# Two Major-Project Proposals in Efficient LLM Inference and Tabular Foundation Models: A Research-Level Technical Report

*Prepared for a final-year B.Tech (AI & ML) major-project proposal. Current as of July 30, 2026. The report starts from fundamentals and builds to research-level detail; each project is covered in all 13 requested sections. Existing work and the proposed contribution are kept strictly distinct.*

## TL;DR

- **Project 1 (Adaptive Speculative Decoding with a learned draft-length controller)** is a strong, implementable, but *incremental* project: the exact idea — a lightweight MLP that predicts per-step speculation length from draft entropy/confidence signals — was published as **SpecKV (arXiv:2605.02888, 2026)**, and adaptive-k work (DISCO, AdaEDL, SpecDec++, PEARL, AdaEAGLE) already crowds the space. It remains publishable at *workshop* level **only if** the student adds the genuinely under-explored pieces: an **asymmetric, wall-clock-calibrated loss** and a **rigorous distributional-equivalence audit**, which SpecKV and DISCO do not combine.
- **Project 2 (Missingness-aware prior for TabPFN)** as originally scoped is **no longer novel**: the precise idea — generating **MNAR missingness mechanisms as causal nodes (X→M, M→M) inside a TabPFN-style synthetic prior** — was published as **"Nearly Optimal Bayesian Inference for Structural Missingness" (PFN-Flow, arXiv:2601.18500, Jan 2026, Harbin Institute of Technology)**, which even runs the with/without-mechanism ablation. LimiX (Sept 2025) already models "variables and missingness" jointly. Novelty can be **restored** by pivoting to under-explored white space (real clinical structured-missingness deployment, an MNAR mechanism on a LimiX/TabPFN-v2 row/column backbone at higher feature counts, or a "prior–reality overlap" measurement contribution).
- **Recommendation:** Accept **both as major projects** — they are excellent learning vehicles and each yields a solid IEEE-style survey — but *re-position each around the narrow, defensible gap* (§6/§11) rather than the original headline. Project 1 is lower-risk to implement; Project 2 is higher-risk but higher-ceiling if the pivot is made.

---

# PART A — PROJECT 1: Adaptive Speculative Decoding with a Learned Draft-Length Controller

## A1. BACKGROUND

**Why this research area exists.** Large language models (LLMs) generate text one token at a time. Each token requires a full forward pass through billions of parameters, and — crucially — during this *decode* phase the GPU spends most of its time **moving weights from High-Bandwidth Memory (HBM) to compute units**, not computing. Prefill (processing the prompt) is compute-bound and reaches high GPU utilization; decode is memory-bandwidth-bound and leaves compute idle. This "memory wall" is the phenomenon speculative decoding exploits.

**The problem researchers are solving.** *How do we produce more than one token per expensive weight-load?* **Speculative decoding (SD)** answers this: a small, cheap **draft model** guesses several future tokens, and the big **target model** verifies all of them **in a single parallel forward pass**. Because the target pass would have loaded the weights anyway, verifying k tokens costs about the same as generating one — so if the draft is right, we get k tokens for the price of one. A rejection-sampling correction guarantees the output distribution is **identical** to the target model's, so quality is provably unchanged.

**Why it matters (academia + industry).** LLM inference now dominates the total cost of ownership of AI services. A 2–3× latency reduction with zero quality loss cuts GPU spend, improves interactive latency, and raises throughput. Speculative decoding matured from research to production standard in 2025: **vLLM, NVIDIA TensorRT-LLM, and SGLang all ship native SD implementations**, and EAGLE-3 has become the de-facto industrial draft architecture, supported across all three engines (vLLM's `--speculative-model`/`--num-speculative-tokens`, SGLang's `--speculative-algorithm EAGLE3`).

**Who works on it.** Google/DeepMind (Leviathan et al. introduced SD), Google DeepMind (Chen et al., concurrent speculative sampling), Meta (Llama draft models; Multi-Token Prediction), the vLLM team (UC Berkeley / community; PagedAttention, P-EAGLE), the SGLang team, NVIDIA (TensorRT-LLM, EAGLE-3 heads, DMS KV-cache compression), Anthropic (Claude serving), DeepSeek (Multi-Token Prediction in DeepSeek-V3), and academic groups (CMU/SpecInfer, HKUST/EAGLE, Intel Labs & Hebrew University/DISCO, Qualcomm AI/AdaEDL).

**Real-world applications.** Interactive chat assistants, coding copilots, agentic pipelines, on-device inference, and any latency-sensitive, small-batch serving scenario. SD helps most exactly where decode is memory-bound (small batch, single user).

## A2. FUNDAMENTAL CONCEPTS

- **Tokenization:** text is split into sub-word units ("tokens"); the vocabulary is a fixed set (e.g., Llama-3.1 has 128,256 tokens).
- **Autoregressive decoding:** the model predicts a distribution over the next token given all previous tokens, samples one, appends it, and repeats — sequential by nature.
- **Transformer inference — prefill vs decode:** *Prefill* processes the whole prompt in one parallel pass (high arithmetic intensity → compute-bound). *Decode* generates one token per pass, re-reading all weights each step (arithmetic intensity ≈ 1 → memory-bandwidth-bound).
- **KV cache:** to avoid recomputing attention over the whole prefix each step, the key/value tensors of past tokens are cached in VRAM. Size ≈ 2 × layers × kv_heads × head_dim × seq_len × bytes.
- **Roofline model & arithmetic intensity (AI):** AI = FLOPs / bytes moved. The "ridge point" I_ridge = peak-FLOPs / memory-bandwidth. If workload AI < I_ridge → memory-bound; else compute-bound. Prefill AI scales with prompt length (compute-bound); decode AI ≈ 1 (memory-bound). This is *the* reason SD works: decode leaves compute idle, so verifying k tokens in parallel is nearly free.
- **Draft model / target model:** the small fast proposer (~0.5B) and the large accurate verifier (~7–8B).
- **Speculative decoding loop:** draft proposes k tokens autoregressively → target scores all k+1 positions in one pass → accept the longest correct prefix → sample a correction/bonus token.
- **Acceptance/rejection sampling (the correctness guarantee):** accept draft token x with probability min(1, p(x)/q(x)), where p is the target prob and q the draft prob; on rejection, sample from the normalized residual (p−q)₊. This makes the output exactly target-distributed.
- **Entropy:** H(p) = −Σ p(v) log p(v). Low entropy = confident (predictable/boilerplate span); high entropy = uncertain (factual/branching position). Entropy is a cheap, already-computed proxy for whether a draft token will be accepted.
- **Hidden states:** the internal vector representation at the last transformer layer; carries rich context and is available for free during the draft pass.
- **Throughput (tokens/sec) vs latency (time-to-first-token, inter-token latency):** SD targets inter-token latency and single-stream throughput.
- **Batch-size effects:** at large batch, decode becomes compute-bound (verifying many candidates activates more compute), so SD's benefit shrinks or can even hurt; SD wins most at batch size 1–4.

**ASCII: one speculative step (k = 4)**
```
draft:   t1  t2  t3  t4        (4 cheap draft forward passes)
target:  ✓   ✓   ✗                (1 parallel verify pass)
         └── accept t1,t2 ──┘  reject t3 → sample correction t3'
result: emitted 3 tokens (t1,t2,t3') for ~1 target pass
```

## A3. RESEARCH EVOLUTION (chronological)

- **Pre-DL / early autoregressive decoding:** greedy, beam search — inherently sequential, one token per model evaluation.
- **Blockwise Parallel Decoding — Stern, Shazeer, Uszkoreit (NeurIPS 2018):** auxiliary heads predict multiple future tokens, then verify; first "propose-then-verify" idea, but approximate (no distributional guarantee).
- **Speculative decoding / speculative sampling — Leviathan, Kalman, Matias (ICML 2023, PMLR v202, pp. 19274–19286; arXiv:2211.17192) and concurrently Chen et al. (arXiv:2302.01318, 2023):** introduced the modified rejection-sampling scheme that is *provably lossless*, reporting a **2×–3× acceleration compared to the standard T5X implementation with identical outputs** (top reported speedup 3.4× on EnDe with T5-small at α = 0.75). This is the foundational pair.
- **Medusa — Cai et al. (ICML 2024; arXiv:2401.10774):** no separate draft model; add extra decoding heads to the target and verify a tree of candidates via tree attention (reported 2.2–3.6× speedup). Its typical-acceptance variant relaxes exactness.
- **SpecInfer — Miao et al. (ASPLOS 2024, pp. 932–949, DOI 10.1145/3620666.3651335):** tree-based token speculation and single-pass parallel verification for serving.
- **Lookahead decoding — Fu et al. (ICML 2024):** exact, parallel, no draft model, using n-gram Jacobi trajectories.
- **EAGLE (ICML 2024, PMLR pp. 28935–28948; arXiv:2401.15077), EAGLE-2 (EMNLP 2024, pp. 7421–7432; arXiv:2406.16858), EAGLE-3 (NeurIPS 2025; arXiv:2503.01840):** feature-level autoregression reusing the target's hidden states; EAGLE-2 adds dynamic draft trees; EAGLE-3 drops feature-prediction for direct token prediction + multi-layer feature fusion ("training-time test"), reaching **3.0–6.5× at temperature 0** across Vicuna-13B, Llama-3.1-8B and Llama-3.3-70B, and about 1.4× over EAGLE-2, becoming the industrial standard.
- **n-gram / prompt-lookup decoding:** draft by copying from the prompt/history — near-zero overhead where text repeats.
- **Self-speculative decoding (Draft & Verify, Zhang et al.):** the target drafts with some layers skipped, verifies with all layers.
- **Adaptive-k line (directly relevant prior art):**
  - **DISCO — Mamou et al. (NeurIPS ENLSP Workshop 2024, PMLR v262 pp. 456–467; arXiv:2405.04304):** a *classifier* decides per step whether to keep drafting; ~10.3% speedup over the best static speculation length, provably identical text; an oracle showed up to 39% headroom over the best static length.
  - **AdaEDL — Agrawal, Jeon, Lee (NeurIPS ENLSP Workshop 2024, PMLR v262 pp. 355–369; arXiv:2410.18351):** *training-free* early stopping via an entropy lower bound on acceptance, stop if 1 − √(γ·H) < λ; reported 10–57% over static, robust at high temperature.
  - **SpecDec++ — Huang et al. (ICML 2024/2025):** frames k-selection as an MDP, proves a threshold policy is optimal, trains an acceptance-prediction head.
  - **PEARL — Liu et al. (ICLR 2025; arXiv:2408.11850):** parallelizes drafting and verification (pre-verify/post-verify) to achieve adaptive length and hide "mutual waiting"; up to 4.43× over autoregressive and 1.50× over vanilla SD; training-free and lossless.
  - **OPT-Tree — Wang et al. (TACL 2025):** adaptive tree maximizing expected accepted tokens under a node budget; up to 3.2× and >10 tokens/step with a strong draft.
  - **AdaEAGLE (arXiv:2412.18910):** explicit Lightweight Draft Length Predictor on top of EAGLE.
- **2025–26 developments:** **SpecKV (arXiv:2605.02888, 2026)** — a single-layer MLP (16 hidden units) predicting acceptance from draft entropy/confidence to pick γ, +56% expected-tokens over fixed γ=4 with 0.34 ms overhead, on a single RTX 3090 with Llama-3.2-1B draft / 3B target; **AdaSpec / FASER / Nightjar / DSDE** — SLO-aware and serving-level adaptive SD; **SVIP** — entropy/KL-TVD acceptance bound; **P-EAGLE (vLLM, Mar 2026)** — parallel drafting to remove EAGLE's sequential-drafting ceiling.

**Why previous methods were insufficient:** fixed k is provably suboptimal because the optimal k varies *within* a single generation; training-free heuristics (AdaEDL, SVIP) leave gains on the table; and trained predictors (DISCO, SpecDec++, SpecKV) optimize a *symmetric* objective (predict acceptance / expected tokens) and generally do **not** encode the asymmetric wall-clock cost structure or rigorously audit distributional equivalence.

## A4. LITERATURE REVIEW (in depth)

**Leviathan, Kalman & Matias — "Fast Inference from Transformers via Speculative Decoding" (ICML 2023).**
- *Motivation:* decode is memory-bound; exploit spare compute.
- *Method:* draft q proposes γ tokens; target p scores them in parallel; accept token i with prob min(1, p_i/q_i); on first rejection sample the residual (p−q)₊/‖(p−q)₊‖₁; sample a bonus token if all accepted.
- *Why lossless (intuition):* the accept step keeps the "agreed" mass min(p,q); the residual step adds back exactly the mass where p>q; summing gives p. (Full derivation in §A10.)
- *Key formulas:* expected accepted tokens per step = (1−α^(γ+1))/(1−α); expected wall-clock speedup = (1−α^(γ+1)) / [(1−α)(γc+1)], with α the mean acceptance rate and c = t_draft/t_target the cost ratio.
- *Results:* 2×–3× over standard T5X with identical outputs (up to 3.4×); empirical α on T5-XXL(11B)/T5-small ≈ 0.53, 0.62, 0.65 (EnDe/CNNDM) and 0.75 at temperature 0.
- *Limitations:* single fixed γ; assumes i.i.d. acceptance (an approximation); benefit collapses if α small or c large.

**Chen et al. — "Accelerating LLM Decoding with Speculative Sampling" (arXiv:2302.01318, 2023).** Concurrent, equivalent scheme applied to Chinchilla 70B; 2–2.5× with no quality change; establishes the same accept/residual rule.

**EAGLE / EAGLE-2 / EAGLE-3.** EAGLE autoregresses at the *feature* (hidden-state) level, reusing the target's top-layer features, raising acceptance versus an independent small draft. EAGLE-2 makes the draft tree *dynamic* (context-dependent topology from confidence). EAGLE-3 abandons feature-prediction for direct token prediction and fuses early/middle/late target-layer features via "training-time test," removing a data-scaling ceiling; reports 3.0–6.5× at temp 0 and ~1.4× over EAGLE-2, plus 1.38× throughput at batch 64 in SGLang. *Limitation:* autoregressive drafting → K sequential draft passes (motivating P-EAGLE's parallel drafting).

**Medusa (ICML 2024).** Multiple decoding heads + tree attention + typical-acceptance. *Advantage:* no separate draft, easy to bolt on. *Limitation:* the typical-acceptance variant is not distribution-exact.

**SpecInfer (ASPLOS 2024).** Token-tree speculation with a single parallel verification pass; a systems-level serving contribution.

**PEARL (ICLR 2025).** Identifies the "mutual waiting" problem of sequential draft/verify. *Pre-verify* checks the first draft token during drafting; *post-verify* keeps drafting during verification. Achieves adaptive length + parallelism; up to 4.43× vs autoregressive, 1.50× vs vanilla SD; training-free and lossless.

**OPT-Tree (TACL 2025).** Constructs an adaptive draft *tree* per step to maximize expected accepted tokens under a node budget; up to 3.2× and >10 tokens/step with a strong draft.

**DISCO, AdaEDL, SpecDec++, AdaEAGLE, SpecKV (adaptive-k core prior art).** All target the "fixed k is suboptimal" gap. DISCO trains a classifier on target-model data to stop drafting, provably preserving text (+10.3%; oracle up to 39% headroom). AdaEDL is training-free entropy thresholding. SpecDec++ proves an MDP threshold policy and trains an acceptance head. AdaEAGLE adds a draft-length predictor to EAGLE. **SpecKV (2026)** is the closest to this proposal: it frames γ-selection as maximizing E[tokens] = f(x,γ)·γ + 1 using a tiny MLP over [mean entropy, mean confidence, max entropy, min confidence, compression level], reporting a draft-confidence/entropy ↔ acceptance correlation ≈ 0.56, and +56% expected-tokens with 0.34 ms/decision on a 24 GB RTX 3090.

## A5. EXISTING SOLUTIONS — comparison

| Method | Draft mechanism | k / length | Adaptive? | Lossless? | Extra training | Reported speedup |
|---|---|---|---|---|---|---|
| Leviathan / Chen 2023 | separate small model | fixed γ | No | Yes (exact) | No | 2×–3× (up to 3.4×) |
| Medusa (2024) | target + extra heads | tree | tree topology | typical-accept (approx) | heads | 2.2–3.6× |
| SpecInfer (2024) | small models, token tree | tree | tree | Yes | No | serving gains |
| Lookahead (2024) | none (Jacobi n-gram) | window | window | Yes | No | ~1.5–2× |
| EAGLE-1/2/3 | feature-level draft head | tree (dyn.) | EAGLE-2/3 yes | Yes | draft head | up to 6.5× |
| DISCO (2024) | any + classifier | dynamic stop | Yes | Yes | classifier | +10.3% vs best static |
| AdaEDL (2024) | any + entropy bound | dynamic stop | Yes | Yes | **none** | +10–57% vs static |
| SpecDec++ (2024/25) | draft + accept head | dynamic (MDP) | Yes | Yes | accept head | task-dependent |
| PEARL (ICLR 2025) | any draft/verify | adaptive+parallel | Yes | Yes | **none** | up to 4.43× |
| OPT-Tree (TACL 2025) | any | adaptive tree | Yes | Yes | No | up to 3.2× |
| SpecKV (2026) | draft + MLP | per-step γ | Yes | Yes (greedy) | tiny MLP | +56% E[tokens] over γ=4 |
| **This project** | draft + MLP controller | per-step k | Yes | **audited** | tiny MLP | target 1.1–1.3× over best fixed-k |

**Complexity:** the controller adds O(1) per step (a few-hundred-parameter MLP over ~5–10 scalar features); target/draft cost dominates. Memory overhead negligible.

## A6. GAP ANALYSIS (blunt)

**The headline idea is largely taken.** "Train a lightweight MLP on draft-forward-pass signals (hidden state, entropy, acceptance history) to pick per-step k" is essentially **SpecKV (2026)** and closely related to **DISCO (2024)** and **SpecDec++ (2024/25)**. As stated in the MVP, the project risks being "a re-implementation of SpecKV with different inputs."

**What is genuinely still under-explored (the defensible gap):**
1. **Asymmetric, wall-clock-calibrated loss.** Existing trained controllers optimize a *symmetric* proxy (predicted acceptance, or E[tokens]=α·k+1). But the true cost is asymmetric: **over-drafting wastes draft FLOPs ~linearly (the γc term)** while **under-drafting forfeits an entire target forward pass** (the far more expensive resource). No prior adaptive-k paper trains the controller against a loss that directly encodes this asymmetry via the measured cost coefficient c. This is the real ML contribution.
2. **Distributional-equivalence audit as a first-class deliverable.** Papers *assert* losslessness (it follows from the accept/residual rule, which the controller does not touch). Few *empirically verify* it. Making this a rigorous experiment (two-sample / total-variation test between adaptive-SD outputs and pure target sampling at matched seeds) is novel in presentation and pedagogically valuable.
3. **Hidden-state features, not just logits.** SpecKV uses only entropy/confidence scalars. Using the draft **hidden state** (via a learned linear probe) to predict acceptance is under-explored and could beat scalar features — but must be shown to still cost microseconds.
4. **Within-generation variance characterization.** A clean empirical study of how optimal k varies *within one sequence* (boilerplate vs factual spans) with an oracle upper bound (à la DISCO's 39% headroom), tailored to a 0.5B/7B pair on one domain.

**Honest verdict:** the *gap is narrow*. This is a solid engineering + small-ML-contribution project, realistically a **workshop paper**, not a main-conference novelty, unless items 1–3 are executed and clearly differentiated from SpecKV/DISCO.

## A7. PROPOSED SOLUTION

**Main idea.** Insert a *tiny* controller C_φ inside the decode loop that, before each drafting round, predicts the number of tokens k the draft should speculate, using only signals already produced by the draft forward pass: the last hidden state h_t, the output entropy H_t, and a short window of recent acceptance outcomes a_{t−1..t−w}. The controller is trained **offline** on acceptance traces, against an **asymmetric loss** calibrated to the measured cost ratio c. The accept/residual verification rule is **unchanged**, so outputs remain provably target-distributed.

**Novel contribution (vs SpecKV/DISCO/SpecDec++):**
1. An **asymmetric regret loss** L(k̂; k*) that penalizes under-prediction (a wasted target pass) more than over-prediction (wasted draft FLOPs), with the penalty ratio derived from c.
2. A **hidden-state probe** feature path (linear projection of h_t) in addition to entropy/confidence.
3. A **distributional-equivalence test** (TV-distance / KS on token stats + exact-match rate at temperature 0) proving quality is unchanged.
4. An **oracle-gap study** quantifying achievable headroom on the chosen 0.5B/7B pair and domain.

**Formal hypothesis.** *Given a fixed target–draft pair and domain, a controller trained with an asymmetric, c-calibrated loss on offline acceptance traces will achieve higher wall-clock tokens/sec than the best fixed k ∈ {2,4,6,8} and than a symmetric-loss controller, while producing outputs statistically indistinguishable from pure target sampling.*

**Expected improvement (realistic).** Over the *best* fixed k, expect **1.1–1.3× tokens/sec** (DISCO ~10%; SpecKV's +56% is over the *default* γ=4, far less over the *best* fixed k). The asymmetric loss should recover a measurable slice of the oracle gap (DISCO's oracle showed up to 39% over best static). Controller overhead must stay <0.5 ms/step.

## A8. SYSTEM ARCHITECTURE

```
                      ┌──────────────────── OFFLINE ────────────────────┐
 target corpus  ──▶  │ Trace Collector: run vanilla SD over corpus,     │
                     │ log per step (h_t, H_t, accept_hist, k_used,     │
                     │ #accepted, t_draft, t_target)                     │
                     └───────────────┬──────────────────────────────────┘
                                     ▼
                     ┌──────────────────────────────────────────────────┐
                     │ Controller Trainer: fit C_φ with asymmetric loss  │
                     │ calibrated by measured c = t_draft/t_target       │
                     └───────────────┬──────────────────────────────────┘
                                     ▼  (few-hundred-param MLP weights φ)
 ┌───────────────────────────── ONLINE DECODE LOOP ─────────────────────────────┐
 │  prompt ─▶ [Draft model qθ] ──▶ h_t, H_t ──▶ [Controller C_φ] ─▶ k̂          │
 │                 │                                     │                        │
 │                 ▼ (draft k̂ tokens autoregressively)  │                        │
 │           draft tokens t1..t_k̂                         │                        │
 │                 ▼                                                             │
 │           [Target model pθ] verify k̂+1 positions in ONE pass                  │
 │                 ▼                                                             │
 │       accept min(1,p/q); residual on reject; bonus token                      │
 │                 ▼                                                             │
 │       emit accepted prefix + correction ; update accept_hist ; loop           │
 └───────────────────────────────────────────────────────────────────────────────┘
```

**Modules & communication:** (1) **Draft** emits logits + hidden state; (2) **Controller** consumes cheap features, emits k̂ (µs latency); (3) **Draft** rolls out k̂ tokens; (4) **Target** verifies in parallel; (5) **Verifier** applies the unchanged accept/residual rule and updates the acceptance-history buffer feeding the controller next step.

## A9. ALGORITHMS

**Trace collection (offline):**
```
for prompt in corpus:
    ctx = prefill(prompt)
    while not done:
        k = K_MAX
        draft_tokens, feats = draft_rollout(qθ, ctx, k)   # feats: h_t,H_t,hist
        n_acc, correction = target_verify(pθ, ctx, draft_tokens)  # exact rule
        log(feats, k, n_acc, time_draft, time_target)
        ctx = append(ctx, draft_tokens[:n_acc], correction)
# derive k*(step) = argmax_k  reward(k, n_acc_curve, c)
```

**Controller training (offline), asymmetric loss:**
```
c = mean(time_draft_per_token)/mean(time_target_pass)     # cost ratio
for (x_feats, k_star) in traces:
    k_hat = C_phi(x_feats)                # scalar (regress) or logits over {1..K_MAX}
    if k_hat < k_star:  loss = LAMBDA_UNDER * (k_star - k_hat)   # forfeited target pass
    else:               loss = c * (k_hat - k_star)             # wasted draft FLOPs
    backprop(loss)
# LAMBDA_UNDER >> c encodes the asymmetry (LAMBDA_UNDER ≈ 1/c)
```

**Adaptive speculative decode loop (online):** as in the architecture diagram; the only change from vanilla SD is `k = C_phi(features)` in place of a constant. The verification rule is untouched ⇒ losslessness preserved.

*Complexity:* controller inference O(d·H) with d≈5–10 features, H≈16 hidden units ⇒ a few hundred FLOPs, ≪ one draft token. Trace collection O(corpus tokens). Training O(epochs·traces).

*Alternatives considered:* (a) RL/bandit online adaptation (SpecKV mentions a contextual-bandit view) — higher variance, harder to make lossless-auditable; (b) MDP threshold policy (SpecDec++) — elegant but needs an accept head; (c) training-free entropy rule (AdaEDL) — simplest baseline, must be included as an ablation.

## A10. MATHEMATICAL FOUNDATIONS

**Accept/residual rule (why it is exact).** Draft samples x∼q. Accept with prob min(1, p(x)/q(x)). If rejected, resample x'∼(p−q)₊ / Σ(p−q)₊, where (p−q)₊(v)=max(0, p(v)−q(v)). Claim: the emitted token is ∼ p.
*Proof.* P(emit v) = P(propose v)·P(accept v) + P(reject)·P(resample v). First term = q(v)·min(1, p(v)/q(v)) = min(q(v), p(v)). Rejection mass = 1 − Σ_v min(q(v), p(v)) = Σ_v (q(v) − min) = Σ_v (q−p)₊ = Σ_v (p−q)₊ (both partial sums are equal because Σq = Σp = 1). Resample term = [Σ(p−q)₊] · (p(v)−q(v))₊ / Σ(p−q)₊ = (p(v)−q(v))₊. Sum: min(p,q) + (p−q)₊ = p(v). ∎ The controller only changes *how many* tokens are proposed, never the accept rule, so exactness is untouched.

**Expected accepted tokens.** Under i.i.d. acceptance with per-token acceptance α, the expected tokens produced per step (incl. bonus) = (1 − α^(k+1)) / (1 − α).

**Wall-clock speedup (improvement factor).** With cost ratio c = t_draft/t_target and speculation length k,
IF(k) = (1 − α^(k+1)) / [(1 − α)(k·c + 1)].
The numerator saturates in k (→ 1/(1−α)); the denominator grows linearly. There is a finite optimal k*.

**Optimal k derivation (intuition).** Maximizing IF(k) (set dIF/dk = 0): because the numerator saturates while the denominator is linear (kc+1), k* increases with α and decreases with c. As α→1, k* grows; as c→0 (very cheap draft), k* grows. When α varies *within* a sequence, a single k is suboptimal — the motivation for the controller.

**Asymmetric controller loss.** Let k* be the oracle length and k̂ the prediction:
L(k̂,k*) = λ_under·(k*−k̂)₊ + c·(k̂−k*)₊, with λ_under ≈ (cost of one target pass)/(cost of one draft token) = 1/c (so λ_under ≫ c).
Interpretation: under-predicting by one token risks triggering an extra full target pass (expensive), whereas over-predicting by one token wastes only ~c of a target pass (cheap). Minimizing expected L yields a policy that skews toward slightly *longer* drafts — exactly the bias the symmetric E[tokens] objective misses.

**Distributional-equivalence metric.** At temperature 0, exact-match rate of generated sequences vs pure target greedy must be 100%. At temperature >0, compare token-frequency and per-position distributions via total-variation distance and a KS/chi-square test over matched prompts and seeds; equivalence ⇒ TV ≈ 0 within Monte-Carlo error.

## A11. COMPARISON WITH STATE OF THE ART (2025–26): IS IT STILL NOVEL?

**Largely NOT novel as originally framed.** SpecKV (2026) already trains a tiny MLP on draft entropy/confidence to pick γ; DISCO (2024) trains a classifier to stop; SpecDec++ (2024/25) trains an acceptance head via an MDP; AdaEAGLE adds a draft-length predictor. The general concept "learn per-step k from draft signals" is done.

**What remains unexplored (to restore novelty):**
- The **asymmetric, c-calibrated loss** (§A6, §A10) — none of SpecKV/DISCO/SpecDec++ train against the true asymmetric wall-clock cost.
- **Hidden-state probe features** vs scalar entropy/confidence only.
- A **rigorous distributional-equivalence audit** paired with the adaptive controller.
- A focused **within-sequence oracle-gap** study for a specific 0.5B/7B pair on one domain, plus the interaction with quantization (SpecKV showed compression shifts the optimal γ — a controlled single-GPU experiment here is tractable).

**Concrete modification to publish:** position the paper as *"Cost-asymmetric draft-length control: closing the oracle gap that symmetric controllers leave open,"* explicitly benchmarking against SpecKV, DISCO, AdaEDL, and fixed-k, with the equivalence audit as a headline figure.

## A12. PUBLICATION POTENTIAL (1–10, justified)

| Criterion | Score | Reasoning |
|---|---|---|
| Novelty | 4 | Core idea pre-empted by SpecKV/DISCO; asymmetric loss + audit is the salvageable delta. |
| Research impact | 5 | Small but real; SD is a hot, practically important area. |
| Implementation difficulty | 6 | Manual SD loop + tiny MLP is very doable on 24 GB; timing-accurate profiling is the fiddly part. |
| Publication potential | 5 | Realistic target: **workshop** (ENLSP@NeurIPS, ES-FoMo@ICML, MLSys workshops); not a main track. |
| Industrial relevance | 8 | Directly relevant to vLLM/SGLang/TensorRT-LLM serving. |
| Resume value | 8 | "I built speculative decoding from scratch and beat fixed-k" is a strong signal. |
| UG difficulty | 6 | Tractable with strong systems/PyTorch skills; timing-accurate benchmarking is the hard skill. |

## A13. GUIDE DISCUSSION NOTES (Project 1)

**2-min:** "LLMs are slow because they make one token per expensive memory read. Speculative decoding uses a small model to guess several tokens and a big model to check them all at once, for free quality-wise. Everyone uses a *fixed* guess length, which is wasteful because the right length changes mid-sentence. I train a tiny neural net inside the decode loop to pick the guess length per step, using signals the draft model already computes, and I train it with a cost-aware loss that knows guessing too short is worse than guessing too long."

**5-min:** add the memory-wall/roofline reason SD works, the accept/residual guarantee (quality provably unchanged), the IF(k) = (1−α^{k+1})/((1−α)(kc+1)) formula and why a single k is suboptimal, and the honest note that SpecKV/DISCO did the base idea — my delta is the asymmetric loss and the equivalence audit.

**15-min technical:** full derivation of the accept-rule exactness; the expected-tokens and improvement-factor formulas; how α varies within a sequence (oracle study); the controller feature set and the asymmetric loss with λ_under = 1/c; the offline trace-collection → training → in-loop-inference pipeline; ablations vs fixed k∈{2,4,6,8}, AdaEDL, and a symmetric-loss controller; and the TV/KS distributional-equivalence experiment.

**Likely (incl. hostile) questions & best answers:**
- *"Isn't this just tuning a hyperparameter?"* No — k is not tuned once; it is predicted *per step* from live signals, and the contribution is the *cost-asymmetric objective*, not the value of k.
- *"Where is the ML?"* The controller is a trained predictor with a novel loss, plus a linear hidden-state probe. The systems wrapper is engineering; the loss + feature study is the ML.
- *"What did you build vs. glue together?"* I build the SD loop, trace collector, controller, and asymmetric-loss trainer myself; I *use* HF Transformers for the models.
- *"Why is this hard?"* The controller must cost microseconds or it eats the speedup, and you must prove you didn't break the distribution.
- *"Didn't SpecKV already do this?"* Yes, the base idea; I differentiate via the asymmetric loss, hidden-state features, and a rigorous equivalence audit, and I benchmark directly against SpecKV.

**Accept as major project?** Yes — with the re-positioning. It teaches inference internals deeply and produces a defensible workshop-grade result.

**Likely guide suggestions:** narrow to one domain + one model pair; add a quantization-interaction experiment; include the AdaEDL training-free baseline; report tokens/sec on real hardware, not just expected-tokens.

**Implementation notes:** a single 24 GB GPU suffices (Llama-3.1-8B or Qwen2.5-7B target in FP16/INT8 + ~0.5B draft). Libraries: PyTorch, HF Transformers (manual SD loop for per-step logging), optionally vLLM for baseline throughput, CUDA events for timing. Timeline (8–10 mo): M1–2 SD loop + baselines; M3–4 trace collection + oracle study; M5–6 controller + asymmetric loss; M7 equivalence audit; M8 ablations; M9–10 writing. **Risks:** (a) controller overhead eats the gain; (b) gains over *best* fixed-k are small and within noise; (c) SpecKV overlap perceived as insufficient novelty — mitigate by leading with the asymmetric-loss framing and audit.

---

# PART B — PROJECT 2: A Missingness-Aware Prior for Tabular Prior-Data Fitted Networks (TabPFN)

## B1. BACKGROUND

**Why this area exists.** Tabular data (rows = samples, columns = features) is the workhorse of biomedicine, finance, and science. For 20 years, gradient-boosted trees (XGBoost, LightGBM, CatBoost) dominated it; deep learning underperformed. **TabPFN** changed this: a transformer **meta-trained once on millions of synthetic datasets** predicts on a *new* dataset in a single forward pass, with the training set fed in as context ("in-context learning"). It now matches or beats tuned trees on small/medium data.

**The problem.** Because TabPFN never sees real data during meta-training, **the synthetic prior *is* the model** — prior design is the main research lever. Real data is often **Missing-Not-At-Random (MNAR)**: the fact that a value is absent is itself informative (a patient skips a test *because* they're healthy; income is blank *because* it's high). The standard **impute-then-predict** pipeline destroys this signal by pretending the value was merely unknown. If the meta-training prior never contains informative missingness, the model can't learn to read absence as evidence.

**Why it matters (academia + industry).** Clinical risk models, credit decisioning, and survey analysis are riddled with MNAR missingness; getting it right improves both accuracy and calibration. Industry players: **Prior Labs** (the TabPFN startup; TabPFN-2.5 / TabPFN-3 used at Affirm for credit risk and Hitachi Rail for track-anomaly detection), **University of Freiburg / Frank Hutter's group** (TabPFN origin), **Amazon** (AutoGluon, Mitra), **Google** (tabular ML), **Inria / Gaël Varoquaux & Marine Le Morvan** (TabICL, NeuMiss, missing-data theory).

**Applications.** Small-data clinical prediction, drug discovery, materials science, credit/fraud, geotechnical and soil mapping, and missing-value imputation itself.

## B2. FUNDAMENTAL CONCEPTS

- **Tabular ML:** predict a target column from feature columns; historically dominated by trees.
- **Foundation model / tabular foundation model (TabFM):** a single pre-trained model reused across datasets without retraining.
- **TabPFN:** a Prior-Data Fitted Network for tabular data; pre-trained on synthetic datasets, does in-context prediction in one forward pass.
- **Bayesian inference & posterior predictive distribution (PPD):** given data D and a prior over data-generating functions Π, the PPD is p(y|x,D) = ∫_Π π(y|x) p(π|D) dπ — average predictions over all plausible explanations weighted by how well they fit D.
- **Meta-learning / prior / synthetic datasets:** instead of one dataset, we learn a *distribution over datasets*; each synthetic dataset is one draw from the prior.
- **Structural causal model (SCM):** a DAG of variables where each node is a (nonlinear) function of its parents plus noise: X_i ← f_i(PA_i, U_i). TabPFN samples a random MLP/DAG, drops connections for sparsity, applies random activations and noise, and reads off features + target.
- **MCAR/MAR/MNAR (worked examples):**
  - *MCAR (Missing Completely At Random):* P(missing) independent of everything — e.g., a lab machine randomly drops readings. Ignorable.
  - *MAR (Missing At Random):* P(missing) depends only on *observed* data — e.g., older patients skip a test, and age is recorded. Ignorable given observed.
  - *MNAR (Missing Not At Random):* P(missing) depends on the *unobserved* value itself — e.g., high earners refuse to state income; a metabolite below the detection limit is left blank (left-censoring). **Non-ignorable** — the missingness carries signal about the missing value/target.
- **Missingness indicator matrix M:** M_ij=1 if cell (i,j) is missing. The joint p(X,M) factorizes differently under MCAR/MAR/MNAR.
- **Imputation methods:** mean/median fill, MICE (multiple imputation by chained equations), KNN, MissForest, EM, GAIN — all *reconstruct* values then predict; they generally assume MAR and destroy MNAR signal.
- **Attention & permutation symmetry:** tables have no natural row order (invariance to row permutation) and (for the model's purposes) exchangeable columns (equivariance to column permutation). TabPFN uses **two-way attention**: each cell attends across features within its row (inter-feature) and across rows within its feature (inter-sample).
- **In-context learning:** predictions come from conditioning on the provided (train) rows, with no gradient updates.

**ASCII: MNAR mechanism in the causal graph**
```
     U (noise)                     "absence is a child of the value"
      │
      ▼
  X1 ─▶ X3 ─▶ Y            X3 ──▶ M3   (X→M : self-masking, MNAR)
  │           ▲            M3 ──▶ M4   (M→M : structural propagation)
  X2 ─────────┘            e.g. skip "Smoker?" ⇒ "Cigarettes/day" undefined
```

## B3. RESEARCH EVOLUTION

- **Classical missing-data theory:** **Rubin (1976, Biometrika)** defines MCAR/MAR/MNAR and *ignorability*; **Little & Rubin, *Statistical Analysis with Missing Data*** — the canonical reference. Multiple imputation and the EM algorithm follow.
- **MICE / multiple imputation (van Buuren):** iterative conditional models; standard in biostatistics but model-specified and MAR-assuming.
- **Trees with native missingness:** **XGBoost** learns a default direction per split; **LightGBM** similarly — handle missing without explicit imputation, a key reason trees dominated.
- **Deep tabular models:** **TabNet**, **FT-Transformer**, and **Gorishniy et al., "Revisiting Deep Learning Models for Tabular Data" (NeurIPS 2021)** — competitive deep baselines. **Grinsztajn, Oyallon & Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022, Datasets & Benchmarks; arXiv:2207.08815)** — trees still win on ~10K-sample data; lists inductive biases NNs must acquire (robust to uninformative features, preserve data orientation, learn irregular functions).
- **PFNs — Müller et al., "Transformers Can Do Bayesian Inference" (ICLR 2022; arXiv:2112.10510):** the founding idea — restate posterior approximation as supervised prediction on data sampled from a prior; a transformer trained to predict masked labels approximates the PPD, with **over 200-fold speedups** in multiple setups vs MCMC (NUTS) / SVI.
- **TabPFN v1 — Hollmann et al. (ICLR 2023):** applies PFNs to tabular classification via an SCM prior; solves small tables "in a second."
- **TabPFN v2 — Hollmann et al., *Nature* 637:319–326, Jan 2025 (DOI 10.1038/s41586-024-08328-6):** classification + regression, two-way attention, datasets up to 10,000 samples and 500 features; **"In 2.8 s, TabPFN outperforms an ensemble of the strongest baselines tuned for 4 h in a classification setting,"** a speedup of 5,140× (classification) and 3,000× (regression). Native NaN handling via missingness indicators added in TabPFN-2.5/3.
- **Missing-data deep learning — NeuMiss, Le Morvan et al. (NeurIPS 2020; arXiv:2007.01627):** derives the optimal predictor under MAR and *self-masking MNAR*; a network whose non-linearity is *multiplication by the missingness indicator*; parameter/compute cost independent of the number of missing patterns; robust to the mechanism. The Le Morvan/Varoquaux line argues absence should be modeled, not imputed away.
- **2025–26 TabFM explosion:** **TabICL** (feature-then-row attention, scalable), **TabDPT**, **CARTE**, **Mitra** (Amazon; curated synthetic-prior mixtures, beats TabPFN v2/TabICL), **TabPFN-Wide** (>50k features), **Orion-MSP/Orion-Bix**, **TabICLv2 (2026)**. **TabImpute (arXiv:2510.02625, Oct 2025)**: zero-shot imputation on TabPFN, with 13 missingness patterns (1 MCAR, 1 MAR, 11 MNAR) and the **MissBench** benchmark (42 OpenML datasets). **LimiX (arXiv:2509.03505, Sept 2025; LimiX-2M at ICML 2026)**: models tabular data as a **joint distribution over variables and missingness** via masked joint-distribution modeling. **PFN-Flow — "Nearly Optimal Bayesian Inference for Structural Missingness" (arXiv:2601.18500, Jan 2026, Harbin Institute of Technology):** the closest prior art (see §B4/§B11).

## B4. LITERATURE REVIEW (in depth)

**Müller et al., "Transformers Can Do Bayesian Inference" (ICLR 2022).**
- *Motivation:* Bayesian inference is powerful but intractable; can a transformer amortize it?
- *Method:* sample a task π from a prior; sample points+labels; mask one label; train the transformer to predict it. The training objective — expected cross-entropy over prior-sampled datasets — is minimized exactly when the network outputs the true PPD.
- *Result:* PFNs approximate GP posteriors near-exactly and run **over 200× faster** than MCMC (NUTS)/SVI; well-calibrated intervals.
- *Limitation:* quality is entirely bounded by prior quality (the "no free lunch" caveat they state).

**Hollmann et al., TabPFN v1 (ICLR 2023) & v2 (*Nature* 2025).**
- *Method:* an SCM-based prior generates synthetic tabular tasks; a transformer with two-way (row/column) attention conditions on the train rows and predicts test labels in one pass. v2 adds regression, mixed types, and scales to 10,000 rows / 500 features.
- *Results:* v2 beats an ensemble of strong baselines (4-hour tuning) in 2.8 s; state-of-the-art on small/medium data; 5,140× (classification) / 3,000× (regression) speedup at equal accuracy.
- *Missingness handling:* v2/2.5/3 encode NaNs with a binary indicator concatenated to the (mean-imputed) value — an *architectural* signal, but the *prior* historically contained little informative (MNAR) missingness.
- *Limitations:* row/feature/class caps and prior–reality mismatch.

**NeuMiss — Le Morvan et al. (NeurIPS 2020).**
- *Contribution:* under a linear-response assumption and MAR / self-masking MNAR, the optimal predictor is a function of observed entries *and* the mask; a Neumann-series unrolling yields an architecture using multiplication-by-mask as its non-linearity, with cost independent of the number of missing patterns and provable Bayes-risk bounds; robust to the mechanism.
- *Why it matters here:* it is the theoretical justification that *the mask is evidence*, exactly the signal impute-then-predict discards.

**LimiX (arXiv:2509.03505, Sept 2025; LimiX-16M / LimiX-2M).**
- *Method:* treats a table as a joint distribution over variables *and missingness*; pretrained via **masked joint-distribution modeling** (random cell masking, predict hidden entries) on SCM-sampled synthetic data; a 12-block transformer alternating sample- and feature-attention; supports classification, regression, imputation, and generation in one model.
- *Results:* consistently beats XGBoost, deep tabular nets, and prior TabFMs across 10 benchmarks; introduces the first LDM scaling law.
- *Relation to this project:* LimiX makes missingness a *modeling target* via masking/corruption but does **not** encode an MNAR causal *mechanism* (M as child nodes with X→M / M→M) in the prior.

**PFN-Flow — "Nearly Optimal Bayesian Inference for Structural Missingness" (arXiv:2601.18500, Jan 2026, Harbin Institute of Technology; preprint, no venue acceptance stated).**
- *Method (the exact proposed idea):* a **second-order SCM prior** in which **missingness indicators M are generated as SCM child nodes with both X→M ("state-dependent invalidity") and M→M ("propagation") edges**, via a randomized "score-and-quantile" gate; a PFN (Transformer encoder, **width 512, 12 layers, 4 heads, FFN 1024**) is trained to approximate the label PPD and *embeds both value and binary mask as tokens*, implicitly marginalizing over missing values in one forward pass; an optional Conditional-Flow-Matching head models the missing-value posterior (imputation). Pretrained 120 h on one RTX PRO 6000; tasks up to 100 features, n ≈ 1152.
- *Datasets/eval:* an "OpenML Missingness Benchmark" — 43 classification datasets with native missingness + 15 datasets × 10 MNAR masks for imputation; ~50 baselines (XGBoost/LightGBM/CatBoost/TabPFN × many imputers).
- *Results:* PFN-Flow ranks **#1** in both missingness regimes: AUC **0.8694** (rank 16.83) vs CatBoost+TDM 0.8664 and raw TabPFN 0.8545 (low, ≤10%); AUC **0.8172** vs raw TabPFN 0.7985 (high, >10%). Inference **0.061 s** vs ~131–161 s for the strongest baselines (≈2–3×10³ speedup). *Gains over the best boosting+imputer baseline are small (~0.003 AUC); the big wins are vs raw TabPFN (~+0.015) and on speed/rank.*
- *Headline ablation (the one this project proposed):* **PFN-NSM** = the same prior with X→M but **no M→M propagation** — the full model beats it (0.8694 vs 0.8663 low; 0.8172 vs 0.8065 high), and both beat raw TabPFN. So the with/without-mechanism ablation is *already run*.
- *Limitations they state:* MNAR is not identifiable in general (correctness is in-model, conditional on prior specification); scale capped at 100 features / N<10k; no large-N engineering tricks.

**TabImpute (arXiv:2510.02625).** Zero-shot imputation on TabPFN with 13 synthetic missingness *patterns* (1 MCAR, 1 MAR, 11 MNAR) and entry-wise featurization (100× speedup); MissBench (42 OpenML datasets). It adds missingness as *corruption patterns*, not as a causal mechanism in the graph, and notes MCAR pretraining generalizes because it models P(X_ij | X_obs), not the missingness dynamics.

## B5. EXISTING SOLUTIONS — comparison

| Method | Handles missingness by | MNAR-aware? | Reads mask as evidence? | Notes |
|---|---|---|---|---|
| Mean/median impute → any model | reconstruct then predict | No | No | Destroys MNAR signal |
| MICE / multiple imputation | conditional models, MAR | Weakly | Partially | Model-specified, slow |
| XGBoost / LightGBM (native) | learned default split direction | Implicitly | Via routing | Strong baseline |
| CatBoost | native categorical + NaN | Implicitly | Partially | Strong baseline |
| NeuMiss (2020) | multiply-by-mask non-linearity | Yes (self-masking) | **Yes** | Linear-response theory |
| TabPFN v2/2.5/3 | NaN indicator + mean-impute | Architecturally partial | Indicator only | Prior lacked MNAR mechanism |
| TabImpute (2025) | 13 synthetic patterns (incl. MNAR) as corruption | Pattern-level | Indirect | Imputation, not mechanism-in-graph |
| LimiX (2025) | masked joint-distribution modeling | Joint but not causal | Yes (mask modeled) | Masking, not X→M/M→M mechanism |
| **PFN-Flow (2026)** | **M as SCM child nodes (X→M, M→M)** | **Yes (structural)** | **Yes** | **The exact proposed idea** |
| **This project (original)** | same as PFN-Flow | Yes | Yes | **Pre-empted** |

## B6. GAP ANALYSIS (blunt)

**The originally proposed contribution is already published.** PFN-Flow (arXiv:2601.18500, Jan 2026) does precisely what the MVP proposes — generates MNAR missingness as causal nodes (X→M and M→M) inside a TabPFN-style synthetic prior, trains a PFN that reads the mask as evidence and marginalizes rather than imputes, evaluates on OpenML datasets with native missingness vs XGBoost+imputation / CatBoost / TabPFN, and runs the with/without-mechanism ablation. LimiX (Sept 2025) already models "variables and missingness" jointly. So the headline novelty is gone.

**White space that genuinely remains (to restore novelty):**
1. **Higher-feature / larger-N regime.** PFN-Flow caps at 100 features, N<10k, and "does not adopt large-N engineering tricks." A missingness-mechanism prior combined with a **TabPFN-v2 / LimiX-style explicit row-column-attention backbone** at higher feature counts is unexplored.
2. **Real structured-missingness deployment.** PFN-Flow evaluates on OpenML (with synthetic MNAR masks for imputation). A study on **real clinical/survey datasets with genuinely MNAR native missingness** (not synthetically masked) is under-explored and high-impact.
3. **"Prior–reality overlap" measurement** as a first-class contribution: a method to quantify how close the synthetic missingness prior is to a target real dataset's missingness distribution (compare mask co-occurrence graphs, missingness-rate-vs-target correlations, or a two-sample test on (X_obs, M) between synthetic draws and the real dataset). No paper cleanly operationalizes this; it is a defensible, novel *evaluation* contribution.
4. **Self-masking vs propagation vs label-linked decomposition** beyond PFN-Flow's single NSM ablation — isolating X→M (self-masking) vs M→M (structural) vs M←Y (label-dependent), and characterizing which real datasets need which.

**Honest verdict:** as originally framed, novelty ≈ 2/10 (pre-empted). With a pivot to (2)+(3) — real MNAR clinical data + a prior–reality overlap metric — it becomes a legitimate, if still incremental, contribution suitable for a workshop or a strong undergraduate thesis, and an excellent implementation/learning project regardless.

## B7. PROPOSED SOLUTION (re-positioned)

**Main idea (unchanged core, re-positioned contribution).** Write a PFN prior generator *from scratch* (random DAGs, nonlinear structural equations, noise) and generate **missingness mechanisms as part of the causal graph** (X→M self-masking, M→M propagation, and optionally M←Y label-linked), so a small transformer meta-trained on this prior reads absence as evidence. **Because the mechanism-in-prior idea is now published (PFN-Flow), the *stated novelty* becomes:** (a) a **prior–reality overlap metric** and experiment design, (b) a **real-native-MNAR evaluation** (clinical/survey), and (c) a **mechanism-decomposition ablation** finer than PFN-Flow's.

**Architecture (symmetry-constrained).** Row-permutation *invariance* + column-permutation *equivariance* via two-way attention (inter-feature within a row; inter-sample within a feature), value+mask token embeddings. MVP: ~5–10M parameters, ≤1000 rows, ≤20 features, ≤10 classes — deliberately small to train on a single 24 GB GPU.

**Formal hypothesis.** *A PFN meta-trained on a prior that contains MNAR missingness mechanisms (X→M, M→M, M←Y) will, on real datasets with native MNAR missingness, outperform (i) the same prior with missingness removed, (ii) XGBoost/CatBoost with imputation, and (iii) released TabPFN — and the size of its advantage will correlate with a measurable "prior–reality overlap" score.*

**Expected improvement (realistic).** Small on accuracy (PFN-Flow saw ~0.003 AUC over strong baselines, ~0.015 over raw TabPFN) but potentially larger on **calibration** and on datasets where missingness is strongly target-linked. The novel, more defensible result is the **overlap-vs-gain correlation**.

## B8. SYSTEM ARCHITECTURE

```
 ┌──────────────── PRIOR GENERATOR (from scratch) ────────────────┐
 │ 1. sample DAG G (random growing net / Erdős–Rényi)              │
 │ 2. sample structural eqs f_i (MLP/affine + random activation)   │
 │ 3. sample noise U_i                                             │
 │ 4. generate complete X via X_i ← f_i(PA_i, U_i); pick target y  │
 │ 5. **generate M: M_j ← g(PA(M_j))  with X→M, M→M, (M←Y)**       │
 │ 6. mask: X_obs = X·(1−M) + ⊥·M ; emit (X_obs, M, y)             │
 └───────────────────────────────┬─────────────────────────────────┘
                                  ▼   millions of synthetic tasks
 ┌──────────────── PFN META-TRAINING (single 24GB GPU) ───────────┐
 │ two-way attention transformer (row-invariant, col-equivariant) │
 │ embed value + mask tokens ; minimize CE on held-out labels     │
 └───────────────────────────────┬─────────────────────────────────┘
                                  ▼   frozen weights
 ┌──────────────── INFERENCE (in-context, no grad) ───────────────┐
 │ feed real train rows (with native NaNs+mask) as context        │
 │ + query row → single forward pass → PPD over y                 │
 └───────────────────────────────┬─────────────────────────────────┘
                                  ▼
 ┌──────────────── EVALUATION ────────────────────────────────────┐
 │ (a) ablation: prior WITH vs WITHOUT missingness mechanism      │
 │ (b) vs XGBoost+impute, CatBoost, released TabPFN               │
 │ (c) PRIOR–REALITY OVERLAP: compare synthetic (X_obs,M) dist.   │
 │     to real dataset's; correlate overlap with accuracy gain    │
 └─────────────────────────────────────────────────────────────────┘
```

## B9. ALGORITHMS

**SCM prior sampling with missingness mechanism:**
```
def sample_task(n_rows, n_feat, n_classes):
    G = sample_dag(n_feat)                         # e.g. random growing network
    f = {i: sample_mechanism(G.parents(i)) for i in nodes}   # affine + random act
    U = sample_noise(n_rows, n_feat)
    X = topological_generate(G, f, U)              # X_i = f_i(PA_i, U_i)
    y = discretize(select_target(X), n_classes)
    # --- missingness mechanism as part of the graph ---
    M = zeros(n_rows, n_feat)
    for j in topological_order(feat):
        parents_M = choose_from(X_values, M_other, maybe_y)   # X->M, M->M, (M<-Y)
        score = g_psi(parents_M)                              # score-and-quantile gate
        tau   = quantile(score, alpha_j)                      # alpha_j ~ U[amin,amax]
        M[:, j] = (score <= tau)
    Xobs = where(M==1, MISSING_TOKEN, X)
    return Xobs, M, y
```

**PFN meta-training loop:**
```
for step in range(num_steps):
    Xobs, M, y = sample_task(...)
    ctx, qry = split(Xobs, M, y)                       # context (train) / query (test)
    tokens = embed_value(ctx.X) + embed_mask(ctx.M)    # value + mask embeddings
    logits = transformer(tokens, qry)                  # two-way attention
    loss = cross_entropy(logits, qry.y)                # minimizing CE ⇒ approximate PPD
    loss.backward(); opt.step()
```

**In-context inference:**
```
def predict(Xtrain, Mtrain, ytrain, Xquery, Mquery):
    tok = embed_value(Xtrain)+embed_mask(Mtrain)
    return softmax(transformer(tok, embed_value(Xquery)+embed_mask(Mquery)))  # PPD
```

**Prior–reality overlap (novel eval):**
```
def overlap(real_Xobs, real_M, prior_sampler, k=1000):
    real_stats  = mask_statistics(real_Xobs, real_M)   # miss-rate/feat, mask co-occurrence, miss↔target corr
    prior_stats = mean(mask_statistics(*prior_sampler()) for _ in range(k))
    return 1 - normalized_distance(real_stats, prior_stats)   # 1 = perfect overlap
```

*Complexity:* attention is O(n²·f + n·f²) per layer for n rows, f features (row and feature attention); MVP sizes (n≤1000, f≤20) are cheap. Prior sampling is O(n·f) per task; meta-training is dominated by transformer forward/backward × steps.

*Alternatives:* Bayesian-NN prior (TabPFN v1 mixture) vs pure SCM (ablate); masking-as-corruption (LimiX/TabImpute style) as a baseline vs mechanism-in-graph.

## B10. MATHEMATICAL FOUNDATIONS

**Bayes' rule & PPD.** p(π|D) ∝ p(D|π)p(π); PPD p(y|x,D) = ∫ π(y|x) p(π|D) dπ. TabPFN learns this map directly.

**PFN objective = amortized Bayes.** Train q_θ to minimize E_{D∼prior, (x,y)∼D}[ −log q_θ(y | x, D_context) ]. The minimizer of expected cross-entropy is the true conditional = the PPD under the prior. Hence minimizing the loss ⇒ approximating Bayesian inference, amortized (one network, all datasets).

**SCM formalism.** X_i ← f_i(PA_i, U_i), U mutually independent (causal sufficiency). Sampling (G, f, U) defines a joint p(X). Target y is one node (or a function of nodes).

**Missingness factorization & ignorability.** Let X = (X_obs, X_mis), mask M. The full-data likelihood factorizes p(X, M) = p(X) · p(M | X).
- *MCAR:* p(M|X) = p(M) — independent.
- *MAR:* p(M|X) = p(M|X_obs) — depends only on observed.
- *MNAR:* p(M|X) depends on X_mis (and/or y) — non-ignorable.
*Ignorability* holds under MAR (+ distinct parameters): one may ignore the missingness model for likelihood inference. Under MNAR one **must** model p(M|X) — exactly what putting M in the SCM does.

**Mechanism in the graph.** M_j ← g_j(PA(M_j), U_{M_j}) with PA(M_j) ⊆ X ∪ M_{−j} ∪ {y}. Edges X→M encode self-masking (MNAR); M→M encode structural propagation; M←y encodes label-linked missingness. The learned PPD then conditions on M, i.e., **reads absence as evidence**.

**Permutation symmetry (formal).** Let σ permute rows and τ permute columns. Row-invariance: model output for a query is invariant to σ applied to the context set (a set, not a sequence). Column-equivariance: permuting features by τ permutes the model's feature-wise representations by τ (predictions unchanged). Two-way attention realizes this: inter-sample attention is permutation-invariant over rows (set attention); inter-feature attention is equivariant over columns.

## B11. COMPARISON WITH STATE OF THE ART (2025–26): IS IT STILL NOVEL?

**NOT novel as originally framed.** PFN-Flow (arXiv:2601.18500, Jan 2026) implements the exact idea — MNAR missingness as SCM child nodes (X→M, M→M) in a TabPFN-style prior, PFN reading the mask, evaluated on OpenML native-missingness datasets vs XGBoost+imputation / CatBoost / TabPFN, *with* the with/without-mechanism ablation (PFN-NSM). LimiX (Sept 2025) already models "variables and missingness" jointly via masked modeling. TabImpute (Oct 2025) injects 11 MNAR patterns as corruption. TabICLv2 (Feb 2026) explicitly still mean-imputes and lists "introducing missingness during pretraining" as *unexplored future work* — but PFN-Flow fills that gap.

**Concrete modifications to restore novelty / improve publication potential:**
1. **Pivot the headline to the "prior–reality overlap" metric** (§B6.3) — operationalize and validate that synthetic-prior/real-data missingness overlap predicts the accuracy gain. This is a genuinely under-explored *measurement* contribution.
2. **Evaluate on real native-MNAR clinical/survey data** (not synthetically masked), where PFN-Flow's OpenML-with-synthetic-masks evaluation is weakest.
3. **Add label-linked missingness (M←Y)** and decompose self-masking vs propagation vs label-linked in the ablation — finer than PFN-Flow's single NSM cut.
4. **Combine the mechanism with a LimiX/TabPFN-v2 explicit row-column backbone at higher feature counts** (PFN-Flow uses a plain encoder capped at 100 features).

Framed this way, the project reads as *"Measuring and exploiting prior–reality missingness overlap in tabular foundation models,"* citing PFN-Flow/LimiX as the mechanism baselines.

## B12. PUBLICATION POTENTIAL (1–10, justified)

| Criterion | Score | Reasoning |
|---|---|---|
| Novelty (original framing) | 2 | Pre-empted by PFN-Flow + LimiX. |
| Novelty (re-positioned) | 5 | Overlap metric + real-MNAR eval is defensible. |
| Research impact | 6 | Missingness matters in clinical/finance; the measurement angle is useful. |
| Implementation difficulty | 8 | Writing a PFN + prior from scratch and meta-training is hard for a UG. |
| Publication potential | 4 (orig) / 5 (repos.) | Workshop (e.g., Table-Representation-Learning@NeurIPS); not a main track. |
| Industrial relevance | 8 | Prior Labs / Amazon / clinical users care. |
| Resume value | 9 | "I built a tabular foundation model and its prior from scratch" is exceptional. |
| UG difficulty | 8 | Meta-training stability, symmetry-correct attention, and eval design are demanding. |

## B13. GUIDE DISCUSSION NOTES (Project 2)

**2-min:** "TabPFN is a model trained entirely on *fake* datasets it generates itself, then it predicts on real tables in one shot. Because it only ever sees fake data, the *recipe* for the fake data is basically the whole model. Real data often has *informative* missing values — a blank means something — but standard pipelines just fill blanks in and lose that clue. I generate the missingness *inside* the causal recipe so the model learns that absence is evidence. I have to be honest that a January 2026 paper (PFN-Flow) already did the core of this, so my contribution is a way to *measure* how well my synthetic prior matches a real dataset's missingness, and testing on real clinical data."

**5-min:** add Bayes/PPD, the SCM prior, MCAR/MAR/MNAR with examples, why impute-then-predict fails on MNAR, the two-way-attention symmetry, and the honest prior-art positioning (PFN-Flow, LimiX) plus the re-positioned novelty (overlap metric + real-MNAR eval).

**15-min technical:** derive the PFN objective = amortized Bayes; the p(X,M) factorization and ignorability; the missingness-in-graph mechanism (X→M, M→M, M←Y); the from-scratch prior generator; the meta-training loop and loss; the permutation invariance/equivariance formalism; the ablation design (with/without mechanism, mechanism decomposition); and the prior–reality overlap experiment.

**Likely (incl. hostile) questions & best answers:**
- *"Hasn't this already been done?"* Yes — PFN-Flow (Jan 2026) and LimiX (Sept 2025). I cite them as baselines; my contribution is the overlap metric and real-native-MNAR evaluation, plus a finer mechanism decomposition.
- *"Where is the ML / what did you build?"* I write the prior generator and the two-way-attention PFN from scratch and meta-train it — that is substantial ML systems + modeling. I *use* scikit-learn/OpenML/XGBoost as baselines.
- *"Isn't this just data augmentation with missing values?"* No — the missingness is a *causal mechanism* in the generative graph (self-masking/propagation/label-linked), so the model learns the *dependence* of absence on unobserved values, which augmentation-as-corruption (LimiX/TabImpute) does not.
- *"Why is this hard?"* Meta-training is unstable; you must enforce the right symmetries; and MNAR is not identifiable in general (correctness is only in-model, conditional on prior specification — state this limitation explicitly).
- *"Will it beat XGBoost?"* Probably only marginally on accuracy (PFN-Flow gained ~0.003 AUC over strong baselines); the honest wins are calibration, speed, and the overlap-vs-gain relationship.

**Accept as major project?** Yes *if re-positioned*; the from-scratch PFN build is an outstanding learning experience even though headline novelty is limited. If the student wants a *novel* result, steer hard toward the overlap-metric + real-clinical-MNAR framing.

**Likely guide suggestions:** shrink scope to a reproducible MVP (≤1000 rows, ≤20 features, ~5–10M params); pick 2–3 real MNAR clinical/survey datasets; make the overlap metric the centerpiece; benchmark against PFN-Flow/LimiX explicitly.

**Implementation notes:** a single 24 GB GPU handles the ~5–10M-param MVP. Libraries: PyTorch, HF (attention primitives), scikit-learn, OpenML, XGBoost/CatBoost, the TabPFN repo (baselines and prior-generator reference). Timeline (8–10 mo): M1–2 prior generator + SCM sampling; M3–4 two-way-attention PFN + meta-training on complete data (reproduce a TabPFN-lite baseline); M5–6 add missingness mechanism + ablation; M7 overlap metric; M8 real-MNAR evaluation; M9–10 writing. **Risks:** (a) meta-training instability / failure to match even TabPFN-lite; (b) the mechanism-in-prior idea seen as fully pre-empted (mitigate with overlap metric + real data); (c) MNAR non-identifiability limiting accuracy claims; (d) compute/time for enough synthetic tasks.

---

## Cross-Project Recommendation (staged, with decision thresholds)

**Stage 0 (both, month 1):** reproduce a *baseline* — vanilla speculative decoding (P1) and a TabPFN-lite on complete synthetic data (P2). **Threshold to proceed:** P1 baseline shows ≥1.5× over autoregressive on your model pair; P2 baseline matches TabPFN within ~2% accuracy on 3 OpenML datasets. If not met, the rest will not work — fix the base first.

**Stage 1 (choose emphasis):** If the student's strength is systems/engineering and low risk is preferred → prioritize **Project 1** and lead with the *asymmetric-loss + equivalence-audit* framing (the only defensible delta vs SpecKV). If the student wants the harder, higher-ceiling build and can tolerate risk → **Project 2**, but *only* after committing to the *prior–reality-overlap + real-MNAR* pivot (the original mechanism-in-prior claim is dead as of Jan 2026).

**Stage 2 (novelty gates):** For P1, if you cannot beat the *best* fixed-k by ≥10% wall-clock with <0.5 ms controller overhead, downgrade the claim to "cost-asymmetric control matches SOTA with a cleaner objective + audit" (still workshop-worthy). For P2, if the overlap metric does **not** correlate with the accuracy gain, pivot the paper to a *negative/measurement result* ("how much does prior–reality missingness overlap actually matter?") — still publishable and honest.

**What would change these recommendations:** (a) a *new* target–draft regime where no adaptive-k paper has measured (e.g., reasoning models with long chains) would raise P1's novelty ceiling; (b) access to a *proprietary real clinical dataset with documented MNAR* would substantially raise P2's impact and separate it from PFN-Flow's OpenML-only evaluation.

**Bottom line:** Both are worthy major projects and superb IEEE-survey vehicles. Neither, as originally worded, is main-conference-novel in mid-2026 — Project 1 is pre-empted by SpecKV and Project 2 by PFN-Flow/LimiX — but each has a narrow, honestly-scoped, *achievable* contribution (asymmetric loss + equivalence audit; prior–reality overlap + real-MNAR eval) that makes for a strong, defensible undergraduate thesis and a realistic workshop submission.

---

## Consolidated References (venue/year)

- Stern, Shazeer, Uszkoreit. Blockwise Parallel Decoding. NeurIPS 2018.
- Leviathan, Kalman, Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023, PMLR v202, pp. 19274–19286 (arXiv:2211.17192).
- Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper. Accelerating LLM Decoding with Speculative Sampling. arXiv:2302.01318, 2023.
- Cai et al. Medusa. ICML 2024 (arXiv:2401.10774).
- Miao et al. SpecInfer. ASPLOS 2024, pp. 932–949, DOI 10.1145/3620666.3651335.
- Fu et al. Lookahead Decoding. ICML 2024.
- Li, Wei, Zhang, Zhang. EAGLE. ICML 2024, PMLR pp. 28935–28948 (arXiv:2401.15077).
- Li et al. EAGLE-2. EMNLP 2024, pp. 7421–7432 (arXiv:2406.16858).
- Li et al. EAGLE-3. NeurIPS 2025 (arXiv:2503.01840).
- Mamou et al. DISCO (Dynamic Speculation Lookahead). NeurIPS ENLSP Workshop 2024, PMLR v262, pp. 456–467 (arXiv:2405.04304).
- Agrawal, Jeon, Lee. AdaEDL. NeurIPS ENLSP Workshop 2024, PMLR v262, pp. 355–369 (arXiv:2410.18351).
- Huang et al. SpecDec++. ICML 2024/2025.
- Liu et al. PEARL. ICLR 2025 (arXiv:2408.11850).
- Wang et al. OPT-Tree. TACL 2025.
- AdaEAGLE. arXiv:2412.18910.
- Shukla. SpecKV: Adaptive Speculative Decoding with Compression-Aware Gamma Selection. arXiv:2605.02888, 2026.
- Müller, Hollmann, Pineda Arango, Grabocka, Hutter. Transformers Can Do Bayesian Inference. ICLR 2022 (arXiv:2112.10510).
- Hollmann, Müller, Eggensperger, Hutter. TabPFN. ICLR 2023.
- Hollmann et al. Accurate predictions on small data with a tabular foundation model (TabPFN v2). Nature 637:319–326, Jan 2025, DOI 10.1038/s41586-024-08328-6.
- Le Morvan, Josse, Moreau, Scornet, Varoquaux. NeuMiss networks. NeurIPS 2020 (arXiv:2007.01627).
- Gorishniy et al. Revisiting Deep Learning Models for Tabular Data. NeurIPS 2021.
- Grinsztajn, Oyallon, Varoquaux. Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS 2022 Datasets & Benchmarks (arXiv:2207.08815).
- Rubin. Inference and Missing Data. Biometrika, 1976. Little & Rubin, Statistical Analysis with Missing Data.
- Zhang et al. LimiX: Unleashing Structured-Data Modeling Capability for Generalist Intelligence. arXiv:2509.03505, 2025; LimiX-2M, ICML 2026 (arXiv:2606.04485).
- TabImpute: Universal Zero-Shot Imputation for Tabular Data. arXiv:2510.02625, 2025.
- Liang et al. Nearly Optimal Bayesian Inference for Structural Missingness (PFN-Flow). arXiv:2601.18500, 2026 (Harbin Institute of Technology).