# 01 — Research Foundation (Phase 1)

**Inputs:** `docs/background/REVISED_PROPOSAL_Project1.md` (primary), `docs/background/compass-research-report.md` (maths only), PRC-1 deck.
**Companion:** all claims below carry a verdict in `02-verification-log.md`.

**Epistemic tags:** `[FACT]` established · `[LIT]` a paper's reported finding · `[OURS]` our interpretation · `[PROP]` proposed contribution · `[ASSUM]` unverified.

---

## 1. Problem

`[FACT]` Autoregressive LLM decoding is **memory-bandwidth-bound, not compute-bound**. Emitting one token requires streaming the entire weight set from HBM through the arithmetic units. At batch size 1 the arithmetic intensity is so low that the GPU's compute pipelines sit largely idle while weights are fetched. Adding FLOPs does not help; the bottleneck is bytes moved per token.

`[FACT]` **Speculative decoding (SD)** exploits that idle compute. A small *draft* model autoregressively proposes k tokens; the large *target* model verifies all k in a **single parallel forward pass**. Because that pass streams the target's weights exactly once regardless of k, verifying 5 tokens costs almost the same wall-clock as generating 1.

`[FACT]` SD is **provably lossless**. Under modified rejection sampling — accept a proposed token with probability `min(1, p(x)/q(x))`, and on rejection resample from the normalised residual `(p − q)₊` — the output distribution is *exactly* the target's. Quality is not traded for speed. (Leviathan et al., ICML 2023, [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).)

`[FACT]` The expected gain is governed by the improvement factor

```
IF(k) = (1 − α^(k+1)) / [ (1 − α)·(k·c + 1) ]
```

where `α` is the per-token acceptance rate and `c` the draft/target cost ratio. Two consequences drive this entire project:

- **IF(k) is non-monotonic in k.** Too small and you leave acceptance on the table; too large and you pay draft cost for tokens that get rejected. An optimum exists and it depends on α, which varies *within a single generation*.
- **IF is acutely sensitive to `c`.** `[OURS]` At α = 0.7, k = 4: a pair with c ≈ 0.07 yields ≈ 2.2×, but c ≈ 0.33 yields only ≈ 1.2×. Draft/target sizing dominates everything else, and this later turns out to matter for how we read the literature (§2).

### The actual problem

`[LIT]` Nearly all deployed systems fix **k = 4**. Because the optimal k moves with local text predictability — long confident stretches of arithmetic or boilerplate punctuated by high-entropy branch points — a fixed k is wrong most of the time.

`[LIT]` So a body of work learns to predict k per step. **Every one of these systems reads essentially the same input: draft-model entropy and confidence.**

`[OURS]` **The signal they all depend on has never been independently validated, and the only two papers that measured it disagree by sign.** That is the problem this project addresses.

---

## 2. Existing Systems

### 2.1 Foundations

| System | Core methodology | Strength | Limitation | Metric | Why it matters here |
|---|---|---|---|---|---|
| **Leviathan et al.** ICML 2023 · [2211.17192](https://arxiv.org/abs/2211.17192) | Modified rejection sampling; draft-then-verify | Provably lossless; 2–3× | Single fixed k | Wall-clock speedup | The correctness guarantee we inherit and must never modify |
| **Chen et al.** [2302.01318](https://arxiv.org/abs/2302.01318) | Concurrent formulation at scale | Validated on 70B | Fixed k | Speedup | Confirms the approach generalises |
| **EAGLE-1/2/3** · [2401.15077](https://arxiv.org/abs/2401.15077), [2503.01840](https://arxiv.org/abs/2503.01840) | Feature-level autoregression; trained draft head | Industrial standard; large gains | Requires training a draft head | Speedup, accepted length | Defines the ceiling; out of scope to retrain |
| **Medusa** [2401.10774](https://arxiv.org/abs/2401.10774) | Multiple decoding heads + tree attention | No separate draft model | Needs finetuning | Accepted length | Alternative draft architecture |

### 2.2 Adaptive draft length — the direct competition

| System | Core methodology | Strength | Limitation | Metric | Why it matters here |
|---|---|---|---|---|---|
| **SpecKV** [2605.02888](https://arxiv.org/abs/2605.02888) | MLP on **draft** entropy + confidence → γ; compression-aware | Cheap (0.34 ms); code + data public | `[LIT]` Compares only against **fixed γ=4**, not best-fixed-γ; signal never independently validated; `[OURS]` its own pair (1B→3B, c≈0.33) caps speedup near 1.2× | `[LIT]` **+56.0% expected tokens/step** (5.82 vs 3.73) — **confirmed not a wall-clock speedup** | **Baseline *and* the claim under audit** |
| **Acceptance Dynamics** [2604.14682](https://arxiv.org/abs/2604.14682) | Pure measurement: 99,768 tree nodes, 4 domains | Large N; honest about limits | Measurement only — builds no system; T=0 only; **target**-side entropy | Spearman ρ; E[L] per domain | **The contradicting evidence; we extend it** |
| **AdaEAGLE** [2412.18910](https://arxiv.org/abs/2412.18910) | LDLP on **target** hidden state + embedding; **asymmetric loss** `λ·|k̄−k°|` for underprediction | First explicit adaptive draft structure; 1.62× | Tied to EAGLE infrastructure | Speedup | **Owns the asymmetric loss and hidden-state features — credit, never claim** |
| **AdaEDL** [2410.18351](https://arxiv.org/abs/2410.18351) | Training-free entropy lower-bound stopping | No training; drop-in | Heuristic threshold | Speedup | **Strong training-free baseline** |
| **DISCO** [2405.04304](https://arxiv.org/abs/2405.04304) | Trained classifier decides when to stop drafting | Learned stopping | Needs training data | Speedup | Baseline if time permits |
| **LTD** [2603.01639](https://arxiv.org/abs/2603.01639) | RL; two co-adaptive policies; optimises cycle throughput | Directly optimises throughput | `[ASSUM]` model list unverified | Throughput | Closest RL prior art; still builds a controller, does not audit the signal |
| **GammaTune** [2504.00030](https://arxiv.org/abs/2504.00030) · **PACER** · **OmniDraft** · **BanditSpec** · **AdaSpec** | Heuristic smoothing / pre-verification / acceptance head / bandits / SLO-aware | Diverse control strategies | All assume the signal is informative | Speedup | The breadth that makes the audit consequential |

### 2.3 Published after the proposal's literature check — **new**

| System | Relevance |
|---|---|
| **When Is a Draft Accepted?** [2606.30265](https://arxiv.org/abs/2606.30265) (Jun 2026) | `[LIT]` **Theoretical** account of acceptance: exact KL certificates, margin bounds, entropy-thresholded acceptance. Does *not* measure entropy-acceptance empirically. `[OURS]` **Complements rather than threatens C1** — it supplies predictions our audit can test. |
| **EDSD**, ACL 2026 ([anthology](https://aclanthology.org/2026.acl-long.2145/)) | `[LIT]` **Verified — does not overlap.** Uses entropy to *train* the draft model (easy-to-hard alignment curriculum) and guide its architecture; 24.8% training efficiency, +4.0% acceptance length, 4.1% speedup on seven LLMs. It neither selects draft length adaptively nor validates the entropy-acceptance correlation. `[OURS]` Cite as **further evidence of how widely the unvalidated premise is relied upon** — it strengthens the motivation for the audit. |
| **Adversarial Prompts for Acceptance Collapse** [2607.21804](https://arxiv.org/abs/2607.21804) (Jul 2026) | Orthogonal robustness angle; cite only. |

### 2.4 Production

`[LIT]` vLLM, TensorRT-LLM and SGLang all ship SD natively. Cohere's Dynamic Speculative Decoding selects K against **measured wall-clock cost** via offline latency profiling; SGLang's DSpark (Jul 2026) uses confidence-driven variable verify length with an online cost-table profiler. `[OURS]` These pre-empt any claim to novelty in "wall-clock-calibrated K" — the original report's second proposed contribution — and are the reason that framing was abandoned.

---

## 3. Baselines — ranked

Ranking is by *how much the project's conclusion depends on each*.

| Rank | Baseline | Why this baseline | What we compare | Metric |
|---|---|---|---|---|
| **1** | **Best-fixed-k**, k ∈ {1…8}, tuned per workload | `[OURS]` The honest bar. SpecKV compared against default γ=4, which is a strawman — most of a "gain" over γ=4 is just tuning k. A learned controller only earns its complexity if it beats the *best* static k. | Adaptive-k vs the strongest static setting | **Wall-clock tokens/sec** |
| **2** | **Vanilla autoregressive** (no SD) | Sanity floor and the ×speedup number examiners expect. Also the **engine correctness gate**. | Full pipeline vs no speculation | tokens/sec; ≥1.5× gate |
| **3** | **Oracle-k** (offline upper bound from traces) | `[OURS]` Not a competitor — the **ceiling**. Computed post-hoc by choosing the best k per step with hindsight. If oracle-k beats best-fixed-k by only a few percent, *no* controller can succeed, and we learn this from traces before writing a controller. **Cheapest and most valuable early kill-signal in the project.** | Achievable headroom | tokens/sec; % over best-fixed-k |
| **4** | **SpecKV** (reproduced from released artifacts) | The claim under audit. Code and profiling data are public, so reproduce — do not reimplement. | Their controller vs ours, same hardware | tokens/sec; ρ |
| **5** | **AdaEDL** | Strong *training-free* comparator. If a threshold heuristic matches a trained controller, that is itself a finding. | Trained vs training-free adaptive | tokens/sec |
| **6** | **AdaEAGLE** | Owns the asymmetric loss. Hardest to run (EAGLE infrastructure). | Optional; loss retained as an **ablation with credit** | speedup |

`[OURS]` **Every number must come from our own hardware.** Quoting speedups from other papers' tables is not a baseline — different GPUs, different pairs, different context lengths.

---

## 4. Research Gap

**Established** `[FACT]` — SD is lossless; the optimum k varies within a generation; IF(k) is non-monotonic and highly sensitive to c.

**Literature findings** `[LIT]` —
- SpecKV: draft entropy/confidence, step-aggregated, **ρ ≈ +0.56**, "reliable, zero-cost predictors".
- Acceptance Dynamics: target entropy, per-node, 99,768 nodes, **ρ ∈ [−0.20, −0.15]**, "weak"; the dominant predictor is `p_target/p_draft`, which is **unavailable at draft time** by construction.
- Every learned adaptive-k controller reads draft entropy/confidence.

**Our interpretation** `[OURS]` — These are opposite answers to nearly the same question and **have never been reconciled**. Verification (`02`, V6) shows they differ in **six** uncontrolled dimensions, not the three the proposal listed:

| # | Dimension | SpecKV | Acceptance Dynamics |
|---|---|---|---|
| 1 | Entropy side | Draft | Target |
| 2 | Aggregation | Step-mean over γ | Per-node |
| 3 | Temperature | unspecified | 0 (greedy) |
| 4 | Structure | Linear chain | Tree |
| 5 | Model pair | Llama-3.2-1B → 3B | TinyLlama-1.1B → Llama-2-7B-GPTQ |
| 6 | Target compression | FP16 / INT8 / NF4 | GPTQ |

`[OURS]` **The leading explanation, and the sharpest testable claim in this project:** SpecKV correlates a *window mean* `H̄ = (1/γ)ΣH(pᵢ)` against a *window acceptance rate*. Both axes are aggregates over the same γ tokens, which suppresses variance and inflates ρ. Its 5,112 records further span a structured 4×4×3 grid, so much of ρ = 0.56 may be **between-cell** variation (task and compression effects) rather than the **within-cell** predictive power a controller needs at run time. Acceptance Dynamics measures per-node inside a fixed configuration and finds almost nothing. **Decomposing ρ into between- and within-cell components is a concrete, cheap, falsifiable test.**

**The gap, stated minimally** `[OURS]`:

> No published work measures, under a single controlled protocol, which **draft-time-available** signals predict token acceptance — nor how much of the reported predictive power is an artifact of aggregation, structure, or configuration.

**Deliberately *not* claimed** — that adaptive-k is novel (it is crowded), that asymmetric loss is ours (AdaEAGLE's), that hidden-state features are ours (AdaEAGLE uses target-side; ours is draft-side, a narrower distinction), or that wall-clock-calibrated K is ours (Cohere DSD).

**Unverified** `[ASSUM]` — whether LTD evaluates reasoning distills (cosmetic; affects related-work wording only). *SpecKV's 56% and EDSD's overlap were both resolved on 21 Aug 2026 — see [`02`](02-verification-log.md) V1 and V5.*

---

## 5. Novelty / Differentiation Check

| Existing approach | Its limitation | Our change | Expected benefit | How we prove it |
|---|---|---|---|---|
| SpecKV: MLP on step-aggregated draft entropy | Signal never independently validated; compares to γ=4; ρ possibly inflated by aggregation and between-cell variance | Controlled audit decomposing ρ across all six dimensions, incl. between/within-cell | Explains a live contradiction; tells the field which signal to use | **C1**: full factorial ρ table with CIs on one fixed configuration + variance decomposition of SpecKV's released data |
| All controllers: scalar entropy/confidence | Scalars may discard information present in the representation | Linear probe on the **draft** last hidden state | Better acceptance prediction at ~µs cost | **C2**: ROC-AUC probe vs scalars; CUDA-event latency |
| AdaEAGLE: asymmetric loss, **target** hidden states | Requires the target forward pass; EAGLE-specific | Same loss, **credited**, as an ablation; features that are genuinely draft-time-available | Isolates how much the loss contributes vs the signal | **C3**: symmetric-vs-asymmetric ablation |
| Whole field | Losslessness asserted, rarely tested | Distributional-equivalence audit | Substantiates the field's core promise | **C4**: exact-match at T=0; TV distance + KS at T>0 |
| Whole field | Gains reported as expected-accepted-tokens | Wall-clock tokens/sec, 3 seeds, mean ± std | Honest, reproducible numbers | **All experiments** |

### Is the idea strong enough? `[OURS]`

**Yes — and the condition it was contingent on has been discharged.** The *method* (a small MLP picking k) is incremental and would not stand alone. The *measurement* (C1) is genuinely novel and is what makes this publishable. **Lead with the contradiction; never lead with the controller.**

The condition was that **EDSD be read in full**, since it was the one paper that could have narrowed C1. It was read on 21 Aug 2026 and does not overlap: it applies entropy to draft-model *training*, not to draft-length selection, and does not validate the correlation.

**Why this de-risks unusually well.** The project cannot produce a null result. If a draft-time signal works, we ship a faster system on the workloads where SD is weakest. If none works, we have shown that a line of published controllers rests on a signal that does not carry the information assumed — which is the more interesting paper. `[OURS]` The failure mode is not "no result", it is "no *speedup*", and C1 is not contingent on speedup.

### Answer to "hasn't this been done?"

> Learned adaptive-k has been done — SpecKV, AdaEAGLE, DISCO, LTD — and I benchmark against them. What has not been done is checking whether the signal they all depend on actually works. Two 2026 papers report +0.56 and −0.15 for essentially the same relationship, and they differ in six uncontrolled ways at once. I resolve that under one protocol and show what to use instead.

---

## 6. An observation that shapes the evaluation

`[OURS]` Neither disputed paper uses a model pair capable of a large speedup: SpecKV's Llama-3.2-1B→3B gives c ≈ 0.33, and Acceptance Dynamics' TinyLlama-1.1B→Llama-2-7B-GPTQ is worse still on a bytes-moved basis. Acceptance Dynamics does not claim speedup, so this is fair to it — but it means **the literature's reported "gains" are largely acceptance-length gains measured on configurations where wall-clock gains would be small.** Reporting honest wall-clock numbers on a well-sized pair (c ≈ 0.07) is therefore not a formality; it is part of the contribution.

---

**Next:** `02-verification-log.md` (evidence) → `03-project-definition.md` (frozen definition) → `04-compute-and-constraints.md` (what the hardware allows).
