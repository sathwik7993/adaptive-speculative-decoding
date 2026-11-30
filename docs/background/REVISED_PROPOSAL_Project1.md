# Revised Major Project Proposal — Project 1

## What Actually Predicts Acceptance? Draft-Side Signal Selection for Adaptive Speculative Decoding on Reasoning Workloads

**Status:** Revision 2 of the Adaptive Speculative Decoding proposal.
**Supersedes:** the "learned draft-length controller with asymmetric loss" framing in `compass-research-report.md` (Part A).
**Date:** August 2026

---

## 0. Why this document exists

The original research report recommended positioning this project around a **cost-asymmetric, wall-clock-calibrated loss** for a learned draft-length controller, claiming (§A6) that "no prior adaptive-k paper trains the controller against a loss that directly encodes this asymmetry."

**That claim is false.** Verification against the live literature found:

- **AdaEAGLE (arXiv:2412.18910, Dec 2024)** already trains a draft-length predictor whose loss *"penalizes underprediction more heavily"* — i.e. the asymmetric loss — and already uses **hidden states** as input, which the report also listed as an unexplored contribution (§A6 item 3).
- **Cohere's Dynamic Speculative Decoding** already selects draft length by explicitly trading marginal acceptance-length gain against **measured wall-clock cost**, via offline latency profiling.

Both of the report's two proposed "real ML contributions" are therefore occupied. Building on them would produce a desk reject.

This revision replaces them with a gap that verification showed is **genuinely open**, and which is *stronger* than the original: not *how to train* the controller, but **what signal the controller should read in the first place.**

---

## 1. The gap: a live contradiction in the 2026 literature

Every learned adaptive-k controller in the field is built on **draft-model entropy and confidence**. Two 2026 papers measured how well that signal actually works, and disagree sharply:

| Paper | Measurement | Reported correlation with acceptance |
|---|---|---|
| **SpecKV** (arXiv:2605.02888, May 2026) | draft entropy / confidence, step-level aggregates, 5,112 step records | **ρ ≈ +0.56** — "reliable, zero-cost predictor" |
| **Acceptance Dynamics Across Cognitive Domains** (arXiv:2604.14682, Apr 2026) | target entropy, per-node, 99,768 nodes across 4 domains | **ρ ≈ −0.15 to −0.20** — "weak"; entropy is *"necessary but not sufficient"* |

The second paper further concludes that the **dominant** predictor of acceptance is the hard probability ratio `p_target / p_draft` — which is **unavailable at draft time**, because computing it requires the target forward pass you are trying to avoid.

**These two results have never been reconciled.** They are not a trivial contradiction — the measurements differ in three ways that nobody has controlled for:

1. **Draft-side vs target-side entropy** (SpecKV measures the draft's entropy; the other measures the target's)
2. **Step-level aggregates vs per-token nodes** (aggregation can inflate correlation)
3. **Sampling temperature** (Acceptance Dynamics is temperature-0 only, by its own stated limitation)

If SpecKV's ρ≈0.56 is an artifact of aggregation, then **an entire line of work — SpecKV, AdaEDL, SVIP, GammaTune — is built on a signal that does not carry the information it is assumed to carry.** That is a result worth publishing either way it lands.

### Why reasoning workloads are the right place to test it

Acceptance Dynamics also measured per-domain acceptance and found reasoning is the *worst* case:

| Domain | Acceptance rate | E[accepted length] |
|---|---|---|
| Chat | 0.5650 | **1.065** |
| Code | 0.5382 | 0.975 |
| Reasoning | 0.5321 | 0.956 |
| Math | 0.5181 | 0.914 |

Only chat clears the E[L] = 1.0 threshold for net speedup. **Math and reasoning — the workloads where generation is longest and latency hurts most — are exactly where speculative decoding works worst.** Adaptive draft length has the most headroom precisely there, and long chain-of-thought traces have visible phase structure (long confident arithmetic/boilerplate stretches punctuated by high-entropy branch points) that a fixed k cannot exploit.

---

## 2. Contributions

**C1 — Signal audit (headline).** Reconcile the SpecKV / Acceptance-Dynamics contradiction under a single controlled measurement protocol: draft-side vs target-side entropy, per-token vs step-aggregated, at temperature 0 and temperature > 0, on one fixed draft/target pair. Report which draft-time-available signals actually predict acceptance and how much of the apparent correlation is an aggregation artifact.

**C2 — Hidden-state probe.** If scalar entropy is weak, test whether a linear probe on the draft model's last hidden state recovers predictive signal that scalars discard. This is now a *motivated* experiment (C1 supplies the motivation) rather than an arbitrary feature-engineering choice. Must be shown to cost microseconds.

**C3 — Controller trained on the winning signal**, evaluated on long-CoT reasoning workloads where E[L] < 1.0. The cost-asymmetric loss is retained as an **ablation**, correctly credited to AdaEAGLE — not claimed as novel.

**C4 — Distributional-equivalence audit.** Empirically verify losslessness (exact-match at T=0; total-variation / KS tests at T>0 over matched prompts and seeds). Widely asserted in this literature, rarely tested.

**Negative-result fallback:** if no draft-time signal predicts acceptance well enough to beat best-fixed-k, that finding *is* the paper — it invalidates the premise of several published controllers. This project cannot produce a null outcome, which is a significant de-risking property.

---

## 3. Hypotheses

**H1.** SpecKV's ρ≈0.56 is substantially reduced under per-token, temperature-matched measurement; draft-side entropy alone is a weak acceptance predictor (|ρ| < 0.3) consistent with Acceptance Dynamics.

**H2.** A linear probe on the draft hidden state predicts acceptance materially better than scalar entropy/confidence, at negligible latency cost.

**H3.** A controller reading the best draft-time signal beats the best fixed k ∈ {2,4,6,8} in wall-clock tokens/sec on long-CoT reasoning workloads by a larger margin than on chat, because reasoning has lower and more variable acceptance.

**H4.** Adaptive-k outputs are statistically indistinguishable from pure target sampling.

---

## 4. Corrected related work

The original report's reference list was missing substantial prior art. The following **must** be cited and, where marked, run as live baselines.

### Foundations
- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023 (arXiv:2211.17192)
- Chen et al. *Accelerating LLM Decoding with Speculative Sampling.* arXiv:2302.01318
- Stern, Shazeer, Uszkoreit. *Blockwise Parallel Decoding.* NeurIPS 2018

### Draft architectures
- EAGLE (arXiv:2401.15077) / EAGLE-2 (arXiv:2406.16858) / **EAGLE-3 (arXiv:2503.01840)** — industrial standard
- Medusa (arXiv:2401.10774); SpecInfer (ASPLOS 2024); Lookahead Decoding (ICML 2024)

### Adaptive draft-length — the direct competition
| Method | Mechanism | Role in this project |
|---|---|---|
| **SpecKV** (arXiv:2605.02888) | MLP on draft entropy/confidence | **Baseline + the claim under audit** |
| **Acceptance Dynamics** (arXiv:2604.14682) | measurement only, 4 domains | **The contradicting evidence; extend it** |
| **AdaEAGLE** (arXiv:2412.18910) | LDLP MLP on hidden state, asymmetric loss | **Credit for asymmetric loss + hidden states** |
| **AdaEDL** (arXiv:2410.18351) | training-free entropy bound | **Baseline** |
| **DISCO** (arXiv:2405.04304) | trained stop classifier | Baseline if time permits |
| **LTD "Learning to Draft"** (arXiv:2603.01639) | PPO, depth + verify-size policies; evaluates DeepSeek-R1-Distill | **Closest prior art on reasoning models** |
| SpecDec++ | MDP threshold policy, acceptance head | Related |
| PEARL (arXiv:2408.11850) | parallel draft/verify | Related |
| OPT-Tree (TACL 2025) | adaptive tree under node budget | Related |
| **GammaTune** (arXiv:2504.00030) | heuristic smoothing on acceptance counts | *Missing from original report* |
| **PACER** (arXiv:2602.01274) | blockwise pre-verification, adaptive length | *Missing from original report* |
| **OmniDraft** (arXiv:2507.02659) | acceptance head, weighted BCE | *Missing from original report* |
| **BanditSpec** | multi-armed bandit over configs | *Missing from original report* |
| **When Drafts Evolve** (arXiv:2603.12617) | online learning, ~24% speedup | *Missing from original report* |
| **AdaSpec** (arXiv:2503.05096) | SLO-aware serving-level control | *Missing from original report* |

### Systems / production
- **Cohere Dynamic Speculative Decoding** — wall-clock-calibrated K via offline profiling *(missing from original report; pre-empts the "c-calibrated" claim)*
- **DSpark in SGLang** (July 2026) — confidence-driven variable verify length, online cost-table profiler *(missing)*
- vLLM, TensorRT-LLM, SGLang native SD

### Context
- *Scaling Laws for Speculative Decoding* (arXiv:2505.07858)
- *The Disparate Impacts of Speculative Decoding* (arXiv:2510.02128)
- *Taming the Long-Tail: Reasoning RL with Adaptive Drafter* (arXiv:2511.16665)

---

## 5. Method

### 5.1 Setup
- **Target:** Qwen2.5-7B-Instruct or DeepSeek-R1-Distill-Qwen-7B (FP16/INT8)
- **Draft:** Qwen2.5-0.5B-Instruct (vocabulary-matched — non-negotiable, avoids cross-tokenizer complications)
- **Hardware:** single 24 GB GPU
- **Workloads:** GSM8K + MATH (long CoT), MT-Bench (chat control), HumanEval (code control)

Chat and code are **controls**, not targets — H3 predicts a *larger* gain on reasoning than on chat, and that comparison is the result.

### 5.2 Trace collection
Run vanilla SD at k = K_MAX, logging per step: draft hidden state `h_t`, draft entropy, draft top-1 confidence, target entropy, per-token accept/reject, `p_target/p_draft` for the proposed token, recent acceptance history, and CUDA-event timings for draft and target passes.

This single trace corpus feeds **every** experiment (C1–C4). Collect it once, carefully, with full metadata — a bad trace corpus poisons the entire project.

### 5.3 The signal audit (C1)
From the traces, compute acceptance correlation for each candidate signal under a 2×2×2 protocol:

- draft-side vs target-side entropy
- per-token vs step-aggregated
- temperature 0 vs temperature 0.7

Report Spearman ρ with confidence intervals for all cells. **The deliverable is a single table that says which cell SpecKV was measuring and which cell Acceptance Dynamics was measuring, and how much of the gap that explains.**

### 5.4 Probe, controller, audit (C2–C4)
- Linear probe `w·h_t` → acceptance; compare AUC against scalar features; benchmark added latency with CUDA events
- Controller: few-hundred-parameter MLP → k, trained on the best signal; ablate symmetric vs asymmetric loss (crediting AdaEAGLE)
- Equivalence audit: exact-match rate at T=0 (must be 100%); TV distance + KS test at T>0 against pure target sampling at matched seeds

### 5.5 Baselines (all run live, on your hardware)
Fixed k ∈ {2,4,6,8} · AdaEDL · SpecKV (reimplemented) · pure autoregressive

Quoting speedups from other papers' tables is not a baseline. Every number in your results must come from your own GPU.

---

## 6. Evaluation

**Primary metric: wall-clock tokens/sec.** Not expected-accepted-tokens. Most reported gains in this area shrink or vanish when measured honestly, and measuring honestly is itself part of the contribution.

Secondary: mean accepted length, controller overhead (ms/step, must stay < 0.5 ms), acceptance rate by domain, oracle gap.

**Report variance.** Minimum 3 seeds, report mean ± std. A 5% gain with 8% variance is not a gain, and reviewers will check.

---

## 7. Honest positioning

**Realistic venue:** workshop — ENLSP@NeurIPS, ES-FoMo@ICML, MLSys workshops. Not a main conference track.

For a degree requirement via an IEEE/Scopus-indexed conference, this comfortably clears the bar.

**Novelty self-assessment:** the *method* is incremental — learned adaptive-k is a crowded field. The *measurement* contribution (C1) is genuinely novel and is what makes this publishable. Lead every abstract, slide, and viva answer with the contradiction, not with the controller.

**Answer to "hasn't this been done?"**
> Learned adaptive-k has been done — SpecKV, AdaEAGLE, DISCO, LTD, and I benchmark against them. What has *not* been done is checking whether the signal they all depend on actually works. Two 2026 papers report correlations of +0.56 and −0.15 for essentially the same relationship. I resolve that under one protocol, and show what to use instead.

That is a defensible answer to a hostile reviewer. The original framing had no such answer.

---

## 8. Timeline (8–10 months)

| Months | Milestone | Gate |
|---|---|---|
| M1–2 | Manual SD loop + fixed-k baselines | **≥1.5× over autoregressive, else stop and fix** |
| M2–3 | Trace collection across 4 domains | ≥50k step records with full metadata |
| M3–4 | **Signal audit (C1)** | 2×2×2 correlation table complete |
| M4–5 | Hidden-state probe (C2) | Probe AUC vs scalar AUC, latency measured |
| M5–6 | Controller + loss ablation (C3) | Beats best fixed-k on GSM8K/MATH |
| M7 | Equivalence audit (C4) | 100% exact-match at T=0 |
| M8 | Baselines: SpecKV, AdaEDL, cross-domain | All live, 3 seeds |
| M9–10 | Writing, workshop submission | |

**Front-load C1.** It is the headline, it is cheap (analysis over traces you already collected), and if it lands early you have a paper even if the controller disappoints.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| Controller overhead eats the gain | Budget < 0.5 ms/step; measure with CUDA events from day one |
| Gains over best fixed-k are within noise | C1 is the headline, not the controller — the paper survives |
| Signal audit merely confirms SpecKV | Still a useful replication + the temperature/aggregation decomposition is new |
| Someone publishes the reconciliation first | Re-run the arXiv check at M3 and M6; if pre-empted, pivot to the reasoning-domain controller (LTD leaves the within-CoT phase structure unanalysed) |
| Reviewers see it as incremental | Lead with the contradiction; never lead with the controller |

---

## 10. Verification note

Within this document: SpecKV, AdaEAGLE, Acceptance Dynamics, LTD, Cohere DSD, DSpark, GammaTune, PACER, and OmniDraft were checked against live sources in August 2026. Well-established foundational citations (Leviathan, EAGLE line, Medusa, SpecInfer, DISCO, AdaEDL, PEARL) were carried over from the original report without independent re-verification.

**Re-run the arXiv search yourself before submission.** This area produced at least six relevant papers in the first half of 2026 alone. The single most valuable habit for this project is checking prior art monthly — the original report's fatal error was an unverified claim about what *didn't* exist, which is always the weakest part of any literature review.
