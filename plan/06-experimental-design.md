# 06 — Experimental Design (Phase 4)

**Depends on:** [`03`](03-project-definition.md) (hypotheses), [`04`](04-compute-and-constraints.md) (tiers), [`05`](05-requirements.md) (FR/NFR)
**Principle:** the software exists to serve the measurement. This document is written **before** the architecture for that reason.

---

## 1. Experiment map

| ID | Experiment | Tests | GPU | Tier |
|---|---|---|---|---|
| **E0.1** | Between/within-cell variance decomposition of SpecKV's released 5,112 records | H1a | **None** | laptop CPU |
| **E0.2** | Wall-clock translation of SpecKV's reported gain | Framing of C1 | **None** | laptop CPU |
| **E1** | Engine correctness — exact-match vs pure target at T=0 | NFR-14 gate | small | L |
| **E2** | Fixed-k sweep, k ∈ {1…8} × 4 workloads × 3 seeds | best-fixed-k; NFR-3 gate | yes | C |
| **E3** | Oracle-k ceiling (offline, from E4 traces) | **kill signal** | none | CPU |
| **E4** | Trace corpus collection, ≥50k records | feeds E5–E8 | yes | C |
| **E5** | **Signal audit** — the factorial | **H1, C1** | partly | C |
| **E6** | Linear probe on draft hidden state | H2, C2 | yes | C |
| **E7** | Controller + loss ablation | H3, C3 | yes | C |
| **E8** | Distributional-equivalence audit | H4, C4 | yes | C |
| **E9** | Live baselines — SpecKV repro, AdaEDL | C3 comparison | yes | C |

`[OURS]` **E0, E3 and the analysis half of E5 need no GPU.** A meaningful fraction of the headline contribution is CPU work over data that already exists. This is why C1 is front-loaded.

---

## 2. Baseline

### 2.1 What is reproduced

| Baseline | Implementation route | Role |
|---|---|---|
| **Vanilla autoregressive** | Ours, no speculation | Reference floor; the ×speedup denominator |
| **Fixed-k**, k ∈ {1…8} | Ours, `fixed_k` policy | **best-fixed-k is the primary comparator** |
| **Oracle-k** | Ours, offline over traces | Upper bound — the achievability ceiling |
| **SpecKV** | **Reproduced from released artifacts** (`github.com/Amorfati123/SpecKV`), not reimplemented | The claim under audit |
| **AdaEDL** | Ours — training-free entropy lower-bound stopping rule | Training-free comparator |
| **AdaEAGLE** | Optional (FR-23) | Owns the asymmetric loss; ablation covers the credited part |

### 2.2 Why best-fixed-k, not k=4

`[LIT]` **Confirmed from SpecKV's own README:** its headline is *"56.0% more tokens per speculation step than the standard fixed gamma=4"*, with the core table showing **5.82 vs 3.73 expected tokens/step**. The comparator is default γ=4, and the metric is **expected tokens per step — not wall-clock speedup.**

`[OURS]` Both facts matter. A learned controller must beat the *best* static k, because most of a gain over γ=4 is simply tuning. And a gain in expected tokens per step is **not** a gain in time, because larger k costs more draft passes.

### 2.3 E0.2 — the wall-clock translation

Wall-clock improvement over autoregressive is `IF = E[L] / (k̄·c + 1)`, where `k̄` is the mean speculation length actually used and `c` the draft/target cost ratio. For SpecKV's pair (Llama-3.2-1B → 3B), `c ≈ 0.33–0.39` on a bytes-moved basis.

Fixed-γ=4 at E[L] = 3.73 gives `IF ≈ 3.73 / (4c + 1)` ≈ **1.61 at c = 0.33**, ≈ **1.47 at c = 0.39**.
SpecKV-fast at E[L] = 5.82 gives `IF ≈ 5.82 / (k̄·c + 1)` — which at `k̄ ≈ 8` is ≈ **1.60 at c = 0.33**, ≈ **1.42 at c = 0.39**.

`[OURS]` **If `k̄` is around 8, the entire +56% in expected tokens may translate to approximately zero — or a slight loss — in wall-clock.** This is stated as an *illustrative calculation, not a result*: `k̄` is unknown from the README and `c` is estimated from parameter counts rather than measured.

**E0.2 is therefore a real experiment, not rhetoric:** recover the realised γ distribution from `phase3_policy_comparison.csv`, measure `c` directly on Tier C, and compute the wall-clock translation properly. `[OURS]` If it holds, it is a publishable finding on its own — obtained on a CPU from public data — and it is the strongest possible motivation for this project's insistence on wall-clock as the primary metric.

---

## 3. Proposed system — what changes

Exactly one thing changes between baseline and proposed: **how k is chosen for the next speculation round.**

| | Baseline | Proposed |
|---|---|---|
| Engine | identical | identical |
| Acceptance rule | modified rejection sampling | **identical — never touched** |
| KV rollback | identical | identical |
| k selection | static, or SpecKV's MLP on step-aggregated draft entropy | MLP on the **signal vindicated by E5**, drawn only from draft-time-available features |

`[OURS]` Holding everything else byte-identical is what makes the comparison clean. It is also the safety property: because the acceptance rule is untouched, a bad controller costs time, never correctness.

---

## 4. Variables

### 4.1 Independent

| Variable | Levels | Notes |
|---|---|---|
| **k policy** | `ar`, `fixed_k`(1–8), `oracle`, `adaedl`, `speckv_repro`, `adaptive` | Primary manipulation |
| **Entropy side** | draft / target | Confound 1 — *post-hoc from one trace* |
| **Aggregation** | per-token / step-aggregated | Confound 2 — *post-hoc from one trace* |
| **Temperature** | 0.0 / 0.7 | Confound 3 — requires re-runs |
| **Structure** | chain / tree | Confound 4 — OFAT only |
| **Model pair** | Qwen 0.5B→7B · Llama-3.2 1B→3B · TinyLlama→Llama-2-7B-GPTQ | Confound 5 |
| **Target compression** | INT8 / NF4 | Confound 6 |
| **Workload** | GSM8K, MATH (primary); MT-Bench, HumanEval (controls) | |

### 4.2 Dependent

Wall-clock tokens/sec · speedup vs AR · E[accepted length] · acceptance rate α · Spearman ρ · ROC-AUC · between/within variance share · controller overhead (ms/step) · exact-match rate · TV distance · KS statistic.

### 4.3 Controlled — held fixed and logged

Batch size = 1 · context length (fixed within a comparison) · `max_new_tokens` · prompt subset and ordering · seeds {0, 1, 2} · warm-up iterations discarded · tier, GPU name, driver, library versions · tracing **disabled during timing runs** (NFR-5) · draft quantisation · top-p.

`[OURS]` **Tier is a control variable, not an implementation detail.** sm_86 has bf16 and FlashAttention-2; the T4 (sm_75) has neither. Comparing across tiers compares kernels, not policies.

---

## 5. Metrics

| Metric | What it measures | Why it matters | How computed | Direction |
|---|---|---|---|---|
| **Wall-clock tokens/sec** | Real generation rate | **PRIMARY.** The only metric a user experiences | Generated tokens ÷ CUDA-event elapsed time; warm-up discarded; mean ± std over 3 seeds | ↑ |
| **Speedup vs AR** | Benefit of speculation | The headline ratio; NFR-3 gate | tok/s(policy) ÷ tok/s(AR), same session | ↑ |
| **E[accepted length]** | Mean tokens accepted per speculation step | Diagnostic, and the literature's usual metric. **Explicitly secondary** — E0.2 shows why | accepted tokens ÷ speculation steps | ↑ |
| **Acceptance rate α** | Per-token accept probability | Drives IF(k); explains cross-domain differences | accepted ÷ proposed tokens | ↑ |
| **Spearman ρ** | Monotone association: signal ↔ acceptance | The audit metric; directly comparable to both papers | `scipy.stats.spearmanr`, bootstrap CI (10k resamples) | \|ρ\| ↑ |
| **ROC-AUC** | Separability of accept vs reject by a signal | `[OURS]` **Better than ρ for per-token analysis**, where the outcome is binary; 0.5 = uninformative | `sklearn.metrics.roc_auc_score`, bootstrap CI | ↑ (0.5 floor) |
| **Between/within variance share** | Fraction of ρ from cross-cell vs in-cell variation | **Tests H1a** — the aggregation-artifact explanation | Variance decomposition over the task × γ × compression grid | within ↑ = signal real |
| **Controller overhead** | ms per k decision | NFR-1; a controller that eats its own gain is worthless | CUDA events around the policy call only | ↓ (< 0.5 ms) |
| **Exact-match rate** | Output identity vs pure target at T=0 | **Correctness gate.** < 100% means a bug | Token-level equality, matched prompts and seeds | = 100% |
| **TV distance / KS** | Distributional equivalence at T>0 | Substantiates losslessness the field asserts but rarely tests | TV over empirical next-token distributions; KS on generation-length and logprob distributions | TV ↓, KS p > 0.05 |
| **Oracle gap** | Headroom above best-fixed-k | **Kill signal.** Bounds what any controller can achieve | (tok/s oracle − tok/s best-fixed) ÷ tok/s best-fixed | ↑ = room to work |

`[OURS]` The aggregation dimension changes the *type* of the outcome variable — per-token acceptance is binary, step-aggregated acceptance is a rate. That is not a nuisance; **it is part of the confound**, and it is a large part of why the two papers' numbers are not directly comparable. Reporting both ρ and AUC in every cell makes the effect visible rather than hidden.

---

## 6. Experimental setup

**Workloads** — GSM8K and MATH (primary; `[LIT]` E[L] = 0.914 and reasoning 0.956, both below the 1.0 net-benefit threshold, so headroom is largest here), MT-Bench (chat control, `[LIT]` E[L] = 1.065, the only domain that already clears the threshold), HumanEval (code control, 0.975). Fixed subset, fixed ordering, recorded by index.

> **MEASURED 28 Aug 2026 (Kaggle v14), headline pair, INT8 target, T4, greedy, 24 prompts each.**
> `[FACT]` E[L] at k=4 and the resulting IF, with cluster-bootstrap 95% intervals over prompts:
>
> | workload | role | E[L] | IF | 95% CI | vs NFR-3's 1.5x |
> |---|---|---|---|---|---|
> | HumanEval | control | 3.90 | 1.947 | 1.827 – 2.063 | passes |
> | MATH | primary | 3.68 | 1.835 | 1.707 – 1.968 | passes |
> | GSM8K | primary | 3.43 | 1.712 | 1.616 – 1.812 | passes |
> | MT-Bench | control | 2.80 | 1.398 | 1.242 – 1.575 | **fails** |
>
> `[FACT]` **This inverts the `[LIT]` ordering above at both ends.** The published figures make
> MT-Bench the best of the four and GSM8K the worst; we measure MT-Bench **worst**. `[OURS]` Their
> numbers cluster near 1.0 and ours near 3.4, so the two are probably **not the same quantity** and
> only the ordering can be compared at all — which makes this a question for
> [`02`](02-verification-log.md), not a refutation. It is flagged here so the `[LIT]` line above is
> never read as corroborated by our own run.
>
> `[FACT]` **Prompt format is a moderator, measured 28 Aug (v15, paired).** Applying the
> tokenizer's chat template changes IF at k=4 by **MATH +0.244, GSM8K +0.190, MT-Bench +0.111
> (n.s.), HumanEval −0.236** — pooled it washes out at +0.077. `[OURS]` §4.3 lists prompt
> formatting among the controls held fixed; this is the measurement showing that was the right
> call, and that the format belongs in every reported result. The rows above are the **raw**
> condition. [`../docs/audits/chat-template-2026-08-28.md`](../docs/audits/chat-template-2026-08-28.md).
>
> `[FACT]` MT-Bench is **eight categories**. **SUPERSEDED 28 Aug by version 16**, which ran all
> **80** prompts (10 per category) and judged each at its own best-fixed-k: the cells run
> **1.162 (roleplay) to 2.254 (math)**, only **2 of 8** clear the 1.5× gate, and **all 8 clear
> parity** — so roleplay is *not* a net loss.
> [`../docs/audits/mt-bench-by-category-2026-08-28.md`](../docs/audits/mt-bench-by-category-2026-08-28.md).
> The 24-prompt reading below is kept because it was cited:
> ~~at k=4 its cells run 0.92 (roleplay) to 2.13 (math),~~
> a wider spread than between whole benchmarks. `[OURS]` Calling it "the chat control" is a useful
> shorthand and a misleading description. Subset digest `5350891e88557e59`; full write-up in
> [`../docs/audits/workloads-nfr3-2026-08-28.md`](../docs/audits/workloads-nfr3-2026-08-28.md).

**Hardware** — Tier C: Kaggle T4 16 GB (restart if allocated a P100). Tier L: RTX 3050 4 GB, development and analysis only.

**Software** — PyTorch + HuggingFace Transformers, bitsandbytes (INT8/NF4), exact pinned versions recorded per trace.

**Runs** — 3 seeds {0, 1, 2} minimum for every wall-clock number; ≥5 warm-up iterations discarded; tracing disabled during timing runs.

**Measurement procedure** — `torch.cuda.Event` around each phase (draft / target / controller / logging), `torch.cuda.synchronize()` before reading, per-step records aggregated per run.

**Reproducibility** — one YAML per experiment; resolved config written to the output directory; environment captured in the run summary.

---

## 7. E5 — the signal audit design

> ⚠ **7 Sep 2026 — the "free" factors were not yet free, and are now.** `[FACT]` This
> section's economy rests on *"if every trace logs BOTH draft and target entropy at
> per-token granularity"*. Until 7 September the engine discarded the target's
> distribution after taking its argmax, and `specaudit/corpus.py` had no column to put it
> in — so **entropy side would have cost a re-run of all 24 cells**, discovered at analysis
> time. `draft_margin` (one of the seven signals below) and `prompt_id` (without which no
> cluster bootstrap over prompts is possible) were missing for the same reason. All are in
> the schema now, `speculate_step(trace=True)` computes both sides through **one shared
> `token_signals`**, and `corpus.trace_record` **refuses** an untraced step so the omission
> cannot recur silently.
> [`../docs/audits/corpus-schema-gap-2026-09-07.md`](../docs/audits/corpus-schema-gap-2026-09-07.md).
>
> `[FACT]` **T = 0.7 collected 7 Sep; the temperature factor is no longer untouched.** Same 8
> prompts by digest, temperature the only variable. **α is unchanged** (0.8145 -> 0.8198, paired
> CI [-0.055, +0.065]), so speculation's speed does not depend on temperature here — but **all
> nine draft-side correlations weakened** while three of nine target-side ones strengthened.
> `[OURS]` Temperature is neutral for acceptance and **not** neutral for the controller, which is
> a constraint on C3 rather than on the audit. `[FACT]` **A5 is now priced: +0.1726 [+0.1064,
> +0.2352]** — and it must come from here, because at T = 0 the sampling ratio scores Spearman
> exactly +1.0000 against acceptance. `[OURS]` And the section's 'side is inert' claim now has a
> boundary: at T = 0.7 all six STEP-LEVEL side effects turn positive (+0.082 to +0.148, absent at
> T = 0), none significant at 8 prompts. **That is the one question worth spending GPU time on.**
> [`../docs/audits/temperature-cell-2026-09-07.md`](../docs/audits/temperature-cell-2026-09-07.md).
>
> `[FACT]` **And the first grid says both free factors are inert.** On the Tier L pilot (8
> prompts, GSM8K, T=0) the side effect is 0.003–0.054 and every mean-vs-extremal interval
> includes zero, against intervals 0.12–0.26 wide. `[OURS]` Free is not the same as
> informative — and if that holds on the real cells, **the two leading candidate explanations
> for the literature's opposite signs are eliminated**, leaving pair, compression, temperature
> and workload, all of which cost GPU time. Read section 1 of that audit first: its own first
> version reported a 6-of-6 significant result that was an artefact of the feature window.
> [`../docs/audits/e5-pilot-grid-2026-09-07.md`](../docs/audits/e5-pilot-grid-2026-09-07.md).
>
> `[OURS]` **Two constraints this added, both new:**
>
> 1. **The leakage boundary is at the SIDE, not at a column; A5 must be read from a T > 0
>    cell.** `[FACT]` On the pilot, `p_target_over_draft x draft_confidence ==
>    target_confidence` reconstructs the accept vector on **342 of 345** evaluated
>    positions (99.13%) — all three columns logged. `[OURS]` So excluding
>    `p_target/p_draft` alone does not close the hazard; `corpus.controller_features()`
>    now refuses **every** target-side column, with `tests/test_leakage.py` pinning the
>    measured combination. `[FACT]` A5's number from this cell is real (+0.6439 leakage vs
>    +0.5178 best draft-time, per token, Spearman), but at greedy the target side is
>    definitionally decisive, so **the headline A5 figure comes from T = 0.7.**
> 2. **Report `margin` with its instability.** `[FACT]` Under a cache-only change it is the
>    only signal that moves by more than 10% of its own value — on 2.3% of positions, where
>    its median value is 0.0122 against 0.600 overall. Its absolute drift is ordinary; the
>    denominator collapses at near-ties, which is where a margin signal would be most
>    informative. Extremal (min/max) aggregation of margin selects those positions
>    preferentially.
>    [`../docs/audits/signal-stability-2026-09-07.md`](../docs/audits/signal-stability-2026-09-07.md).


Full factorial over six confounds is infeasible. The design exploits a structural asymmetry:

`[OURS]` **Confounds 1 and 2 cost nothing.** If every trace logs *both* draft and target entropy at *per-token* granularity, then entropy side and aggregation are computed **offline from a single corpus** — no extra GPU runs. Only temperature, structure, model pair, and compression require re-runs.

### Design

**Core factorial — 2 × 2 × 2 × 3 = 24 cells**

| Factor | Levels | Cost |
|---|---|---|
| Entropy side | draft / target | free (post-hoc) |
| Aggregation | per-token / step-aggregated | free (post-hoc) |
| Temperature | 0.0 / 0.7 | 2 runs per pair |
| Model pair | Qwen · SpecKV's · Acceptance Dynamics' | 3 pairs |

This preserves the proposal's 2×2×2 exactly, crossed with model pair — and **two of the three pairs are the disputed papers' own configurations**, so their results appear as *anchor cells* inside our grid. That is what turns a comparison into a reconciliation.

**One-factor-at-a-time extensions**

| Factor | Levels | Held at | Purpose |
|---|---|---|---|
| Compression | INT8 / NF4 | Qwen pair, T=0 | Directly tests SpecKV's claim that the relationship "holds consistently across compression levels" |
| Structure | chain / tree | AD pair, T=0 | Reproduces the Acceptance Dynamics anchor (FR-22) |

**Signals evaluated in every cell** — draft entropy · draft top-1 confidence · draft top-2 margin · recent acceptance history · position · draft hidden-state probe (E6) · **`p_target/p_draft`** (analysis only — the leakage-bounded reference).

`[OURS]` Including `p_target/p_draft` as an *analysis-only* signal is deliberate: it quantifies **the price of not having it.** Acceptance Dynamics named it the dominant predictor and noted it is unavailable at draft time. Measuring the gap between it and the best draft-time signal states precisely how much information speculation must forgo — a quantity nobody has reported.

### Deliverable

> A single table stating **which cell SpecKV measured, which cell Acceptance Dynamics measured, and how much of the +0.56 → −0.18 gap each dimension explains** — plus the variance decomposition from E0.1 attributing the remainder to between-cell structure.

---

## 8. Comparison and statistics

**Baseline vs proposed.** Same engine, same prompts, same seeds, same session, same tier; only the k policy differs. Report tok/s mean ± std over 3 seeds and the paired difference per prompt.

**Significance.** Paired bootstrap over prompts (10,000 resamples) for wall-clock differences; report 95% CIs, not just p-values. Bootstrap CIs for every ρ and AUC. `[OURS]` With 3 seeds, a difference smaller than the seed-to-seed spread is not a result — **report the spread alongside every gain**. A 5% gain with 8% variance is not a gain, and a reviewer will check.

**Multiple comparisons.** The audit evaluates ~7 signals × 26 cells. Apply Benjamini–Hochberg FDR control across the audit family and say so. `[OURS]` Omitting this in a paper whose entire point is measurement rigour would be self-defeating.

**Not claimed.** No expected improvement is reported as achieved. Every number in the results comes from our own hardware; no speedup is quoted from another paper's table.

---

## 9. Ablations

Ablation is necessary — C3 combines several parts and a reviewer will ask which one carries the gain.

| ID | Ablation | Isolates | Expected reading |
|---|---|---|---|
| **A1** | Controller features: entropy only → +confidence → +margin → +history → +hidden-state probe | Which signal earns the gain | If entropy-only ≈ full, C2 adds nothing and should be reported as such |
| **A2** | Loss: symmetric L1 vs asymmetric λ ∈ {1, 2, 5} | AdaEAGLE's contribution, **credited** | Quantifies how much comes from the loss vs the signal |
| **A3** | Capacity: linear vs MLP hidden ∈ {8, 16, 32} | Whether depth is needed at all | A linear controller matching an MLP is a *simpler, better* result |
| **A4** | k range: {1…4} vs {1…8} | Whether gains need long speculation | Interacts with c; report per pair |
| **A5** | **Leakage bound**: add `p_target/p_draft` as a controller feature | The value of the unavailable signal | **Not a competitor — an upper bound.** Reported explicitly as unrealisable |
| **A6** | Tracing on vs off during timing | Instrumentation distortion (NFR-5) | Should be ≈ 0; if not, all timings are suspect |

`[OURS]` A5 and A6 are unusual inclusions and both are deliberate. A5 turns Acceptance Dynamics' central negative finding into a measurable quantity. A6 protects against the failure mode where the measurement apparatus corrupts the measurement — the exact class of error this project accuses the literature of.

---

## 10. Gates and kill signals

| Gate | Criterion | If it fails |
|---|---|---|
| **G1** (E1) | 100% exact-match at T=0 | **Halt.** Bug, almost certainly KV rollback. Nothing downstream is valid. |
| **G2** (E2) | ≥1.5× over AR at best-fixed-k, Tier C headline pair | Wrong pair or a broken engine. Re-check `c` before proceeding. |
| **G3** (E3) | **Oracle gap over best-fixed-k** | `[OURS]` **The project's most important early signal.** If oracle-k beats best-fixed-k by only a few percent, *no* controller can succeed on that configuration — pivot immediately to C1-only, which is already the headline. Costs nothing but analysis of traces already collected. |
| **G4** (E4) | ≥50k records with full provenance | Corpus is unusable for the audit; re-collect before analysing |
| **G5** (E5) | Factorial table complete with CIs | This *is* C1 — it is the paper |

`[OURS]` G3 deserves emphasis. It is the difference between discovering at month 3 that the controller cannot win, and discovering it at month 6 after building one.

---

## 11. Threats to validity

| Threat | Mitigation |
|---|---|
| **Instrumentation distorts timing** | A6; timing runs with tracing disabled (NFR-5) |
| **Tier mixing** | Hard rule: Tier L timings never in results (NFR-19) |
| **Feature leakage** — target-side info reaching the controller | FR-11 enforced in code + a failing test |
| **Tokenizer mismatch** silently corrupting acceptance | FR-15 startup assertion |
| **Overfitting the controller to the trace corpus** | Prompt-level train/test split; report test-set results only |
| **Single draft/target pair doesn't generalise** | Three pairs in the core factorial, two of them the disputed papers' own |
| **`c` estimated rather than measured** | Measure draft and target pass times directly with CUDA events in E2; use measured `c` in every IF calculation |
| **3 seeds is thin** | Report full spread; increase to 5 for the headline comparison if quota allows |
| **Cherry-picking cells** | Pre-register the factorial here, before collection; report all 26 cells including null ones |

`[OURS]` The last row is the project's credibility hinge. **This document is the pre-registration.** A project whose contribution is measurement rigour cannot select its cells after seeing them.
