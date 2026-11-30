# 13 — E0 Results (CPU-only, no engine required)

**E0.1 executed 26 August 2026.** Script: [`../analysis/e01_between_within.py`](../analysis/e01_between_within.py).
Data: SpecKV `results/phase2_step_results.csv`, n = 5,112 step records, 48 cells
(3 compressions × 4 speculation lengths × 4 tasks).

`[OURS]` `phase2_step_results.csv` is **absent from the SpecKV README** and must be taken from the repo
tree. [`02`](02-verification-log.md) previously named the wrong file; corrected 26 Aug.

---

## 1. Calibration — SpecKV Table 2 reproduces exactly

| Compression | Entropy (paper) | Entropy (ours, Pearson) | Confidence (paper) | Confidence (ours) |
|---|---|---|---|---|
| FP16 | −0.549 | **−0.549** | +0.563 | **+0.563** |
| INT8 | −0.559 | **−0.559** | +0.566 | **+0.566** |
| NF4 | −0.567 | **−0.567** | +0.582 | **+0.582** |

max |ours − paper| = **0.0005**. `[FACT]` This establishes that **SpecKV reports Pearson**, not Spearman
— Spearman on the same data gives −0.585 / −0.582 / −0.592.

`[OURS]` **The SpecKV anchor cell is banked, on CPU, before the engine exists.** It calibrates our
*analysis* code; the engine still needs its own calibration against this pair at M2.

---

## 2. E0.1 — H1a is rejected

| Signal | Pooled ρ | Between-cell ρ | Within-cell ρ | Sign consistency |
|---|---|---|---|---|
| `mean_draft_entropy` | −0.586 | −0.682 | **−0.556** | negative in **48/48** cells |
| `mean_draft_confidence` | +0.596 | +0.722 | **+0.569** | positive in 48/48 |
| `max_draft_entropy` | −0.625 | **−0.955** | −0.559 | negative in 48/48 |
| `min_draft_confidence` | +0.642 | **+0.963** | +0.570 | positive in 48/48 |

**Variance decomposition of `acceptance_rate`: between-cell 10.3%, within-cell 89.7%.**

`[FACT]` **H1a is rejected for the mean signals.** Within-cell ρ (−0.556) retains 95% of pooled ρ
(−0.586). The association is not an artifact of aggregating across the grid.

`[OURS]` **It survives for the extremal signals**, and this is the more interesting half. For
`min_draft_confidence` and `max_draft_entropy`, between-cell (±0.96) far exceeds within-cell (±0.57) —
the aggregation artifact H1a went looking for, located in different signals than predicted. These are
exactly the two features SpecKV's own importance analysis ranks 1st (30.0%) and 2nd (24.1%), so its
controller leans hardest on the signals whose apparent strength is most inflated by between-cell
structure. **This is a genuine finding and it was free.**

---

## 3. What this leaves for the corpus

`[FACT]` The sign contradiction does not exist — both papers report entropy as negative
([`02`](02-verification-log.md) V1). `[FACT]` Compression is not a confound: −0.549 / −0.559 / −0.567 is
flat across three levels. `[FACT]` The between/within explanation is rejected for the mean signals.

**Surviving explanations for the ≈3× magnitude gap** (−0.55 draft/step-aggregated vs −0.18
target/per-node):

1. **Aggregation** — step-aggregated vs per-token. Untested; needs our corpus. **Primary suspect.**
2. **Side** — draft vs target entropy. Untested; needs our corpus.
3. **Statistic** — Pearson vs Spearman. Worth ≈0.04 here; free to control.
4. Model pair, temperature, structure — secondary.

`[OURS]` Both primary suspects are answerable **post-hoc from a single corpus**, provided the corpus
stores per-token arrays (ADR-0002). That is the whole reason the schema decision is load-bearing.

---

## 4. E0.2 — the +56% is approximately zero in wall-clock

**Executed 26 August 2026.** Script: [`../analysis/e02_wallclock_translation.py`](../analysis/e02_wallclock_translation.py).

`[FACT]` **Method (Q7).** `phase3_policy_comparison.csv` contains no γ column, so k̄ was recovered by
transcribing SpecKV's own policy from `notebooks/Phase3_Adaptive_Controller.ipynb` **cells 12/13/16** and
re-running it over `phase2_step_results.csv`. The replication reproduces their 4,089 / 1,023 train/test
split sizes exactly.

### 4.1 k̄ recovered

| Predictor | γ=2 | γ=4 | γ=6 | γ=8 | **k̄** |
|---|---|---|---|---|---|
| Ridge | 0.1% | 0.2% | 1.8% | **97.9%** | **7.95** |
| MLP-32 | 0.1% | 0.5% | 9.2% | **90.2%** | **7.79** |

`[FACT]` **SpecKV picks γ = 8 in 90–98% of steps.** The proposal's hypothesised k̄ ≈ 8 was correct.

### 4.2 Wall-clock translation

`IF = E[tokens per step] / (k̄·c + 1)`, using their published 3.73 and 5.82:

| `c` | Fixed-γ=4 | SpecKV (k̄ ≈ 7.9) | Wall-clock delta |
|---|---|---|---|
| 0.33 | 1.608 | 1.606–1.630 | **−0.1% to +1.4%** |
| 0.39 | 1.457 | 1.419–1.441 | **−2.6% to −1.1%** |

`[FACT]` **A reported +56% in expected tokens per step translates to between −2.6% and +1.4% in
wall-clock throughput.** At the pessimistic end of the cost ratio it is a net loss.

### 4.3 Why: the objective is monotone in γ, so the controller degenerates

Cell 13, verbatim: `expected_tokens = pred_ar * g + 1`, maximised over `GAMMA_OPTIONS = [2, 4, 6, 8]`.

Their own measured means make it monotone increasing:

| γ | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| mean acceptance rate | 0.811 | 0.704 | 0.625 | 0.558 |
| **mean tokens produced** | 2.611 | 3.763 | 4.630 | **5.235** |

`[OURS]` Acceptance falls with γ, but never fast enough to turn the product over. **argmax therefore
degenerates to γ_max, and would do so even with a perfect predictor.** The controller is not learning a
per-step policy; it is learning to always pick the largest γ on offer. Its adaptivity is an artifact of
an objective that cannot prefer a small γ.

### 4.4 Most of the gain needs no controller at all

`[FACT]` On **actually measured** tokens, fixed γ=8 beats fixed γ=4 by **+39.1%** (5.235 vs 3.763). The
reported figure is +56.0%. `[OURS]` So roughly three-quarters of SpecKV's headline is available from a
one-line change of constant, and the remainder comes from the simulation scoring every policy against
**the predictor's own output rather than measured outcomes** (cell 16 computes `pred_ar * chosen_g + 1`
for all policies, never consulting `tokens_produced`). Selecting argmax over noisy predictions inflates
the winner's score — ordinary maximisation bias.

### 4.5 Their own Phase 2 contradicts their Phase 3

`phase2_optimal_gamma.csv` records the γ that maximised **measured tokens/sec** per configuration:

| Compression | code | math | chat | summarization |
|---|---|---|---|---|
| **fp16** | **2** | **4** | **2** | **2** |
| int8 | 8 | 8 | 6 | 6 |
| **nf4** | **4** | 6 | **4** | **4** |

`[FACT]` **In 7 of 12 configurations the wall-clock optimum is γ = 2 or 4** — including all four fp16
cells. The Phase 3 controller picks γ = 8 in 90–98% of steps.

`[OURS]` **This is the finding.** SpecKV optimises expected tokens per step, a metric its own Phase 2
measurements show is misaligned with wall-clock throughput, and its controller therefore selects γ well
above the optimum it had already measured.

### 4.6 Caveats, stated plainly

- `c` is **estimated** at 0.33–0.39 from parameter counts, not measured. **Measure it with CUDA events at
  M2 and recompute this table** — every number in §4.2 moves with it.
  `[OURS]` **Instrument written 27 Aug: `scripts/measure_c.py`, awaiting a Tier C session.**
  It also measures `b(k) = t_verify(k)/t_target_1` — the `+1` in `IF = E[L]/(k·c+1)`, which charges
  verifying k+1 tokens as equal to decoding one. **That term is asserted here and in both disputed
  papers, and measured in none of them.** If `b(k) > 1` the table above is optimistic, and it would be
  most optimistic at γ=8, exactly where SpecKV's controller sits.
- The train/test split matches their record counts but not necessarily their exact partition; the paper's
  predictor is MLP-16, the notebook's is MLP-32. Both Ridge and MLP-32 degenerate to γ = 8, so the
  conclusion is not architecture-specific.
- The matched-subset bias check (predicted vs actual on steps where the chosen γ equals the γ that
  actually ran) is **+0.08 to +0.09 tokens** — small, but only 16–17% of steps match, so it is weak
  evidence either way.
- `best_tps` in §4.5 was measured on their RTX 3090 with their prompt set.

### 4.7 What this changes for us

`[OURS]` E0.2 is the strongest available motivation for two decisions already taken, and it cost no GPU:

1. **Wall-clock tokens/sec as the primary metric** ([`06`](06-experimental-design.md) §5) is not
   pedantry. Optimising expected tokens per step demonstrably produces a controller that is slower than
   a well-chosen constant.
2. **best-fixed-k as the comparator, never default k=4** ([`06`](06-experimental-design.md) §2.2). Against
   fixed γ=8 the published gain largely disappears.

`[OURS]` It also sharpens H3. Our controller must beat best-fixed-k **in wall-clock**, and the failure
mode to avoid is now concrete and named: an objective monotone in k, scored against its own predictions.
