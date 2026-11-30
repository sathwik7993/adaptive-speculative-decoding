# Are the cluster-bootstrap intervals honest?

**Status: STUDY RUN. The intervals are CALIBRATED - three of four predictions refuted. The real cause was a variance component nobody was measuring: the DECODING DRAW.** 7 September 2026.
Section 1 was written and saved **before** any coverage number existed. Everything
from section 2 on is added afterwards and is not edited back into agreement.

No GPU. Instrument: `scripts/probe_interval_coverage.py`.

---

## 0. The observation that forced this

`[FACT]` Two GSM8K samples, same pair, same temperature, same statistic, same code,
per-token `|rho_target| - |rho_draft|` on confidence:

| cell | n prompts | estimate | 95% CI |
|---|---|---|---|
| four-workload corpus, GSM8K subset | 20 | **+0.0235** | [-0.0122, +0.0591] |
| GSM8K-only corpus | 80 | **-0.0497** | [-0.0686, -0.0310] |

**The intervals do not overlap.** `[FACT]` Treating the two prompt sets as
independent (they share 3 prompts of 80), the gap is 0.073 against a combined
standard error of about 0.021 - **roughly 3.5 SE, a one-in-two-thousand event** if
the procedure is calibrated. `[OURS]` That is too large to attribute to luck
without checking, and the check is free. Every interval this project has published
comes from the same estimator.

`[FACT]` **Measured structure of the 80-prompt corpus**, which the simulation below
is calibrated to rather than guessing at:

- 3456 per-token observations over 80 prompts; 40 to 47 tokens per prompt, mean 43.2
- **between-prompt variance: 7.4% of the signal, 3.7% of acceptance** (ICC ~ 0.037,
  so a design effect of about 1 + 42 x 0.037 = 2.6)
- corr(draft confidence, target confidence) = **0.828 Spearman**
- acceptance rate 0.7891; rho_draft +0.4719, rho_target +0.4222

`[OURS]` The last two lines are the crux: the quantity in dispute is a **small
contrast between two strongly correlated statistics**. That is exactly the shape
whose bootstrap distribution is easiest to get wrong, and it is not a shape the
project has ever validated.

---

## 1. What is predicted, before the study

**Test A - empirical, on the real corpus.** Treat the 80 prompts as the population;
its statistic is the truth. Draw many subsamples of m prompts, compute the ordinary
cluster-bootstrap 95% CI from each, and count how often it contains that truth.

`[FACT]` Note the direction of the bias this test carries: sampling m of 80 without
replacement has a finite-population correction of `sqrt(1 - m/80)` - 0.87 at m = 20 -
which the bootstrap does not apply. **The intervals are therefore about 15% too wide
for this test, so measured coverage is if anything flattering.** Under-coverage here
is strong evidence; over-coverage is weak evidence of nothing.

**Test B - synthetic, with the truth known exactly.** Generate data matching the
structure above with a **true paired difference of exactly zero**, then measure how
often the CI excludes zero at n = 80. A calibrated procedure gives 5%.

| # | Prediction | Why |
|---|---|---|
| **P1** | **Test A at m = 20 under-covers: 85 - 93%**, against a nominal 95% and an FPC that should push it above | The percentile cluster bootstrap is known to under-cover when clusters are few; 20 is few. If this is what happened, the n = 20 cell was not unlucky - it was **predictably** unlucky, which is a different and more useful finding. |
| **P2** | **Test A at m = 40 recovers: 92 - 96%** | If coverage is a cluster-count problem it should improve steeply between 20 and 40, since the bootstrap's error falls fast once clusters are no longer scarce. |
| **P3** | **Test B at n = 80 is near nominal: 5 - 8% false positives** | 80 clusters should be enough. `[OURS]` **This is the prediction with something at stake.** If it comes back at 15% or more, then the paired per-token intervals in every audit here are too narrow, including the ones behind A5, and several "6 of 6, every interval clear of zero" statements need re-reading. |
| **P4** | **The step-level intervals are BETTER calibrated than the per-token ones** | Step-level has one observation per step (1235) rather than 3456 partially-redundant ones, so its nominal n is closer to its effective n. If true, the project's step-level claims survive even if the per-token ones need widening. |

`[OURS]` **What each outcome would mean, committed to in advance.** If P1 and P3
both hold, the estimator is fine at n = 80 and the entire episode reduces to
"20 clusters is too few", which trap #42 already says on other grounds - and A5,
measured at n = 80, stands unchanged. If P3 fails, the problem is the estimator
rather than the sample size, **A5's interval is wrong even though its effect size
is large**, and every per-token interval in the repo needs recomputing with a
method that handles this contrast properly. `[OURS]` The second outcome is worse
and is the reason to run the test rather than reason about it.

---

## 2. Scoreboard

Raw: [`tier_l_results/coverage_per_token.json`](../../tier_l_results/coverage_per_token.json),
[`tier_l_results/coverage_step_mean.json`](../../tier_l_results/coverage_step_mean.json).
250 trials, 500 resamples each.

| # | Prediction | Outcome |
|---|---|---|
| **P1** | Test A at m = 20 under-covers, 85 - 93% | **REFUTED. 96.8%** per-token, **95.2%** step-mean. At or above nominal. |
| **P2** | Test A at m = 40 recovers to 92 - 96% | **REFUTED, on the other side: 99.2%** at both aggregations. |
| **P3** | Test B near nominal, 5 - 8% false positives at n = 80 | **CONFIRMED. 6.4%** at both aggregations (7.2% at n = 20). With 250 trials the standard error is 1.4%, so 6.4% is about one SE from nominal. |
| **P4** | Step-level better calibrated than per-token | **REFUTED - they are indistinguishable**, because neither needed to be better. |

`[FACT]` **The estimator is calibrated, and a second check agrees.** Test A says a
20-prompt interval should be about **0.073** wide; the real 20-prompt cell's interval
was **0.071**. The interval that "disagreed" was exactly the width it should be.

`[OURS]` **So the hypothesis that prompted this study is dead, and A5's interval
stands as published** - `+0.2060 [+0.1808, +0.2307]` needs no widening, and neither
does any other n = 80 number in the repo. `[OURS]` That is the good news, and it
immediately makes the original discrepancy *harder* to explain rather than easier:
0.073 apart, about 3.5 SE, with nothing wrong with the intervals.

---

## 3. What it actually was: the decoding draw

`[FACT]` The 20-prompt cell was re-collected on **exactly the same 20 prompts**,
changing only the sampling randomness:

| cell | alpha | per-token | step-mean |
|---|---|---|---|
| original (old single-stream RNG) | 0.8154 | +0.0235 [-0.0116, +0.0588] | **+0.0830 [+0.0275, +0.1428], P = 100%** |
| **re-collected, same 20 prompts** | 0.8002 | -0.0210 [-0.0625, +0.0190] | **-0.0091 [-0.0737, +0.0524], P = 39.5%** |
| n = 80, 77 fresh prompts | 0.7891 | -0.0497 [-0.0686, -0.0310] | **-0.0092 [-0.0360, +0.0178]** |

`[FACT]` **The verdict reversed on identical prompts.** A step-mean effect of
+0.0830 whose interval was clear of zero became -0.0091 with an interval spanning
it - and the re-collected value matches the 80-prompt answer to **three decimal
places** (-0.0091 against -0.0092).

`[FACT]` **The original interval [+0.0275, +0.1428] does not contain the
re-decode's point estimate.** One 95% interval, one repetition of the same
experiment with nothing changed but the random draw, and it missed.

`[OURS]` **So the effect was never a property of that prompt set. It was one
decoding draw.** At T > 0 each prompt's trace is a *sample*, not a measurement: the
48 tokens are drawn, and re-running produces different text, different acceptance
patterns and different correlations. The cluster bootstrap resamples **prompts**
while holding the observed tokens fixed, so a single corpus at T > 0 answers "what
if I had drawn other prompts?" and never "what if these prompts had decoded
differently?"

---

## 4. Pricing it: the same 80 prompts, decoded twice

`[FACT]` `corpora/gsm8k-n80-t07` and `corpora/gsm8k-n80-decode1` share prompt digest
**`55a1363cbf829750`** and differ only in `decode_seed`. alpha **0.7891 vs 0.7884**.

| signal | aggregation | decode 0 | decode 1 | shift |
|---|---|---|---|---|
| entropy | per-token | -0.0461 [-0.064, -0.029] | -0.0276 [-0.046, -0.009] | +0.0185 |
| entropy | step-mean | -0.0029 [-0.028, +0.023] | +0.0181 [-0.007, +0.043] | +0.0209 |
| confidence | per-token | -0.0497 [-0.069, -0.031] | -0.0302 [-0.051, -0.008] | +0.0195 |
| confidence | step-mean | -0.0092 [-0.036, +0.019] | +0.0049 [-0.025, +0.034] | +0.0141 |
| margin | per-token | -0.0460 [-0.066, -0.027] | -0.0280 [-0.051, -0.004] | +0.0180 |
| margin | step-mean | -0.0115 [-0.038, +0.018] | +0.0009 [-0.031, +0.033] | +0.0124 |

`[FACT]` **Every sign and every significance verdict is unchanged at n = 80.**
Per-token stays negative and clear of zero in both draws; step-mean includes zero in
both. `[FACT]` But the point estimates move by **+0.012 to +0.021**, and the shift is
in the **same direction in all six cells** - about the size of one interval
half-width.

`[OURS]` **Two readings, and both matter.** The reassuring one: at n = 80 the
conclusions this project has drawn are stable against a variance component that was
never being measured. The cautionary one: a **common** shift across all six cells is
not independent per-prompt noise, so it is not something prompt-resampling can be
expected to average away - and at n = 20 it was large enough to reverse a verdict.

`[FACT]` **The aggregation factor survives this test too**, which is the strongest
thing said about it yet: draft-side mean-beats-extremal is +0.0414 / +0.0463,
+0.0541 / +0.0643, +0.0898 / +0.0978 across the two decodes, **all six intervals
clear of zero**. It now holds across two prompt sets *and* two decoding draws.

---

## 5. The rule this buys

`[OURS]`

1. **At T > 0, a result from a single decoding draw at n = 20 is not a result.** Not
   because the interval is wrong - it is right - but because it answers a narrower
   question than the one being asked.
2. **n = 80 is adequate for sign and significance, but quote point estimates to two
   decimals, not four.** The decode shift is ~0.017; a fourth decimal is noise.
3. **Anything the project intends to publish should be confirmed on a second
   `--decode-seed`.** That flag now exists precisely because `--seed` drives prompt
   selection *and* decoding together and so could never ask this question.
4. `[FACT]` **A5 was checked against all of this and is unaffected**: +0.21 against a
   decode shift of 0.02 and an interval width of 0.05.

---

## 6. What this study cannot support

`[OURS]`

- **Two decoding draws is two.** Section 4 measures a shift, not a distribution; the
  honest reading of "+0.012 to +0.021" is "of this order", not a variance estimate.
  A proper figure needs 5 to 10 decode seeds, which is ~10 minutes each on Tier L.
- **One workload, one pair, one temperature.** The size of the decode component
  should depend on temperature, and at T = 0 it is exactly zero by construction -
  which is worth stating, because it means **this entire concern applies only to the
  T > 0 cells**, and the T = 0 corpora are unaffected.
- **Test B's generator is a model, not the system.** It reproduces the measured
  cluster sizes, ICC, signal-signal correlation and accept rate, and nothing else.
  Its own calibration bug is trap #43.
- **Safe to quote:** the paired cluster bootstrap is **calibrated** (6.4% false
  positives against a nominal 5% at n = 80, coverage 95-99% in subsampling); the
  n = 20 GSM8K effect was a **decoding draw, not a prompt-set property**, shown by
  re-collecting the identical prompts; **conclusions at n = 80 are stable under
  re-decoding** while point estimates move by about one interval half-width.
