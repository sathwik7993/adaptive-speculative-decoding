# The decoding draw: putting a number on the variance component the intervals never measured

**Status: RUN MADE. Five of six predictions confirmed, including the one flagged as most likely to fail. The one refuted is P1, and its failure IS the result: the decode draw moves alpha by more than the whole temperature effect this project measured.**
Section 1 was written and saved **before** any statistic had been computed on any of the eight corpora. 7 September 2026.
Everything from section 2 on is added afterwards and is not edited back into
agreement.

Design: `Qwen2.5-0.5B-Instruct` fp16 draft against `Qwen2.5-1.5B-Instruct` NF4
target - the `tier_l` pair, unchanged. **The same 80 GSM8K prompts** (digest
`55a1363cbf829750`), T = 0.7, k = 4, 48 new tokens. **Eight decode seeds**: seeds 0
and 1 already exist as `corpora/gsm8k-n80-t07` and `corpora/gsm8k-n80-decode1`; seeds
2-7 are new (`corpora/gsm8k-n80-nf4-d2` ... `-d7`), collected from a single model
load. The prompt set is held **fixed**, so the only thing that varies between the
eight corpora is the sampling randomness.

---

## 0. What this measures, and why the existing intervals cannot

`[OURS]` Every interval this project reports is a **cluster bootstrap over prompts**.
That answers one question: *if I had drawn a different set of 80 prompts, how much
would this number move?* At T = 0 it is the only question there is, because decoding
is deterministic and the corpus is a fixed function of the prompt set.

`[FACT]` At T > 0 it is not. Trap #44 records the observation that produced this run:
two decode seeds of the identical cell gave A5 estimates differing by +0.012 to
+0.021, while the prompt bootstrap's own standard error was 0.0127 - a movement of
the same order as the entire published uncertainty, arising from a source the
interval does not model at all. Two points cannot distinguish a variance component
from a coincidence, so trap #44 was recorded as a caution and not as a number.

`[OURS]` Eight seeds at a fixed prompt set isolate that component exactly. Holding
the prompts fixed removes prompt sampling entirely; the statistic is then a
deterministic function of the decode draw, so the **spread across seeds is the
decoding-draw variance and nothing else**. The two components can then be combined:

    SE_total = sqrt( SE_prompt^2 + SD_decode^2 )

which assumes the two sources are independent. That assumption is stated here as an
assumption, and section 6 says what would break it.

`[OURS]` This is worth doing even though no current claim depends on it, because the
failure mode it guards is the worst kind: an interval that is **narrow, calibrated,
and answering a different question than the reader thinks**. The coverage study
(`interval-coverage-2026-09-07.md`) already established that the prompt bootstrap is
calibrated *for prompt resampling* - 6.4% against a nominal 5%. A calibrated interval
around an incompletely specified quantity is more dangerous than a badly calibrated
one, because nothing in the output looks wrong.

---

## 1. Predictions, registered before any statistic was computed

`[OURS]` Reference values, all from the already-published seed-0 audit
(`tier_l_results/signal_audit_gsm8k_n80.json`): A5 (raw) = 0.2060 with prompt
SE = 0.0127; alpha = 0.7891 at seed 0 and 0.7884 at seed 1; per-token Spearman
prompt SEs 0.0119-0.0135.

| # | Prediction | Why |
|---|---|---|
| **P1** | **SD of alpha across the eight seeds is below 0.005.** | alpha is an average over ~3800 evaluated positions and the two known seeds differ by 0.0007. If this fails, something other than the decode draw is varying and the whole run is suspect. |
| **P2** | **SD_decode(A5) lands in [0.004, 0.015]**, i.e. between 0.3x and 1.2x the prompt SE of 0.0127, giving an inflation factor `sqrt(1 + r^2)` between **1.04 and 1.56**. | Two seeds differing by 0.012-0.021 implies an SD near `diff / sqrt(2)` = 0.008-0.015 if that gap was typical, and less if it was a lucky draw. The band is wide on purpose: the point of the run is that two points could not pin it. |
| **P3** | **No seed flips a published conclusion.** A5 > 0 at all eight; aggregation mean > extremal on all three signals at all eight; the side per-token difference stays negative (target weaker) at all eight. | If a headline sign is seed-dependent, the finding is an artefact of one decode draw and the project has a much larger problem than an interval width. |
| **P4** | **Base-rate normalisation does NOT materially reduce the across-seed spread of A5** - less than a 20% reduction in relative spread. | Deliberately the opposite of what trap #45 predicts for workload and quantisation changes, and it is a test of whether that trap was correctly scoped. `sqrt(p(1-p))` explains movement caused by alpha *moving*; P1 says alpha barely moves here. If normalising helped, the trap would be absorbing variance it has no mechanism for, and the compression audit's central claim would be weaker than it looks. |
| **P5** | **The decode-inflated A5 interval still excludes zero by more than 6 SE_total.** | A5 ~ 0.19 against a combined SE that P2 caps near 0.020. The project's headline result should not be within reach of this correction, and if it is, the correction is the finding. |
| **P6** | **Decode SD computed on random halves of the prompt set exceeds the full-set SD by a factor of 1.2 to 1.8** (sqrt(2) = 1.41 if the noise is prompt-local and averages down). | This is the check on P2's independence assumption. A ratio near 1.0 would mean the decode draw shifts every prompt together - a global per-seed effect - and the variance-addition model would then be describing the wrong structure. |

`[OURS]` P3 is the one that matters for the degree scope. P2 sets the number the
project will have to quote from now on. **P6 is the one most likely to fail**, since
it is the only prediction about the shape of the noise rather than its size, and
nothing measured so far constrains it.

---

## 2. Scoreboard

`[FACT]` Eight corpora, 80 GSM8K prompts each, digest `55a1363cbf829750` on all
eight, T = 0.7, k = 4, `tier_l` pair. Seeds 0-1 pre-existing, seeds 2-7 collected
7 September from one model load (414-586 s each; **not a benchmark**, traps #9/#12).
Instrument: `scripts/decode_variance.py`. Raw:
[`tier_l_results/decode_variance.json`](../../tier_l_results/decode_variance.json).

| # | Prediction | Outcome |
|---|---|---|
| **P1** | SD(alpha) across seeds below 0.005 | **REFUTED. 0.0084** [0.0055, 0.0170]. alpha ran 0.7839 to **0.8101**, a range of **0.0262**. The two seeds known beforehand differed by 0.0007 and were, by luck, the two closest of the eight. |
| **P2** | SD_decode(A5) in [0.004, 0.015]; inflation 1.04-1.56 | **CONFIRMED. 0.0087** [0.0057, 0.0177], ratio to the prompt SE **0.66**, inflation **1.20**. |
| **P3** | No seed flips a published conclusion | **CONFIRMED, 18 of 18.** Every quantity - A5, both leakage ratios, all six per-token rho, all six aggregation contrasts, all three side contrasts - keeps its sign across all eight draws. |
| **P4** | Base-rate normalisation does NOT help here (< 20% reduction) | **CONFIRMED, and more sharply than asked.** Normalising makes the relative spread **9% WORSE** (4.07% -> 4.45%), and corr(alpha, A5) across the eight draws is **+0.007** where the mechanism needs it negative. |
| **P5** | Inflated A5 clears zero by > 6 SE_total | **CONFIRMED. 13.5 sigma.** |
| **P6** | Half-set decode SD exceeds full-set by 1.2-1.8x | **CONFIRMED - the prediction flagged as most likely to fail.** Eight quantities, ratios **1.27 to 1.60, mean 1.37**, against sqrt(2) = 1.414. |

---

## 3. The size of the component that was never in the interval

`[FACT]` alpha, the same 80 prompts, re-decoded eight times:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| alpha | 0.7891 | 0.7884 | 0.7839 | 0.7869 | 0.7992 | **0.8101** | 0.7915 | 0.7918 |

`[FACT]` **SD 0.0084, so a single-draw alpha carries +/- 0.0164 of decode-only
uncertainty at 95%** - before any prompt-sampling uncertainty is added. `[OURS]` The
project has been quoting alpha to four decimal places. It is good to about two.

`[FACT]` Inflation factor `sqrt(1 + (SD_decode / SE_prompt)^2)` across the 17
quantities with a published bootstrap interval: **minimum 1.17, median 1.39, maximum
1.61**. `[OURS]` So the honest summary is that **every interval this project has
reported at T > 0 is too narrow, typically by about 40%**. Not by an order of
magnitude, and not negligibly.

`[FACT]` A5, the headline: values 0.1990 to 0.2231; mean **0.2135**; SE_prompt
0.0132; SD_decode 0.0087; **SE_total 0.0158**, giving a single-draw interval of
**[+0.1825, +0.2445]** where the published seed-0 figure was +0.2060 [+0.1808,
+0.2307].

`[OURS]` Two things are worth noticing about that comparison. The corrected interval
is wider, as expected - but the point estimate also **moved up by 0.0075**, because
seed 0 was a low draw. The published number was not the value plus noise in the
interval; **the published number was itself one draw**, and nothing in its output
said so.

---

## 4. What it changes, claim by claim

`[OURS]` The component is real but it is not large enough to overturn anything, and
saying so precisely matters more than either alarm or reassurance.

| claim | size | vs SD_decode = 0.0084 | verdict |
|---|---|---|---|
| Workload spread in alpha | 0.0826 | **9.9x** | untouched |
| Compression, NF4 -> INT8 | +0.0596 | ~7x | survives, weaker: see below |
| Temperature, T = 0 -> 0.7 | +0.005 | **0.6x** | already reported as indistinguishable, [-0.055, +0.065]; now known to be smaller than the noise in a single alpha |
| A5 | +0.2135 | ~25x | untouched, 13.5 sigma |
| Side, aggregation contrasts | 0.028-0.075 | 3-9x | all 18 signs stable across eight draws |

`[FACT]` **The compression finding is the one that pays.** Its alpha effect was
+0.0596 with a prompt-bootstrap SE of 0.0114 - **5.2 sigma**. Both arms carry decode
noise and their draws are effectively independent (the two targets diverge at the
first differing token even from the same seed), so
`SE_total = sqrt(0.0114^2 + 2 x 0.0084^2) = 0.0164`, and the interval widens from
[+0.0368, +0.0817] to **[+0.0274, +0.0918]** - **3.6 sigma**. `[OURS]` Still
comfortably a finding, still replicated at a second decode seed (+0.0510), but 3.6
sigma is a different sentence from 5.2 sigma and the audit should say the smaller one.

`[FACT]` **The temperature claim is unaffected, because it was already stated
honestly.** +0.005 [-0.055, +0.065] was reported as indistinguishable from zero; a
decode SD of 0.0084 sits well inside that. `[OURS]` This is the one place the
project's earlier caution paid a dividend it did not know it was buying: had that
+0.005 been reported as a measured effect with a narrow interval, this run would have
withdrawn it.

`[FACT]` **P4's result scopes trap #45 rather than extending it.** Base-rate scaling
predicts A5 should track `sqrt(p(1-p))`, and alpha does move across draws - the scale
factor ranges 0.3923 to 0.4116. But that predicts only about **1.6%** of relative
spread against **4.07%** observed, corr(alpha, A5) is **+0.007** where the mechanism
requires negative, and normalising makes the spread **9% worse**.

`[OURS]` The reading is not "trap #45 is wrong" - it is that the trap is about a
**population** base rate that genuinely differs between cells, and a decode draw
changes the **realised** rate without changing the distribution it came from. The
base-rate component is real here and simply too small to see against decode noise
four times its size. **Normalise across cells; do not normalise across draws.** Had
P4 come out the other way, the compression audit's central claim would have been
absorbing variance it has no mechanism for.

---

## 5. The shape of the noise, and the cheapest fix

`[FACT]` P6: decode SD measured on random halves of the prompt set, 200 splits, eight
quantities: ratios **1.27, 1.29, 1.31, 1.33, 1.34, 1.40, 1.47, 1.60**, mean **1.37**,
against sqrt(2) = **1.414** for noise that is prompt-local and averages down.

`[OURS]` This is the prediction section 1 called most likely to fail, and it did not.
It matters for two reasons. First, it licenses `SE_total = sqrt(SE_p^2 + SD_d^2)`:
the decode draw perturbs prompts roughly independently rather than shifting them
together, which is the structure variance addition assumes. Second, and more usefully,
**it says how to buy the uncertainty down.**

`[OURS]` Because decode SD scales as `1/sqrt(n_prompts)` just as the prompt SE does,
**doubling the prompt count halves both variance components, while doubling the seed
count halves only one - at the same GPU cost.** The reflex when a T > 0 result looks
noisy is to add another seed. That is the worse buy, and this run is what shows it.
Trap #46.

`[FACT]` For a number already collected, averaging is nearly free: the mean over m
draws has `SE = sqrt(SE_p^2 + SD_d^2 / m)`. Over these eight draws A5's SE falls from
0.0158 to **0.01354**, barely above the prompt SE alone - the prompt component does
**not** average down, because all eight corpora use the same 80 prompts.

`[OURS]` **So the figure the project should now quote for A5 on GSM8K at T = 0.7 is
+0.2135 [+0.1869, +0.2400]** - an eight-draw mean over 80 prompts. It is both more
honest and *narrower* than the corrected single-draw interval, which is the usual
reward for measuring a variance component instead of guessing at it.

---

## 6. What this run cannot support

`[OURS]`

- **One cell.** One pair, one workload, one temperature, one k, one quantisation.
  The inflation factor near 1.4 is measured for `tier_l` on GSM8K at T = 0.7 and is
  not established for Tier C, for other workloads, or at other temperatures. `[FACT]`
  It should be expected to *grow* as alpha rises, since the compression arm's higher
  alpha means fewer rejections per prompt and a noisier realised rate - untested.
- **Eight draws is eight.** `[FACT]` The 95% interval on SD_decode(alpha) itself is
  [0.0055, 0.0170] - a factor of three - and on A5's, [0.0057, 0.0177]. The
  *existence* and rough size of the component are established; its value to two
  significant figures is not.
- **The independence assumption is supported, not proved.** P6 shows the noise
  averages down like prompt-local noise. It does not rule out a small shared
  component, which would make `SE_total` a slight underestimate.
- **Nothing here is a timing measurement** (traps #9, #12). The 414-586 s per seed
  are collection wall-clock on a laptop GPU sharing the CPU with a test suite.
- **Safe to quote:** at T = 0.7 on this cell, **a single-draw alpha carries +/- 0.016
  of decode-only uncertainty**; **published prompt-bootstrap intervals are too narrow
  by a median factor of 1.39** (range 1.17-1.61); **no conclusion flips across eight
  draws, 18 of 18**; **A5 = +0.2135 [+0.1869, +0.2400]** as an eight-draw mean; and
  **more prompts dominates more seeds at equal cost**.
