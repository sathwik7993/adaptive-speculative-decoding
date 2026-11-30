# The T = 0.7 cell

**Status: RUN MADE. Three of the five registered predictions were REFUTED.**
7 September 2026. Section 1 was written and saved **before** the corpus was collected;
everything from section 2 on was added afterwards and has not been edited back into
agreement with the outcome.

Cells: `corpora/cell-t00` (`1dd6514e15077e8a`) and `corpora/cell-t07`
(`38e466e0b43f2b9e`), provenance tracked at
[`tier_l_results/cell-t00/`](../../tier_l_results/cell-t00/) and
[`tier_l_results/cell-t07/`](../../tier_l_results/cell-t07/).
`[FACT]` Both carry **prompt digest `058d05aa7db563aa`** - the same 8 GSM8K prompts,
same seed, same k=4, same 48-token budget. **Temperature is the only variable**, and
that is checked by a hash rather than asserted.

---

## 1. What was predicted, before the run

`[OURS]` The T = 0 pilot found that nothing in the E5 grid separates
([`e5-pilot-grid-2026-09-07.md`](e5-pilot-grid-2026-09-07.md)), which leaves temperature as
one of four surviving candidate explanations for the literature's disagreement. A cell that
can only be interpreted after it is seen is worth much less than one whose predictions were
written down, so:

| # | Prediction | Why |
|---|---|---|
| **P1** | **α falls**, from 0.8145 to somewhere in **0.60 – 0.78** | At greedy, acceptance is exactly argmax agreement. At T > 0 both sides sample, so acceptance is `E[min(1, p/q)]` — strictly below 1 wherever the two distributions differ, even for a *perfect* draft. The drop is arithmetic, not a quality change. |
| **P2** | **Every signal–acceptance correlation weakens** | At T = 0 the label is a deterministic function of the two distributions. At T > 0 it carries an irreducible coin flip, which is noise in the label and attenuates every correlation. |
| **P3** | **The SAMPLING ratio outpredicts the RAW ratio** | The acceptance test thresholds `p_scaled/q_scaled`. The raw ratio is a different quantity, related by a per-step constant, so pooling across steps should cost it accuracy. |
| **P4** | **The A5 gap shrinks in size but becomes meaningful** | At T = 0 the +0.126 gap is measured against a near-deterministic label; at T > 0 it prices a genuine prediction problem. |
| **P5** | **Entropy side stays inert, and aggregation stays inert** | Nothing about temperature obviously breaks the T = 0 finding. If either factor *does* wake up at T = 0.7, that is the most interesting outcome available here — it would mean the design's free factors are temperature-dependent, and the literature dispute becomes reconcilable after all. |

`[OURS]` **P5 is the one worth watching.** P1–P4 are close to arithmetic; P5 is the
project's actual question, and it is the one prediction whose failure would be good news.

---

## 2. Scoreboard

| # | Prediction | Outcome |
|---|---|---|
| **P1** | α falls to 0.60 – 0.78 | **REFUTED.** 0.8145 → **0.8198**. Paired over prompts: **[−0.0551, +0.0648]**, P(rise) = 58%. Indistinguishable. |
| **P2** | Every correlation weakens | **CONFIRMED, with structure I did not predict.** 15 of 18 cells weaker — but **all 9 draft-side** cells weakened (−0.044 to −0.169) while the target side is mixed (3 of 9 *strengthened*). |
| **P3** | The sampling ratio outpredicts the raw ratio | **REFUTED.** +0.6435 against +0.6419 — a difference of **0.0016**. |
| **P4** | The A5 gap shrinks | **REFUTED, direction inverted.** +0.1262 → **+0.1726**. It grew. |
| **P5** | Side and aggregation stay inert | **PARTIALLY HELD, and this is the interesting one.** Per-token side effect stays at zero. At **step level** all six side effects turn positive at T = 0.7 (+0.082 to +0.148), favouring the target — a pattern absent at T = 0. No interval excludes zero. |

`[OURS]` **Three of five refuted.** Writing the predictions down first is the only reason
that sentence can be made at all; every one of P1, P3 and P4 would have been easy to
rationalise after the fact, and P4's inversion is the most useful result on the page.

---

## 3. α does not fall with temperature (P1)

`[FACT]` α = **0.8145** at T = 0 and **0.8198** at T = 0.7, on the same prompts. Paired
cluster bootstrap over the 8 prompts: **[−0.0551, +0.0648]**, P(α rises) = 58%. Per prompt
the change runs from −0.128 to +0.125, five up and three down.

`[OURS]` **My reasoning was wrong in a specific way worth recording.** I argued that
acceptance is `E[min(1, p/q)]`, which is below 1 whenever the distributions differ *even
for a perfect draft* — true, and irrelevant here. That argument prices the loss against a
**perfect** draft, where T = 0 gives α = 1. This pair is mismatched: at greedy, α is
already only 0.81, because acceptance requires **exact argmax agreement**, an
all-or-nothing test. Raising the temperature *softens* that test — a non-modal token the
target also considers likely is now accepted with probability `min(1, p/q)`. Two effects
run in opposite directions and, on this pair, they cancel.

`[FACT]` **Consequence:** the *speed* of speculation is unchanged by temperature here.
113 steps at T = 0.7 against 117 at T = 0 for the same 384 tokens.

`[OURS]` The common intuition that acceptance falls with temperature does **not** hold for
this pair. One pair, one temperature, 8 prompts — but the prediction was specific and it
failed by a wide margin.

---

## 4. The draft side degrades and the target side does not (P2)

`[FACT]` |ρ| change from T = 0 to T = 0.7, Spearman:

| side | per-token | step-mean | step-extremal |
|---|---|---|---|
| **draft** entropy | −0.057 | −0.100 | **−0.169** |
| **draft** confidence | −0.049 | −0.067 | **−0.149** |
| **draft** margin | −0.044 | −0.054 | **−0.117** |
| target entropy | −0.066 | −0.013 | −0.068 |
| target confidence | −0.056 | **+0.045** | −0.012 |
| target margin | −0.050 | **+0.060** | **+0.040** |

`[FACT]` **All nine draft-side cells weakened. Three of nine target-side cells
strengthened.** The largest losses are draft-side *extremal* aggregation.

`[OURS]` This is the session's most consequential reading, and it was not predicted. The
signals a controller may legally use lose predictive power at temperature; the signals it
may not use hold theirs. **Temperature is neutral for acceptance (§3) and not neutral for
the controller.** A draft-side controller therefore has less to work with exactly where
sampling — the setting real deployments use — lives.

---

## 5. A5, priced properly at last (P4, P3)

`[FACT]` Leakage reference against the best draft-time signal, per token, paired cluster
bootstrap over prompts:

| cell | leakage ρ | best draft-time ρ | **A5 gap** | 95% CI | P(gap > 0) |
|---|---|---|---|---|---|
| T = 0.0, raw ratio | +0.6439 | +0.5178 (confidence) | **+0.1262** | [+0.0503, +0.1947] | 100.0% |
| **T = 0.7, raw ratio** | +0.6419 | +0.4693 (confidence) | **+0.1726** | [+0.1064, +0.2352] | 100.0% |
| **T = 0.7, sampling ratio** | +0.6435 | +0.4693 (confidence) | **+0.1742** | [+0.1130, +0.2320] | 100.0% |

`[FACT]` **The gap grew by 37%**, and it grew for the reason §4 gives: the leakage
reference barely moved (0.6439 → 0.6419) while the best draft-time signal fell by 0.049.

`[OURS]` **This is the number A5 exists to produce, and T = 0.7 is the cell entitled to
report it.** At T = 0 the same corpus contains a column with Spearman **exactly +1.0000**
against acceptance — the *sampling* ratio, which at greedy is one-hot over one-hot and is
therefore the label itself. That degeneracy is now printed by `scripts/audit_signals.py`
rather than left to be rediscovered.

`[FACT]` **P3 refuted:** the sampling ratio and the raw ratio are interchangeable at
T = 0.7 (+0.6435 vs +0.6419). `[OURS]` Within a step the two are related by a monotone
transform and a per-step constant; the constants evidently vary too little across steps to
matter. Logging both was still right — that conclusion is a **measurement**, and the
alternative was a judgement call made after seeing one number.

---

## 6. The first hint that entropy side is not inert (P5)

`[FACT]` Paired over prompts, `|ρ_target| − |ρ_draft|` at each cell:

| aggregation | T = 0.0 | T = 0.7 |
|---|---|---|
| per-token | +0.003, +0.006, +0.011 | −0.006, −0.001, +0.005 |
| step-mean | +0.010, +0.019, +0.034 | **+0.097, +0.131, +0.148** |
| step-extremal | −0.019, −0.054, −0.053 | **+0.082, +0.083, +0.104** |

`[FACT]` At T = 0 the step-level differences scatter around zero, three positive and three
negative. At T = 0.7 **all six are positive**, and the largest (margin, step-mean, +0.1480)
has a 95% interval of **[−0.0057, +0.2532]** — which still includes zero, by a hair.

`[OURS]` **Not significant, and not nothing.** The T = 0 pilot concluded that entropy side
is inert; that conclusion now has a boundary on it — *inert at greedy, and possibly not at
temperature, in step-level aggregation only*. The per-token cells stay flat at both
temperatures, which makes the pattern more credible than a uniform drift would be.

`[OURS]` This is the sharpest follow-up the project has: **eight prompts cannot settle it,
and the question is now precise enough to be settled** — does the target-side advantage at
step-level aggregation survive at n = 80 prompts and T = 0.7? If yes, entropy side is a
temperature-dependent factor, and the literature's opposing signs become reconcilable after
all. If no, side is inert everywhere and the design should stop paying for it.

---

## 7. What this cell cannot support

`[OURS]`

- **8 prompts, one workload, one pair, one non-zero temperature.** Every interval here is
  as wide as 8 clusters allow.
- **α's stability is a claim about THIS pair.** A pair whose draft is a better match would
  start from a higher greedy α and have more to lose.
- **No timing.** T > 0 collection took 119.9 s against 117.3 s, but these ran back to back
  on a laptop GPU alongside other work; traps #9 and #12 forbid reading either as a
  benchmark. `[OURS]` What *is* safe to say is that T > 0 adds a per-token `rng.choice`
  over a 152k vocabulary on the host — a real cost when planning the Tier C run, and one
  that did not exist in any greedy measurement.
- **Safe to quote:** α is unchanged (P1 refuted); the draft side degrades while the target
  side does not; **A5 = +0.1726 [+0.1064, +0.2352] at T = 0.7**; and the sampling ratio is
  exactly the label at T = 0.
