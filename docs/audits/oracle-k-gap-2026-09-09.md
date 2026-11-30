# The oracle-k gap - G3, and whether the controller is worth building

**STATUS: RUN MADE - G3 PASSES, AND THE CEILING IS FIVE TIMES WHAT A LEGAL POLICY
REACHES.** Four of six predictions confirmed. The per-step oracle-k ceiling is **+18% to
+20%** over best-fixed-k at the measured cost ratio; a legal draft-side early-stop rule
reaches **+2.7% to +4.0%** on held-out prompts, about **one fifth** of it; and the
obvious signal - the previous step's acceptance count - reaches **approximately nothing**
despite a real correlation of +0.15 to +0.19.

Sections 0 and 1 were written and saved before the instrument existed and before any
corpus was replayed. Sections 2 onward were appended afterwards and never edit what is
above them.

---

## 0. What this measures, and what it does not

`[OURS]` G3 is the gate that decides whether the M7 controller is worth building. The
question it asks is not "does adaptive k help?" but the narrower and answerable one:
**how much is left on the table by the best CONSTANT k, if a chooser had hindsight?**
If a hindsight chooser gains almost nothing, no run-time controller can gain anything,
and the milestone dies before a line of it is written. That is the whole point of
measuring a ceiling first.

The replay, precisely. A corpus is collected at a fixed `k` (4, everywhere). Within one
step, `accept_vector` is a prefix of ones; let `n` be its sum. Replaying that step at a
candidate `kp <= k` emits `min(n, kp) + 1` tokens and costs `1 + c*kp` target-forward
units.

`[FACT]` **Truncation within a step is exact.** The accept decision at position j depends
only on the prefix up to j and never on k, so a k = 4 step carries, inside it, the true
answer for every kp <= 4.

`[OURS]` **Truncation across steps is not.** A different kp emits a different number of
tokens, so every later step sees a different context. This is a **within-step replay, not
a simulation**, and the gap it reports is therefore an estimate of the ceiling under the
trajectory that was actually collected - not under the trajectory an adaptive policy
would have produced. Nothing in this design fixes that; only re-collection under the
policy would, and that is a GPU cost this project has not paid.

Three further limits, stated before the numbers so they cannot be chosen afterwards:

- **The ceiling is the collected k.** Nothing here can say whether k = 6 beats k = 4. If
  the best fixed k turns out to be 4, the corpus is answering at its own boundary and the
  honest report is "at least 4", not "4".
- **One decode draw.** Trap #44: at T > 0 a corpus is one sample of the decoding
  randomness as well as one sample of prompts, and this replay uses a single draw. Every
  interval below is too narrow by the factor measured on 7 September, median 1.39.
- **The oracle is not the controller's ceiling.** It is told `n`. A controller is told
  draft-side signals whose per-token correlation with acceptance this project has already
  measured, and which are far from perfect. The gap below bounds the controller from
  above and does not predict it.

---

## 1. Registered predictions

`[OURS]` A geometric acceptance model with a per-token acceptance probability alpha
gives, for `k = 4` and `alpha = 0.79` (the measured Tier L GSM8K figure at T = 0.7),
`P(n = j) = alpha^j (1 - alpha)` for j < k and `P(n = k) = alpha^k`. The oracle picks
`kp = max(1, n)`, since emitting stops paying above n and each extra draft costs c. That
model is the source of the point values quoted below. It is a **prediction**, not a
result, and its assumptions are the thing P6 attacks.

| # | Prediction | Rationale |
|---|---|---|
| **P1** | The per-step oracle gap at `c = 0.20` is **at least +10%**, and lands in **[+15%, +25%]**. Geometric point value **+19.9%**. So **G3 does NOT kill the controller.** | The oracle avoids every wasted draft pass. At alpha = 0.79 roughly a fifth of steps accept nothing at all, and each of those pays 4 draft passes for one token under fixed k = 4. |
| **P2** | The gap **grows monotonically in c** across the whole sweep, 0.05 to 0.50. | The oracle's entire advantage is not paying for drafts that will be thrown away, and a thrown-away draft costs exactly c. At c = 0 the gap must be **zero by construction** - a free draft is never wasted - which is a check on the instrument as much as a prediction. |
| **P3** | `best_fixed_k = 4` for `c <= 0.25`, falling to **3** somewhere in `0.25 < c <= 0.40`. | Geometric arithmetic: at c = 0.30 the k = 3 arm overtakes k = 4. **Corollary, and the more useful half:** at small c the answer sits ON the collected ceiling, so the corpus cannot report a best fixed k, only a lower bound on one. |
| **P4** | The gap is **larger than the +2.2% category-level oracle** from the MT-Bench audit by roughly an **order of magnitude**. | Different oracles, not different amounts of headroom. The category oracle picks one k per workload category; this one picks per step with full knowledge of the outcome. `[OURS]` The consequence matters more than the number: **a large oracle gap is weak evidence for the controller**, because a hindsight oracle is nearly free to look good. If this project ever quotes the gap as if it were a forecast, this row is the retraction written in advance. |
| **P5** | The cluster-bootstrap interval on the gap **excludes zero, with P(gap > 0) = 100%**. | Structural, not statistical: every step with `n < k` contributes a strictly positive increment and no step contributes a negative one. `[OURS]` This is a prediction that **the interval is uninformative**, registered now so that a 100% figure is not later read as a strong result. The bootstrap here is worth running for the WIDTH, never for the sign. |
| **P6** | *(the one most likely to fail)* The observed gap **misses the geometric point value by more than 3 percentage points**, and misses it **upward**. | The geometric model assumes token acceptance is i.i.d. within a step. This project has already measured that it is not: extremal draft signals behave differently from mean ones, which is what within-step dependence looks like. Positive autocorrelation makes `n` more bimodal - nearer 0 or k, less often in between - and a more bimodal `n` is **easier** to exploit with hindsight, so the gap should exceed the i.i.d. value. If instead it lands within 3 points, the i.i.d. approximation is better than this project has been assuming, which is itself worth knowing. |

`[OURS]` P1 and P5 are the two that would be embarrassing to write down after the fact:
P1 because a gate is only a gate if its threshold precedes its measurement, and P5
because a 100% probability is the kind of number that gets quoted out of its context.

---

## 2. Scoreboard

`[FACT]` Two corpora, both k = 4, T = 0.7, `tier_l`, 80 prompts each:
`corpora/gsm8k-n80-t07` (1235 steps, alpha 0.7891) and `corpora/n80-t07` (1172 steps,
four workloads, alpha 0.8091). Instrument `scripts/oracle_k.py`, 10 tests. Raw:
[`tier_l_results/oracle_k_gsm8k_n80.json`](../../tier_l_results/oracle_k_gsm8k_n80.json),
[`tier_l_results/oracle_k_n80_t07.json`](../../tier_l_results/oracle_k_n80_t07.json).
Section 4's policy replays come from
[`tier_l_results/controller_replay/`](../../tier_l_results/controller_replay/) - script
and output archived together. `[OURS]` That script carries **no unit tests**; promoting
it to a `scripts/` instrument is owed work, and until then section 4's numbers are
reproducible but not gated.

| # | Outcome |
|---|---|
| **P1** | **CONFIRMED.** Gap at `c = 0.20`: **+18.48%** [+16.87, +20.13] on four workloads, **+20.42%** [+18.88, +21.85] on GSM8K. Both inside the registered [+15%, +25%]. **G3 does not kill the controller.** |
| **P2** | **REFUTED.** The gap is **not monotonic in c**. It rises to a peak at `c = 0.40` (+23.78% / +25.43%) and then **falls** at `c = 0.50` (+21.99% / +23.95%). |
| **P3** | **CONFIRMED, exactly as stated.** `best_fixed_k = 4` for `c <= 0.25`, **3** at `c = 0.30`, 2 from `c = 0.40`. The corollary binds: at the only `c` this project has measured (**0.201**, Tier C INT8) the answer sits **on the collected ceiling**, so the corpus reports `k >= 4`, not `k = 4`. |
| **P4** | **CONFIRMED.** +18.5% against the MT-Bench category oracle's +2.2% - a factor of **8.4**. |
| **P5** | **CONFIRMED.** `P(gap > 0) = 100%` at every c on both corpora, as predicted and as uninformative as predicted. |
| **P6** | **REFUTED.** At the registered `c = 0.20` the geometric value misses by **+0.45** points (GSM8K) and **+0.26** (four workloads) - the predicted direction, a fraction of the predicted 3-point size. The largest miss anywhere in the sweep is +2.7 points, still inside. |

### 2a. P2 was refutable at the desk, and its author did not check

`[OURS]` The geometric model that produced P1's point value **already predicts the
non-monotonicity**: run it at alpha = 0.7891 and it peaks at c = 0.30 and declines
after. So P2 was not refuted by data. It was refuted by arithmetic available before the
prediction was written, from the same three lines that generated the prediction next to
it.

`[FACT]` The mechanism is that **the comparator moves.** `best_fixed_k` falls from 4 to
3 to 2 as c rises, and a smaller fixed k is itself already avoiding much of the waste
the oracle exists to avoid. The oracle's lead widens while the baseline is stuck at 4,
and narrows once the baseline starts adapting on its own.

`[OURS]` The transferable form: **when the comparator is a "best" re-chosen in every
condition, it is a moving target, and a difference against it does not have the same
shape as the quantity underneath.** Recorded as trap #47.

---

## 3. The shape of n, and why the i.i.d. model survived

`[FACT]` Observed distribution of `n` against geometric at the matched alpha, GSM8K:

| n | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| observed | 0.2656 | 0.1547 | 0.0955 | 0.0745 | 0.4097 |
| geometric | 0.2109 | 0.1664 | 0.1313 | 0.1036 | 0.3877 |

`[FACT]` **More bimodal than geometric** - excess at both ends, a depleted middle. That
is the positive within-step dependence P6's rationale argued for, and it is plainly
there.

`[FACT]` Conditional acceptance by position, given the position was evaluated:

| position | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| GSM8K | 0.7344 | 0.7894 | 0.8352 | 0.8462 |
| four workloads | 0.7790 | 0.8072 | 0.8399 | 0.8320 |

`[OURS]` Acceptance **rises** with position. This is **survivorship, not a positional
effect**: a step that reached position 3 is a step whose first three tokens were all
accepted, which selects for easy contexts. The right reading is that **steps differ in
difficulty**, which is the premise the whole controller rests on. It is not itself
exploitable, because k is chosen before any verification happens.

`[OURS]` So why did P6 fail? Bimodality helps the oracle at the `n = 0` end and does
nothing at the `n = k` end, where oracle and fixed-k behave identically. The two
deviations very nearly cancel in the ratio - which is why a model this project can now
see is **wrong about the distribution** is still **right about the gap to half a point**.
A model can be wrong in its mechanism and right in its output, and the gap alone would
never have revealed the bimodality.

---

## 4. What a LEGAL policy actually gets - the number that matters

`[OURS]` P4 warned that a hindsight gap is weak evidence for a controller. This section
is that warning cashed out, and it is the reason this audit exists at all.

### 4a. The obvious signal, and its failure

`[FACT]` Difficulty does persist across steps: `corr(n_t, n_previous)` within a prompt is
**+0.1503** (GSM8K) and **+0.1928** (four workloads).

`[FACT]` And the **best possible** map from the previous step's `n` to this step's k -
fitted in-sample by exhaustive search over all 1024 assignments - captures **0%, 0% and
3%** of the ceiling at c = 0.10, 0.20, 0.30 on GSM8K (**-0%, 4%, 9%** on four
workloads). Held out on unseen prompts, 200 half-splits: **-0.26% to +1.8%**. At
c = 0.20 the fitted map is essentially *"always draft 4"*.

`[OURS]` **A real correlation bought nothing.** The naive form of the policy - set
`k = n_previous` - is worse still, losing 5% to 12% against the constant it replaces,
because a predictor with rho = 0.15 used as a point estimate is far more variable than
the decision warrants. **Correlation is not a controller.**

### 4b. The rule that does work, and it is legal

`[FACT]` A draft-side **early-stop rule** - keep drafting while the just-proposed
token's own signal passes a threshold, stop otherwise - is exactly replayable from these
corpora, because drafting fewer tokens yields precisely the prefix the k = 4 run
recorded. Threshold chosen on half the prompts, scored on the other half, 200 splits:

| c | ceiling | `draft_confidence` | `draft_margin` | `draft_entropy` |
|---|---|---|---|---|
| 0.10 | +12.24% | +0.35% (3%) | -0.34% | +0.52% (4%) |
| **0.20** | **+20.42%** | **+4.03% (20%)** | **+4.17% (20%)** | **+3.95% (19%)** |
| 0.30 | +25.03% | +8.31% (33%) | +8.26% (33%) | +7.96% (32%) |

GSM8K; bracketed percentages are the share of the ceiling captured. Four workloads is
the same picture one notch lower: **+2.67% (14%)** at c = 0.20, **+6.72% (29%)** at 0.30.

`[FACT]` **Held-out tracks in-sample to within half a point** everywhere - one threshold
fitted on ~600 steps does not overfit. `[OURS]` The held-out mean itself moves by up to
**0.15 points** when only the split RNG's draw order changes, which is the resolution
these figures actually have and another reason section 6 refuses to quote them as
intervals.

`[FACT]` **Confidence, margin and entropy are interchangeable here**: 20% / 20% / 19%.

`[OURS]` Three things follow. First, **the controller is worth building**: at the
measured `c = 0.201` a legal, one-parameter, model-free rule gains about **+4% in
improvement factor on held-out prompts** - not nothing, and not the 20% ceiling either.
Second, **the gain rises steeply with c** - roughly zero at 0.10, a third of the ceiling
at 0.30 - so **how much adaptive k is worth is mostly a property of the model pair, not
of the controller**. Third, the choice of signal, which this project has spent much of
its measurement budget on, **does not change this decision**: the three land within 0.3
points of each other.

`[OURS]` That last point deserves to sting. `A5` exists to establish that draft-side
signals carry real predictive content, and it does. But the *ranking* among them, which
several audits have chased, has **no consequence for the only decision the controller
makes**.

---

## 5. The answer to G3

`[OURS]` G3 passes, and the honest verdict is three numbers, not one:

- **Ceiling** (per-step hindsight, knows `n`): **+18% to +20%** at c = 0.20.
- **Reached** by the best legal rule found here, held out: **+2.7% to +4.0%**.
- **Reached** by the obvious signal (the previous step's `n`): **approximately zero**.

`[FACT]` The controller captures about **one fifth** of what hindsight could, at the
measured cost ratio.

`[OURS]` **Quote the middle number.** The ceiling is what the corpus can bound; the
controller is what the project can ship; and the distance between them is an honest
measure of how much draft-side information is missing - which is, restated from the
other direction, the same quantity `A5` reports.

---

## 6. What this run cannot support

`[OURS]`

- **No interval on the controller gain.** Section 4b reports a mean over 200 half-splits
  and its spread across splits. That is **not** a cluster bootstrap over prompts and is
  not comparable to the intervals elsewhere in this repo. **The +4.0% has no published
  uncertainty and must not be quoted as though it did**, and it moves by 0.15 points on
  the split RNG alone. What would settle it: a paired
  cluster bootstrap over the 80 prompts with the threshold refitted inside each
  resample, which `scripts/oracle_k.py` does not yet do.
- **One decode draw** (trap #44). Every interval in section 2 is too narrow by the
  factor measured on 7 September, median 1.39, and every point estimate is one draw.
- **The k = 4 ceiling binds** at every c below 0.30. Nothing here says whether k = 6 or 8
  would beat k = 4, and P3's corollary makes the reported best fixed k a **lower bound**.
- **Within-step replay, not simulation.** A different k changes the trajectory of every
  later step. Both the ceiling and the controller gain are estimated under the collected
  trajectory; only re-collection under the policy settles it, and that is GPU time.
- **`c` is a parameter here, and the one measured value (0.201) is Tier C, INT8, on a
  different pair** from the `tier_l` pair these corpora were collected on. The c = 0.20
  column is the most relevant available, not a matched one.
- **Safe to quote:** at k = 4, T = 0.7, c = 0.20, the per-step oracle-k ceiling is **+18%
  to +20%** over best-fixed-k; a legal draft-side early-stop rule reaches about **one
  fifth of it** on held-out prompts; **confidence, margin and entropy are
  interchangeable** for that rule; and **the value of adaptive k rises steeply with the
  cost ratio**, from roughly nothing at c = 0.10 to a third of the ceiling at c = 0.30.
