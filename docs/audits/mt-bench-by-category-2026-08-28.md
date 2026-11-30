# MT-Bench by category — does roleplay pay at all?

**Status: CLOSED. Roleplay is NOT a net loss — this project's most eye-catching lead is refuted
by its own data. It does fail NFR-3 absolutely. And a larger finding fell out: a measured
ORACLE ceiling of +2.2% on any category-level adaptive-k policy.**
Measured 28 August 2026, Kaggle `major-project-runs` **version 16**.
Raw data: [`m2_results/tier_c/20260828T163000Z-v16/`](../../m2_results/tier_c/20260828T163000Z-v16/).

Section 2 is the prediction, recorded **before** the numbers existed and **not edited
afterwards**. Five of six held; §3a scores the one that did not.

Reproduce every number below with no GPU:

```
python scripts/measure_alpha.py --reanalyse m2_results/tier_c/20260828T163000Z-v16/alpha_mt_bench_by_category.json
```

---

## 1. What was run, and why this shape

`[FACT]` **All 80 MT-Bench first-turn prompts** — the whole benchmark — grouped **by category**
(8 categories × 10 prompts), k ∈ {2, 3, 4, 6}, 40 new tokens, greedy, headline pair
(Qwen2.5-0.5B fp16 draft → Qwen2.5-7B INT8 target), T4, `c` = 0.201.

Three design choices, each answering a specific defect in the v14 reading:

1. **All 80, not a larger sample.** `[OURS]` MT-Bench is only 80 prompts, so taking all of them
   **removes the sampling step** rather than making it bigger. There is no seed left to matter and
   no draw left to be unlucky. It also makes v14's 24 prompts a **strict subset**, so this run must
   reproduce them per-prompt — a fourth cross-session reproduction check, free.
2. **Grouped by category, not by benchmark.** `[FACT]` MT-Bench is eight categories; v14 measured
   its cells from 1 to 6 prompts each, incidentally. Here every cell is 10 prompts and is a unit of
   analysis with its own interval.
3. **Each category at its OWN best-fixed-k**, and k=3 included purely to bracket the peak.
   `[OURS]` §4a of [`workloads-nfr3-2026-08-28.md`](workloads-nfr3-2026-08-28.md) is the reason:
   roleplay read 0.92 at the pooled k=4 and **1.016** at its own k=2. A sweep whose best value sits
   at its own endpoint has shown a boundary, not a peak.

`[FACT]` Two thresholds are reported, because they are different questions. **1.5** is NFR-3: is
the speedup worth the requirement. **1.0** is parity: is speculating faster than not speculating.
A cell below 1.5 misses a target; a cell below 1.0 makes the system **slower**, and only the second
says the technique should not be used there.

---

## 2. The prediction, recorded before the run returned

`[OURS]` Written now, unedited afterwards, because this project's complaint about the literature is
that predictions get quietly reconciled with results — and because the last prediction it wrote
down (that the plan/06 corpus would *lower* the pooled figure) was **wrong**, which is the most
useful thing in the previous audit. A prediction is only worth recording if it can embarrass us.

| # | prediction | how it can be wrong |
|---|---|---|
| P1 | **Roleplay clears parity**: IF between **1.0 and 1.3** at its own best k, with P(IF > 1.0) **above 90%** | an interval straddling 1.0, or a point estimate below it |
| P2 | **Roleplay fails NFR-3 decisively**: P(IF > 1.5) **below 20%** | roleplay reaching the gate at n=10 |
| P3 | **No category has its whole interval below 1.0.** Nowhere in this benchmark is speculation an established net loss | any cell with `hi < 1.0` |
| P4 | **Roleplay's own best k is 2**, and the low-IF categories peak at lower k than the high-IF ones | roleplay peaking at 4 or 6 |
| P5 | **The 3-prompt estimate was pessimistic**: roleplay at n=10 lands **above** 1.016 | landing below it |
| P6 | **v14's 24 MT-Bench prompts reproduce per-prompt**, identical step sequences | any divergence — which would be a far bigger finding than roleplay |

`[OURS]` The reasoning behind P1 and P5, so it can be judged separately from the outcome: 1.016
came from **three** prompts with an interval of [0.79, 1.34], and MT-Bench pooled is 1.398. A cell
selected *because* it was the minimum of eight noisy cells is the textbook setup for regression to
the mean, so the honest expectation is that roleplay rises. **If it does, the interesting finding
is not roleplay — it is that this project nearly published a net-loss claim built on a selected
minimum.** P3 is the prediction that would most change the project's conclusions if wrong.

`[OURS]` P6 is not a formality. It is the only prediction here whose failure would invalidate the
other five, and it costs nothing to check because the subset relationship was designed in.

---

## 3. Result

### 3.1 Roleplay pays. It just does not pay 1.5x.

`[FACT]` All ten roleplay prompts, at roleplay's own best-fixed-k = **2**:

| | value |
|---|---|
| E[L] | **1.88** |
| **IF** | **1.162** |
| 95% CI | **1.027 – 1.294** |
| **P(IF > 1.0)** | **99.3%** |
| **P(IF > 1.5)** | **0.0%** |

`[OURS]` **The "speculative decoding may be a net loss on roleplay" lead is dead, and this
project killed it.** The whole interval sits above parity. What replaces it is narrower and still
worth having: **roleplay fails the 1.5x gate absolutely** — not marginally, not undecided, but
with zero bootstrap mass above the threshold — while still being worth doing.

`[FACT]` **At k = 6 roleplay *is* below parity: 0.88.** `[OURS]` So "roleplay is a net loss" is a
true statement about roleplay at k = 6 and a false one about roleplay. That is §4a of the
workloads audit made concrete rather than argued: **the k is part of the claim**, and a category
read at a k chosen by other workloads can be reported as harmful when it is not.

### 3.2 The whole benchmark, and the whole spread

`[FACT]` Every category, 10 prompts each, at its own best-fixed-k:

| category | best k | E[L] | IF | 95% CI | P(IF>1.5) | P(IF>1.0) |
|---|---|---|---|---|---|---|
| **roleplay** | **2** | 1.88 | **1.162** | 1.027 – 1.294 | **0.0%** | 99.3% |
| writing | 4 | 2.71 | 1.352 | 1.194 – 1.548 | 6.8% | 100% |
| reasoning | 3 | 2.56 | 1.417 | 1.314 – 1.547 | 8.9% | 100% |
| stem | 3 | 2.65 | 1.462 | 1.347 – 1.601 | 29.6% | 100% |
| humanities | 3 | 2.66 | 1.472 | 1.352 – 1.603 | 34.0% | 100% |
| coding | 4 | 3.09 | 1.542 | 1.398 – 1.705 | 70.1% | 100% |
| **extraction** | 3 | 2.98 | **1.646** | 1.511 – 1.777 | 98.3% | 100% |
| **math** | **6** | 5.69 | **2.254** | 1.948 – 2.559 | **100%** | 100% |

`[FACT]` **Two of eight clear the gate decisively** (math, extraction). Coding's point estimate
clears it at 1.542 with P = 70.1%, which is not a pass. **All eight clear parity.**

`[FACT]` **Pooled over all 80 prompts: IF = 1.458**, 95% CI **[1.378, 1.546]**,
P(IF > 1.5) = **16.8%** — and best-fixed-k is **k = 3 and k = 4 tied to four decimals** (1.4576
vs 1.4577). **alpha = 0.733**, stable across k to 0.5% (0.7320 / 0.7329 / 0.7358 / 0.7338).

`[OURS]` **MT-Bench's NFR-3 failure survives quadrupling its sample.** v14 measured 1.398 on 24
prompts; the full benchmark gives 1.458 with an interval less than half as wide. It moved towards
the gate and did not reach it. Three explanations have now been eliminated in turn — the prompt
format (v15), the sample size (here), and the choice of k (§3.1) — so the reasonable reading is
that **MT-Bench is genuinely harder for this pair**, not that we measured it badly.

### 3.3 The finding that outgrew the question: a ceiling on adaptive k

`[FACT]` Each category's best k differs — **2, 3, 3, 3, 3, 4, 4, 6** — *inside one benchmark*.
That is the setup for adaptive k, and this run can price it. Every category contributes the same
40 tokens x 10 prompts, so the pooled speedup is the harmonic mean of the per-category factors:

| policy | pooled IF |
|---|---|
| fixed k = 2 | 1.393 |
| fixed k = 3 | 1.458 |
| **fixed k = 4 (best fixed)** | **1.458** |
| fixed k = 6 | 1.277 |
| **ORACLE: each category at its own best k** | **1.490** |

`[FACT]` **The oracle beats the best fixed k by +0.032 — 2.2%.**

`[FACT]` A bookkeeping note so the tables can be reconciled: these figures pool by **token
budget** (equal per category), while §3.2's 1.4577 pools by **step**. They differ in the
fourth decimal (1.4583 vs 1.4577) because categories that accept more finish their 40 tokens
in fewer steps. `[OURS]` Stated rather than smoothed: the comparison above is internally
consistent — every row uses the same weighting — and the difference is far below the effect.

`[OURS]` This is an **upper bound, and deliberately a generous one**: the oracle picks each
category's k *after* seeing that category's results, on the same data, with perfect knowledge of
which category a prompt belongs to. No real controller gets any of that. **So no category-level
adaptive-k policy can beat the best fixed k by more than about 2% on this benchmark, and a real
one would get less.**

`[OURS]` **This agrees with two results this project already had, and that is why it matters.**
E0.1 decomposed acceptance-signal variance as **10.3% between-cell / 89.7% within-cell**; a
category-level policy can only exploit the between-cell part, and here that part is worth
**2.2%**. E0.2 measured SpecKV's adaptive controller at **-2.6% to +1.4%** in wall-clock. Those
were two separate findings; they now have a common explanation and a measured ceiling.
**Three independent routes to the same conclusion is a result, not a coincidence.**

`[OURS]` **What this does NOT say**, and the distinction is the whole project: it bounds
adaptivity at the granularity of a *workload category*, chosen once. It says nothing about
**per-step** adaptivity, which is what SpecKV does and what H1a / C1 are about — and E0.1's 89.7%
within-cell variance is precisely the headroom this bound does not cover. **The honest statement
is that the cheap kind of adaptivity is worth ~2% and the expensive kind is still open**, which is
a sharper version of the project's own research question rather than an answer to it.

---

## 3a. Scoring the predictions — five right, one wrong

| # | prediction | outcome | |
|---|---|---|---|
| P1 | roleplay IF 1.0–1.3, P(IF>1.0) > 90% | **1.162, 99.3%** | correct |
| P2 | roleplay P(IF>1.5) < 20% | **0.0%** | correct |
| P3 | no category with its whole interval below 1.0 | lowest bound is roleplay's **1.027** | correct |
| P4a | roleplay's own best k is 2 | **2** | correct |
| **P4b** | **low-IF categories peak at lower k than high-IF ones** | **false in the middle** | **WRONG** |
| P5 | roleplay lands above the 3-prompt 1.016 | **1.162** | correct |
| P6 | v14's 24 prompts reproduce per-prompt | **identical at k = 2, 4, 6** | correct |

`[FACT]` **P4b is wrong.** The extremes order — roleplay is lowest and peaks at k=2, math is
highest and peaks at k=6 — but the middle does not: **writing** has the second-*lowest* IF and
peaks at **k=4**, while **extraction** has the second-*highest* and peaks at **k=3**.

`[OURS]` Why it failed is more useful than that it did. Optimal k is set by the *shape* of the
acceptance distribution, not by its mean: a category that usually accepts a little and
occasionally accepts a lot rewards a deeper k than one with the same mean and less spread. IF and
best-k are therefore both functions of acceptance without being functions of each other, and the
prediction quietly assumed a monotone relationship that nothing implies. **This matters beyond
bookkeeping: best-k cannot be inferred from a workload's measured speedup**, so a controller
cannot shortcut to it from E[L] alone — a small point in favour of the project's own thesis,
arrived at by being wrong.

`[OURS]` P5 deserves a note. Roleplay rose from 1.016 to 1.162 exactly as predicted, and the
reason was predicted too: **it was a selected minimum**, the smallest of eight noisy cells, so
regression to the mean was the default expectation. **The interesting finding is not roleplay — it
is that this project came within one run of publishing a net-loss claim built on a selected
minimum of three prompts.** The instrument that would have caught it — per-category sampling,
own-k verdicts, an interval on each — did not exist until this run needed it.

---

## 3b. The reproduction check

`[FACT]` v14's 24 MT-Bench prompts are a **strict subset** of these 80 and reproduce **exactly** —
identical integer step sequences per prompt, at every shared k:

| k | prompts paired | v14 E[L] | v16 E[L] | identical sequences |
|---|---|---|---|---|
| 2 | 24 | 2.2200 | 2.2200 | **yes** |
| 4 | 24 | 2.8017 | 2.8017 | **yes** |
| 6 | 24 | 3.0736 | 3.0736 | **yes** |

`[OURS]` The **fourth** exact cross-session reproduction on Tier C, and the first in which the
prompt *set* changed — 24 prompts became 80 — and the shared subset still reproduced token for
token. That is a stronger check than the previous three, which re-ran an identical set: it shows
the loader's index contract holds under resampling, not merely that a deterministic run is
deterministic. `[FACT]` Checked mechanically by `compare_conditions.py --match-on source-index`,
which reports per-prompt identity rather than an aggregate delta; the previous three were checked
by hand.

`[FACT]` **The pairing tool refused the first, wrong, attempt.** Pairing v14 against v16 on the
source index alone raised `duplicate prompt key 1`, because v14 spans four workloads and row 1
exists in each. `[OURS]` The guard was written for that case and fired on its author within
minutes of being added. Restricting v14 to MT-Bench is what the check *means*; the tool made the
sloppy version impossible rather than silently pairing GSM8K row 1 against MT-Bench row 1.

---

## 4. Limits, stated in advance and unedited after

`[OURS]`

- **10 prompts per category.** Enough to separate a cell at 1.0 from one at 1.5; not enough for
  fine distinctions between adjacent cells.
- **k = 1 is not evaluated, and for the weakest cells it might be optimal.** `b(k)` is measured at
  k = 2, 4 and 8 only, so `b(1)` would be *held* at `b(2)` — an invented denominator for exactly
  the cells whose verdict is closest to the line. Stated rather than measured badly. **If roleplay
  peaks at the k=2 endpoint, its true optimum may be lower and its IF higher than reported here**,
  which is a bias against the project's own convenience and is left in.
- **Single turn.** MT-Bench is multi-turn; only the first turn is used, as everywhere else here.
- **One pair, one quantisation, one device.** Nothing here is a claim about roleplay in general —
  only about roleplay on the pair NFR-3 is written about.

---

## 5. Safe to quote

- **Roleplay is not a net loss: IF = 1.162 at its own best-fixed-k = 2, 95% CI [1.027, 1.294],
  P(IF > 1.0) = 99.3%** — on all ten of MT-Bench's roleplay prompts.
- **Roleplay fails NFR-3 absolutely: P(IF > 1.5) = 0.0%.** Both clauses travel together.
- **MT-Bench, whole benchmark, 80 prompts: IF = 1.458 at best-fixed-k, CI [1.378, 1.546],
  P(IF > 1.5) = 16.8%.** Still fails, on four times the sample, with the interval halved.
- **Only 2 of 8 categories clear the 1.5x gate decisively** (math 2.254, extraction 1.646);
  **all 8 clear parity.**
- **An oracle that picks each category's best k gains 2.2% over the best fixed k** (1.490 vs
  1.458) — an upper bound on category-level adaptive k, consistent with E0.1's 10.3% between-cell
  variance and with E0.2's measured -2.6% to +1.4%.
- **alpha = 0.733 on MT-Bench**, against 0.818 on the four-workload corpus.
- **Fourth exact cross-session reproduction**, and the first across a changed prompt set.

Not safe to quote: the oracle figure as a bound on **per-step** adaptivity (it bounds
category-level choice only, and E0.1's 89.7% within-cell variance is exactly what it does not
cover); "roleplay is a net loss" (refuted here); any single category's number without its k;
or MT-Bench's 1.458 as passing.
