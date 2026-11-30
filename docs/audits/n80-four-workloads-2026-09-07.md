# n = 80, four workloads, T = 0.7 — does the step-level target-side advantage survive?

**Status: RUN MADE. P1 refuted as stated; the effect is real on GSM8K and absent on three other workloads. AGGREGATION, predicted inert by the pilot, separates 6 of 6.** 7 September 2026.
Section 1 was written and saved **before** collection started. Everything from
section 2 on is added afterwards and is not edited back into agreement.

Configuration: `tier_l` pair (Qwen2.5-0.5B fp16 -> Qwen2.5-1.5B NF4), k = 4,
48 new tokens, **T = 0.7**, seed 0, 20 prompts each from GSM8K, MATH, MT-Bench
and HumanEval — **80 prompts, prompt digest `715e7ee5b7cd84d5`**.

`[OURS]` The pilot that motivates this run is 8 prompts of GSM8K
([`temperature-cell-2026-09-07.md`](temperature-cell-2026-09-07.md) section 6). It
found that at T = 0.7 **all six step-level side effects turn positive** (+0.082 to
+0.148), a pattern absent at T = 0, with the largest interval **[-0.0057, +0.2532]**
— including zero by a hair. That is the whole reason to spend GPU time: the
question is now precise, and 8 clusters cannot answer it.

---

## 1. What is predicted, before the run

| # | Prediction | Why |
|---|---|---|
| **P1** | **The step-level target-side advantage SURVIVES**: all six `\|rho_target\| - \|rho_draft\|` step-level cells positive, and at least the three **step-mean** cells excluding zero | Purely a power argument. 8 -> 80 clusters narrows a bootstrap interval by roughly `sqrt(10)` = 3.2x. The pilot's largest cell, +0.148 with a width-0.259 interval, becomes width ~0.082 — about **[+0.107, +0.189]** — *if the point estimate is stable*. It is the "if" that is being tested. |
| **P2** | **Workload moves alpha more than temperature did**: spread (max - min alpha across the four) **> 0.05**, with ordering **MT-Bench > HumanEval > MATH ~ GSM8K** | Temperature moved alpha by +0.005 [-0.055, +0.065] — indistinguishable. `[LIT]` plan/06 records E[L] = 1.065 for MT-Bench (the only domain clearing the 1.0 threshold), 0.975 HumanEval, 0.956 reasoning, 0.914 GSM8K. Higher E[L] means more tokens accepted per step, so alpha should follow that order. |
| **P3** | **Per-token side stays inert**, `\|effect\| < 0.03` in every workload | The pilot found per-token flat at BOTH temperatures while step-level moved. An effect confined to one aggregation is the interesting shape; a per-token effect appearing here would instead suggest a uniform drift and would weaken P1's reading rather than support it. |
| **P4** | **A5 stays positive and narrows**: every interval clear of zero, width **< 0.10**, point estimate **0.13 - 0.20** | The pilot gives +0.1726 [+0.1064, +0.2352], width 0.129. Same power argument as P1, applied to a quantity that was already significant, so this one should be safe — which is what makes it a useful control on the bootstrap rather than a discovery. |
| **P5** | **Pooled alpha lands in 0.78 - 0.86** | The pilot's GSM8K figure is 0.8198. Adding three workloads should move the pooled figure but not far, since alpha is a property of the pair as much as of the text. |

`[OURS]` **P1 is the only one that matters, and it is genuinely two-sided.** If it
holds, entropy side is a **temperature-dependent** factor: it is inert at greedy and
live at T = 0.7, which is enough to reconcile two papers reporting opposite signs
and is the project's thesis in one measurement. If it fails — the intervals still
spanning zero with 80 clusters — then side is inert everywhere that has been looked
at, and plan/06 should **stop spending a core factor on it**. Both outcomes are
reportable; only one is exciting, which is exactly why the prediction is written
down before the number exists.

`[OURS]` One risk named in advance: the pilot is **GSM8K only**, and this run is
three-quarters new domains. A pooled result that differs from the pilot may be a
mixture effect rather than a sample-size effect, so section 2 must report the
**per-workload** cells and not only the pooled ones.

---

## 2. Scoreboard

`[FACT]` Corpus `corpora/n80-t07`, `content_sha256` **`0326d33bafffea0e`**, 1172
records, 80 prompts, 3840 tokens in 436 s, **alpha = 0.8091** over 3441 evaluated
positions. Instrument: `scripts/audit_signals.py` (no GPU). Raw:
[`tier_l_results/signal_audit_n80_t07.json`](../../tier_l_results/signal_audit_n80_t07.json).

| # | Prediction | Outcome |
|---|---|---|
| **P1** | The step-level target-side advantage survives | **REFUTED AS STATED - and refuted for the reason section 1 named in advance.** Pooled over four workloads the largest step-mean cell is **+0.0175 [-0.0034, +0.0402]**, P = 94.5%, against the pilot's +0.148. All six step-level cells still point the same way; every interval includes zero. |
| **P2** | Workload spread > 0.05, ordering MT-Bench > HumanEval > MATH ~ GSM8K | **SPLIT. Spread CONFIRMED and large: 0.0826.** Ordering **REFUTED and inverted** - MATH 0.8437, HumanEval 0.8172, GSM8K 0.8154, **MT-Bench 0.7611 (last, predicted first)**. |
| **P3** | Per-token side stays inert, < 0.03 | **CONFIRMED**, in every workload. The largest per-token cell anywhere is -0.0213; all 24 include zero. |
| **P4** | A5 clear of zero, width < 0.10, point 0.13 - 0.20 | **CONFIRMED.** Raw **+0.1893 [+0.1649, +0.2148]**, width 0.050, P = 100%. Sampling +0.2003, a hair above the predicted band. |
| **P5** | Pooled alpha in 0.78 - 0.86 | **CONFIRMED. 0.8091.** |

---

## 3. The finding: entropy side is a WORKLOAD effect, and pooling hides it

`[FACT]` `|rho_target| - |rho_draft|`, Spearman, step-mean, paired cluster bootstrap
over prompts within each workload (20 prompts each):

| workload | entropy | confidence | margin | alpha |
|---|---|---|---|---|
| **GSM8K** | **+0.0634 [+0.0113, +0.1194]** | **+0.0830 [+0.0278, +0.1462]** | **+0.0936 [+0.0410, +0.1518]** | 0.8154 |
| MATH | -0.0093 [-0.0502, +0.0289] | -0.0081 [-0.0532, +0.0329] | -0.0047 [-0.0519, +0.0382] | 0.8437 |
| MT-Bench | -0.0005 [-0.0476, +0.0449] | -0.0108 [-0.0625, +0.0401] | -0.0207 [-0.0755, +0.0279] | 0.7611 |
| HumanEval | +0.0166 [-0.0342, +0.0741] | +0.0086 [-0.0554, +0.0773] | +0.0020 [-0.0647, +0.0758] | 0.8172 |
| **pooled** | +0.0175 [-0.0034, +0.0402] | +0.0157 [-0.0101, +0.0424] | +0.0149 [-0.0116, +0.0422] | 0.8091 |

`[FACT]` **On GSM8K all three intervals are clear of zero** (P = 99.5%, 100%, 100%).
On the other three workloads every interval includes zero, and MATH and MT-Bench
point the other way. Pooled, the effect is +0.016 and includes zero.

`[OURS]` **This is neither "the pilot was right" nor "the pilot was noise".** The
pilot was GSM8K-only, and on GSM8K the effect replicates - at roughly half the
pilot's magnitude, which is the regression to the mean an 8-cluster estimate
should show. What the pilot could not know is that the effect **does not
generalise**: three other workloads show nothing.

`[FACT]` **The replication is close to independent.** The pilot's 8 GSM8K prompts
and this run's 20 share only **2** - `workloads.load` does not sample nested
subsets - so 18 of 20 prompts are new data rather than a re-reading of the same rows.

`[OURS]` **Honest limits, stated before anyone quotes it.** Twenty prompts per
workload is small; entropy, confidence and margin are three highly correlated views
of the same quantity, so GSM8K's three hits are closer to one; and scanning four
workloads for the one that separates has the shape of a multiple comparison. What
keeps it above fishing is that **GSM8K was named in section 1, before the run**, as
the workload the effect had to survive on - and it did. The claim that follows is
deliberately narrow: **the side factor is not inert everywhere, its size depends on
the workload, and any experiment that pools workloads will report it as inert.**

---

## 4. The reversal nobody predicted: AGGREGATION separates

`[FACT]` `|rho_mean| - |rho_extremal|`, Spearman, paired over the 80 prompts:

| side | entropy | confidence | margin |
|---|---|---|---|
| draft | +0.0363 [+0.0194, +0.0536] | +0.0537 [+0.0330, +0.0746] | +0.0926 [+0.0643, +0.1217] |
| target | +0.0421 [+0.0254, +0.0595] | +0.0549 [+0.0323, +0.0779] | +0.0841 [+0.0557, +0.1145] |

**Six of six, every interval clear of zero, P = 100%. Mean beats extremal.**

`[OURS]` **That sentence is word for word the artefact of trap #38, so it was
checked before it was believed rather than after.** The artefact came from
aggregating step features over the *evaluated prefix*, whose length is the label.
The current code aggregates over **all k** (`scripts/audit_signals.py`,
`observations`), and the ten tests in `tests/test_audit_signals.py` that pin both
window rules pass. The values are also consistent with the *corrected* pilot rather
than the artefactual one: the pilot's point estimates were +0.011 to +0.078 with
intervals 0.13-0.19 wide, and every value above sits inside those intervals. The
effect did not appear - the intervals shrank around it.

`[OURS]` So plan/06's two "free" post-hoc factors have come apart. **Aggregation is
real and earns its place. Side is not inert either, but only on one workload.** The
pilot's "nothing in the grid separates" was a statement about 8 clusters and it does
not survive 80.

---

## 5. Workload moves alpha; temperature does not

`[FACT]` alpha by workload: MATH 0.8437, HumanEval 0.8172, GSM8K 0.8154,
MT-Bench 0.7611. **Spread 0.0826.** For comparison, the entire T = 0 -> T = 0.7 move
on the same pair was **+0.005 [-0.055, +0.065]**.

`[OURS]` **The predicted ordering was inverted, and the prediction had a citation
behind it.** plan/06 records `[LIT]` E[L] = 1.065 for MT-Bench - the only domain
clearing the 1.0 net-benefit threshold - against 0.914 for GSM8K, so MT-Bench was
predicted to accept most. It accepts **least**, by a clear margin. Two readings, and
this run cannot separate them: either E[L] and alpha are not monotonically related
(E[L] is reported for a different pair and folds in the bonus token), or chat's
open-endedness costs a 0.5B draft more than reasoning does. `[OURS]` The practical
consequence is not ambiguous: **workload is a factor worth its GPU time and
temperature is not** - the opposite of how the two were ranked going into this
session.

---

## 6. A5, at 80 clusters

| cell | gap | 95% CI | width | P(> 0) |
|---|---|---|---|---|
| T = 0.7, 8 prompts, GSM8K | +0.1726 | [+0.1064, +0.2352] | 0.129 | 100% |
| **T = 0.7, 80 prompts, 4 workloads** | **+0.1893** | **[+0.1649, +0.2148]** | **0.050** | **100%** |
| T = 0.7, 80 prompts, sampling ratio | +0.2003 | [+0.1764, +0.2255] | 0.049 | 100% |

`[OURS]` A5 is the one number in this project that has been measured three times,
grown slightly each time, and never come near zero. **This is the figure to quote:
leakage buys +0.19 of Spearman over the best signal a controller may legally use, at
T = 0.7, over 80 prompts and four workloads.**

---

## 7. What this run cannot support

`[OURS]`

- **One pair, one temperature, one k, one tier.** All of it is Qwen2.5-0.5B fp16 ->
  1.5B NF4 at T = 0.7, k = 4, 48 tokens, on a laptop 3050.
- **20 prompts per workload.** Section 3's per-workload intervals are exactly as
  wide as 20 clusters allow, and its own caveats apply.
- **No timing.** 436 s of collection is not a benchmark (traps #9, #12).
- **Univariate.** "Aggregation separates" is about single signals, not a model that
  combines them. A1 and A3 remain undone.
- **The RNG scheme changed after this corpus was collected.** `corpora/n80-t07` was
  drawn from one stream across the prompt list; corpora collected from now on derive
  a stream per prompt and record `rng_scheme` in `collection.json`. At T > 0 the two
  give different tokens, so this corpus cannot be *extended* by collecting more
  prompts - it would have to be re-collected whole.
- **Safe to quote:** alpha = 0.8091 pooled with a 0.083 workload spread;
  **A5 = +0.1893 [+0.1649, +0.2148]**; aggregation separates 6/6; and side separates
  **on GSM8K only**.
