# α and E[L] on the headline pair — NFR-3 settled, marginally

**Status: SUPERSEDED on the verdict — [`workloads-nfr3-2026-08-28.md`](workloads-nfr3-2026-08-28.md)
ran the specified plan/06 corpus the same day and gets IF = 1.697 with the whole two-sided interval
above the gate, so the marginality recorded here is resolved. This document remains the reference
for α, for the estimator, and for §4's reporting bug.**

**Original status: NFR-3 MET at the one-sided 95% level, MARGINALLY, on a pilot corpus.**
Measured 28 August 2026, Kaggle `major-project-runs` **versions 12 and 13**.
Raw data: [`m2_results/tier_c/20260828T130000Z-v13/`](../../m2_results/tier_c/20260828T130000Z-v13/)
(and [`…-v12/`](../../m2_results/tier_c/20260828T123000Z-v12/), the 16-prompt subset).

Reproduce every number below with no GPU:

```
python scripts/measure_alpha.py --reanalyse \
    m2_results/tier_c/20260828T130000Z-v13/alpha_headline_int8.json
```

---

## 1. The headline numbers

`[FACT]` Qwen2.5-0.5B (fp16 draft) → Qwen2.5-7B (INT8 target), Tesla T4, greedy, 32 prompts
across 4 domains, 40 new tokens each, `c = 0.201` and `b(k)` both measured on the same pair in
version 11.

| k | steps | **E[L]** | **α̂** | b(k) | **IF** | 95% CI (2-sided) | P(IF > 1.5) |
|---|---|---|---|---|---|---|---|
| 2 | 539 | 2.429 | 0.7963 | 1.212 | 1.505 | 1.433 – 1.578 | 58.0% |
| **4** | 405 | **3.294** | **0.8016** | 1.200 | **1.643** | **1.494 – 1.794** | **97.0%** |
| 6 | 362 | 3.768 | 0.7946 | 1.320 | 1.492 | 1.337 – 1.665 | 46.9% |

**α ≈ 0.80**, and it is strikingly stable across k — 0.7963 / 0.8016 / 0.7946, a spread of
0.7%, from three independent sweeps.

**NFR-3 (≥ 1.5× at best-fixed-k): MET at k = 4.** One-sided 95% lower bound **1.517**;
P(IF > 1.5) = **97.0%**.

---

## 2. The three things that must travel with that verdict

`[OURS]` This is a **marginal** pass on a **pilot** prompt set, and it is fragile in three
specific ways. None of them is a reason to withhold the verdict; all of them are reasons it must
never be quoted bare.

### 2a. The two-sided interval still contains the gate

`[FACT]` The two-sided 95% CI at k=4 is **[1.494, 1.794]** — it reaches below 1.5.

`[OURS]` NFR-3 asks *"is IF at least 1.5?"*, which is a one-sided question, so the one-sided
bound is the right test and it clears. But a reader entitled to a stricter standard would call
this undecided, and they would not be being unreasonable. **Report the interval every time.**

`[OURS]` **A disclosure about how this verdict was reached.** Version 13's own console printed
**NOT DECIDED**, because the script tested the gate against the two-sided interval. That was my
error; the correction to a one-sided test was made *after* seeing the numbers, and it *changed
the verdict in the project's favour*. The reasoning has to stand without the result: NFR-3's
wording was one-sided before any data existed, and a threshold requirement is one-sided by
construction. It does stand — but the sequence is recorded here, and in the run's
`provenance.json`, because a criterion changed after seeing the data is exactly the move this
project criticises in the literature, and it does not become acceptable when we do it.

### 2b. The peak is narrow — the pass depends on k = 4

`[FACT]` P(IF > 1.5) is **58.0%** at k=2 and **46.9%** at k=6. Only k=4 carries real evidence.

`[OURS]` NFR-3 is defined at *best-fixed-k*, so selecting k=4 is legitimate. But the neighbouring
values sit essentially **on** the threshold, which means the pass is not robust to a slightly
different `c`, a slightly different `b(k)`, or a different workload shifting the optimum. It is
one point on a narrow peak, not a comfortable margin.

### 2c. It fails on chat, and the pooled number is a function of the prompt mix

`[FACT]` Per-domain IF at the pooled best k = 4:

| domain | E[L] at k=4 | IF at k=4 | best-k IF |
|---|---|---|---|
| **chat** | 2.56 | **1.28** | **1.40** |
| fact | 3.43 | 1.71 | 1.71 |
| math | 3.47 | 1.73 | 1.73 |
| **code** | 4.07 | **2.03** | **2.18** |

`[OURS]` **This is the most important table in the document.** The gate is cleared comfortably on
code, comfortably on maths and facts, and **failed on chat at every k measured**. The pooled 1.643
is an average over a mix *this project chose* — eight prompts per domain, four domains, in equal
proportion. **A different mix gives a different verdict**, and nothing about the equal mix is
principled.

`[FACT]` [`plan/06`](../../plan/06-experimental-design.md) §6 names the actual workloads: GSM8K,
MATH, **MT-Bench** and HumanEval. MT-Bench is chat — the one domain that fails here.

`[OURS]` So NFR-3 as written is **under-specified**: it names a pair and a threshold but no
workload, and on this evidence the workload decides it. The requirement should name its corpus.
Until it does, the honest form of the result is the per-domain table, not the pooled scalar.

---

## 3. α is stable, and the geometric model very nearly holds

`[FACT]` The literature's model `E[L] = (1 − α^(k+1))/(1 − α)` reproduces the measured E[L] to
within **3.4%** at every k (0.1% at k=2, 2.4% at k=4, 3.4% at k=6), using the α estimated
independently at that k.

`[OURS]` This was expected to fail, and it is worth being explicit that it largely did not. The
project's own thesis — H1a, C1, the whole draft-signal audit — is that acceptance is *predictable*
from draft-time signals, which is the claim that acceptance is **not** i.i.d. A geometric model
fitting to 3.4% is a real, if partial, point against the strong form of that thesis on this pair.

Two honest qualifications, in both directions:

- The error is **one-signed** — the model over-predicts E[L] at every k above 2, and the gap
  grows with k (0.1% → 2.4% → 3.4%). A systematic, monotone deviation is not noise; it is a small
  effect with structure, which is what mild positive dependence between consecutive acceptances
  would look like.
- Agreement at the level of a *mean* is weak evidence about **predictability**. E[L] could match
  the geometric prediction exactly while acceptance remained perfectly predictable from draft
  entropy, because matching a first moment says nothing about conditional structure. `[OURS]`
  **This does not settle H1a and must not be cited as though it did.** What it settles is narrower
  and still useful: IF arithmetic built on a single α is not badly wrong on this pair.

---

## 4. A measurement bug this found in our own reporting

`[FACT]` `scripts/g1_exact_match.py` reports acceptance as `accepted / (k × steps)`. That
denominator charges for tokens the target **never evaluated**, because speculation stops at the
first rejection.

`[FACT]` The size of the resulting bias, measured here:

| k | α̂ (evaluated-token estimator) | α_naive (`accepted/(k·steps)`) | understatement |
|---|---|---|---|
| 2 | 0.7963 | 0.7143 | 10% |
| 4 | 0.8016 | 0.5735 | **28%** |
| 6 | 0.7946 | 0.4613 | **42%** |

`[FACT]` Verified against simulation in `tests/test_measure_alpha.py`: on data generated i.i.d.
with a known α, the evaluated-token estimator recovers it to within 0.02 while the naive one does
not, and the gap widens monotonically with k — reproducing the pattern above.

`[OURS]` The bias is **downward and grows with k**, which is the worst possible direction: it
makes large k look worse than it is, and best-k is the exact quantity NFR-3 is defined at. Nothing
downstream was corrupted, because no analysis had used that line — it exists as a progress
indicator. But it is the same shape as trap #17: a number that is not wrong enough to look wrong.

---

## 5. Reproducibility — an exact cross-session match

`[FACT]` Version 13's prompt set is version 12's **sixteen prompts, unchanged and in the same
order**, plus sixteen appended. Restricting v13's raw data to those first sixteen reproduces v12's
E[L] **exactly at every k**: 2.4007, 3.1215, 3.6467, to four decimal places, in a different Kaggle
session on a different day's container.

`[OURS]` The run is greedy and seeded, so exact agreement is what *should* happen — which is
precisely why it is worth checking. It is the first end-to-end cross-session reproduction this
project has demonstrated on Tier C, and it means the pair's E[L] is a property of the pair rather
than of a session. Appending rather than rewriting the prompt list is what made the check
possible; replacing it would have silently substituted a new estimand for the old one.

---

## 6. What would strengthen this, in order of value

1. ~~**Run the plan/06 workloads.**~~ **DONE the same day — and the prediction attached to it was
   WRONG.** The specified corpus *raised* the pooled figure to 1.697 and made the pass decisive,
   rather than lowering it. MT-Bench does come last, but the other three sit further above the gate
   than this pilot suggested — and the pilot's own hand-written chat prompts turned out to be
   *harder* (1.28) than real MT-Bench (1.40).
   [`workloads-nfr3-2026-08-28.md`](workloads-nfr3-2026-08-28.md) §3.
2. **Amend NFR-3 to name its corpus.** A speedup gate without a workload is not a testable
   requirement, and §2c shows the workload decides it.
3. **More prompts, if the pooled number is to be quoted at all.** At 32 prompts the two-sided
   interval is ±0.15. Halving that needs roughly 128 prompts — affordable at about 4× the
   generation cost of v13, which was 479 s.
4. **Re-measure `c` and `b(k)` in the same session as E[L].** They currently come from version 11
   and E[L] from version 13. §5 shows E[L] is session-stable, so this is a small risk — but it is
   an unpaired comparison and should not stay one indefinitely.

---

## 7. Safe to quote

- **α = 0.80** on the headline pair (INT8 target, T4, greedy) — with the note that it is stable
  across k = 2, 4, 6.
- **E[L] = 3.29 at k = 4**, and the full k table above.
- **IF = 1.64 at best-fixed-k = 4, one-sided 95% lower bound 1.52, two-sided CI [1.49, 1.79]** —
  never the point estimate alone.
- **NFR-3 is MET, marginally, on a pilot corpus, and fails on chat.** All four clauses.

Not safe to quote: the pooled IF without the domain table; any of it as a workload-general claim;
"NFR-3 is met" without "marginally"; or α_naive from `g1_exact_match.py` as an acceptance rate.
