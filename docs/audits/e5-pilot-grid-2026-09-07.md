# E5's first grid — and a "significant" result of mine that was an artefact

**Status: PILOT, and a corrected one. Eight prompts, one workload, one pair, T = 0 — read
the directions, not the values.** 7 September 2026.
Corpus: `corpora/pilot-tier-l` (`content_sha256` `692dff83174239b0`), 117 records, 8 GSM8K
prompts, Qwen2.5-0.5B fp16 → Qwen2.5-1.5B NF4, k=4, 48 new tokens, Tier L,
**α = 0.8145** over 345 evaluated positions. `corpora/` is gitignored — corpora are
content-hashed data, not source — so the corpus's **provenance** is tracked separately at
[`tier_l_results/pilot-tier-l/`](../../tier_l_results/pilot-tier-l/) (both hashes, the
prompt digest, the collection parameters). `[OURS]` Without that copy every number below
would be a claim with no backing file reachable from the repo, which is the exact failure
[`number-traceability-2026-08-28.md`](number-traceability-2026-08-28.md) was written about.
Instrument: [`scripts/audit_signals.py`](../../scripts/audit_signals.py) — **no GPU**.
Raw: [`tier_l_results/signal_audit_pilot.json`](../../tier_l_results/signal_audit_pilot.json).

---

## 0. What this run proves before any number in it

`[FACT]` The whole grid — both entropy sides × three aggregations × three signals, with
cluster-bootstrap intervals — was computed **offline from one corpus, on the CPU**.
`[OURS]` That is plan/06 section 7's central economy demonstrated rather than asserted, and
as of yesterday it was not true: the corpus had no target side to compute it from
([`corpus-schema-gap-2026-09-07.md`](corpus-schema-gap-2026-09-07.md)).

---

## 1. The mistake, first, because it is the most useful thing here

`[FACT]` The first version of this audit reported that **mean aggregation beats extremal
aggregation, 6 of 6, every bootstrap interval clear of zero, P(mean stronger) = 100.0%**,
by +0.19 to +0.30 of Spearman ρ. `[FACT]` **It was an artefact, and the corrected numbers
are in §3: every interval now includes zero and P ranges from 36% to 95%.**

`[OURS]` The cause. Step-level features were aggregated over the **evaluated prefix** —
`min(n_accepted + 1, k)` positions — because that is the rule the α estimator uses and the
rule the per-token analysis needs. But the evaluated window's **length is a function of the
label**: a step that accepted 4 averaged 4 values, a step that accepted 0 averaged 1. So
the feature encoded `n_accepted` through its own sample size, and part of what the
correlation measured was the window length rather than the signal.

`[OURS]` Two things make this worth writing down rather than quietly fixing:

1. **It produced a textbook-clean result.** Six of six, all intervals clear of zero, a
   paired cluster bootstrap over prompts, an effect size of 0.2–0.3. Every statistical
   precaution this project has adopted was applied correctly, to a quantity that should
   never have been computed. `[OURS]` Rigour downstream of a bad feature definition
   produces confident wrong answers faster, not slower — this is trap #34's shape (a
   correct computation at a meaningless position) moved from a logit index to a feature
   window.
2. **The correct rule differs by aggregation, which is why it was easy to get wrong.**
   Per-token observations *must* stop at the first rejection: acceptance is undefined past
   it. Step-level features *must not*: a controller sees all k draft signals before any
   verification happens, so all k is the honest feature. One file, two rules, opposite
   directions. Both are now pinned by tests in `tests/test_audit_signals.py`.

---

## 2. Every correlation, with its sign, statistic and aggregation

Spearman, 95% cluster bootstrap over the 8 prompts (2000 resamples). Per-token
observations stop at the first rejection; step-level features aggregate over all k.

| side | signal | per-token | step-mean | step-extremal |
|---|---|---|---|---|
| draft | entropy | −0.5167 | −0.6107 | −0.5994 |
| draft | confidence | +0.5178 | +0.5970 | +0.6117 |
| draft | margin | +0.5096 | +0.5874 | +0.5966 |
| target | entropy | −0.5195 | −0.6210 | −0.5809 |
| target | confidence | +0.5237 | +0.6156 | +0.5576 |
| target | margin | +0.5205 | +0.6213 | +0.5435 |

`[FACT]` **Every sign is the one CONTEXT.md states**: entropy negative, confidence and
margin positive, on both sides at every aggregation. `[OURS]` Worth one line because a sign
error on exactly this table is the mistake this project was started to audit, and checking
it is free.

---

## 3. Nothing in the grid separates from anything else

`[FACT]` **Aggregation.** Paired cluster bootstrap over prompts (4000 resamples),
`|ρ_mean| − |ρ_extremal|` — the only like-for-like comparison available, since these two
share an outcome variable, a unit of observation and an n:

| side | signal | difference | 95% CI | P(mean stronger) |
|---|---|---|---|---|
| draft | entropy | +0.0113 | [−0.0674, +0.0908] | 60.0% |
| draft | confidence | **−0.0147** | [−0.0849, +0.0577] | 36.0% |
| draft | margin | **−0.0092** | [−0.1004, +0.0845] | 40.9% |
| target | entropy | +0.0401 | [−0.0170, +0.1032] | 90.1% |
| target | confidence | +0.0580 | [−0.0204, +0.1458] | 92.3% |
| target | margin | +0.0778 | [−0.0151, +0.1773] | 94.7% |

**Every interval includes zero.** On the draft side — the only side a controller can use —
two of the three point estimates favour *extremal*.

`[FACT]` **Side.** Draft against target, same signal, aggregation and statistic:

| aggregation | \|Δρ\| draft vs target | CI widths for comparison |
|---|---|---|
| per-token | 0.003 – 0.011 | 0.120 – 0.136 |
| step-mean | 0.010 – 0.034 | 0.159 – 0.203 |
| step-extremal | 0.019 – 0.054 | 0.168 – 0.261 |

`[FACT]` **Signal.** Within one side and aggregation, the spread across entropy,
confidence and margin is **0.004 to 0.037**, against intervals 0.12 to 0.26 wide.

`[OURS]` **So all three of the design's post-hoc factors are inert at this resolution.**
Every effect is between 4× and 40× smaller than the interval it would need to clear. That
is one result, not three, and it is uncomfortable for the design: plan/06's core factorial
spends two of its four factors on side and aggregation *because they are free*, and **free
is not the same as informative**.

`[OURS]` The useful direction is that a near-zero result is still a finding about the
dispute this project exists to adjudicate. If side and aggregation genuinely do not move
the correlation, then **two papers reporting opposite signs cannot be reconciled by which
side or which aggregation they measured** — and those were the two leading candidate
explanations. The remaining candidates are model pair, compression, temperature and
workload, all of which cost GPU time. That is a more expensive project than the design
assumed, and better to know in September than in February.

---

## 4. No draft-time signal is ahead of the others

`[FACT]` Within any aggregation the three draft-time signals differ by 0.008 to 0.023 —
an order of magnitude inside their own intervals.

`[OURS]` plan/06's ablation A1 names the reading this implies: *"if entropy-only ≈ full, C2
adds nothing and should be reported as such."* On the pilot, entropy-only ≈ full. It is not
evidence — A1 is multivariate and this is univariate, and 8 prompts is 8 prompts — but the
direction is on the record **before** the real run, which is the only time recording it is
worth anything.

---

## 5. The leakage reference, and the price of not having it

`[FACT]` `p_target/p_draft`, per-token Spearman **+0.6439** [+0.6032, +0.6790], against the
best draft-time per-token signal at **+0.5178**. Gap: **+0.126** — and this is the one
comparison in the whole audit where something does separate: the interval on the leakage
reference [+0.6032, +0.6790] does not overlap the best draft-time interval [+0.4600,
+0.5853].

`[OURS]` A5 prices exactly this, and **this cell is the greedy extreme, not the headline.**
At T=0 acceptance is a deterministic function of the two distributions —
`p_target_over_draft × draft_confidence == target_confidence` reconstructs the accept
vector on **99.13%** of evaluated positions, which is why the leakage boundary is drawn at
the *side* rather than at a named column
([`corpus-schema-gap-2026-09-07.md`](corpus-schema-gap-2026-09-07.md) §3). A5's reported
number must come from the **T = 0.7** cell, with +0.126 beside it as the T=0 bound.

---

## 6. What this pilot cannot support

`[OURS]` Everything above is **8 prompts**, and the cluster bootstrap resamples prompts, so
no interval here can be narrower than 8 clusters allow.

- **One workload** (GSM8K) — nothing here speaks to the between-workload variation that
  decided NFR-3.
- **One pair, and not a headline one**: Qwen2.5-0.5B → 1.5B **NF4**, chosen to fit 4 GB.
  α = 0.8145 is close to the headline pair's 0.80, and that is a coincidence until measured.
- **T = 0 only**, which §5 says matters more than it looks.
- **Tier L.** No timing taken and none permitted (traps #9 and #12).
- **Univariate throughout.** "Nothing separates" is a statement about single signals, not
  about a model that combines them. A1 and A3 are the multivariate questions and are undone.

`[OURS]` Safe to quote: **that the grid ran offline from one corpus**; **that no factor
separates at this resolution**; and **§1** — a paired cluster bootstrap gave 6/6 with every
interval clear of zero for an effect that did not exist, because the feature's window
length encoded the label.
