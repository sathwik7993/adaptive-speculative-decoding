# NFR-3 on the plan/06 workloads — met decisively, and failed on the chat control

**Status: NFR-3 MET on the specified corpus. FAILS on MT-Bench — confirmed on the WHOLE
benchmark by version 16 (1.458 on all 80 prompts) — and that failure survived its
leading alternative explanation ([`chat-template-2026-08-28.md`](chat-template-2026-08-28.md)).
A prediction this project made in writing was wrong, and is corrected here.**
Measured 28 August 2026, Kaggle `major-project-runs` **version 14**.
Raw data: [`m2_results/tier_c/20260828T134500Z-v14/`](../../m2_results/tier_c/20260828T134500Z-v14/).

Reproduce every number below with no GPU:

```
python scripts/measure_alpha.py --reanalyse \
    m2_results/tier_c/20260828T134500Z-v14/alpha_workloads_int8.json
```

This replaces the pilot verdict in [`alpha-and-nfr3-2026-08-28.md`](alpha-and-nfr3-2026-08-28.md),
which was measured on 32 prompts this project wrote itself.

---

## 1. What was run

`[FACT]` The four workloads [`plan/06`](../../plan/06-experimental-design.md) §6 names:
**GSM8K** and **MATH** (primary), **MT-Bench** (chat control) and **HumanEval** (code control).
**24 prompts each**, drawn by seeded sample (seed 0) with the row indices recorded, ordering fixed
ascending, prompt-set digest `5350891e88557e59`. 40 new tokens, greedy, k ∈ {2, 4, 6}, on the
headline pair (Qwen2.5-0.5B fp16 draft → Qwen2.5-7B INT8 target) on a Tesla T4. G1 passed first.

`[FACT]` **α = 0.806 / 0.818 / 0.816** at k = 2 / 4 / 6 — stable, and slightly above the pilot's
0.80. **E[L] = 2.448 / 3.402 / 3.962.**

`[OURS]` Prompts are used **raw, with no chat template applied**, uniformly across all four. That
is a held-fixed control, not an oversight — see §6.

---

## 2. The verdict

`[FACT]` At k = 4, the pooled best-fixed-k, with cluster-bootstrap intervals over prompts:

| prompt set | IF | one-sided 95% lower bound | two-sided 95% CI | P(IF > 1.5) |
|---|---|---|---|---|
| **All four, equal weight** | **1.697** | **1.626** | 1.612 – 1.784 | **100.0%** |
| **Primary only (GSM8K + MATH)** | **1.771** | **1.703** | 1.690 – 1.855 | **100.0%** |
| Controls only (MT-Bench + HumanEval) | 1.629 | 1.512 | 1.489 – 1.773 | 96.5% |

**NFR-3 (≥ 1.5× at best-fixed-k) is MET, decisively.** `[OURS]` Decisively is the right word and
is used deliberately: unlike the pilot, **even the two-sided interval clears the gate** (1.612 >
1.5), so the verdict does not depend on the one-sided/two-sided question that qualified the earlier
result. On the primaries alone it clears by a wider margin still.

`[FACT]` Per workload at k = 4:

| workload | role | E[L] | IF | 95% CI | P(IF > 1.5) | verdict |
|---|---|---|---|---|---|---|
| HumanEval | control | 3.90 | **1.947** | 1.827 – 2.063 | 100.0% | passes |
| MATH | primary | 3.68 | **1.835** | 1.707 – 1.968 | 100.0% | passes |
| GSM8K | primary | 3.43 | **1.712** | 1.616 – 1.812 | 100.0% | passes |
| **MT-Bench** | **control** | 2.80 | **1.398** | 1.242 – 1.575 | **13.5%** | **fails** |

`[OURS]` Three of four clear the gate with their whole interval above it. **MT-Bench fails, and
fails decisively in the other direction** — its interval reaches only 1.575 and P(IF > 1.5) is
13.5%. So the domain dependence found in the pilot survives contact with the real benchmarks. The
pooled pass is real; so is the failure inside it.

---

## 3. A prediction this project made, and got wrong

`[FACT]` Written into `HANDOFF.md` before this run, as the reason to do it:

> "MT-Bench is chat, the domain that fails, so the specified corpus may well **lower** the pooled
> figure."

`[FACT]` It did the opposite. Pooled IF went **1.643 → 1.697**, and the two-sided lower bound went
**1.494 → 1.612** — from a marginal pass to a decisive one.

`[OURS]` Why the prediction failed is more useful than the fact that it did:

1. **The pilot's own chat prompts were harder than MT-Bench's.** Twelve prompts this project wrote
   to represent "chat" gave IF **1.28**; the real chat control gives **1.40**. The hand-written set
   was not a neutral stand-in — it was a slightly pessimistic one, and there was no way to know
   that without running the real thing.
2. **The interval mattered more than the point estimate.** The pilot's 32 prompts gave ±0.15; 96
   prompts give ±0.086. Most of the movement from "marginal" to "decisive" is sample size, not the
   corpus swap.
3. **The reasoning was right and the conclusion was wrong.** MT-Bench *does* drag the pooled figure
   down — it is the worst of the four. It just does not drag it below the gate, because the other
   three are further above it than the pilot suggested.

`[OURS]` Recorded at this length because the prediction was made in writing, in a document that
tells the next reader what to expect, and because this project's entire complaint about the
literature is that predictions get quietly reconciled with results afterwards. **The pilot set
mattered, and not in the direction assumed** — which is itself the argument for having run the
specified corpus rather than reasoning about it.

---

## 4. MT-Bench is not a chat benchmark, and inside it the spread is enormous

> ✅ **SETTLED the same day, version 16 — and roleplay is NOT a net loss.**
> `[FACT]` All ten roleplay prompts, at roleplay's own best-fixed-k = 2: **IF = 1.162**, 95% CI
> **[1.027, 1.294]**, **P(IF > 1.0) = 99.3%** — the whole interval above parity — and
> **P(IF > 1.5) = 0.0%**. `[OURS]` So the lead in §4 and §4a is closed in the direction that
> costs this project its most striking potential claim: **roleplay fails the gate absolutely and
> pays anyway.** The full per-category table, the whole-benchmark figure (1.458, still failing),
> and the oracle bound on adaptive k are in
> [`mt-bench-by-category-2026-08-28.md`](mt-bench-by-category-2026-08-28.md).
> `[FACT]` Every per-category number in §4 and §4a below is superseded by that run's, which has
> **10 prompts per cell instead of 1–6**.

`[FACT]` MT-Bench is **eight categories**. In the 24-prompt sample: coding 6, writing 4, roleplay
3, math 3, stem 3, extraction 2, humanities 2, reasoning 1. At k = 4:

| category | prompts | E[L] | IF | 95% CI |
|---|---|---|---|---|
| math | 3 | 4.28 | **2.13** | 1.859 – 2.494 |
| coding | 6 | 3.10 | 1.55 | 1.354 – 1.764 |
| stem | 3 | 3.00 | 1.50 | 1.341 – 1.814 |
| reasoning | 1 | 2.80 | 1.40 | — |
| humanities | 2 | 2.79 | 1.39 | 1.247 – 1.573 |
| writing | 4 | 2.72 | 1.36 | 1.162 – 1.800 |
| extraction | 2 | 2.65 | 1.32 | 1.310 – 1.330 |
| **roleplay** | 3 | 1.85 | **0.92** | 0.748 – 1.430 |

`[OURS]` **Read these as indicative only.** One to six prompts per cell is not a sample; the
`reasoning` row is a single prompt and has no interval at all, and the `extraction` interval is
narrow because two prompts happened to agree, not because it is well determined. They are reported
because the *spread* is the finding and it is far too large to be noise: **0.92 to 2.13 inside a
single workload**, wider than the spread between whole benchmarks (1.40 to 1.95).

### 4a. CORRECTION — the 0.92 is roleplay judged at somebody else's k

`[FACT]` **The table above reads every category at the POOLED best-fixed-k = 4.** Re-read at each
category's *own* best k, from the same stored data and with no new run
(`--reanalyse … --regroup label`), **roleplay is 1.016 at k = 2**, not 0.92:

| category | n | own best k | E[L] | IF | 95% CI | P(IF>1.5) | P(IF>1.0) |
|---|---|---|---|---|---|---|---|
| **roleplay** | 3 | **2** | 1.64 | **1.016** | 0.794 – 1.337 | **0.0%** | **63.2%** |
| writing | 4 | 2 | 2.19 | 1.358 | 1.209 – 1.599 | 12.1% | 100% |
| extraction | 2 | 2 | 2.24 | 1.390 | 1.337 – 1.446 | 0.0% | 100% |
| humanities | 2 | 4 | 2.79 | 1.393 | 1.247 – 1.573 | 24.4% | 100% |
| stem | 3 | 4 | 3.00 | 1.497 | 1.341 – 1.814 | 36.8% | 100% |
| coding | 6 | 4 | 3.10 | 1.547 | 1.358 – 1.763 | 65.8% | 100% |
| math | 3 | 6 | 6.10 | 2.413 | 2.227 – 2.772 | 100% | 100% |

`[OURS]` **Optimal k falls as acceptance falls**, so charging a weak category the k that the maths
prompts chose charges it for speculating deeper than it ever would have. Three of the eight
categories peak at k = 2 and one at k = 6 — *inside a single benchmark*. **The 0.92 in §4 is not
wrong, it is answering a different question**: "what does roleplay contribute at the corpus's
operating point" rather than "does roleplay pay". The first is what the pooled verdict needs; the
second is what "a category where speculation is a net loss" claims, and only the second licenses
that claim.

`[FACT]` So the honest statement is weaker than §4's and sharper: at its own best k roleplay sits
**at parity**, 1.016, with **P(IF > 1.0) = 63%** — undecided — and **P(IF > 1.5) = 0%**. `[OURS]`
Roleplay's failure of the *gate* is not in doubt; its failure to pay *at all* is entirely in doubt,
on three prompts. **Neither "roleplay is a net loss" nor "roleplay is fine" is supportable here.**

`[OURS]` Recorded as a correction rather than folded into §4 because the error was **methodological
and ours**: the per-category numbers were produced by a code path that only ever reported the
pooled best k, so the framing came from the instrument rather than from a choice anyone made. That
is the trap #16 shape again — every number consistent with every other, and the quantity mislabelled.

`[FACT]` **Roleplay's point estimate at k = 4 is 0.92 — below 1.0**, meaning speculation would be
*slower than not speculating at all*. `[OURS]` Its interval reaches 1.43, so **"roleplay is a net
loss" is not established** on three prompts, and §4a shows the point estimate itself rises to
parity once the k is chosen fairly. What *is* established, at either k, is that roleplay fails the
1.5× gate: the whole interval sits below it. **This is the lead item 1f exists to settle**, with
all ten roleplay prompts rather than three.

`[OURS]` This is also why the sub-labels are carried through the pipeline at all. Calling MT-Bench
"the chat control" and reporting one number for it would have averaged a coding cell (1.55) with a
roleplay cell (0.92) and reported the result as a fact about chat.

---

## 5. The literature's ordering is inverted — with a large caveat

`[FACT]` [`plan/06`](../../plan/06-experimental-design.md) §6 records published figures and calls
MT-Bench *"the only domain that already clears the threshold"*:

| workload | `[LIT]` | ours (E[L], k=4) |
|---|---|---|
| MT-Bench | **1.065** (highest) | **2.80** (lowest) |
| HumanEval | 0.975 | **3.90** (highest) |
| MATH | 0.956 | 3.68 |
| GSM8K | **0.914** (lowest) | 3.43 |

`[FACT]` Literature order, best first: **MT-Bench > HumanEval > MATH > GSM8K**.
Ours: **HumanEval > MATH > GSM8K > MT-Bench**. The two agree on the middle and **invert at both
ends**, most sharply on MT-Bench.

`[OURS]` **This is suggestive and it is not yet a finding, for a reason that must not be skipped:
the two columns are almost certainly not the same quantity.** Theirs cluster around 1.0 and ours
around 3.4, so `[LIT] E[L]` is probably a normalised or net-benefit figure rather than a mean
accepted length. Comparing magnitudes is meaningless; comparing *ordering* is the most that can be
attempted, and even that assumes the two quantities are monotone in each other. The model pair,
quantisation and hardware also all differ.

`[OURS]` So the honest statement is: **on our pair, the workload the literature reports as having
the most headroom has the least.** Whether that contradicts anyone requires resolving what their
number is — which is a `plan/02` verification task, and exactly the kind of thing this project's
audit exists to do. It should be raised as a question, not brandished as a refutation.

> ✅ **RESOLVED the same day — and the guess above was half wrong.**
> [`plan/02`](../../plan/02-verification-log.md) **V7**. `[LIT]` Their E[L] **is** the same
> quantity as ours — mean accepted tokens per target call, by the standard cumulative-product
> formula — **not** a normalised or net-benefit figure. `[FACT]` The magnitude gap is architectural:
> theirs is a sum over a tree capped at **depth 3** with per-node acceptance **0.51–0.59** on
> TinyLlama-1.1B → Llama-2-7B-GPTQ, which lands near 1.0 mechanically; ours is a linear chain to
> k=4 with α ≈ 0.81.
>
> `[OURS]` So the paragraph above was right that the columns are not comparable and **wrong about
> why**: not "probably different quantities" but *the same quantity over incomparable tree
> geometries and model pairs*. That makes the ordering inversion slightly **more** meaningful than
> assumed, and still not a refutation — the confounds (chain vs tree, depth cap, model pair, and
> each paper's own prompt sets behind the same domain labels) remain too large. **The question is
> closed; the stronger claim is still not licensed.**

---

## 6. Limits, stated before anyone else has to find them

`[OURS]`

- ~~**No chat template.**~~ **TESTED THE SAME DAY, AND REJECTED AS THE EXPLANATION.**
  [`chat-template-2026-08-28.md`](chat-template-2026-08-28.md): applying the template moves
  MT-Bench 1.398 → 1.509 — **onto** the gate, not over it — with a paired 95% CI of
  [−0.024, +0.266] that spans zero, and P(IF > 1.5) = 56% even templated. `[FACT]` So §2's failure
  row **stands without a formatting caveat**. `[OURS]` The experiment paid for itself twice over:
  it also found the template significantly *hurts* HumanEval (−0.236) while helping MATH and
  GSM8K, which is a finding about prompt format rather than about any workload.
- **24 prompts per workload, 40 new tokens.** Enough for the per-workload intervals quoted; not
  enough for the per-category ones in §4.
- **`c` and `b(k)` come from version 11**, E[L] from version 14 — an unpaired comparison across
  sessions. Version 13 showed E[L] is session-stable to four decimals, which is reassurance, not a
  substitute.
- **One seed.** Generation is greedy, so seeds do not change the output and plan/06's "3 seeds"
  applies to wall-clock timing rather than to E[L]. Worth stating so the absence is not read as an
  omission.
- **Single-turn only.** MT-Bench is a multi-turn benchmark and only its first turn is used.

---

## 7. Safe to quote

- **NFR-3 is MET on the plan/06 corpus: IF = 1.697 at best-fixed-k = 4, two-sided 95% CI
  [1.612, 1.784]** — and 1.771 on the primaries alone.
- **α = 0.81** on the headline pair across the four workloads.
- **It fails on MT-Bench: 1.398, CI [1.242, 1.575].** This clause travels with the verdict.
- Per-workload E[L] and IF from §2's table.

Not safe to quote: any per-category number from §4 as a measurement; "roleplay is a net loss";
the literature-ordering inversion as a refutation; or the pooled figure without MT-Bench's failure.
