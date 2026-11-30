# The chat template does not rescue MT-Bench — and it hurts HumanEval

**Status: CLOSED. The leading alternative explanation for MT-Bench's NFR-3 failure is tested
and REJECTED. A new finding falls out: prompt format is a moderator with opposite signs by
workload, so there is no single best format.**
Measured 28 August 2026, Kaggle `major-project-runs` **version 15**.
Raw data: [`m2_results/tier_c/20260828T143000Z-v15/`](../../m2_results/tier_c/20260828T143000Z-v15/).

Reproduce the comparison with no GPU:

```
python scripts/compare_conditions.py \
    --baseline m2_results/tier_c/20260828T143000Z-v15/alpha_workloads_raw_paired.json \
    --variant  m2_results/tier_c/20260828T143000Z-v15/alpha_workloads_templated.json \
    --label raw templated
```

---

## 1. The question, and why it was worth a run

`[FACT]` [`workloads-nfr3-2026-08-28.md`](workloads-nfr3-2026-08-28.md) found NFR-3 met on the
plan/06 corpus (IF = 1.697) but **failed on MT-Bench** (1.398, P(IF > 1.5) = 13.5%). That audit
named the leading alternative explanation and flagged it as untested:

> Prompts are used raw, with no chat template. The models are Instruct variants; raw continuation
> is off-distribution for them, and most so for MT-Bench, the workload that fails.

`[OURS]` If MT-Bench's failure were a formatting artefact, the finding would be about our harness
rather than about speculative decoding — which is worth knowing before it goes in a report.

**Design: paired, same session, all four workloads.** `[OURS]` Applying the template only to the
failing workload would have been unfalsifiable — any improvement could be the template working, or
just the workload moving. Applying it everywhere makes the shape of the effect readable: a change
that appears in every workload is about **format**; one confined to a single workload is about
**that workload**.

---

## 2. The answer: no

`[FACT]` Paired over the same 96 prompts (digest `5350891e88557e59`), same session, k = 4:

| | raw | templated | paired delta | 95% CI |
|---|---|---|---|---|
| **MT-Bench** | 1.398 | **1.509** | **+0.111** | **[−0.024, +0.266]** |

`[FACT]` MT-Bench's own interval in the templated condition is **[1.334, 1.714]**, and
**P(IF > 1.5) = 56.0%** — a coin-flip against the gate.

`[OURS]` So the template moves MT-Bench **onto** the threshold, not over it, and the improvement is
**not statistically distinguishable from zero**. Two conclusions, and the second is the one that
matters:

1. The formatting explanation is **not supported**. It cannot be ruled out as a contributing
   factor — the point estimate is positive and the interval is mostly positive — but it does not
   account for the failure.
2. **MT-Bench's weakness is a property of the workload, not of how we fed it.** The NFR-3 failure
   recorded in the previous audit stands, and should now be reported without the formatting caveat
   attached to it.

---

## 3. What the template actually does — opposite signs, and a pooled null

`[FACT]` The same paired comparison, per workload, at k = 4:

| workload | raw | templated | delta | 95% CI | |
|---|---|---|---|---|---|
| MATH | 1.835 | 2.079 | **+0.244** | [+0.091, +0.399] | **better** |
| GSM8K | 1.712 | 1.901 | **+0.190** | [+0.044, +0.342] | **better** |
| MT-Bench | 1.398 | 1.509 | +0.111 | [−0.024, +0.266] | not established |
| **HumanEval** | 1.947 | 1.711 | **−0.236** | **[−0.390, −0.081]** | **worse** |
| **Pooled** | 1.697 | 1.774 | +0.077 | [−0.006, +0.162] | **washes out** |

`[OURS]` **This is a pooled null hiding two real effects of opposite sign**, and it is the reason
the experiment was run on all four workloads rather than the failing one. Reported as a single
number, the chat template "makes no significant difference" (+0.077, interval spanning zero). Read
per workload, it significantly helps two and significantly hurts a third, with intervals well clear
of zero in both directions.

`[FACT]` The mechanism is not mysterious. HumanEval prompts are **function stubs** — a signature
and a docstring, shipped as completion prompts. Wrapping a code stub in
`<|im_start|>user … <|im_end|><|im_start|>assistant` asks the model to *talk about* the function
rather than continue it, which changes what the draft proposes and what the target expects.

`[OURS]` The general statement is the useful one: **prompt format is a moderator of E[L], and there
is no single format that is best across workloads.** A speedup measured under one formatting
convention does not transfer to another. That is a small addition to this project's central
complaint — the field reports E[L] and speedup without reporting the format they were measured
under, and here that choice is worth up to **±0.24 in IF**, comparable to the entire margin by
which NFR-3 passes.

---

## 4. Secondary observations

`[FACT]` **α rises under the template**: 0.8248 / 0.8351 / 0.8282 at k = 2 / 4 / 6, against
0.8063 / 0.8183 / 0.8161 raw. E[L] rises correspondingly (3.402 → 3.557 at k = 4).

`[FACT]` **The geometric model fits better under the template** — maximum error 2.7% against 4.1%
raw, with the same monotone growth in k. `[OURS]` Consistent with the templated condition being
closer to the distribution the models were tuned on, and therefore better behaved; offered as an
observation, not an explanation.

`[FACT]` **NFR-3 under the template**: pooled **1.774**, two-sided CI [1.687, 1.863]; primaries
alone **1.987**, CI [1.897, 2.079]. The gate is met in either condition, so **no NFR-3 verdict
turns on this choice** — which is worth stating plainly, because it means the format decision can
be made on other grounds.

`[FACT]` MT-Bench's sub-categories under the template (1–6 prompts each, indicative only):
coding +0.32, extraction +0.78, roleplay +0.09, stem +0.05, humanities +0.00, math +0.00,
reasoning −0.12, writing −0.12. `[OURS]` **Roleplay remains the worst cell**, and version 16
later measured it at **1.162** on all ten of its prompts — above parity, P(IF>1.0) = 99.3%,
but P(IF>1.5) = 0.0%. Whatever makes roleplay hard, it is not the prompt format.

---

## 5. The control that makes this trustworthy

`[FACT]` Step 2.8 re-ran the **raw** condition in the same session as the templated one. Its
per-prompt step sequences are **identical to version 14's** across all 96 prompts at k = 4 —
not merely equal in aggregate, but the same integer sequence for every prompt.

`[OURS]` Two things follow. The templating change did not perturb the baseline path, so the delta
above is attributable to the template and not to the edit that added it. And this is the **third**
exact cross-session reproduction on Tier C, which is now enough to treat greedy E[L] on this pair
as a property of the pair rather than of a session.

---

## 6. Limits

`[OURS]`

- **One template, one turn.** Qwen2.5's default ChatML wrapper with its default system message,
  as a single user turn. A different system prompt, or MT-Bench's second turn, is untested.
- **24 prompts per workload.** Enough for the per-workload deltas quoted; the sub-category rows in
  §4 are 1–6 prompts and are indicative only.
- **The comparison is at k = 4 only.** That is the established best-fixed-k in both conditions, and
  the templated arm swept k ∈ {2, 4, 6} showing the same peak — but the paired control was run at
  k = 4 to keep the session inside its cap.
- **This says nothing about output quality.** A template that raises E[L] may also change what the
  model writes; G1 guarantees the speculative output matches what the target would have produced
  *under the same prompt*, not that the prompt was a good one.

---

## 7. Safe to quote

- **The chat template does not rescue MT-Bench:** 1.398 → 1.509, paired delta +0.111,
  95% CI [−0.024, +0.266], and P(IF > 1.5) = 56% even templated.
- **The template significantly helps MATH (+0.244) and GSM8K (+0.190) and significantly hurts
  HumanEval (−0.236)**; pooled it washes out (+0.077, CI [−0.006, +0.162]).
- **Prompt format moderates E[L] by up to ±0.24 in IF**, with no single best format across
  workloads.
- **NFR-3 passes in both conditions** — 1.697 raw, 1.774 templated.

Not safe to quote: the pooled delta as evidence the template "does nothing"; any sub-category row
as a measurement; or MT-Bench's templated 1.509 as clearing the gate.
