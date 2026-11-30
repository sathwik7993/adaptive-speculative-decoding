# The corpus schema could not answer the design's free factors

**Status: CLOSED. Found before the corpus was collected, which is the only time it is
cheap.** 7 September 2026. Schema: [`specaudit/corpus.py`](../../specaudit/corpus.py).
Collection: [`scripts/collect_traces.py`](../../scripts/collect_traces.py).
Tests: `tests/test_trace_record.py` (CPU), `tests/test_trace.py` (GPU),
`tests/test_signals.py` (CPU).

---

## 1. The gap

`[FACT]` plan/06 section 7 buys the entire feasibility of the audit design with one
sentence:

> "**Confounds 1 and 2 cost nothing.** If every trace logs *both* draft and target entropy
> at *per-token* granularity, then entropy side and aggregation are computed **offline
> from a single corpus** — no extra GPU runs. Only temperature, structure, model pair, and
> compression require re-runs."

`[FACT]` The schema as built carried:

```
ARRAY_COLUMNS = ["draft_entropy", "draft_confidence", "accept_vector",
                 "p_target_over_draft"]
```

No target entropy. No top-2 margin. `[FACT]` And the engine did not compute either: it
took the target's **argmax** over the verification rows and discarded the distribution.

`[OURS]` So the design's cheapest factor — the one that justifies a 24-cell grid on a
student's GPU budget — **would have cost a full re-run of every cell**, and the discovery
would have come at analysis time, after the GPU hours were spent. plan/12 section 3 names
this exact shape as the top risk in the project: *"Never cut the pilot corpus. Collecting
the corpus once, wrong, is still the top risk."* The risk was recorded; the schema that
would realise it was not checked against the design that depends on it.

`[FACT]` Two further columns were missing for the same reason — nobody had walked from an
analysis back to the schema:

- **`draft_margin`** — top-2 margin is one of the seven signals section 7 evaluates *in
  every cell*, and it is not recoverable from entropy or confidence.
- **`prompt_id`** — every interval this project reports is a **cluster bootstrap over
  prompts** (not over steps). A corpus with no prompt identity cannot produce a confidence
  interval at all, only a point estimate.

---

## 2. What changed

| Where | Change |
|---|---|
| `specaudit/draft.py` | `token_signals(probs)` returns entropy, top-1 confidence and top-2 margin from one distribution. `DraftProposal` gains `margin`. |
| `specaudit/engine.py` | `speculate_step` and `speculate_step_uncached` take `trace=False`. When traced, `_target_trace` softmaxes the k verification rows and calls **the same `token_signals`**, so the two entropy sides are the same quantity by construction rather than by promise. `StepOutcome` gains `margin`, `proposed_tokens` and six target-side fields. |
| `specaudit/corpus.py` | `ARRAY_COLUMNS` gains `draft_margin`, `target_entropy`, `target_confidence`, `target_margin`, `proposed_tokens`. `PROVENANCE` gains `prompt_id`, `prompt_len`, `step_start_pos`. `FORBIDDEN_AGGREGATES` gains the target-side aggregates. New `trace_record()`. |
| `scripts/collect_traces.py` | The M4 collection path: prompts → traced generation → records → constraints → write → **read back and verify in the same process**. |

`[OURS]` Three design points are worth stating, because each one is a decision rather than
a detail:

1. **One signal definition, two call sites.** The target side calls the function the draft
   side calls. "Entropy side" is only a *factor* if both sides are the same quantity;
   sharing the function makes that structural, so there is no second definition to drift.
2. **Tracing is off by default.** A6 measures instrumentation distortion by comparing
   timings with tracing on against tracing off. If tracing were always on there would be
   no "off" to compare against — the ablation would have no control. `tests/test_trace.py`
   pins that the target fields are `None` unless asked for.
3. **`trace_record` REFUSES an untraced step.** `[OURS]` This is the whole point. A
   collection run that quietly wrote records with no target side would **succeed**, and
   the corpus would read as complete until someone tried to compute the entropy-side
   factor months later. The refusal converts a silent, expensive failure into a loud, free
   one.

---

## 3. `p_target/p_draft`: what it can and cannot bound at T = 0

`[FACT]` The logged ratio is computed from the **raw softmaxes** on both sides, not from
the degenerate one-hot distributions the greedy sampler actually uses. The one-hot ratio
carries no information beyond the accept vector.

`[FACT]` `tests/test_trace.py` pins what acceptance *is* at greedy: the accept vector is
the running AND of "the target's argmax equals the proposed token".

> ⚠ **CORRECTED the same day, after measuring it.** This section first said that
> `p_target/p_draft` is "nearly the label" at T=0. **That was wrong, and the truth is
> worse.** `[FACT]` On the Tier L pilot the logged ratio's per-token Spearman against
> acceptance is **+0.6439** — strong, and nothing like a label. But the label *is*
> recoverable, from a different combination:
>
> ```
> p_target_over_draft x draft_confidence  ==  target_confidence   <=>   accepted
> ```
>
> `[FACT]` which reconstructs the accept vector on **342 of 345** evaluated positions
> (**99.13%**; the three misses are exact ties at floating-point tolerance). At greedy the
> draft proposes its own argmax, so `q_draft(proposed)` *is* `draft_confidence`, and the
> identity closes. **All three columns are in the corpus by design.**

`[OURS]` **So the leakage boundary is at the SIDE, not at a column.** CONTEXT.md names
`p_target/p_draft` "the canonical hazard", which is true and too narrow: a controller does
not need that column to cheat, it needs any two target-side columns and one multiplication.
And at greedy this is not a statistical leak that a bound could quantify — acceptance is a
*deterministic function* of the two distributions, so a target-side feature set is
disqualified by construction rather than by degree.

`[FACT]` This is now a control rather than a rule: `corpus.controller_features()` **refuses**
any target-side column and names every offender, with `tests/test_leakage.py` pinning the
measured combination specifically. `[OURS]` It refuses rather than filters — silently
dropping an illegal feature would turn a feature set into a different, weaker one while the
ablation table went on reporting the original name.

`[OURS]` **What survives of the original point, correctly stated:** A5 prices *"the value
of the unavailable signal"*, and at T=0 the per-token gap between the leakage reference
(+0.6439) and the best draft-time signal (+0.5178, confidence) is **+0.126 of Spearman ρ**.
That is a real measurement and a usable number. It is still the wrong cell to headline,
because at greedy the target side is definitionally decisive; **A5's reported figure should
come from the T = 0.7 cell**, with this one shown beside it as the greedy extreme.

---

## 4. Pilot: the pipeline, end to end

`[FACT]` `--pair small` (self-pair, fp16), GSM8K, 3 prompts, k=4, 24 new tokens, Tier L:
**15 records, 72 tokens, 4.2 s**, all constraints passed, corpus written, hashed, and read
back in the same process with a matching row count. **α = 1.0000 over 60 evaluated
positions**, which is the correct answer for a self-pair and is the pilot's sanity check
on the whole path rather than a result.

`[OURS]` The self-pair is deliberate for a *pipeline* pilot and disqualifying for a
*signal* pilot: every proposal is accepted, so the acceptance signal is degenerate and both
entropy sides are the same model's. It exercises write, hash, export and read-back without
spending target-model time. The corpus records the pair, so the distinction survives into
analysis rather than living in someone's memory.

---

## 5. Safe to quote

- **The schema omitted target-side per-token signals and the top-2 margin**, and the
  engine computed neither — so plan/06 section 7's "free" factors would have required a
  re-run of every cell.
- **It was caught before collection, not after.** No GPU time was spent on a corpus that
  could not answer the design.
- **The signals now come from one shared definition**, so draft and target entropy are the
  same quantity computed twice, not two similarly named quantities.
- **At T = 0, `p_target/p_draft` is nearly the acceptance label**, so A5's leakage bound
  must be read from a T > 0 cell.

Not safe to quote: anything about signal *values* from the pilot — it is a self-pair, and
its α of 1.0 is a property of that choice, not a measurement of acceptance.
