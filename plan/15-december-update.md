# Adaptive speculative decoding · December 2026 update

**17 December 2026 · January review and February–April paper**

**Implementation update.** The [evaluation log](../EVALS.md) tracks the new GPU
runs, simulation with output limits, Rust parity and the T4 benchmark entry point.
The original measurements below document the starting point. The new laptop
engine reduces draft outputs to token and confidence, reuses a graph for short
draft prompts, catches up after copies and stops drafting at the final token.

The working system answers a practical question. When the draft has proposed one token,
is proposing another worth the time? The research question is which signals available
at that moment predict acceptance reliably across workloads and model pairs.

The January demonstration should show the **effect of changing k on the same engine**.
The paper should explain **when the signal helps, how much time it saves, and where it
fails**. A slower result on one workload is worth reporting.

## What runs today

| Path | What it establishes |
|---|---|
| [Reference engine](../specaudit/engine.py) and [sampler](../specaudit/sampling.py) | Greedy and sampled decoding, verification, cache rollback and trace collection. At positive temperature the goal is the target distribution. |
| [Corpus](../specaudit/corpus.py) and [audit](../scripts/audit_signals.py) | Compare draft and target signals offline. Only draft-side signals reach the live confidence rule. |
| [Simulator](../specaudit/policy_sim.py) and [search](../scripts/policy_search.py) | Rank policies on recorded positions using measured call costs. Training splits choose the fixed baseline and adaptive settings. |
| [Laptop engine](../specaudit/fast_engine.py) and [demo](../app/demo_core.py) | Greedy Qwen2.5 0.5B → 1.5B, both int4, on a 4 GB RTX 3050. The target checks proposals from either source. |

The [saved policy](../tier_l_results/fast_engine/chosen_policy.json) keeps drafting
while confidence is at least 0.80, up to four proposals. The token that triggers
stopping still goes to verification. Optional prompt lookup proposes up to eight
tokens from previous context. The fixed comparator is k = 2. CostAware is a separate
offline candidate. The [search log](../tier_l_results/policy_search/laptop_search.log)
puts ConfidenceStop, CostAware, SVIP and AdaEDL within 0.2 percentage points of one
another without lookup. The evidence supports adaptation over fixed k. It leaves the
ranking among adaptive rules unresolved.

**Before these changes** the full suite ran 289 tests. 285 passed on the
first run. Windows denied temporary-directory access for three source-hash tests
and one policy-search test. All eight tests in the affected groups passed on
rerun outside the sandbox. The timing analysis below uses existing GPU results.

## What the saved measurements support

The [laptop benchmark](../tier_l_results/fast_engine/unseen_bench.json) contains 30
distinct questions, two timing repeats and a 128-token cap. All four methods have
30 identical output verdicts in the file. The file retains only the last verdict per
method and question. These are geometric means of paired wall-clock ratios.

| Comparison | Gain | Questions faster | Exploratory 95% interval |
|---|---:|---:|---:|
| Adaptive vs fixed, lookup off for both | +4.42% | 24/30 | +2.83% to +6.03% |
| Adaptive vs fixed, lookup on for both | +4.02% | 26/30 | +2.18% to +5.84% |
| Adding lookup to adaptive | +1.50% | 10/30 | −1.55% to +5.95% |
| Adaptive with lookup vs fixed without lookup | +5.98% | 23/30 | +2.47% to +10.88% |

For each row, divide the two saved speedups within each question. Report
`100 × (geometric_mean(ratios) − 1)`. For the interval, reset Python's
`random.Random(0)` per row, draw 10,000 samples using `choices(ratios, k=30)`,
sort their gains and take entries 250 and 9,750 (one-based). This measures sensitivity
to the question mix. Raw repeat times are unavailable. Dropping the single largest
lookup gain changes the lookup-only estimate to −0.07%. Keep all questions in the
reported result and test lookup separately on fresh prompts.

### How much of the simulation gap remains with matched settings?

The original search pooled token throughput at a 160-token cap. The laptop benchmark
used a geometric mean at 128 tokens. Twenty questions had different lengths. For this
review I checked question order and IDs, then replayed the [30 frozen prompts](../tier_l_results/native/pos_laptop_unseen_ids.npz)
on CPU using [score](../scripts/policy_search.py) and the [laptop cost table](../tier_l_results/fast_engine/graph_ms_laptop.json).
I clipped the match, confidence, entropy, margin and output token arrays to 128,
preserved the prompt IDs and used the four settings above. All 30 lengths then
matched. For each comparison I took the geometric mean of per-question time ratios.

| Change | Replay gain | Recorded wall-clock gain |
|---|---:|---:|
| Adapt k, lookup off | +5.99% | +4.42% |
| Adapt k, lookup on | +4.70% | +4.02% |
| Add lookup to adaptive | +4.90% | +1.50% |
| Add both to fixed k | +11.18% | +5.98% |

Lookup has the largest discrepancy among the individual changes. The replay charges
no additional cost for catching up after copying. The live engine can require
several draft calls. Log these calls and compare their measured cost with the
prediction. Also align the first token from prefill and work beyond the final
token cap. This replay uses stored signals and adds no new GPU timings.

### What the T4 result measures

The [T4 run](../docs/audits/workloads-nfr3-2026-08-28.md) gives **1.697×** at fixed
k = 4, best among 2, 4 and 6. The [calculation](../scripts/measure_alpha.py)
divides measured tokens per step by `k × c + b(k)`, the draft and verification
costs in target-call units. This passes the historical modeled 1.5× gate on the
pooled workload. Direct T4 timings for adaptive decoding remain open.

### Can we reach 1.5× in actual use?

**The T4 target looks feasible for the pooled workload.** The first experiment
should time plain, fixed and adaptive generation on the same T4 before further
controller tuning. Count returned tokens, include prompt processing in request
latency, and report decode-only throughput separately.

I combined the [T4 component timings](../m2_results/tier_c/20260828T115900Z-v11/c_headline_int8.json)
at context 512 with the [96 saved requests](../m2_results/tier_c/20260828T134500Z-v14/alpha_workloads_int8.json).
At k = 4, a warm proposal takes 137.44 ms and verification takes 193.80 ms.
The 1,170 steps produced 3,980 tokens before truncation. The 40-token cap allows
at most 3,840 returned tokens. The logs omit exact EOS positions. Assuming all
requests reach the cap and using a warm 161.43 ms target call per output token,
the estimated ratio is `3840 × 161.43 / (1170 × 331.24) ≈ 1.60`.

| Four-token drafts | Steps | Estimated ratio | Extra time per step that still allows 1.5× |
|---|---:|---:|---:|
| HumanEval | 257 | 1.82× | 70.8 ms |
| MATH | 270 | 1.73× | 51.4 ms |
| GSM8K | 290 | 1.61× | 25.0 ms |
| MT-Bench | 353 | 1.33× | Needs 38.6 ms saved |
| All four | 1,170 | 1.60× | 22.0 ms |

This is a sensitivity calculation with fixed call costs. Prefill, actual context
lengths, synchronization and controller overhead can move the outcome. Even a
positive result against plain decoding leaves a second question: does adaptive
k beat the strongest fixed choice selected on separate data?

**The laptop has a different bottleneck.** On the 30 saved questions, I replayed
positions after the first token through position 128 using the laptop cost table.
For each position, minimize the cost of the current step plus the cheapest remaining
suffix. Try every k from 1 through 8, charge k draft calls and one verification,
and advance by the matching prefix plus one, clipped to the remaining output.
This uses future matches and excludes prefill and host overhead. With the model
as the sole proposal source, even this hindsight policy gives only **1.42×**
pooled over tokens. At the current 0.80 threshold and cap 4, the estimated draft
cost would have to fall from 3.63 to **2.05 ms** for 1.5×, holding all matches
and verification costs fixed. This is a diagnostic for these questions.

### Performance experiments in priority order

1. **Reduce draft latency.** The [T4 batch sweep](../docs/audits/c5-two-pairs-2026-08-28.md)
   suggests launch overhead. Test CUDA graph replay on the fp16 draft alone,
   keeping the INT8 target common to all methods. Compare the original and graphed
   draft at identical k. For greedy confidence stopping, keep the vocabulary on
   the GPU and return just the chosen token and confidence. Preserve full signals
   for the audit path. [PyTorch CUDA graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)
2. **Stop spending work near the output cap.** With r tokens remaining, allow at
   most r − 1 proposals and take a plain target step at r = 1. On the saved T4
   requests this removes 209 of 4,680 fixed proposals. Reproduce by summing
   `max(0, 5 - r)` over requests, with `r = 40 - sum(j + 1 for j in accepts[:-1])`.
   Measure elapsed time and check exact greedy output including EOS and partial
   rejection. Apply the same limit to both fixed and adaptive decoding.
3. **Choose the cheapest source for each step.** Compare plain decoding, prompt
   lookup and confidence-based drafting using only context, remaining budget,
   measured costs and draft-side information available before the decision.
   Price the cache work needed to resume drafting. A confidence value from a
   draft call already made cannot save the cost of that call. Test code edits
   and repetitive text separately from fresh chat. Keep the original workload mix
   for the main result. [Dynamic speculation](https://huggingface.co/blog/dynamic_speculation_lookahead)
   and [SuffixDecoding](https://arxiv.org/abs/2411.04975) provide relevant baselines.

## January delivery plan

Budget assumption from [plan 12](12-revised-plan-january.md) is 12 hours per week.
The estimates below total 66 hours including review time. Run GPU jobs one at a time.

### 17–24 December · Make the live comparison reliable · 12 h

- [x] Use a shared cap of eight for the [dashboard](../app/dashboard.py) and
  FastDemo. Reject unsupported settings before decoding.
- [x] Apply the lookup toggle equally to both policies. Label speed as tokens/s.
  Display the settings used for the last run and flag prompt truncation. Show both
  output checks. Label the T4 tab as a fixed-k estimate.
- [ ] Rehearse a short question, long input, code, Telugu and repeated text. Require
  exact token IDs for the int4 demo. Keep the reference engine's calibrated near-tie
  verdict separate from exact matches.

### 25 December–7 January · Make the result reproducible · 24 h

- [x] In [fast_bench](../scripts/fast_bench.py), save every repeat's order, elapsed
  time, token count, output digest and verdict. Rotate plain decoding too.
- [ ] Run a complete five-order cycle for plain and the four saved methods. Retain every
  mismatch and investigate it before publishing a speed claim.
- [x] In [position_corpus](../scripts/position_corpus.py), persist prompt token IDs,
  sampling seed and prompt digest. The legacy search fallback reconstructs prompts
  with seed 0. Verify old files still replay. Expose the split seed in policy search.
- [x] Correct the search uncertainty calculation. Report split variability separately
  and use a paired prompt bootstrap on a locked holdout for the primary interval.
- [ ] Reproduce seed 0, repeat selection with split seed 1 and record both choices.
  A new split checks selection stability. For generalization, reserve at least 80
  distinct prompts, check overlap by ID and text, and freeze settings before timing.
  The 380-prompt search used all 80 MT-Bench prompts. Keep that workload as a
  repeatability check and use fresh chat questions for generalization.

### 8–21 January · Test what earns the gain · 20 h

- [ ] Compare confidence, entropy and margin on identical splits with equal tuning
  budgets (A1). Keep the target-side leakage bound offline at T = 0.7 (A5).
  Report negative and null results alongside gains.
- [ ] Extend [simulation validation](../scripts/validate_sim.py) to the actual four
  methods. The [existing check](../tier_l_results/fast_engine/validate_sim.json)
  used k = 4 and threshold 0.5 with cap 8. All 30 adaptive texts matched, but zero
  full adaptive step sequences matched. Compare first differing step, cache catch-up
  work, total calls and elapsed time before crediting the gap to synchronization.
- [ ] Test one improvement using training prompts only. Compare unconditional lookup
  with lookup restricted to longer context matches. Count hits, accepted copies,
  catch-up calls and elapsed time. Keep a change only if it improves paired time
  on fresh data with exact output. Preserve the original benchmark as a baseline.

### 22–31 January · Freeze the review build · 10 h

- [ ] Record dependency versions and model revisions, run the full suite, G1 and
  rollback mutations, then cold-start the demo from the documented setup. Save the
  commit, environment, test counts and any skips with the review results.
- [ ] Prepare one results table with separate rows for laptop timings, simulated
  policy gains and modeled T4 improvement. Include the slowest case, output verdicts
  and workload mix. If a gain disappears, report it and demonstrate automatic k
  selection with the measured trade-off.

## February–April research plan

1. **February · Freeze the audit scope before collection.** [ADR-0001](../docs/adr/0001-scope-cut-to-audit-plus-controller.md)
   cut GPTQ and tree speculation. The [original design](06-experimental-design.md)
   and handoff still describe 26 cells. The proposed paper scope uses the
   existing Qwen 0.5B → 1.5B NF4 traces and replicate on Llama 3.2 1B → 3B NF4.
   This gives 16 core cells across two sides, two aggregations, two temperatures
   and two pairs. Document the Qwen pair change from ADR-0001, list omitted cells
   and keep the original 4/26 status in the historical record. Treat Qwen 7B INT8
   as the speed experiment. Record any scope amendment before adopting it.
2. **February · Fill the largest evidence gaps first.** All 15 local Parquet files
   match their manifest hashes and sum to 13,802 stored steps against 50,000.
   The 117 steps in `pilot-tier-l` and `cell-t00` agree on every shared field except
   run ID. Counting that repeat once leaves 13,685 steps before further eligibility
   checks. Start with the same 80 four-workload prompts
   as `n80-t07` at T = 0, then collect both temperatures for Llama. Verify IDs,
   schemas and hashes. Budget remaining steps from observed yield, tracking unique
   prompts, decode seeds and repeated runs separately. Report any shortfall.
3. **March · Measure T4 throughput directly.** Run the [T4 benchmark](../scripts/kaggle_benchmark.py)
   with the graphed draft and INT8 target. The [Kaggle checklist](../KAGGLE_RUN_CHECKLIST.md) covers trace collection.
   Gate on output correctness, warm up each method, disable tracing, synchronize
   timing boundaries and balance run order. Choose fixed k on training data.
   Compare plain, fixed and adaptive on the same raw prompts across the four workloads.
   Report tokens/s, time per request and paired intervals by workload and pooled.
4. **April · Write from the frozen results.** Report signed correlations with their
   aggregation, clustered intervals, decode-seed sensitivity and BH-FDR correction.
   Check sampled output distributions at positive temperature using the planned
   TV/KS protocol. Include failed hypotheses, limited model coverage and the
   distinction between statistical agreement and exact greedy output.
