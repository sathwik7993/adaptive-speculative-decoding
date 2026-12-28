# Evaluation log

## 28 December 2026 · Test the target before comparing speeds

The [fused draft run](tier_l_results/fast_engine/dec28_fused_draft.json) kept
target prefill eager and gave the draft the prompt and first committed token in
one CUDA graph. For prompts of at most 127 tokens, a warmed graph selects the
last real position before projecting vocabulary logits. Longer inputs retain
the existing path. The Rust index supplied lookup proposals. The target
checked every proposal. All 30 plain outputs matched the frozen reference
and all 90 speculative outputs matched plain decoding.

| Method | Speed relative to plain | Questions faster | Draft calls after prefill |
|---|---:|---:|---:|
| Fixed 2 | 1.129× | 26/30 | 2,675 |
| Adaptive 0.80, cap 4 | 1.178× | 29/30 | 2,398 |
| Adaptive with lookup 8 | 1.209× | 29/30 | 2,044 |

Adaptive without lookup beat fixed 2 by 4.34% (24/30). Adding lookup won on
13/30, with a paired 95% interval of −0.30% to +6.81%. Keep lookup optional.
Plain decoding delivered 135.8 tokens/s pooled versus 164.4 with adaptive
lookup. Across separate runs the latter took 19.36 s versus 19.44 s for
the control below, saving 28 draft calls. The per-question geometric mean
gain over control was 1.51%. This is exploratory. The runs had different
method counts and timing orders. A CPU test process was started and stopped
during the fused run before it was observed using the GPU. Repeat under
isolated conditions before attributing that small difference to the code.

The [eager target control](tier_l_results/fast_engine/dec28_eager.json) reproduced all
30 plain answers from the 17 December controller test. The adaptive method with
lookup also matched every answer and reached 1.192× plain decoding in one pass
(29/30 wins). Across all 3,184 tokens the pooled rates were 136.4 and 163.8
tokens/s for plain and adaptive with lookup respectively. The slowest question
was translation at 0.974×. These are single-run measurements.

**Two rejected experiments.** Both [chunked target graphs](tier_l_results/fast_engine/rejected/dec28_target.json)
and [single-pass target graphs](tier_l_results/fast_engine/rejected/dec28_single_pass.json)
matched the first token on every question. Each reproduced only 11 of 30 complete
reference answers. Even though speculative outputs matched their own plain runs,
both experiments changed the target. Exclude them from speed comparisons. Changing
the prompt mask alone did not resolve the differences. The active target retains
its eager prompt path.

The benchmark now checks plain answer hashes against the previous controller
run automatically on the full 128-token laptop workload. Use `--reference` for
other matched runs. Compare the prompt list, model names, chat formatting,
token limits, prompt lengths and output hashes. Inspect failures before using
any ratios. Run one GPU process at a time.

```powershell
python scripts/eval_report.py tier_l_results/fast_engine/dec28_eager.json --reference tier_l_results/fast_engine/december_controller.json
python scripts/eval_report.py tier_l_results/fast_engine/dec28_fused_draft.json
python scripts/fast_bench.py --separate-draft-prompt --repeats 3 --arms fixed:2 conf:0.8,4 --out tier_l_results/fast_engine/next_separate.json
python scripts/fast_bench.py --repeats 3 --arms fixed:2 conf:0.8,4 --out tier_l_results/fast_engine/next_fused.json
```

## 17 December 2026

## Laptop results

The RTX 3050 Laptop GPU ran greedy Qwen2.5 0.5B → 1.5B, both int4, on the
[same 30 questions](scripts/unseen_questions.py) with a 128-token maximum.
Each ratio is the geometric mean of per-question speedups over plain decoding.
Timing includes prompt processing and excludes model loading, warmup and tokenization.

| Run | Repeats | Fixed 2 | Adaptive | Fixed 2 + lookup | Adaptive + lookup |
|---|---:|---:|---:|---:|---:|
| [October](tier_l_results/fast_engine/unseen_bench.json) | 2 | 1.087× | 1.135× | 1.108× | 1.152× |
| [December, eager draft prompt](tier_l_results/fast_engine/december_30.json) | 1 | 0.940× | 0.971× | 0.971× | 0.984× |
| [December, graphed draft prompt](tier_l_results/fast_engine/december_prefill.json) | 1 | 1.076× | 1.121× | 1.117× | 1.153× |
| [December, controller check](tier_l_results/fast_engine/december_controller.json) | 3 | 1.063× | 1.115× | — | — |

**Three-repeat check completed 17 December at 23:19 IST.** With lookup off,
adaptive beat fixed on 28/30 questions by **4.86%** overall (paired 95% bootstrap
interval across questions +3.73% to +5.99%). Each method ran once in each
timing position per question. All 180 speculative outputs matched plain decoding
and the earlier graph run. The first question had unusually variable timings
and remains included. The headline uses per-question median times. Calculated
separately by repeat, gains were +4.32%, +4.56% and +1.52%.

The controller used threshold 0.80 and cap 4. Lookup copied up to 8 tokens.
All 120 speculative outputs in each single-repeat December run matched the target exactly.
Target hashes agreed across runs. October retains the last verdict only.
The graph run also optimized last-row logits. These separate runs cannot
isolate the two changes or establish a speed record over October.

## What saved time in the graph run?

| Change | Gain | Paired 95% interval | Wins |
|---|---:|---:|---:|
| Adaptive over fixed, lookup off | +4.14% | +2.18% to +5.95% | 25/30 |
| Adaptive over fixed, lookup on | +3.23% | +0.86% to +5.46% | 23/30 |
| Add lookup to adaptive | +2.89% | −0.43% to +7.31% | 22/30 |

Without lookup, adaptation reduced draft calls after prefill from 2,705 to
2,428 and target calls from 1,390 to 1,357 across 3,184 output tokens.
Adding lookup reduced draft calls to 2,072. The combined method lost to plain
decoding on translation (0.944×) and chat (0.991×). Lookup remains optional.
Intervals resample paired questions 4,000 times, NumPy seed 0. One repeat
cannot measure timing variation. Treat these prompts as a regression set.

## Offline results

The [Rust planner](tier_l_results/native/december_plans.json) agreed with Python
at all 62,295 positions from 410 prompts and took 4.89× less time by median
over six alternating runs. This measures CPU lookup preparation only.

The [first seed 1 replay](tier_l_results/policy_search/december_seed1.json) used
historical step accounting and caps through 12. The [updated replay](tier_l_results/policy_search/december_fast_seed1.json)
uses caps 4, 6 and 8, charges the first token as a plain call and reserves
the final verification token at the budget limit. Across ten splits on 380
prompts it chose fixed 2 and confidence 0.90 with cap 8 without lookup every
time. Estimated gain was 6.98% (range 6.75% to 7.19%). SVIP gained 6.97%.
The simulator uses a 160-token cap and approximates prompt and catch-up costs.

## Resume and maintain

The first command checks the completed run. Use fresh filenames
for new runs. Save mismatches and exclude affected methods from speed claims.

```powershell
python scripts/eval_report.py tier_l_results/fast_engine/december_controller.json
python scripts/fast_bench.py --tokens 128 --repeats 3 --arms fixed:2 conf:0.8,4 --out tier_l_results/fast_engine/next_controller.json
python scripts/fast_bench.py --tokens 128 --repeats 5 --out tier_l_results/fast_engine/next_all.json
python scripts/bench_native.py plans --out tier_l_results/native/next_plans.json
python scripts/policy_search.py --positions tier_l_results/native/positions_laptop_ids.npz --holdout tier_l_results/native/pos_laptop_unseen_ids.npz --cost tier_l_results/fast_engine/graph_ms_laptop.json --k-max 4 6 8 --splits 10 --split-seed 1 --json tier_l_results/policy_search/next_seed1.json
python scripts/make_kaggle_bundle.py --session benchmark --out t4_benchmark_cell.py
```

Run one GPU job at a time. Use `--eager-draft-prefill` for a controlled
comparison. The dashboard reads validated saved laptop files automatically.
The [T4 estimate](docs/audits/workloads-nfr3-2026-08-28.md) of 1.697× uses
fixed k = 4. The T4 bundle compares plain, fixed 4 and confidence 0.80 cap 8
on 96 raw prompts at 40 tokens. Direct measurement of the 1.5× goal remains open.
