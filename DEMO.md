# Final review demo

The product is a live web app on the laptop GPU (RTX 3050, 4 GB). A panel member types
any question, and the app answers it three ways on the same engine: normal decoding
(the big model alone), the usual fixed draft length, and our adaptive controller. It
shows the real speed of each on this laptop and checks that the answer is word-for-word
the same as the big model alone.

## Start it

Double-click `run_demo.bat`, or run this from the repo root:

```
python -m streamlit run app/dashboard.py
```

Then open http://localhost:8501 (localhost only, NFR-27). The first **Run** loads both
models and records the CUDA graphs: about 70 seconds, once. After that a run takes a few
seconds.

**Before the panel arrives:** plug in the charger, close LM Studio, Antigravity, ChatGPT
and other heavy apps, start the app, and press **Run** once. The app uses at most 3 GB of
the 4 GB GPU (`specaudit.loading.cap_gpu_memory`), so the laptop stays responsive.

## Settings for a fair live comparison

Set **Fixed k** to 2, the adaptive threshold to 0.80 and the adaptive limit to 4.
Leave **prompt lookup off** for the first comparison. Turning it on enables
copying for both methods. The sliders stop at 8 because the target verifies up to
9 tokens per call. The dashboard shows the settings for the last completed run.
Check both output verdicts before discussing speed.

## What each tab shows

| Tab | What the panel sees |
|---|---|
| Live demo | Three decodes of the same question, tokens/s, speed ratios, a draft length chart and an output check. Green marks accepted drafts, purple marks accepted copies, blue marks target tokens and red marks rejected proposals. |
| 30 unseen questions | The benchmark on questions the controller was never tuned on (facts, essays, jokes, code, maths, Hindi, Telugu): speed-up per question, and "same answer 30/30" |
| T4 estimate | Fixed k = 4 estimate from Kaggle step costs and acceptance, 1.70× [1.61, 1.78], c = 0.201. The laptop call timings appear below it. |
| Correctness | The safety rule and a **Run tests** button (sampler, controller, simulator, copy drafting) |
| How it works | Draft, decide, verify, repeat - and why the engine is fast on a laptop |

## December results

Select **december_prefill** to compare all four methods. Adaptive decoding reached
1.121× plain decoding with lookup off and 1.153× with lookup on. Every output
matched. See [EVALS.md](EVALS.md) for repeat counts, timing variability and the
earlier run in which all four methods fell below plain decoding.

## Historical results from 22 October

| What | Number | Source |
|---|---|---|
| Big-model step, eager PyTorch -> our engine | 62 ms -> **7.3 ms** (8.5x) | `tier_l_results/policy_search/step_ms.json`, `tier_l_results/fast_engine/graph_ms_laptop.json` |
| ConfidenceStop vs fixed k = 2 without lookup, simulated across 10 splits | **+6.87%** with cap 8, **+13.88%** with lookup and cap 4 | `tier_l_results/policy_search/laptop_search.log` |
| Same comparison on the 30 unseen questions, simulated | **+6.47%** with cap 8, **+12.43%** with lookup and cap 4 | same log, OUT-OF-DOMAIN block |
| Real laptop wall-clock, 30 unseen questions | Over plain decoding, fixed k = 2 **1.087×**, adaptive **1.135×**, fixed with lookup **1.108×**, adaptive with lookup **1.152×** | `tier_l_results/fast_engine/unseen_bench.json` |
| Same answer as the big model alone | **30/30** for every method | same file |

## Suggested 5-minute script

1. **How it works** tab: the idea in four steps (1 min).
2. **Live demo**: run an example. Point at the green banner, the three speeds, and the
   chart - the bars change height because the controller picks k per step (1.5 min).
3. Ask a panel member for a question and run it (1 min).
4. **30 unseen questions**: "it was never tuned on these, and the answer is the same on
   all 30" (1 min).
5. **Correctness**: press **Run tests** (30 s).

## Honest notes for questions

- **The controller's gain depends on the comparison.** In October, with lookup off, adaptive
  beats fixed k by 4.42% and wins 24/30. With lookup on for both, it gains 4.02%
  and wins 26/30. The largest slowdown without lookup was 5.36%.
- **The simulation overestimates the combined gain.** The original simulation used
  a 160-token cap and pooled throughput. The [matched replay](plan/15-december-update.md)
  used the laptop's 128-token cap and geometric mean. Adaptive with lookup beat fixed
  without lookup by 11.18% in that replay and 5.98% on the laptop.
- **Why "word-for-word the same"?** On this engine, verifying k tokens at once and
  decoding one at a time give bit-identical logits (measured: max difference 0.0 over
  2338 positions, `tier_l_results/fast_engine/noise_floor.json`). So any difference would
  be a bug, never a tie.
- **The laptop target is Qwen2.5-1.5B int4.** Its reference answer is its own greedy
  output. The T4 estimate uses Qwen2.5-7B INT8.
- **Rust is optional.** The demo displays the active lookup backend. Rust also
  prepares offline lookup plans. Those CPU timings are separate from GPU generation.

## Code

- `specaudit/fast_engine.py`: the CUDA-graph engine (static cache, bucketed attention,
  draft catch-up, copy drafting). See `tests/test_fast_engine.py`.
- `specaudit/int4.py`: int4 weights on PyTorch's tinygemm kernel, fused projections, fused
  RMSNorm. `tests/test_int4.py`, 9 tests.
- `specaudit/ngram.py` and `specaudit/policy_sim.py`: copy drafting and the exact T = 0
  simulator. `tests/test_ngram.py`, `tests/test_policy_sim.py`.
- `app/demo_core.py` (`FastDemo`): the logic; `app/dashboard.py`: the UI only.
- `rust/specaudit_rs` + `specaudit/_native.py`: optional Rust `NgramIndex` (ADR-0007).
  `tests/test_native_parity.py`, `tests/test_native_dispatch.py`.
- Scripts that produced every number above: `scripts/measure_graph_ms.py`,
  `scripts/position_corpus.py`, `scripts/policy_search.py`, `scripts/validate_sim.py`,
  `scripts/measure_fast_noise.py`, `scripts/fast_bench.py`.
