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

## What each tab shows

| Tab | What the panel sees |
|---|---|
| Live demo | Any question, decoded three ways. Real words/second on this laptop for each, speed-up over normal decoding, and "ours vs fixed k". Words coloured: green = small model's draft, kept; purple = copied from the context, kept; blue = the big model's own word; red = rejected. A chart of the draft length chosen at each step, and a green **Output check** banner |
| 30 unseen questions | The benchmark on questions the controller was never tuned on (facts, essays, jokes, code, maths, Hindi, Telugu): speed-up per question, and "same answer 30/30" |
| Measured on T4 GPU | The Kaggle numbers: 1.70x [1.61, 1.78], c = 0.201, per workload. Plus what one model call costs on our laptop engine |
| Correctness | The safety rule and a **Run tests** button (sampler, controller, simulator, copy drafting) |
| How it works | Draft, decide, verify, repeat - and why the engine is fast on a laptop |

## Headline numbers (all measured 22 Oct 2026)

| What | Number | Source |
|---|---|---|
| Big-model step, eager PyTorch -> our engine | 62 ms -> **7.3 ms** (8.5x) | `tier_l_results/policy_search/step_ms.json`, `tier_l_results/fast_engine/graph_ms_laptop.json` |
| Adaptive vs best fixed k, held out, simulated | **+7.0%** [+6.5, +7.5]; with copy **+13.9%** | `tier_l_results/policy_search/laptop_search.log` |
| Same, on the 30 unseen questions, simulated | **+7.0%**, faster on 28/30; with copy **+12.4%** | same log, OUT-OF-DOMAIN block |
| Real laptop wall-clock, 30 unseen questions | fixed k=2 **1.09x**, ours **1.14x**, ours + copy **1.16x** over normal; ours beats fixed k on 24/30 | `tier_l_results/fast_engine/unseen_bench.json` |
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

- **Speed is real but modest on a laptop.** On this GPU a small-model step costs half a
  big-model step (c = 0.50; on a T4 it is 0.20), so speculation gives about 1.1-1.2x here
  and 1.70x on the T4. The *comparison* between methods is fair: all three share the
  engine, graphs are recorded before timing, and each arm gets an untimed warm-up.
- **The simulator promised more than the wall clock delivers** (+12% vs +6% with copy).
  The difference is the CPU-GPU sync per drafted token, which the simulator does not
  charge. The simulator's step and token counts match the live engine within 2%
  (`tier_l_results/fast_engine/validate_sim.json`).
- **Our controller does not win every question**: 24 of 30, worst case -5%. The panel
  sees both numbers.
- **Why "word-for-word the same"?** On this engine, verifying k tokens at once and
  decoding one at a time give bit-identical logits (measured: max difference 0.0 over
  2338 positions, `tier_l_results/fast_engine/noise_floor.json`). So any difference would
  be a bug, never a tie.
- **The laptop target is an int4 model**, not the NF4 one used on the T4 (ADR-0006). Its
  reference answer is its own greedy output.
- **The demo never needs Rust.** The optional Rust extension (ADR-0007) only speeds up
  prompt lookup, and that only matters on long prompts, which the demo does not use; the
  demo runs the same with or without it. The policy-search speed-up (633 s to 77 s) came
  from plain-Python fixes, not from Rust. Why Rust is not in the engine: the engine is GPU-bound
  (`tier_l_results/native/RESULT.md`).

## Code

- `specaudit/fast_engine.py`: the CUDA-graph engine (static cache, bucketed attention,
  draft catch-up, copy drafting). `tests/test_fast_engine.py`, 13 tests.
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
