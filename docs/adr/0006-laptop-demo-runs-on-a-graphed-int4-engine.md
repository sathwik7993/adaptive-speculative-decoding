# The laptop demo runs on a CUDA-graph int4 engine, and shows laptop wall-clock

The live demo no longer decodes through `specaudit.engine` (eager PyTorch, bitsandbytes
NF4). It runs on `specaudit.fast_engine`: every model call is a captured CUDA graph on a
static cache, weights are int4 for PyTorch's tinygemm kernel (`specaudit.int4`), and
attention reads only the length bucket in use. The pair is `laptop` (Qwen2.5-0.5B
draft, Qwen2.5-1.5B target, both int4). Because every arm, plain decoding included,
runs on the same engine, the dashboard shows real laptop words/second, labelled as this
machine.

## Why

On the RTX 3050 laptop the eager path was launch-bound, not compute-bound. A draft step
cost 54 ms and a target step 62 ms (c = 0.86), and verifying 1 or 12 tokens cost the same.
At c = 0.86 speculation loses to plain decoding at every draft length, so no draft-length
policy could ever show a win on the demo machine. Measured on the new engine
(`tier_l_results/fast_engine/graph_ms_laptop.json`): target 7.3 ms, draft 3.6 ms,
verify k=4 8.5 ms.

## Consequences

- **The laptop target is a different model** from the T4 NF4 target. Its reference
  output is its own greedy decode, never the bf16 or NF4 model's. Speculative decoding
  is lossless relative to whichever target verifies.
- The T4 results (plan/06 section 6, the oracle-k audit) are unchanged and still come
  from `specaudit.engine`. The paper's wall-clock claims stay T4 claims.
- Laptop wall-clock is now a fair *comparison between policies*, because the policies
  share everything else. It is still not a benchmark *machine*, and it is labelled as such.
- Before timing: one GPU job at a time, charger connected. A concurrent job and battery
  mode both produced invalid numbers on 22 Oct 2026.
- `fast_engine` depends on a transformers 5.16 detail: `StaticLayer.update` writes at its
  own on-device `cumulative_length` counter and ignores `cache_position`. The engine resets
  that counter inside the graph. `tests/test_fast_engine.py` fails loudly if this changes.
- ADR-0005 still applies. The int4 engine's own noise floor is measured by
  `scripts/measure_fast_noise.py`, not assumed.
