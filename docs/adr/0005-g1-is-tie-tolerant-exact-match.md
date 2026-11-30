# G1 is tie-tolerant exact-match, not bare exact-match

The G1 correctness gate compares speculative output against pure target decoding at T=0.
A divergence counts as a **failure only when the target had a clear preference** at that
position. Where the target's own top-2 logits are closer together than the numerical
difference between computation paths, the two disagree by coin-flip and that is not a
defect. `specaudit.equivalence.compare` makes the distinction; the gate reports both
exact-match and tie-adjusted match.

## Why

Speculative decoding is lossless: the emitted distribution equals the target's. At T=0
that becomes "emit the argmax", and **argmax is discontinuous** — an arbitrarily small
perturbation flips it. The speculative path computes target logits over a k+1 token
window; the reference decodes one token at a time. Different reduction orders, different
rounding, same mathematics.

The tolerance is **measured per configuration, never assumed**. It depends on the model
pair, the quantisation and the kernels:

| Configuration | median inter-path difference | p99 | tie-breakable positions |
|---|---|---|---|
| Qwen2.5-0.5B fp16 | 0.027 | ~0.05 | 3.3% |
| Llama-3.2 1B/3B **NF4** | **0.141** | **0.281** | **5.4%** |

`[FACT]` **NF4 is ~5x noisier than fp16**, with a maximum inter-path difference of 1.25
logits. Applying the fp16 figure to the NF4 pair produced a false G1 failure on
26 Aug 2026 — the divergence gap was 0.0625, below even the NF4 *median*.
`specaudit.equivalence.noise_floor_for` therefore refuses to guess; run
`scripts/measure_noise_floor.py` for any new configuration.

Measured on Qwen2.5-0.5B over 368 greedy positions:

| | |
|---|---|
| Exact ties (top-2 gap == 0) | **0.54%** |
| Within the observed inter-path difference (~0.05) | **3.26%** |
| Median top-2 gap | 2.0 |
| **P(a 48-token generation contains at least one)** | **~80%** |

The first G1 run scored 7/8 prompts, which is exactly what that predicts. The one failure
was traced to a position where the target's top-2 gap was **0.00000** — a genuine tie.

## Consequences

- **`plan/06` section 10's "100% exact-match, hard halt" is unachievable in principle at
  fp16** and must be restated. A bare exact-match gate fails ~80% of the time *on correct
  code*, which would send a student hunting a KV-rollback bug that does not exist. It very
  nearly did.
- **C4 (distributional equivalence) becomes the primary correctness evidence**, not the
  secondary check `plan/03` treats it as. TV distance and KS at T>0 are robust to this;
  argmax at T=0 is not. The project's most defensible losslessness claim is the
  distributional one.
- This is a **publishable observation in its own right**. The literature asserts
  "provably identical output" and verifies it with exact-match at T=0 — the single setting
  where the property is numerically fragile. Belongs in the paper.
- Tests comparing two computation paths must be tie-tolerant, or they encode a false
  expectation. See `tests/test_engine.py::TestPartialAcceptance`.
- **The noise floor is a control variable and belongs in every trace record**, alongside
  tier and target quantisation (`plan/04` section 6). Without it, an exact-match rate
  cannot be interpreted.
- **This is a mechanism by which compression affects apparent losslessness**, and the
  audit did not anticipate it. Compression is confound #6; a paper reporting exact-match
  at T=0 across compression levels would see compression-dependent losslessness and could
  easily attribute it to the algorithm rather than to argmax instability under
  quantisation noise. Worth stating explicitly in the write-up.
