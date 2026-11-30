# Controller pilot - `tier_l` pair, 12 GSM8K prompts, greedy

**PILOT, NOT A RESULT.** n = 12 prompts, against this project's own n >= 80 bar. The
threshold is tuned in-sample on these same 12, so every gain below is optimistic. The
held-out estimate from `docs/audits/oracle-k-gap-2026-09-09.md` is the honest one.

Pair `tier_l` (Qwen2.5-0.5B fp16 draft, Qwen2.5-1.5B NF4 target), k_max = 4, T = 0,
48 tokens per prompt, 576 tokens emitted by every policy.
`[OURS]` Counts only. Wall-clock on Tier L is never a benchmark (traps #9, #12); `c` is
a swept parameter exactly as in `scripts/oracle_k.py`.

| policy | draft fwd | steps | IF c=0.20 | IF c=0.30 | IF c=0.40 |
|---|---|---|---|---|---|
| fixed k=4 | 736 | 184 | 1.7391 | 1.4229 | 1.2040 |
| stop tau=0.30 | 680 | 183 | 1.8056 (+3.8%) | 1.4884 (+4.6%) | 1.2659 (+5.1%) |
| stop tau=0.50 | 601 | 215 | 1.7184 (-1.2%) | 1.4571 (+2.4%) | 1.2648 (+5.1%) |
| **stop tau=0.60** | 542 | 206 | **1.8321 (+5.3%)** | **1.5627 (+9.8%)** | 1.3623 (+13.2%) |
| stop tau=0.70 | 510 | 217 | 1.8056 (+3.8%) | 1.5568 (+9.4%) | 1.3682 (+13.6%) |
| stop tau=0.80 | 482 | 226 | 1.7866 (+2.7%) | 1.5542 (+9.2%) | **1.3754 (+14.2%)** |
| stop tau=0.90 | 461 | 239 | 1.7391 (+0.0%) | 1.5266 (+7.3%) | 1.3604 (+13.0%) |

`[FACT]` The shape predicted offline holds: the gain rises steeply with `c`, and the
best threshold rises with it too.

`[OURS]` **Fewer draft passes is not the win.** tau = 0.90 does 37% less draft work than
fixed k=4 and gains **nothing** at c = 0.20, because stopping early costs extra steps and
each step costs a full target pass. The first version of this measurement reported the
draft saving alone and was wrong by that whole mechanism.

## Equivalence - the safety property

`[FACT]` Against **pure target decoding** (ADR-0004), noise floor 0.29 for NF4:

| policy | exact | tie-explained | **defects** |
|---|---|---|---|
| fixed k=4 | 7/12 | 5 | **0** |
| stop tau=0.30 | 8/12 | 4 | **0** |
| stop tau=0.60 | 8/12 | 4 | **0** |
| stop tau=0.90 | 7/12 | 5 | **0** |

`[FACT]` Every divergence sits at a tie-breakable position - logit gaps of 0.1250 and
0.0000 against a floor of 0.2900 - and the **comparator diverges at the same rate**.

`[OURS]` So the guarantee to state is **tie-adjusted exact match, ADR-0005's standard and
G1's**, not byte-identical: on an NF4 target, argmax at a near-tie is a coin flip between
computation paths, and changing k changes the path. On an fp16 pair the output IS
byte-identical - `tests/test_controller.py` asserts exactly that on the real model.

Reproduce: `python tier_l_results/controller_pilot/run_pilot.py` and
`equivalence_check.py`, from the repo root.
