# Scope cut to audit + controller, two model pairs, no tree speculation

The plan was costed at ~525–575 hours against a solo student's ~12 h/week. We cut to
**C1 (audit) + C3 (controller) + C4 (correctness)**, dropping the draft hidden-state probe (C2),
the live SpecKV/AdaEDL reproductions, and ablations A2–A4. We also drop the
**TinyLlama-1.1B → Llama-2-7B-GPTQ pair** and **tree speculation** entirely, leaving two pairs:
Llama-3.2-1B → 3B (calibration; fits the 4 GB laptop) and Qwen2.5-0.5B → 7B-INT8 (the speed pair).

## Considered options

- **Audit-only (C1 + C4), ~295 h** — strongest paper, but no working system. Rejected: the college
  assesses a working demo.
- **Keep the full plan** — rejected: discovers the ~1.5× overrun in February, with nothing finishable.
- **Audit + controller (chosen), ~350 h** — has a demo, keeps the headline, needs the cuts above.

## Consequences

- The **compression confound is already answered** by SpecKV's own Table 2 (−0.549 / −0.559 / −0.567,
  flat across FP16/INT8/NF4), so dropping the GPTQ arm costs nothing.
- The SpecKV **anchor cell is already banked on CPU** — its published table reproduces exactly
  (d = 0.000) from released data — so the Llama pair is needed for engine calibration, not for
  external calibration.
- We **lose the ability to reproduce Acceptance Dynamics' exact configuration**. Their cell differs in
  side *and* aggregation *and* structure simultaneously, so it was never a clean anchor; we infer
  their −0.18 rather than reproduce it. This belongs in the paper's threats-to-validity section.
- Dropping tree speculation removes the largest single block of engine complexity and the
  `gptqmodel` dependency and gated Llama-2 licence request along with it.
