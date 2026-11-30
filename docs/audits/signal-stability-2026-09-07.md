# The top-2 margin is unstable exactly where it is informative

**Status: a measured limit on one of the seven candidate signals, found while wiring the
trace corpus. It changes how `margin` may be reported, not whether it may be used.**
Measured 7 September 2026 on Tier L (RTX 3050, 4.29 GB), Qwen2.5-0.5B-Instruct fp16,
self-pair, k=4, 256 per-token observations.
Instrument: [`scripts/probe_signal_stability.py`](../../scripts/probe_signal_stability.py).
Raw: [`tier_l_results/signal_stability.json`](../../tier_l_results/signal_stability.json).

---

## 1. The question, and why it was asked at all

`[OURS]` It was not on the roadmap. It surfaced because a new test — "the cached engine
and the uncached oracle must agree on every traced signal" — **failed**, at a tolerance
of 1e-4, on a step where the two paths emitted **identical tokens**.

ADR-0005 already established that the target's **argmax** is discontinuous: two paths
differing only in fp16 rounding can pick different tokens at a near-tie, and that is not a
defect. Entropy, confidence and margin are **continuous**, so they never diverge — they
drift. `[OURS]` That makes the failure mode quieter, and for this project more dangerous:
every correlation the audit reports is computed from these numbers. A signal that moves
under a change that should not matter bounds how finely the audit can slice, and nothing
in the project had ever measured that.

Trap #8's rule, applied to signals rather than logits: **measure the floor per
configuration, never assume one.** The probe holds the token stream fixed — the cached
path drives it, the oracle recomputes the same context — so the only variable is the KV
cache. **0 proposal-token mismatches across all 256 observations**, so the comparison is
not confounded by divergent tokens.

---

## 2. What was measured

`[FACT]`

| signal | \|Δ\| p95 | rel. max | share rel > 10% | median value | median value where rel > 10% |
|---|---|---|---|---|---|
| draft entropy | 0.0110 | 3.20% | **0.0%** | 0.923 | — |
| draft confidence | 0.0038 | 1.44% | **0.0%** | 0.722 | — |
| **draft margin** | 0.0060 | **33.2%** | **2.3%** | 0.600 | **0.0122** |
| target entropy | 0.0102 | 4.04% | **0.0%** | 0.922 | — |
| target confidence | 0.0037 | 2.18% | **0.0%** | 0.722 | — |
| **target margin** | 0.0059 | **101.2%** | **2.3%** | 0.599 | **0.0106** |
| p_target/p_draft | 0.0105 | 2.80% | **0.0%** | 1.000 | — |

---

## 3. The finding

`[FACT]` **The absolute drift is the same order for every signal** — p95 between 0.0037
and 0.0110, margin sitting in the middle of that range. Margin is not a noisier
measurement than the others.

`[FACT]` **The relative drift is not.** Margin is the only signal that ever moves by more
than 10% of its own value, and it does so on **2.3% of positions**. At those positions its
median value is **0.0122**, against **0.600** across all positions — **49× smaller**.
`target_margin`'s relative drift reaches **101.2%**: the change exceeds the quantity.

`[OURS]` The mechanism is arithmetic, not a bug. Margin is `top-1 − top-2`, a difference
of two nearly equal fp16 numbers. When the top two are close, the leading digits cancel
and what survives is rounding. **The instability is not spread across the signal; it is
concentrated exactly at the near-ties** — the positions where acceptance is a coin flip
and where a margin signal would carry the most information if it carried any.

`[OURS]` **2.3% is a number this project has seen before.** ADR-0005 measured near-ties at
about **3% of greedy positions**, by a different instrument (top-2 logit gaps against a
measured noise floor). `[OURS]` **Two cautions before that is called a replication, and
both matter.** The 10% threshold is arbitrary — a different cut moves 2.3% up or down, so
the agreement is qualitative, not numerical. And the draft and target rows above are **not
two independent observations**: this ran on the self-pair, so they are the same model
measured twice, which is why they agree to the same 2.3%. What the coincidence supports is
the *mechanism* — margin instability is concentrated at near-ties, and near-ties are a few
per cent of positions — not the value.

---

## 4. What follows from it

`[OURS]`

- **Compare traced signals on an ABSOLUTE scale.** A relative tolerance manufactures
  failures at near-ties, which is what the new test did before it was corrected. The
  measured tolerance is now recorded as `MEASURED_SIGNAL_DRIFT` in
  `specaudit/equivalence.py`, reached through `signal_drift_for()`, which refuses to guess
  for an unmeasured configuration — the same contract as `noise_floor_for`.
- **`margin` stays in the audit, and gets reported with its instability.** Removing it
  would be the wrong lesson: its median stability (0.068%) is as good as anything else's.
  What cannot be done is to trust an individual small margin, or to bin by margin near
  zero without saying that the bin's boundary is inside the noise.
- **This bounds the SIGNAL, not the engine.** The engine's guarantee (G1: identical
  tokens) is untouched — 0 token mismatches here is the same result from a new angle.
- **It applies to the literature's features too.** SpecKV's ranked features include
  extremal within-step signals; `min` and `max` of a per-token array select the extreme
  value, and for margin that is systematically the least stable element of the array. That
  is worth stating in the audit, and it was not visible from anyone's published numbers.

---

## 5. Not safe to quote

- **Anything about the DISTRIBUTION of these signals.** This ran on the **self-pair**
  (draft and target are the same model), so `p_target/p_draft` has a median of exactly
  1.000 **by construction** and the draft and target columns are the same quantity twice.
  The probe measures **path stability**, which is what it is for; it says nothing about
  how these signals behave on a real pair.
- **Tier L timings.** None were taken, and traps #9 and #12 forbid them here.
- **One model, one quantisation, one k.** fp16 on Qwen2.5-0.5B. NF4 and INT8 have coarser
  weight representations and can only be expected to be worse; that has not been measured.
