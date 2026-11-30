"""Comparing speculative output against pure target decoding, honestly.

Speculative decoding is lossless: the emitted distribution equals the target's. At T=0
that becomes "emit the argmax", and argmax is DISCONTINUOUS - an arbitrarily small
perturbation flips it. Two computation paths that differ only in floating-point reduction
order (one forward over a k+1 window vs one token at a time) therefore disagree wherever
the target's own top-2 logits are closer together than that numerical difference.

Measured on Qwen2.5-0.5B, 368 greedy positions:
    0.54% of positions are EXACT ties (top-2 gap == 0)
    3.26% fall within the observed inter-path difference (~0.05)
    => a 48-token generation has a ~80% chance of containing one

So a bare "100% exact-match" gate fails ~80% of the time on correct code. This module
separates the two things that gate was conflating:

    a real divergence   - the sequences differ where the target had a clear preference
    a tie-break         - they differ where the target had no meaningful preference

Only the first is a bug.
"""
from dataclasses import dataclass
from typing import Optional

import torch

# The noise floor is a property of the CONFIGURATION - model pair x quantisation x
# kernels - not a universal constant. Measured with scripts/measure_noise_floor.py
# (p99 of the inter-path |logit difference|, rounded up).
#
#   Qwen2.5-0.5B  fp16 : median 0.027, p99 ~0.05   -> 0.05
#   Llama-3.2 1B/3B nf4: median 0.141, p99  0.281  -> 0.29
#
# NF4 is ~5x noisier than fp16. Using the fp16 figure for an NF4 pair manufactures false
# G1 failures, which is exactly what happened on 26 Aug 2026 before this was measured.
MEASURED_NOISE = {
    ("qwen2.5", "fp16"): 0.05,
    ("llama-3.2", "nf4"): 0.29,
    # The graphed int4 engine (ADR-0006), width-7 verify vs width-1 decode, measured
    # 22 Oct 2026 by scripts/measure_fast_noise.py over 2338 positions of the 30 unseen
    # questions: max |logit difference| 0.0. tinygemm pads every input to 16-row tiles,
    # so a row's arithmetic does not depend on how many rows ride with it. Any
    # divergence on this engine is therefore a defect, never a tie.
    ("qwen2.5", "int4"): 0.0,
}
NOISE_FLOOR = 0.05          # fp16 default; pass an explicit value for anything else


# How far a traced SIGNAL moves when only the computation path changes, with the token
# stream held identical. Measured 7 Sep 2026 by scripts/probe_signal_stability.py:
# Qwen2.5-0.5B fp16, k=4, 256 observations, cached step vs the uncached oracle.
#
# `[FACT]` p95 |delta| is 0.011 or below for every one of the seven signals, and the
# ABSOLUTE drift is the same order for all of them. `[OURS]` The tolerance is absolute
# for that reason: on a RELATIVE scale `margin` drifts up to 101%, not because it is
# noisier but because its denominator collapses at near-ties. A relative tolerance would
# fail the test at exactly the positions ADR-0005 says are coin flips. See
# `docs/audits/signal-stability-2026-09-07.md`.
MEASURED_SIGNAL_DRIFT = {
    ("qwen2.5", "fp16"): 0.05,      # p95 0.011; 0.05 is ~4.5x headroom over the p95
}


def signal_drift_for(quantisation, family=None):
    """The absolute tolerance within which two computation paths agree on a signal.

    Refuses to guess, for the same reason `noise_floor_for` does (trap #8): a floor
    measured on one configuration and applied to another manufactures false verdicts.
    """
    if family is not None and (family, quantisation) in MEASURED_SIGNAL_DRIFT:
        return MEASURED_SIGNAL_DRIFT[(family, quantisation)]
    for (fam, quant), value in MEASURED_SIGNAL_DRIFT.items():
        if quant == quantisation:
            return value
    raise KeyError("no measured signal drift for quantisation %r - run "
                   "scripts/probe_signal_stability.py first" % quantisation)


def noise_floor_for(quantisation, family=None):
    """Look up a measured floor, or refuse to guess."""
    if family is not None and (family, quantisation) in MEASURED_NOISE:
        return MEASURED_NOISE[(family, quantisation)]
    for (fam, quant), value in MEASURED_NOISE.items():
        if quant == quantisation:
            return value
    raise KeyError("no measured noise floor for quantisation %r - run "
                   "scripts/measure_noise_floor.py first" % quantisation)


def classify_lengths(ours, reference):
    """Do these two generations DISAGREE, or did they merely STOP in different places?

    Returns "identical", "diverges" (they disagree at a shared position), or "prefix"
    (they agree everywhere both exist, and one simply ran longer).

    `[OURS]` This distinction did not exist until 28 Aug 2026, and its absence cost the
    project its "most consequential open question". `compare()` took the first index at
    which the sequences differed OR, if there was none, `min(len(a), len(b))` - so a
    reference that agreed on every one of its 32 tokens and stopped there was scored as
    diverging at token 32, and the target's top-2 gap was measured at a position that was
    never a divergence. The gap was real, large (1.13), and answering a different
    question. See `docs/audits/g1-token-horizon-2026-08-28.md`.

    A prefix relationship is still a discrepancy - two paths that stop in different places
    are not identical - but it is a STOPPING-RULE discrepancy, and diagnosing it with a
    logit gap is a category error.
    """
    idx = next((i for i, (a, b) in enumerate(zip(ours, reference)) if a != b), None)
    if idx is not None:
        return "diverges"
    return "identical" if len(ours) == len(reference) else "prefix"


@dataclass
class MatchReport:
    exact: bool                        # identical token for token
    tie_explained: bool                # divergence sits at a position the target ties
    first_divergence: Optional[int]    # index into the generated tokens
    gap: Optional[float]               # target's top-2 logit gap there
    # Set when the two agreed everywhere both existed but stopped at different lengths.
    # `[OURS]` Carried separately, and with NO gap, because there is no divergent position
    # to measure a gap at. A number here would be a number about the wrong question.
    length_mismatch: Optional[tuple] = None

    @property
    def ok(self):
        """Correct code passes: either identical, or divergent only at a tie.

        A length mismatch is NOT ok - the paths stopped somewhere different, and a gate
        asserting exact equivalence should say so - but it is reported as itself.
        """
        return self.exact or self.tie_explained


@torch.no_grad()
def compare(target, prompt_ids, ours, reference, noise=NOISE_FLOOR):
    """Compare two generations and decide whether any divergence is a real defect.

    Only the FIRST divergence is diagnosed: once the sequences differ, everything after
    is conditioned on different context and comparing it says nothing.
    """
    verdict = classify_lengths(ours, reference)
    if verdict == "identical":
        return MatchReport(True, False, None, None)
    if verdict == "prefix":
        # They agree on every token both produced. This is a stopping-rule difference,
        # not a divergence, and it gets no logit gap - there is no divergent position.
        return MatchReport(False, False, None, None,
                           length_mismatch=(len(ours), len(reference)))
    idx = next(i for i, (a, b) in enumerate(zip(ours, reference)) if a != b)

    # Recompute the target's own distribution at the divergent position, on the
    # reference's context, and ask how strongly it preferred its choice.
    context = torch.cat(
        [prompt_ids,
         torch.as_tensor(reference[:idx], device=prompt_ids.device,
                         dtype=prompt_ids.dtype).unsqueeze(0)], dim=1)
    logits = target(input_ids=context, use_cache=False).logits[0, -1].float()
    top2 = torch.topk(logits, 2).values
    gap = (top2[0] - top2[1]).item()
    return MatchReport(False, gap < noise, idx, gap)
