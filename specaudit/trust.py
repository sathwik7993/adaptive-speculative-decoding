"""When is a timing trustworthy? Answered per QUANTITY, not per run.

A run of `scripts/measure_c.py` produces two independent results that happen to share a
process: `c` (draft cost over target cost) and `b(k)` (verification cost over target cost).
They are computed from DIFFERENT measurements:

    c     needs t_draft and t_target_1 to be stable
    b(k)  needs t_verify(k) and t_target_1 to be stable, and needs b(k) to be physically
          possible - weakly increasing in k, and never below 1

Judging them together throws away good data. On 28 Aug a Tier C run measured `c = 1.010`
on a self-pair - the known answer is 1.0, with the baseline drifting +0.2% and both inputs
repeating to within 3.4% and 4.7% - and the harness reported INCONCLUSIVE, because two
`t_verify` measurements were noisy and `b(k)` dipped. The `c` measurement was perfect and
was discarded by a verdict about a different number.

`[OURS]` Hence this module. The rule is: **a quantity is judged by the measurements it is
computed from, and by nothing else.**
"""
from dataclasses import dataclass, field

# Relative IQR above this means the GPU is not holding still. On an idle T4 a decode step
# repeats to within ~1-2%; anything near 10% is contention or thermal throttling.
UNSTABLE_REL_IQR = 0.05

# Baseline movement across the sweep, above which every ratio inherits the drift.
MAX_DRIFT = 0.03

# b(k) below this is physically impossible: verifying k+1 tokens cannot cost less than
# decoding one. Slightly under 1.0 to leave room for measurement noise.
MIN_PLAUSIBLE_B = 0.98

# A drop this large between consecutive k is a dip rather than noise.
DIP_TOLERANCE = 0.02


@dataclass
class Verdict:
    """Trustworthiness of one quantity, with the reasons it failed."""
    ok: bool
    reasons: list = field(default_factory=list)

    def __bool__(self):
        return self.ok


@dataclass
class Assessment:
    c: Verdict
    b: Verdict
    drift: float

    @property
    def anything_wrong(self):
        return not (self.c.ok and self.b.ok)


def assess(draft_rel_iqr, target_rel_iqr, verify_rel_iqr, b_values, drift):
    """Judge `c` and `b(k)` separately.

    draft_rel_iqr / target_rel_iqr : relative IQR of the two single-token timings
    verify_rel_iqr                 : {k: relative IQR} of each verification timing
    b_values                       : {k: b(k)}
    drift                          : (baseline_before - baseline_after) / baseline_before
    """
    drifting = abs(drift) >= MAX_DRIFT

    # --- c: depends on t_draft, t_target_1 and the baseline holding still ---
    c_reasons = []
    if draft_rel_iqr > UNSTABLE_REL_IQR:
        c_reasons.append("draft repeat spread %.1f%% (limit %.0f%%)"
                         % (100 * draft_rel_iqr, 100 * UNSTABLE_REL_IQR))
    if target_rel_iqr > UNSTABLE_REL_IQR:
        c_reasons.append("target repeat spread %.1f%% (limit %.0f%%)"
                         % (100 * target_rel_iqr, 100 * UNSTABLE_REL_IQR))
    if drifting:
        c_reasons.append("baseline drifted %+.1f%% across the sweep" % (100 * drift))

    # --- b(k): depends on t_verify, the same baseline, and being possible at all ---
    b_reasons = list(c_reasons) if drifting or target_rel_iqr > UNSTABLE_REL_IQR else []
    b_reasons = [r for r in b_reasons if "draft" not in r]   # the draft is not in b(k)
    for k in sorted(verify_rel_iqr):
        if verify_rel_iqr[k] > UNSTABLE_REL_IQR:
            b_reasons.append("verify k=%s spread %.1f%%" % (k, 100 * verify_rel_iqr[k]))

    ordered = [b_values[k] for k in sorted(b_values)]
    if any(later < earlier - DIP_TOLERANCE for earlier, later in zip(ordered, ordered[1:])):
        b_reasons.append("b(k) decreases across k, which cannot be true of the work done")
    below = [k for k in sorted(b_values) if b_values[k] < MIN_PLAUSIBLE_B]
    if below:
        b_reasons.append("b(k) < %.2f at k = %s"
                         % (MIN_PLAUSIBLE_B, ", ".join(str(k) for k in below)))

    return Assessment(c=Verdict(not c_reasons, c_reasons),
                      b=Verdict(not b_reasons, b_reasons),
                      drift=drift)
