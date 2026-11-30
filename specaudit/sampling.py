"""Modified rejection sampling - the acceptance rule for speculative decoding.

This rule is never altered by this project (plan/03 section 8). It is the safety
property: because output is provably identical to the target's own sampling, a bad
draft-length controller can only make the system slower, never wrong.
"""
from typing import NamedTuple

import numpy as np


class StepResult(NamedTuple):
    """Outcome of one speculation step.

    n_accepted: how many of the k proposed tokens were accepted, in [0, k].
    emitted:    the one extra token the step emits - resampled from the residual
                distribution at the rejection point, or drawn from the target's bonus
                position when all k were accepted.
    """
    n_accepted: int
    emitted: int


def speculative_step(p, q, proposed, rng):
    """Verify `proposed` against the target and return the accepted prefix length.

    p:        (k+1, V) target next-token distributions; p[k] is the bonus position.
    q:        (k, V)   draft next-token distributions.
    proposed: (k,)     tokens the draft sampled from q.
    """
    k = len(proposed)
    for i in range(k):
        token = int(proposed[i])
        q_i = q[i][token]
        # A token the draft could not have produced is always accepted: min(1, p/0) = 1.
        ratio = 1.0 if q_i <= 0 else p[i][token] / q_i
        if rng.random() < min(1.0, ratio):
            continue
        return StepResult(n_accepted=i, emitted=_sample_residual(p[i], q[i], rng))
    return StepResult(n_accepted=k, emitted=int(rng.choice(len(p[k]), p=p[k])))


def _sample_residual(p_i, q_i, rng):
    """Draw from norm((p - q)+), the distribution that corrects a rejection."""
    residual = np.clip(p_i - q_i, 0.0, None)
    total = residual.sum()
    if total <= 0:
        # p is dominated by q at every token; nothing to correct toward.
        return int(rng.choice(len(p_i), p=p_i))
    return int(rng.choice(len(residual), p=residual / total))
