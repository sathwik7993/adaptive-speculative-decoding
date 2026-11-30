"""The draft-length controller: how many tokens the draft proposes, decided per step.

`[OURS]` This is C3, and it is deliberately the smallest component in the project. It
may change SPEED and it may never change OUTPUT - plan/03 section 8's safety property -
and the way that is guaranteed here is structural rather than careful: a controller runs
inside `draft.propose`, which is called BEFORE the target forward pass exists. There is
no target quantity in scope for it to read, so the leakage boundary (CONTEXT.md) is
enforced by the call graph and not by a rule someone has to remember. `DraftView` is the
only thing a controller is handed, and it has five fields, none of them target-side.

**What it is worth, measured before it was built** (9 Sep 2026,
`docs/audits/oracle-k-gap-2026-09-09.md`):

- A per-step chooser with HINDSIGHT beats best-fixed-k by **+18% to +20%** at c = 0.20.
  That is the ceiling, and no run-time controller can reach it.
- `ConfidenceStop` reaches **+2.7% to +4.0%** on held-out prompts - about one fifth.
- The obvious alternative, choosing k from the previous step's acceptance count, reaches
  **approximately zero** despite correlating +0.15 to +0.19. Correlation is not a
  controller, and that policy is not offered here.
- The gain rises steeply with the cost ratio: roughly nothing at c = 0.10, about a third
  of the ceiling at c = 0.30. **How much this component is worth is mostly a property of
  the model pair, not of the controller.**

`[FACT]` Confidence, margin and entropy were measured as interchangeable for this
decision (20% / 20% / 19% of the ceiling), which is why one class takes all three by name
instead of three classes competing.
"""
from dataclasses import dataclass

import numpy as np

# Draft-side signals only. `[OURS]` This tuple is the allow-list, and the refusal below
# names `p_target_over_draft` explicitly, because that is the column a well-meaning
# future author would reach for first: it is the strongest known predictor of acceptance
# and it does not exist until after the target has run.
SIGNALS = ("confidence", "margin", "entropy")

# Entropy runs the other way from the other two: high entropy means an uncertain draft.
# `[OURS]` Quoting a bare magnitude without its sign is the error that produced this
# project's own sign contradiction, so the direction lives in a table, once.
STOP_WHEN_BELOW = {"confidence": True, "margin": True, "entropy": False}


@dataclass(frozen=True)
class DraftView:
    """Everything a controller may legally see about the token just proposed.

    Frozen, and deliberately not the `DraftProposal`: a controller gets scalars for the
    position it is deciding about, not the arrays, so it cannot accumulate hidden state
    inside the object the engine reuses.
    """
    index: int          # 0-based position of the token just proposed
    n_proposed: int     # index + 1, i.e. the k this step would have if it stopped now
    entropy: float
    confidence: float
    margin: float


class FixedK:
    """Draft exactly `k` tokens, always.

    `[OURS]` Not a controller: this is the **comparator** (CONTEXT.md, "Best-fixed-k").
    It exists so the honest baseline is a real object that runs through the same code
    path, rather than a separate branch that might differ in some other way.
    """

    def __init__(self, k):
        if int(k) < 1:
            raise ValueError("k must be >= 1, got %r: a step must propose something" % k)
        self.k = int(k)
        self.k_max = self.k

    def should_continue(self, view):
        return view.n_proposed < self.k

    def __repr__(self):
        return "FixedK(k=%d)" % self.k


class ConfidenceStop:
    """Stop drafting once the token just proposed fails a threshold on `signal`.

    The rule, in one line: **the draft keeps going while it is sure, and hands over as
    soon as it is not.**

    `[OURS]` The failing token is still proposed - it has already been computed by the
    time its signal is known - so stopping at index j yields j+1 tokens. Reporting j
    instead would understate every draft length by one and is the off-by-one this class
    is written around.
    """

    def __init__(self, tau, k_max, k_min=1, signal="confidence"):
        if signal not in SIGNALS:
            raise ValueError(
                "signal must be one of %s, got %r. Target-side quantities such as "
                "p_target_over_draft are not available when this runs and are refused "
                "here as well as by corpus.controller_features()." % (list(SIGNALS), signal))
        if not np.isfinite(tau):
            raise ValueError("tau must be finite, got %r" % (tau,))
        if int(k_min) < 1:
            raise ValueError("k_min must be >= 1, got %r: a step must propose something"
                             % k_min)
        if int(k_max) < int(k_min):
            raise ValueError("k_max (%r) must be >= k_min (%r)" % (k_max, k_min))
        self.tau = float(tau)
        self.k_max = int(k_max)
        self.k_min = int(k_min)
        self.signal = signal
        self._below = STOP_WHEN_BELOW[signal]

    def should_continue(self, view):
        if view.n_proposed >= self.k_max:
            return False
        if view.n_proposed < self.k_min:
            return True
        value = getattr(view, self.signal)
        failed = value < self.tau if self._below else value > self.tau
        return not failed

    def __repr__(self):
        return ("ConfidenceStop(tau=%.4f, k_max=%d, k_min=%d, signal=%r)"
                % (self.tau, self.k_max, self.k_min, self.signal))


def draft_length(controller, views):
    """How many tokens `controller` would draft, given the views in order.

    `[OURS]` This is the controller's decision rule extracted from the drafting loop, so
    a test can check the decision without a model and the loop has one place to call.
    """
    n = 0
    for view in views:
        n = view.n_proposed
        keep = controller.should_continue(view)
        if not isinstance(keep, bool) and not isinstance(keep, np.bool_):
            raise TypeError("should_continue must return a bool, got %r (%s). A truthy "
                            "non-bool silently drafts to k_max." % (keep, type(keep).__name__))
        if not keep:
            break
    return n
