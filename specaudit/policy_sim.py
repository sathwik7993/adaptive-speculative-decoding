"""Exact replay of a draft-length policy at T = 0, from a per-position corpus.

`[OURS]` At T = 0 the emitted text does not depend on k (G1), and a draft token at
position p is accepted exactly when the draft's greedy choice on the true prefix equals
the target's token - every earlier token in its window was accepted, so the draft saw
the true prefix. `scripts/position_corpus.py` records that bit and the draft's signals
per position, and this module replays any controller over them: step boundaries,
acceptances and the trajectory itself are exact, not held fixed as in `oracle_k.py`.

The controller objects are the REAL ones from `specaudit.controller`, asked through the
same `should_continue(DraftView)` call `draft.propose` makes, so the policy that is
scored is the code that ships.
"""
from dataclasses import dataclass

from specaudit.controller import DraftView
from specaudit.ngram import NgramIndex


@dataclass(frozen=True)
class SimStep:
    start: int       # position of the first drafted token
    k: int           # tokens drafted
    accepted: int    # leading drafted tokens the target kept
    emitted: int     # accepted + the target's own token (cut at the sequence end)
    source: str = "draft"   # "draft": the draft model proposed; "copy": prompt lookup


def _bounds(n, budget):
    # Historical reference replay starts at token zero. The fast engine gets
    # token zero from target prefill and reserves a final verification token.
    if budget is None:
        return [], 0, n
    if budget < n or budget < 1:
        raise ValueError("output budget must cover the recorded tokens")
    first = [SimStep(0, 0, 0, 1, "plain")] if n else []
    return first, len(first), min(n, budget - 1)


def simulate(controller, match, confidence, entropy, margin, *, max_new_tokens=None):
    """Replay `controller` over one prompt's positions; returns a list of SimStep.

    A controller with an `observe(k, accepted)` method is told each step's outcome after
    verification, which is all a stateful policy such as AdaEDL may learn from.
    """
    n = len(match)
    steps, p, end = _bounds(n, max_new_tokens)
    while p < n:
        k = _window(controller, p, end, confidence, entropy, margin)
        accepted = 0
        while accepted < k and match[p + accepted]:
            accepted += 1
        emitted = min(accepted + 1, n - p)
        steps.append(SimStep(p, k, accepted, emitted, "draft" if k else "plain"))
        observe = getattr(controller, "observe", None)
        if k and observe is not None:
            observe(k, accepted)
        p += emitted
    return steps


def _window(controller, p, n, confidence, entropy, margin):
    """How many tokens the controller drafts before the proposal limit n."""
    k = 0
    for j in range(min(controller.k_max, n - p)):
        q = p + j
        k = j + 1
        view = DraftView(index=j, n_proposed=k, entropy=float(entropy[q]),
                         confidence=float(confidence[q]), margin=float(margin[q]))
        if not controller.should_continue(view):
            break
    return k


def simulate_hybrid(controller, match, confidence, entropy, margin, prompt, tokens,
                    ngram_k=8, n_max=4, n_min=2, *, lookup_plan=None, max_new_tokens=None):
    """Like `simulate`, but a step first tries a free prompt-lookup copy (specaudit.ngram).

    At position p the committed context is prompt + tokens[:p]. If it ends in an n-gram
    seen earlier, the copied continuation is proposed (cut to ngram_k and to the end) and
    accepted for as long as it equals the target's tokens; no draft model call is made.
    Otherwise the step is an ordinary draft-model step under `controller` - or, with
    `controller=None` (prompt lookup alone), a plain target step: k = 0, one token.
    Exact at T = 0 for the same reason `simulate` is. Requires n_min >= 1 (NgramIndex
    refuses 0, where `lookup` would degenerate to copying from the last token).
    """
    n = len(match)
    if ngram_k < 0 or len(tokens) != n:
        raise ValueError("non-negative copy length and matching token count required")
    steps, p, end = _bounds(n, max_new_tokens)
    if lookup_plan is None:
        tokens = [int(t) for t in tokens]
        index = NgramIndex(list(prompt) + tokens[:p], n_max=n_max, n_min=n_min)
    elif (n_max, n_min) != (4, 2) or len(lookup_plan) != n:
        raise ValueError("lookup plan requires matching length and suffix range 2..4")
    elif any(not (isinstance(length, int) and isinstance(agree, int)
                  and 0 <= agree <= length <= n - i)
             for i, (length, agree) in enumerate(lookup_plan)):
        raise ValueError("invalid lookup plan")
    while p < n:
        limit = min(ngram_k, end - p)
        if lookup_plan is None:
            copy = index.propose(limit) if limit else []
            k = len(copy)
            accepted = 0
            while accepted < k and copy[accepted] == tokens[p + accepted]:
                accepted += 1
        else:
            available, agree = lookup_plan[p]
            k = min(limit, available)
            accepted = min(k, agree)
        if k:
            source = "copy"
        elif controller is None or p >= end:
            k, accepted, source = 0, 0, "plain"
        else:
            k = _window(controller, p, end, confidence, entropy, margin)
            accepted = 0
            while accepted < k and match[p + accepted]:
                accepted += 1
            source = "draft"
            observe = getattr(controller, "observe", None)
            if observe is not None:
                observe(k, accepted)
        emitted = min(accepted + 1, n - p)
        steps.append(SimStep(start=p, k=k, accepted=accepted, emitted=emitted,
                             source=source))
        if lookup_plan is None:
            index.extend(tokens[p:p + emitted])
        p += emitted
    return steps


def step_cost(k, c=None, table=None, draft_calls=None):
    """Cost of one step that verified k proposed tokens.

    Either the linear model `1 + c*k` (target pass = 1), or a MEASURED table
    {"target_ms": {k: ms to verify k drafts}, "draft_ms": ms per draft token}.
    `draft_calls` defaults to k; a prompt-lookup step makes none.
    """
    d = k if draft_calls is None else draft_calls
    if table is not None:
        return table["target_ms"][k] + d * table["draft_ms"]
    return 1.0 + c * d
