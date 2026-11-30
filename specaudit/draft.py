"""Draft-side proposal: propose k tokens autoregressively, capturing per-token signals.

Everything returned here is DRAFT-TIME-AVAILABLE (CONTEXT.md): computed before the target
forward pass, so a controller may legally read it. No target-side quantity appears.

Entropy definition. plan/11 section 4 flags pre- vs post-temperature entropy as a
"medium severity, easy to miss" error class, so it is fixed here and stated once:

    entropy and confidence are computed from the model's RAW softmax (temperature 1),
    not from a temperature-scaled sampling distribution.

That is the model's intrinsic uncertainty, it is well defined at every temperature
including greedy, and it is what the audit measures. When temperature-scaled sampling
lands, the scaled distribution becomes a SEPARATE field used only by the rejection
sampler, which needs the distribution actually sampled from.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from specaudit.controller import DraftView


def scale_logits(logits, temperature):
    """The distribution the sampler draws from: softmax(logits / T), one row per position.

    `[OURS]` Two distributions exist per position and conflating them is the error class
    plan/11 section 4 rates "medium severity, easy to miss":

    - the RAW softmax (T = 1) is the model's opinion, and every SIGNAL comes from it;
    - this scaled one is the sampling policy, and only the ACCEPTANCE RULE uses it.

    T = 0 returns the greedy one-hot, which is what the rejection sampler needs at greedy
    (the distribution actually sampled from, not the underlying softmax). The engine still
    keeps a separate argmax path at T = 0 rather than routing through here: sampling from
    a one-hot would consume a random draw and shift every seeded result already recorded,
    for no change in output.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    if temperature == 0.0:
        out = np.zeros_like(logits)
        out[np.arange(len(logits)), logits.argmax(axis=-1)] = 1.0
        return out
    if temperature < 0:
        raise ValueError("temperature must be >= 0, got %r" % temperature)
    scaled = logits / temperature
    # Subtract the row max before exponentiating, or a large logit overflows to inf and
    # the row becomes nan. T < 1 divides, so it makes large logits LARGER.
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class TokenSignals:
    """The three distributional signals, computed once from one distribution.

    `[OURS]` This exists as its own type because plan/06 section 7 makes ENTROPY SIDE a
    free post-hoc factor: draft-side and target-side signals must be the SAME quantities
    or the factor is not a factor. Sharing the function is what makes that structural
    rather than a promise - there is no second definition to drift.
    """
    entropy: np.ndarray       # (n,)  Shannon entropy in NATS
    confidence: np.ndarray    # (n,)  top-1 probability
    margin: np.ndarray        # (n,)  top-1 minus top-2 probability


def token_signals(probs):
    """Entropy, top-1 confidence and top-2 margin for each row of `probs`.

    probs: (n, V) rows that sum to 1. Nats, not bits; probability space, not logits.
    Both choices are stated in the tests with hand-computed values, because either one
    silently rescales every correlation this project reports.
    """
    probs = np.asarray(probs, dtype=np.float64)
    safe = np.where(probs > 0, probs, 1.0)
    entropy = -(probs * np.log(safe)).sum(axis=-1)
    if probs.shape[-1] < 2:
        raise ValueError("margin is undefined on a vocabulary of size %d" % probs.shape[-1])
    # partition, not sort: the top two are all that is read, and V is ~150k per row.
    top2 = np.partition(probs, -2, axis=-1)[..., -2:]
    confidence = top2[..., -1]
    margin = confidence - top2[..., -2]
    return TokenSignals(entropy=entropy, confidence=confidence, margin=margin)


@dataclass
class DraftProposal:
    """One draft window of k proposed tokens."""
    tokens: np.ndarray        # (k,)    proposed token ids
    probs: np.ndarray         # (k, V)  RAW softmax (T=1). Every SIGNAL comes from this.
    sampling_probs: np.ndarray  # (k, V) softmax(logits/T). The SAMPLER uses only this.
    entropy: np.ndarray       # (k,)    Shannon entropy in nats, from probs
    confidence: np.ndarray    # (k,)    top-1 probability, from probs
    margin: np.ndarray        # (k,)    top-1 minus top-2 probability, from probs
    past_key_values: Any      # advanced cache, for the next window


@torch.no_grad()
def propose(model, input_ids, k, temperature=0.0, past_key_values=None, rng=None,
            controller=None):
    """Propose up to k tokens from the draft, one forward pass per token.

    input_ids: (1, T) the full sequence so far, cached or not.

    At T > 0 the tokens are SAMPLED from `softmax(logits / T)` and `rng` is required: a
    draft that silently seeded itself would make every run unreproducible, which is worse
    than refusing. The greedy path keeps its own argmax branch rather than sampling from a
    one-hot, so no recorded T = 0 result moves.

    `controller` (specaudit.controller) may end the window early, making `k` an UPPER
    BOUND rather than the length. `[OURS]` It is consulted here, and only here, because
    at this point in the call graph the target has not run: there is no target-side
    quantity in scope to leak, so the leakage boundary is enforced by construction.
    Every returned array is the length actually drafted, so a short window produces a
    short, self-consistent trace record rather than a padded one.
    """
    tokens, rows, sampled_rows = [], [], []
    past = past_key_values
    # input_ids is always the FULL sequence. Feed only the suffix the cache does not
    # already cover, so callers never track cache offsets themselves.
    cached = past.get_seq_length() if past is not None else 0
    current = input_ids[:, cached:]

    for _ in range(k):
        out = model(input_ids=current, past_key_values=past, use_cache=True)
        past = out.past_key_values
        # float32 for the softmax: fp16 loses resolution in the tail, and entropy is a
        # tail-sensitive statistic.
        logits = out.logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)[0]
        raw = probs.cpu().numpy()
        if temperature == 0.0:
            token = int(torch.argmax(probs))
            sampled = None                    # filled in below, from the raw row
        else:
            if rng is None:
                raise ValueError("sampling at temperature %r needs an rng" % temperature)
            sampled = scale_logits(logits[0].cpu().numpy(), temperature)[0]
            token = int(rng.choice(len(sampled), p=sampled))
        tokens.append(token)
        rows.append(raw)
        sampled_rows.append(sampled)
        current = torch.tensor([[token]], device=input_ids.device)

        if controller is not None:
            # Signals for THIS token only. Identical arithmetic to the batch call below -
            # `token_signals` is row-wise - so a controlled run and an uncontrolled one
            # report the same numbers for the tokens they share.
            one = token_signals(raw[None, :])
            view = DraftView(index=len(tokens) - 1, n_proposed=len(tokens),
                             entropy=float(one.entropy[0]),
                             confidence=float(one.confidence[0]),
                             margin=float(one.margin[0]))
            keep = controller.should_continue(view)
            if not isinstance(keep, (bool, np.bool_)):
                raise TypeError(
                    "should_continue must return a bool, got %r (%s). A truthy non-bool "
                    "silently drafts to k." % (keep, type(keep).__name__))
            if not keep:
                break

    probs = np.stack(rows)
    if temperature == 0.0:
        # At greedy the distribution actually sampled from IS the one-hot at the argmax.
        # The sampler must be given that, not the underlying softmax.
        sampling = np.zeros_like(probs)
        sampling[np.arange(len(tokens)), tokens] = 1.0
    else:
        sampling = np.stack(sampled_rows)
    sig = token_signals(probs)
    return DraftProposal(
        tokens=np.array(tokens, dtype=np.int64),
        probs=probs,
        sampling_probs=sampling,
        entropy=sig.entropy,
        confidence=sig.confidence,
        margin=sig.margin,
        past_key_values=past,
    )
