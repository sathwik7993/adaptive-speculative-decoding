"""One speculation step: draft proposes, target verifies, rejection sampling decides.

The step is the seam. Verification is deliberately NOT its own module: a function that
does a forward pass and a softmax fails the deletion test - remove it and the complexity
moves to one caller, so it is a pass-through, not a deep module.

`propose` is a callable rather than a model so that callers can substitute a draft. Two
real adapters exist: the live draft (`functools.partial(draft.propose, model)`) and test
doubles such as the adversarial draft, which pins the safety property that a bad draft
costs time and never correctness.

NO KV CACHE REUSE YET. This recomputes from the full prefix every step: slower, and
obviously correct. The cached implementation lands next and must prove it produces
identical output, with this version as its oracle. That turns the project's
highest-severity code (plan/11 section 4) into an optimisation with a reference behind it.
"""
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from specaudit.draft import scale_logits, token_signals
from specaudit.sampling import speculative_step


@dataclass
class StepOutcome:
    """What one speculation step produced.

    The first block is always populated. The `target_*` block is populated only when the
    step was called with `trace=True`, and every field in it is TARGET-SIDE: a controller
    may never read one (CONTEXT.md, "Leakage"). They exist so that plan/06 section 7's
    entropy-side and aggregation factors can be computed offline from one corpus instead
    of costing a re-run per cell.
    """
    tokens: np.ndarray         # accepted prefix + the one emitted token
    n_accepted: int            # in [0, k]
    accept_vector: np.ndarray  # (k,) ones then zeros; stops at the first rejection
    entropy: np.ndarray        # (k,) draft-time signal
    confidence: np.ndarray     # (k,) draft-time signal
    margin: np.ndarray = None          # (k,) draft-time signal: top-1 minus top-2
    proposed_tokens: np.ndarray = None  # (k,) what the draft offered, before acceptance
    state: Any = None          # opaque cache handle; None for the uncached oracle

    # Target-side. None unless trace=True. NEVER a controller feature.
    target_entropy: Optional[np.ndarray] = None
    target_confidence: Optional[np.ndarray] = None
    target_margin: Optional[np.ndarray] = None
    target_probs_at_proposed: Optional[np.ndarray] = None
    draft_probs_at_proposed: Optional[np.ndarray] = None
    p_target_over_draft: Optional[np.ndarray] = None
    p_target_over_draft_sampling: Optional[np.ndarray] = None


def _verification_distributions(rows, proposal, k, temperature):
    """(p, q) for the rejection sampler: the distributions actually SAMPLED FROM.

    `[OURS]` At greedy both sides are degenerate, and handing the sampler the underlying
    softmaxes instead of the one-hots would silently turn exact target decoding into
    something else. At T > 0 both are the temperature-scaled distributions. Neither is the
    raw softmax the SIGNALS are computed from - that separation is the whole of
    plan/11 section 4's "easy to miss" error class.
    """
    vocab = rows.shape[-1]
    if temperature == 0.0:
        argmax = torch.argmax(rows, dim=-1).cpu().numpy()
        return _one_hot(argmax, vocab), _one_hot(proposal.tokens, vocab)
    return scale_logits(rows.cpu().numpy(), temperature), proposal.sampling_probs


def _target_trace(rows, proposal, k, sampling_p, sampling_q):
    """Per-token target-side signals at the k proposed positions.

    `rows` is the (k+1, V) logit block the target produced; the last row is the bonus
    position, which no proposal occupies, so only the first k are traced. That keeps
    every per-token array in a trace record the same length k, which is the invariant
    `corpus.check_constraints` enforces.

    `[OURS]` This calls the SAME `token_signals` the draft calls. Making the two sides
    share one definition is the difference between "entropy side" being a factor and
    being two quantities that happen to have similar names.

    `p_target_over_draft` is computed from the RAW softmaxes on both sides, not from the
    degenerate one-hot distributions the greedy sampler actually uses. The one-hot ratio
    carries no information beyond the accept vector; the softmax ratio is what
    Acceptance Dynamics reports and what A5 bounds.
    """
    probs = torch.softmax(rows[:k], dim=-1).cpu().numpy().astype(np.float64)
    sig = token_signals(probs)
    idx = np.arange(k)
    p_at = probs[idx, proposal.tokens]
    q_at = np.asarray(proposal.probs, dtype=np.float64)[idx, proposal.tokens]
    tiny = np.finfo(np.float64).tiny
    # BOTH ratios, deliberately. The RAW one is the model's own quantity and is
    # comparable across temperature cells; the SAMPLING one is what the acceptance test
    # actually thresholds, so it is the ratio Acceptance Dynamics names and the one A5
    # must be priced against. They are the same number only at T = 1. `[OURS]` Choosing
    # between them at analysis time would be a judgement call made after seeing the
    # answer; logging both costs one array and removes the choice.
    q_sample = np.asarray(sampling_q, dtype=np.float64)[idx, proposal.tokens]
    p_sample = np.asarray(sampling_p, dtype=np.float64)[idx, proposal.tokens]
    return dict(
        target_entropy=sig.entropy,
        target_confidence=sig.confidence,
        target_margin=sig.margin,
        target_probs_at_proposed=p_at,
        draft_probs_at_proposed=q_at,
        p_target_over_draft=p_at / np.maximum(q_at, tiny),
        p_target_over_draft_sampling=p_sample / np.maximum(q_sample, tiny),
    )


def _one_hot(indices, size):
    """The distribution greedy decoding actually samples from."""
    out = np.zeros((len(indices), size), dtype=np.float64)
    out[np.arange(len(indices)), indices] = 1.0
    return out


@torch.no_grad()
def speculate_step_uncached(propose, target, input_ids, k, rng, temperature=0.0,
                            state=None, trace=False):
    """Reference implementation: recompute everything, no cache. The oracle."""
    extra = {} if temperature == 0.0 else {"temperature": temperature, "rng": rng}
    proposal = propose(input_ids, k, **extra)
    # `[OURS]` k is an UPPER BOUND: a controller may have ended the window early
    # (specaudit.controller), so every length below comes from what was actually drafted.
    # Reading the requested k here instead would slice one row too many from the target's
    # logits and build an accept_vector longer than the proposal it describes.
    k = len(proposal.tokens)
    prefix_len = input_ids.shape[1]

    # The target verifies all k proposals in ONE forward pass. This is the whole point of
    # speculative decoding: k+1 distributions for the price of one pass.
    proposed = torch.as_tensor(proposal.tokens, device=input_ids.device).unsqueeze(0)
    window = torch.cat([input_ids, proposed], dim=1)
    logits = target(input_ids=window, use_cache=False).logits[0]

    # Position prefix_len-1+i predicts proposed token i; prefix_len-1+k is the bonus.
    # SLICE BEFORE UPCASTING. Only these k+1 rows are ever read, but `.float()` on the
    # whole window allocates len(window) x |V| x 4 bytes - 0.53 GB at 1024 context on a
    # 128k vocabulary, which is what actually broke the plan/04 section 3 budget. fp16 ->
    # fp32 is lossless, so this changes memory only, never the argmax.
    rows = logits[prefix_len - 1:prefix_len + k].float()
    p, q = _verification_distributions(rows, proposal, k, temperature)

    result = speculative_step(p, q, proposal.tokens, rng)

    accept_vector = np.zeros(k, dtype=np.int64)
    accept_vector[:result.n_accepted] = 1
    tokens = np.append(proposal.tokens[:result.n_accepted], result.emitted)

    return StepOutcome(
        tokens=tokens.astype(np.int64),
        n_accepted=result.n_accepted,
        accept_vector=accept_vector,
        entropy=proposal.entropy,
        confidence=proposal.confidence,
        margin=proposal.margin,
        proposed_tokens=proposal.tokens,
        **(_target_trace(rows, proposal, k, p, q) if trace else {}),
    )


@dataclass
class EngineState:
    """Opaque cache handle. Callers pass it back; they never index into it.

    Invariant, and the whole of the rollback: after every step both caches hold EXACTLY
    the tokens on the committed path - never a rejected proposal. The emitted token is
    deliberately not cached, because neither model has attended to it yet.
    """
    draft_past: Any = None
    target_past: Any = None


def _crop(cache, length):
    """Truncate a cache to `length` tokens. Rollback is exactly this, done twice.

    transformers deprecated `crop(positive)` (crop TO a length) in favour of
    `crop(negative)` (remove THAT MANY tokens), removing the positive form in 5.18. The
    two have inverted meanings, so the conversion is done here, once, rather than left as
    a call-site detail in the project's most safety-critical line.
    """
    if cache is None:
        return cache
    current = cache.get_seq_length()
    if current > length:
        cache.crop(-(current - length))
    return cache


@torch.no_grad()
def speculate_step(propose, target, input_ids, k, rng, temperature=0.0, state=None,
                   trace=False):
    """Cached speculation step. Must reproduce `speculate_step_uncached` exactly."""
    state = state or EngineState()
    prefix_len = input_ids.shape[1]

    extra = {} if temperature == 0.0 else {"temperature": temperature, "rng": rng}
    proposal = propose(input_ids, k, past_key_values=state.draft_past, **extra)
    k = len(proposal.tokens)      # upper bound -> actual; see speculate_step_uncached

    proposed = torch.as_tensor(proposal.tokens, device=input_ids.device).unsqueeze(0)
    window = torch.cat([input_ids, proposed], dim=1)
    cached = state.target_past.get_seq_length() if state.target_past is not None else 0
    out = target(input_ids=window[:, cached:], past_key_values=state.target_past,
                 use_cache=True)
    # Logits cover only the fed suffix, so index relative to `cached`.
    logits = out.logits[0]
    start = prefix_len - 1 - cached
    rows = logits[start:start + k + 1].float()   # slice before upcasting; see the oracle
    p, q = _verification_distributions(rows, proposal, k, temperature)

    result = speculative_step(p, q, proposal.tokens, rng)

    # Rollback. Everything from the first rejection onward is off the committed path and
    # must leave both caches, or the next step attends to tokens that were never emitted.
    committed = prefix_len + result.n_accepted
    _crop(out.past_key_values, committed)
    _crop(proposal.past_key_values, committed)

    accept_vector = np.zeros(k, dtype=np.int64)
    accept_vector[:result.n_accepted] = 1
    tokens = np.append(proposal.tokens[:result.n_accepted], result.emitted)

    return StepOutcome(
        tokens=tokens.astype(np.int64),
        n_accepted=result.n_accepted,
        accept_vector=accept_vector,
        entropy=proposal.entropy,
        confidence=proposal.confidence,
        margin=proposal.margin,
        proposed_tokens=proposal.tokens,
        state=EngineState(draft_past=proposal.past_key_values,
                          target_past=out.past_key_values),
        **(_target_trace(rows, proposal, k, p, q) if trace else {}),
    )


@dataclass
class GenerationResult:
    """A complete greedy speculative generation."""
    tokens: np.ndarray   # the emitted tokens, excluding the prompt
    steps: list          # one StepOutcome per speculation step, for tracing


@torch.no_grad()
def _eos_set(eos_token_id):
    """Every id that ends generation, as a set.

    `[FACT]` A model may declare SEVERAL. Qwen2.5-0.5B-Instruct has
    `tokenizer.eos_token_id = 151645` (`<|im_end|>`) but
    `generation_config.eos_token_id = [151645, 151643]`, and it emits 151643
    (`<|endoftext|>`) in ordinary greedy continuation.

    `[OURS]` Accepting only the tokenizer's single id is what made G1 "fail" at 48 tokens:
    `transformers.generate` stopped at the 151643 and ours ran on, so two sequences that
    agreed on every token they shared were scored as diverging. The engine was correct
    throughout. Take the ids from the MODEL's generation config, not the tokenizer's
    convenience attribute - the tokenizer knows what a sentence ends with, the model knows
    what IT stops on. See `docs/audits/g1-token-horizon-2026-08-28.md`.
    """
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, (list, tuple, set)):
        return {int(t) for t in eos_token_id}
    return {int(eos_token_id)}


def generate(propose, target, input_ids, max_new_tokens, k, rng, temperature=0.0,
             eos_token_id=None, step_fn=speculate_step, trace=False):
    """Speculatively decode up to max_new_tokens.

    `step_fn` is injectable so the uncached oracle can drive the same loop - the two must
    produce identical output, which is what makes the cache an optimisation rather than a
    rewrite.

    A step emits n_accepted + 1 tokens, so the final step usually overshoots
    max_new_tokens or runs past an end-of-sequence token. Both are truncated here, and
    generation stops: a step is atomic, so there is no way to "un-emit" part of one.
    """
    ids = input_ids
    eos_ids = _eos_set(eos_token_id)
    emitted, steps, state = [], [], None

    while len(emitted) < max_new_tokens:
        outcome = step_fn(propose, target, ids, k=k, rng=rng, temperature=temperature,
                          state=state, trace=trace)
        steps.append(outcome)
        new = [int(t) for t in outcome.tokens]

        stop = False
        hit = next((i for i, t in enumerate(new) if t in eos_ids), None)
        if hit is not None:
            new = new[:hit + 1]
            stop = True
        room = max_new_tokens - len(emitted)
        if len(new) > room:
            new = new[:room]
            stop = True

        emitted.extend(new)
        ids = torch.cat(
            [ids, torch.as_tensor(new, device=ids.device).unsqueeze(0)], dim=1)
        state = outcome.state
        if stop:
            break

    return GenerationResult(tokens=np.array(emitted, dtype=np.int64), steps=steps)
