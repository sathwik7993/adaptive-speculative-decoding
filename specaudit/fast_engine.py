"""Greedy speculative decoding on captured CUDA graphs.

`[OURS]` Why this exists. On the RTX 3050 laptop the eager draft step cost 54 ms and the
eager target step 62 ms, and verifying 1 or 12 drafted tokens cost the same
(tier_l_results/policy_search/step_ms.json). That shape means the GPU was idle: the time
went on launching ~400 small kernels per forward from Python, not on arithmetic. With the
draft costing 0.86 of a target step, speculation loses to plain decoding at ANY draft
length, so no draft-length policy could show a wall-clock win on the demo machine.

A CUDA graph records the kernels of one forward once and replays them with a single
launch. That needs every tensor address fixed in advance, so this module uses a
`StaticCache` and one graph per window width, and keeps the per-step host work to two
small uploads (the tokens and the start position).

Correctness rests on three facts, each pinned in tests/test_fast_engine.py:

- the cache write position. In transformers 5.16 `StaticLayer.update` writes at its own
  on-device `cumulative_length` counter and IGNORES `cache_position`. A graph replays the
  counter's in-place `add_`, so it drifts. Each replay therefore first copies the start
  position into every layer's counter, inside the graph. Rollback is that copy: entries
  past the position are stale but masked, and are overwritten by the next write.
- the attention mask. Left to the library, the mask is built once at capture and frozen.
  It is built here instead, inside the graph, from the static position buffer.
- the tokens. Greedy decoding on graphs equals `generate`; speculative decoding equals
  greedy decoding (the acceptance rule at T = 0 is the argmax comparison, unchanged).

Scope: T = 0 only, batch 1. Sampling stays on `specaudit.engine`.
"""
from dataclasses import dataclass, field
import gc
import time

import numpy as np
import torch
from transformers import StaticCache

from specaudit.controller import DraftView

ATTENTION = "specaudit_bucketed"
_BUCKET = [None]     # keys to read, set while a graph is captured or a prefill runs


def _bucketed_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                   is_causal=None, **kwargs):
    """SDPA over the first `_BUCKET[0]` cache slots only, with native grouped-query heads.

    `[OURS]` A static cache hands attention all `max_len` slots. Profiled on the int4
    draft, attending over 1024 mostly-masked slots cost 1.53 ms of a 5.25 ms step, and
    HF's `repeat_kv` copying 2 KV heads out to 14 for it cost 0.78 ms more. Reading only
    the bucket that holds the current position, and letting SDPA group the heads itself
    (`enable_gqa`), removes both. Slots past the bucket are never needed: the caller picks
    the smallest bucket that covers every position in the window.
    """
    b = _BUCKET[0]
    if b is not None and key.shape[2] > b:
        key, value = key[:, :, :b], value[:, :, :b]
        if attention_mask is not None:
            attention_mask = attention_mask[..., :b]
    if attention_mask is not None and attention_mask.dtype != torch.bool             and attention_mask.dtype != query.dtype:
        attention_mask = attention_mask.to(query.dtype)
    causal = (attention_mask is None and query.shape[2] > 1
              and (is_causal if is_causal is not None else getattr(module, "is_causal", True)))
    groups = getattr(module, "num_key_value_groups", 1)
    if groups > 1 and not causal:
        # Fold the query heads that share a KV head into the query-length axis: one KV
        # head then serves G*w query rows and SDPA's efficient kernel runs with no copy of
        # K or V. Graphed, at 384 keys: 29 us, against 41 us repeating K/V and 76 us for
        # `enable_gqa` (which falls back to the math kernel when a mask is given).
        bsz, heads, w, dim = query.shape
        kv = key.shape[1]
        folded = query.reshape(bsz, kv, groups * w, dim)
        mask = attention_mask
        if mask is not None:
            mask = mask.expand(bsz, 1, w, mask.shape[-1]).repeat(1, 1, groups, 1)
        out = torch.nn.functional.scaled_dot_product_attention(
            folded, key, value, attn_mask=mask, dropout_p=0.0, scale=scaling)
        out = out.reshape(bsz, heads, w, dim)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, scale=scaling,
            is_causal=causal, enable_gqa=groups > 1)
    return out.transpose(1, 2).contiguous(), None


def _register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register(ATTENTION, _bucketed_sdpa)
    AttentionMaskInterface.register(ATTENTION, sdpa_mask)


_register()


class _Using:
    """Run the model with the bucketed attention, then put its own back."""

    def __init__(self, model, bucket):
        self.model, self.bucket = model, bucket

    def __enter__(self):
        self.saved = self.model.config._attn_implementation
        self.model.config._attn_implementation = ATTENTION
        _BUCKET[0] = self.bucket

    def __exit__(self, *exc):
        self.model.config._attn_implementation = self.saved
        _BUCKET[0] = None


class EagerTarget:
    """Dynamic-cache target for INT8 models. Only the fp16 draft needs graphs."""
    reduce = "argmax"

    def __init__(self, model, k_top):
        self.model = model
        self.widths = range(1, k_top + 2)
        self.cache = None

    @torch.no_grad()
    def prefill(self, input_ids):
        self.cache = None
        out = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        self.cache = out.past_key_values
        return out.logits[0]

    @torch.no_grad()
    def step(self, pos, tokens):
        cached = self.cache.get_seq_length()
        if pos > cached:
            raise ValueError("target cache missing committed prefix")
        if pos < cached:
            self.cache.crop(pos - cached)
        ids = torch.tensor([tokens], device=self.model.device)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.logits[0].argmax(-1)


class GraphModel:
    """One causal LM on a static cache, with a captured graph per window width.

    `step(pos, tokens)` feeds `tokens` at positions pos, pos+1, ... and returns their
    logits, (width, V). The returned tensor is the graph's own output buffer: read it
    before the next `step` on this model, which overwrites it.
    """

    def __init__(self, model, max_len=1024, widths=(1,), buckets=None, reduce=None,
                 graph_prompt=False):
        self.model = model
        self.graph_prompt = graph_prompt
        if graph_prompt and reduce != "confidence":
            raise ValueError("draft graph prompts require confidence reduction")
        self._prompt_widths = ()
        # What a replay hands back. None: the (width, V) logits. "argmax": the (width,)
        # greedy choices. "signals": (token, entropy, confidence, margin) of the LAST row.
        # `[OURS]` Reducing inside the graph turns each graph's 151936-wide output into a
        # temporary the shared pool reuses; keeping full logits per (width, bucket) graph
        # overran the 3 GB cap when the demo captured all of them up front.
        if reduce not in (None, "argmax", "signals", "confidence"):
            raise ValueError("unknown graph reduction: %r" % reduce)
        self.reduce = reduce
        self.max_len = max_len
        self.widths = tuple(sorted(set(widths)))
        # Cache lengths attention may read. One graph per (width, bucket), captured on
        # first use; the step picks the smallest bucket covering its whole window.
        if buckets is None:
            buckets = range(64, max_len, 64)
        self.buckets = tuple(sorted(set(b for b in buckets if b < max_len))) + (max_len,)
        self.device = next(model.parameters()).device
        self.dtype = model.dtype
        self.cache = StaticCache(config=model.config, max_cache_len=max_len)
        self._graphs = {}
        self._pool = None
        self._inp, self._host, self._copied = {}, {}, {}
        self._ready = False

    def _counters(self):
        return [layer.cumulative_length for layer in self.cache.layers]

    @torch.no_grad()
    def prefill(self, input_ids):
        """Reset the cache and run the prompt eagerly; returns the LAST position's logits."""
        n = input_ids.shape[1]
        if n >= self.max_len:
            raise ValueError("prompt of %d tokens does not fit a %d-token cache"
                             % (n, self.max_len))
        if self._ready:
            for c in self._counters():
                c.fill_(0)
        with _Using(self.model, self._bucket(n)):
            out = self.model(input_ids=input_ids.to(self.device), past_key_values=self.cache,
                             cache_position=torch.arange(n, device=self.device),
                             use_cache=True, logits_to_keep=1)
        if not self._ready:
            if not all(isinstance(c, torch.Tensor) for c in self._counters()):
                raise RuntimeError(
                    "StaticCache layers have no tensor `cumulative_length`; this module "
                    "relies on the transformers 5.16 write-position behaviour")
            self._ready = True
        return out.logits[0]

    def warm_prompts(self):
        """Capture dedicated draft prompt graphs after initializing the cache."""
        if not self._ready or self.reduce != "confidence":
            raise RuntimeError("initialize the draft with prefill first")
        widths = tuple(w for w in (16, 32, 48, 64, 96, 128) if w <= self.max_len)
        for w in widths:
            self._replay(w, self._bucket(w), [5] * w + [w - 1], prompt=True)
        self._prompt_widths = widths

    def prompt_width(self, n):
        if self.graph_prompt and 0 < n < self.max_len:
            return next((w for w in self._prompt_widths if w >= n), None)

    def prompt_proposal(self, seq, width):
        # Causal padding is overwritten when decoding resumes at len(seq).
        staged = [*seq] + [0] * (width - len(seq)) + [len(seq) - 1]
        return self._replay(width, self._bucket(width), staged, prompt=True)

    def prefill_draft(self, input_ids, seq):
        """Populate KV only. The next step overwrites any causal right padding."""
        width = 32
        starts = range(0, len(seq), width)
        if (not seq or len(seq) >= self.max_len or
                len(seq) > min(128, self.max_len // width * width) or
                any((width, self._bucket(i + width), False) not in self._graphs for i in starts)):
            self.prefill(input_ids)
            return
        for i in starts:
            chunk = seq[i:i + width]
            self.step(i, chunk + [0] * (width - len(chunk)))

    def _inputs(self, w):
        """The device input buffer for width w: [tokens..., start], shared by buckets."""
        if w not in self._inp:
            self._inp[w] = torch.empty(w + 1, dtype=torch.long, device=self.device)
            self._host[w] = torch.empty(w + 1, dtype=torch.long, pin_memory=True)
            self._copied[w] = torch.cuda.Event()
        return self._inp[w]

    def _bucket(self, end):
        return next(b for b in self.buckets if b >= end)

    def _capture(self, w, bucket, staged, prompt):
        # The warm-up below EXECUTES the forward, writing into the cache, so the buffers
        # must already hold the real step's inputs: zeros would overwrite the prompt's
        # first w cache rows with token 0.
        inp = self._inputs(w)
        inp.copy_(staged)
        ids = inp[:w].view(1, w)
        # The final input is the row of the last real prompt token for prefill,
        # or the KV write position for ordinary decode graphs.
        start = torch.zeros_like(inp[w:]) if prompt else inp[w:]
        options = {}
        if prompt:
            options["logits_to_keep"] = inp[w:]
        elif self.reduce in ("confidence", "signals"):
            options["logits_to_keep"] = 1
        offsets = torch.arange(w, device=self.device)
        columns = torch.arange(bucket, device=self.device)
        neg = torch.finfo(self.dtype).min
        counters = self._counters()

        def forward():
            for c in counters:
                c.copy_(start[0])
            pos = start + offsets                                  # (w,)
            visible = columns[None, :] <= pos[:, None]
            mask = torch.where(visible, 0.0, neg).to(self.dtype)[None, None]
            logits = self.model(input_ids=ids, past_key_values=self.cache,
                                cache_position=pos, attention_mask=mask,
                                use_cache=True, **options).logits[0]
            if self.reduce == "argmax":
                return logits.argmax(-1)
            if self.reduce == "signals":
                return _packed_signals(logits[-1])
            if self.reduce == "confidence":
                confidence, token = torch.softmax(logits[-1].float(), dim=-1).max(dim=0)
                return torch.stack([token.float(), confidence])
            return logits

        # Warm up on a side stream (allocator and library workspaces), then capture.
        using = _Using(self.model, bucket)
        using.__enter__()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                forward()
        torch.cuda.current_stream().wait_stream(side)
        # A collection DURING capture can free an older graph or tensor, which is a CUDA
        # call the capture rejects (cudaErrorStreamCaptureInvalidated). Collect first.
        gc.collect()
        gc.disable()
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, capture_error_mode="thread_local"):
                out = forward()
        finally:
            gc.enable()
            using.__exit__()
        self._pool = graph.pool()
        # `forward` is kept because it owns `offsets` and `columns`. A graph replays raw
        # addresses: had the closure been collected, those two tensors would be freed, the
        # allocator would hand their memory to someone else, and every replay would build
        # its mask from whatever lives there now - wrong tokens, no error.
        self._graphs[w, bucket, prompt] = (graph, ids, start, out)
        self._keep = getattr(self, "_keep", []) + [forward]

    @torch.no_grad()
    def step(self, pos, tokens):
        w = len(tokens)
        if w not in self.widths:
            raise ValueError("no graph for width %d; widths are %s" % (w, self.widths))
        if not self._ready:
            raise RuntimeError("call prefill() before step()")
        if pos + w > self.max_len:
            raise ValueError("position %d + %d tokens overflows the %d-token cache"
                             % (pos, w, self.max_len))
        return self._replay(w, self._bucket(pos + w), [*tokens, pos])

    @torch.no_grad()
    def _replay(self, w, bucket, values, prompt=False):
        if (w, bucket, prompt) not in self._graphs:
            self._capture(w, bucket, torch.tensor(values, dtype=torch.long), prompt)
        graph, ids, start, out = self._graphs[w, bucket, prompt]
        # ONE asynchronous upload from pinned memory. `[OURS]` Two blocking copies from
        # pageable memory per call stalled the CPU on the GPU every step - part of why the
        # wall clock trailed the simulator. The pinned buffer may only be rewritten once
        # its previous copy has run, hence the event.
        host = self._host[w]
        self._copied[w].synchronize()
        host.numpy()[:] = values
        self._inputs(w).copy_(host, non_blocking=True)
        self._copied[w].record()
        graph.replay()
        return out


@dataclass
class FastResult:
    """One decode: tokens, per-step record, and what it cost."""
    tokens: list
    steps: list = field(default_factory=list)     # SimStep per speculation step
    target_calls: int = 0                          # including the prefill
    draft_calls: int = 0                           # draft forwards after the prefill
    seconds: float = 0.0                           # wall clock, prefill included
    proposals: list = field(default_factory=list)  # tokens proposed at each step

    @property
    def tokens_per_second(self):
        return len(self.tokens) / self.seconds if self.seconds else 0.0


def _eos_set(eos_token_id):
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return set(eos_token_id)


def _packed_signals(row):
    """[token, entropy, confidence, margin] of one logit row, as one float tensor."""
    probs = torch.softmax(row.float(), dim=-1)
    top = torch.topk(probs, 2)
    return torch.stack([top.indices[0].float(), torch.special.entr(probs).sum(),
                        top.values[0], top.values[0] - top.values[1]])


def _choices(model, out):
    """Greedy token per row of a step's output, as a list."""
    if getattr(model, "reduce", None) == "argmax":
        return out.tolist()
    return out.argmax(-1).tolist()


def _draft_signals(model, out):
    """(token, entropy, confidence, margin) after the last token a draft step was fed."""
    if getattr(model, "reduce", None) == "confidence":
        token, confidence = out.tolist()
        return int(token), None, confidence, None
    if getattr(model, "reduce", None) == "signals":
        token, entropy, confidence, margin = out.tolist()
        return int(token), entropy, confidence, margin
    return _signals(out[-1])


def _signals(row):
    """Greedy token and the three draft signals from one logit row, in ONE device sync.

    Same definitions as `specaudit.draft.token_signals` (raw softmax, nats, top-1 and
    top-1 minus top-2), computed in float32 on the GPU rather than float64 on the CPU:
    copying a 151k-entry row to the host every draft token would cost more than the
    graph saves. `entr` is -p log p with 0 log 0 = 0.
    """
    token, entropy, confidence, margin = _packed_signals(row).tolist()
    return int(token), entropy, confidence, margin


def _sync_clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def _commit(out, new, eos, max_new_tokens):
    """Append a step's tokens, cut at end-of-sequence or the budget; True means stop."""
    for i, t in enumerate(new):
        if len(out) >= max_new_tokens:
            return i, True
        out.append(t)
        if t in eos:
            return i + 1, True
    return len(new), len(out) >= max_new_tokens


@torch.no_grad()
def fast_autoregressive(target, input_ids, max_new_tokens, eos_token_id=None):
    """Plain greedy decoding on the target's width-1 graph: the honest baseline.

    `[OURS]` The speed-up is measured against THIS, not against eager decoding. Comparing
    graphed speculation with eager plain decoding would credit speculation with the
    graph's win, which belongs to both.
    """
    eos = _eos_set(eos_token_id)
    t0 = _sync_clock()
    tok = int(target.prefill(input_ids)[-1].argmax())
    out, pos, calls = [], input_ids.shape[1], 1
    _, stop = _commit(out, [tok], eos, max_new_tokens)
    while not stop:
        tok = _choices(target, target.step(pos, [tok]))[-1]
        calls += 1
        pos += 1
        _, stop = _commit(out, [tok], eos, max_new_tokens)
    return FastResult(tokens=out, target_calls=calls, seconds=_sync_clock() - t0)


def _catch_up(draft, seq, valid):
    """Feed the draft every committed token it has not seen; returns the last logit row.

    `seq` is the committed sequence (prompt + output, the newest token last) and the
    draft cache is correct for seq[:valid]. The missing tokens go in power-of-two chunks
    so a handful of graph widths covers any lag. Returns (step output, draft calls).
    """
    # Replaying committed tokens on the left lets a single wider graph cover
    # a non-power-of-two gap. The graph resets the cache cursor before writing.
    missing = len(seq) - valid
    if missing > 1:
        for width in draft.widths:
            if missing <= width <= len(seq):
                return draft.step(len(seq) - width, seq[-width:]), 1
    feed, at, calls, out = seq[valid:], valid, 0, None
    while feed:
        w = 1 << (len(feed).bit_length() - 1)
        w = max(x for x in draft.widths if x <= w)
        out = draft.step(at, feed[:w])
        feed, at, calls = feed[w:], at + w, calls + 1
    return out, calls


@torch.no_grad()
def fast_generate(draft, target, input_ids, controller, max_new_tokens,
                  eos_token_id=None, copy_k=0, copy_index=True):
    """Greedy speculative decoding on graphs. Output equals `fast_autoregressive`.

    Positions. `seq` is the committed sequence; its newest token `pending` sits at
    `pos = len(seq) - 1` and the target cache does not hold it yet. A step proposes
    d1..dk, then the target scores [pending, d1..dk] in one width-(k+1) pass, whose rows
    are its own choices after each prefix. The longest agreeing prefix d1..da is kept and
    the target's own next token is appended. Rejected entries left in either cache lie
    past the new `pos`: masked, and overwritten by the next write.

    Proposals come from the draft model under `controller` - or, with `copy_k > 0`, first
    from a free prompt-lookup copy of up to copy_k tokens (specaudit.ngram) whenever the
    context offers one. The draft cache is then behind; `draft_valid` records how much of
    `seq` it holds, and the next model step feeds it the rest (`_catch_up`).

    `copy_index=True` takes those copies from one incremental index (`specaudit._native`:
    Rust if built, else Python) fed the tokens `seq` gains, instead of rescanning `seq`
    with `lookup` every step: same proposals, constant cost per step however long the
    context. With SPECAUDIT_CHECK_INDEX=1
    every step also compares the index with `lookup` and raises on a difference.
    """
    from specaudit.ngram import lookup
    from specaudit.policy_sim import SimStep

    eos = _eos_set(eos_token_id)
    k_max = controller.k_max
    if getattr(draft, "reduce", None) == "confidence":
        from specaudit.controller import ConfidenceStop, FixedK
        if not (type(controller) is FixedK or
                (type(controller) is ConfidenceStop and controller.signal == "confidence")):
            raise ValueError("confidence graphs support only fixed k or confidence stopping")
    if max_new_tokens < 1 or copy_k < 0:
        raise ValueError("positive output budget and non-negative copy length required")
    if any(w not in target.widths for w in range(1, max(k_max, copy_k) + 2)):
        raise ValueError("target verification width unavailable for requested draft length")
    if copy_k and copy_index:
        from specaudit import _native
        _native.backend()  # Resolve and check the extension before timing.
    t0 = _sync_clock()
    seq = input_ids[0].tolist()
    first = int(target.prefill(input_ids)[-1].argmax())
    draft_valid = len(seq)
    initial = None
    if max_new_tokens > 2 and first not in eos:
        if getattr(draft, "reduce", None) == "confidence":
            width = draft.prompt_width(len(seq) + 1)
            if width:
                # The target's first token is already committed. Include it in
                # draft prefill so the last real row predicts the first proposal.
                initial = draft.prompt_proposal([*seq, first], width)
                draft_valid += 1
            else:
                draft.prefill_draft(input_ids, seq)
        else:
            draft.prefill(input_ids)
    out, steps, proposals = [], [], []
    target_calls, draft_calls = 1, 0
    _, stop = _commit(out, [first], eos, max_new_tokens)
    seq.append(first)
    index = None
    if copy_k and copy_index:
        import os
        index = _native.ngram_index(seq)
        check = os.environ.get("SPECAUDIT_CHECK_INDEX") == "1"

    while not stop:
        pos = len(seq) - 1
        # Verification supplies one extra token. A final singleton needs no draft.
        budget = max_new_tokens - len(out) - 1
        copy_limit = min(copy_k, budget)
        if not copy_limit:
            drafts = []
        elif index is None:
            drafts = lookup(seq, k=copy_limit)
        else:
            drafts = index.propose(copy_limit)
            if check and drafts != lookup(seq, k=copy_limit):
                raise AssertionError("NgramIndex %s disagrees with lookup at position %d"
                                     % (_native.backend(), pos))
        source = "copy" if drafts else "draft"
        if budget == 0:
            source = "plain"
        elif not drafts:
            if initial is not None and len(out) == 1:
                out_d, calls = initial, 0
            else:
                out_d, calls = _catch_up(draft, seq, draft_valid)
            draft_calls += calls
            for j in range(min(k_max, budget)):
                if j:
                    out_d = draft.step(pos + j, [drafts[-1]])
                    draft_calls += 1
                token, entropy, confidence, margin = _draft_signals(draft, out_d)
                drafts.append(token)
                view = DraftView(index=j, n_proposed=j + 1, entropy=entropy,
                                 confidence=confidence, margin=margin)
                if not controller.should_continue(view):
                    break
        k = len(drafts)

        choice = _choices(target, target.step(pos, [seq[-1]] + drafts))
        target_calls += 1
        accepted = 0
        while accepted < k and drafts[accepted] == choice[accepted]:
            accepted += 1
        new = drafts[:accepted] + [choice[accepted]]
        if source == "draft":
            # The draft was fed pending, d1 .. d(k-1); of those, the accepted ones are
            # now committed history it holds correctly.
            draft_valid = pos + 1 + min(accepted, k - 1)
            observe = getattr(controller, "observe", None)
            if observe is not None:
                observe(k, accepted)

        emitted, stop = _commit(out, new, eos, max_new_tokens)
        steps.append(SimStep(start=len(out) - emitted, k=k, accepted=accepted,
                             emitted=emitted, source=source))
        proposals.append(drafts)
        seq.extend(new[:emitted])
        if index is not None:
            index.extend(new[:emitted])

    return FastResult(tokens=out, steps=steps, target_calls=target_calls,
                      draft_calls=draft_calls, seconds=_sync_clock() - t0,
                      proposals=proposals)
