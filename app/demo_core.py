"""Everything the demo dashboard computes, kept out of the UI so it can be tested.

The reference demo estimates costs from counts. FastDemo times each method on the same target.
"""
from dataclasses import dataclass, field
from threading import Lock

# Streamlit shares one model across sessions. Both KV caches belong to a whole decode.
_DECODE_LOCK = Lock()
MAX_DRAFT = 8


@dataclass
class Summary:
    emitted: int                 # tokens shown to the user
    target_calls: int            # one per speculation step
    draft_calls: int             # one per proposed token
    k_per_step: list = field(default_factory=list)
    accepted_per_step: list = field(default_factory=list)
    c: float = 0.20

    @property
    def normal_target_calls(self):
        """Ordinary decoding calls the big model once per token."""
        return self.emitted

    @property
    def target_calls_saved(self):
        return self.normal_target_calls - self.target_calls

    @property
    def tokens_per_target_call(self):
        return self.emitted / self.target_calls

    @property
    def improvement_factor(self):
        """IF = emitted / (target calls + c * draft calls); ordinary decoding is 1.0."""
        return self.emitted / (self.target_calls + self.c * self.draft_calls)


def summarise(steps, c=0.20, emitted=None):
    """Counts and the improvement factor for one generation.

    `emitted` is the length actually returned by `generate()`, which truncates the last
    step at max_new_tokens or end-of-sequence. Default: every token the steps produced.
    """
    if not steps:
        raise ValueError("no speculation steps: nothing was generated")
    k_per_step = [len(s.accept_vector) for s in steps]
    if emitted is None:
        emitted = sum(len(s.tokens) for s in steps)
    return Summary(emitted=int(emitted), target_calls=len(steps),
                   draft_calls=sum(k_per_step), k_per_step=k_per_step,
                   accepted_per_step=[int(s.n_accepted) for s in steps], c=float(c))


def segments(steps, emitted=None):
    """Each step as {kept, discarded, target}, for colouring on screen.

    `kept` are draft tokens the target accepted; `discarded` are the rejected one and
    everything drafted after it; `target` is the one token the target supplies itself
    (a correction, or the bonus after full acceptance). Tokens past `emitted` were
    computed but cut by `generate()`, so they are not shown as output.
    """
    out, left = [], None if emitted is None else int(emitted)
    for s in steps:
        if left is not None and left <= 0:
            break
        n = int(s.n_accepted)
        kept = [int(t) for t in s.proposed_tokens[:n]]
        discarded = [int(t) for t in s.proposed_tokens[n:]]
        target = int(s.tokens[n]) if len(s.tokens) > n else None
        if left is not None:
            if len(kept) >= left:
                kept, target = kept[:left], None
            elif len(kept) + 1 > left:
                target = None
            left -= len(kept) + (target is not None)
        out.append({"kept": kept, "discarded": discarded, "target": target})
    return out


@dataclass
class DemoRun:
    prompt_ids: object
    tokens: list          # what speculative decoding emitted
    reference: list       # what the big model alone emits (ADR-0004 settings)
    text: str
    reference_text: str
    summary: Summary
    segments: list
    level: str
    message: str


def encode(tok, question, chat=True):
    """Prompt ids for one question. Instruct models answer properly only when templated."""
    if chat and getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": question}],
                                       tokenize=False, add_generation_prompt=True)
    else:
        text = question
    return tok(text, return_tensors="pt").input_ids


def run_demo(tok, draft, target, question, controller, k_max=4, max_new_tokens=64,
             c=0.20, noise=None, chat=True, seed=0):
    """Speculative decode with `controller`, then the big model alone, then compare.

    Greedy (T = 0) only: that is where the output guarantee is checkable token by token.
    """
    from functools import partial

    import numpy as np
    import torch

    from specaudit.draft import propose
    from specaudit.engine import generate
    from specaudit.equivalence import NOISE_FLOOR, compare

    device = next(target.parameters()).device
    ids = encode(tok, question, chat).to(device)
    eos = target.generation_config.eos_token_id
    result = generate(partial(propose, draft, controller=controller), target, ids,
                      max_new_tokens=max_new_tokens, k=k_max,
                      rng=np.random.default_rng(seed), eos_token_id=eos)
    tokens = [int(t) for t in result.tokens]

    with torch.no_grad():
        # repetition_penalty=1.0: pure target decoding, per ADR-0004.
        out = target.generate(ids, max_new_tokens=len(tokens), do_sample=False,
                              repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
    reference = [int(t) for t in out[0, ids.shape[1]:]]

    report = compare(target, ids, tokens, reference,
                     noise=NOISE_FLOOR if noise is None else noise)
    level, message = verdict(report)
    return DemoRun(prompt_ids=ids, tokens=tokens, reference=reference,
                   text=tok.decode(tokens, skip_special_tokens=True),
                   reference_text=tok.decode(reference, skip_special_tokens=True),
                   summary=summarise(result.steps, c=c, emitted=len(tokens)),
                   segments=segments(result.steps, emitted=len(tokens)),
                   level=level, message=message)


def verdict(report):
    """(level, plain-English sentence) for a `specaudit.equivalence.MatchReport`.

    Levels: identical, tie (ADR-0005: a near-tie broken the other way - allowed),
    length (same words, stopped at a different place), defect (a real difference).
    """
    if report.exact:
        return "identical", "Output is word-for-word the same as the big model alone."
    if report.tie_explained:
        return "tie", ("Same output up to word %d, where the big model had a near-tie "
                       "(gap %.3f, below its noise floor). Either word is its own "
                       "choice - allowed by ADR-0005." % (report.first_divergence + 1,
                                                           report.gap))
    if report.length_mismatch is not None:
        a, b = report.length_mismatch
        return "length", ("Every shared word is the same; the two runs stopped at "
                          "different lengths (%d vs %d)." % (a, b))
    return "defect", ("Output differs at word %d with a clear gap (%.3f). This would be "
                      "a bug." % (report.first_divergence + 1, report.gap))


# ------------------------------------------------------------------ the fast laptop demo
@dataclass
class ArmRun:
    """One decode of one question under one policy, on the graphed engine."""
    name: str
    tokens: list
    text: str
    seconds: float
    steps: list = field(default_factory=list)
    proposals: list = field(default_factory=list)
    target_calls: int = 0
    draft_calls: int = 0
    speedup: float = 1.0          # plain decoding seconds / this arm's seconds
    level: str = "identical"
    message: str = ""

    @property
    def tokens_per_second(self):
        return len(self.tokens) / self.seconds if self.seconds else 0.0


def fast_segments(run):
    """`segments` for a fast-engine run: {kept, discarded, target, copy} per step.

    The first token comes from the big model's prefill, so it is its own segment. A
    step's tokens are run.tokens[start : start + emitted] (already cut at the end of
    the answer): the accepted proposals, then the big model's own token if one fits.
    """
    if not run.tokens:
        return []
    out = [{"kept": [], "discarded": [], "target": int(run.tokens[0]), "copy": False}]
    for step, prop in zip(run.steps, run.proposals):
        n_kept = min(step.accepted, step.emitted)
        target = (int(run.tokens[step.start + n_kept]) if step.emitted > n_kept else None)
        out.append({"kept": [int(t) for t in prop[:n_kept]],
                    "discarded": [int(t) for t in prop[step.accepted:]],
                    "target": target, "copy": step.source == "copy"})
    return out


class FastDemo:
    """The laptop demo engine: one graphed target and draft, every policy on them.

    `[OURS]` Wall-clock on this laptop IS shown, because every arm - plain decoding
    included - runs on the same CUDA-graph engine, graphs are captured before anything
    is timed, and the arms run back to back on the same question. What it is not is a
    T4 number: it is labelled as this machine, and the T4 tab keeps the measured ones.
    """

    def __init__(self, pair, max_len=768, k_top=MAX_DRAFT, noise=0.0, bucket=128,
                 confidence_only=False, eager_target=False, graph_prefill=True,
                 fused_draft_prompt=True):
        from specaudit.fast_engine import GraphModel
        self.pair, self.tok, self.noise = pair, pair.tokenizer, noise
        self.max_len = max_len
        self.k_top = k_top
        # Sized for the 3 GB cap: widths up to k_top + 1 (the chosen policy drafts <= 4,
        # copies <= 8), buckets every 128 slots, outputs reduced inside the graphs.
        buckets = range(bucket, max_len, bucket)
        if eager_target:
            from specaudit.fast_engine import EagerTarget
            self.target = EagerTarget(pair.target, k_top)
        else:
            widths = range(1, k_top + 2)
            self.target = GraphModel(pair.target, max_len=max_len, widths=widths,
                                     buckets=buckets, reduce="argmax")
        widths = (1, 2, 4, 8, 32) if confidence_only and graph_prefill else (1, 2, 4, 8)
        self.draft = GraphModel(pair.draft, max_len=max_len, widths=widths,
                                buckets=buckets, reduce="confidence" if confidence_only else "signals",
                                graph_prompt=confidence_only and graph_prefill and fused_draft_prompt)
        self.eos = pair.target.generation_config.eos_token_id

    def warm(self, upto=None):
        """Capture every graph a decode up to `upto` positions can need, untimed."""
        with _DECODE_LOCK:
            self._warm(upto)

    def _warm(self, upto):
        import torch
        upto = upto or self.max_len
        ctx = torch.randint(100, 20000, (1, 8), device="cuda")
        for g in (self.target, self.draft):
            g.prefill(ctx)
            for b in getattr(g, "buckets", ()):
                for w in g.widths:
                    pos = max(0, b - w)
                    if pos + w <= g.max_len:
                        g.step(pos, [5] * w)
                if b >= upto:
                    break
            if getattr(g, "graph_prompt", False):
                g.warm_prompts()

    def prompt_ids(self, question, max_new_tokens, chat=True):
        """Keep the end of long chat prompts. Raw benchmark prompts must fit fully."""
        room = self.max_len - max_new_tokens
        if max_new_tokens < 1 or room < 1:
            raise ValueError("output budget leaves no room for the prompt")
        ids = encode(self.tok, question, chat).to("cuda")
        if not chat and ids.shape[1] > room:
            raise ValueError("raw benchmark prompt exceeds context capacity")
        return ids[:, -room:]

    def run(self, question, arms, max_new_tokens=128, *, rotation=0, chat=True):
        """Rotate the actual timed order, return the reference first for callers."""
        from specaudit.equivalence import compare
        from specaudit.fast_engine import fast_autoregressive, fast_generate
        for make, copy_k in arms.values():
            if not 0 <= copy_k <= self.k_top or not 1 <= make().k_max <= self.k_top:
                raise ValueError("draft and copy lengths must fit the captured widths")
        ids = self.prompt_ids(question, max_new_tokens, chat)
        names = [None, *arms]
        offset = rotation % len(names)
        order = names[offset:] + names[:offset]

        def decode(name, limit):
            if name is None:
                return fast_autoregressive(self.target, ids, limit, self.eos)
            make, copy_k = arms[name]
            return fast_generate(self.draft, self.target, ids, make(), limit,
                                 self.eos, copy_k=copy_k)

        with _DECODE_LOCK:
            for name in names:
                decode(name, min(16, max_new_tokens))
            measured = {name: decode(name, max_new_tokens) for name in order}
            base = measured[None]
            runs = []
            for name in names:
                res = measured[name]
                level, message = "identical", "the reference answer"
                if name is not None:
                    level, message = verdict(compare(self.pair.target, ids, res.tokens,
                                                     base.tokens, noise=self.noise))
                runs.append(ArmRun(name or "Normal decoding (big model alone)", res.tokens,
                                   self.tok.decode(res.tokens, skip_special_tokens=True),
                                   res.seconds, res.steps, res.proposals, res.target_calls,
                                   res.draft_calls, base.seconds / res.seconds, level, message))
        return ids, runs
