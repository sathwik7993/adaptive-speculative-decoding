"""Everything the demo dashboard computes, kept out of the UI so it can be tested.

`[OURS]` FR-21: the dashboard is **not a measurement instrument**. It runs on Tier L,
where wall-clock is never a benchmark (traps #9, #12), so the speed it shows is the
COUNT model from `scripts/oracle_k.py` - emitted / (target calls + c * draft calls) -
with `c` a stated parameter, never a laptop timing.
"""
from dataclasses import dataclass, field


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

    def __init__(self, pair, max_len=768, k_top=8, noise=0.0, bucket=128):
        from specaudit.fast_engine import GraphModel
        self.pair, self.tok, self.noise = pair, pair.tokenizer, noise
        self.max_len = max_len
        # Sized for the 3 GB cap: widths up to k_top + 1 (the chosen policy drafts <= 4,
        # copies <= 8), buckets every 128 slots, outputs reduced inside the graphs.
        buckets = range(bucket, max_len, bucket)
        self.target = GraphModel(pair.target, max_len=max_len, widths=range(1, k_top + 2),
                                 buckets=buckets, reduce="argmax")
        self.draft = GraphModel(pair.draft, max_len=max_len, widths=(1, 2, 4, 8),
                                buckets=buckets, reduce="signals")
        self.eos = pair.target.generation_config.eos_token_id

    def warm(self, upto=None):
        """Capture every graph a decode up to `upto` positions can need, untimed."""
        import torch
        upto = upto or self.max_len
        ctx = torch.randint(100, 20000, (1, 8), device="cuda")
        for g in (self.target, self.draft):
            g.prefill(ctx)
            for b in g.buckets:
                if b > upto:
                    break
                for w in g.widths:
                    pos = max(0, b - w)
                    if pos + w <= g.max_len:
                        g.step(pos, [5] * w)

    def prompt_ids(self, question, max_new_tokens):
        """Chat-templated ids; a long prompt keeps its END (the question) and is cut."""
        ids = encode(self.tok, question).to("cuda")
        room = self.max_len - max_new_tokens - 32
        if ids.shape[1] > room:
            ids = ids[:, -room:]
        return ids

    def run(self, question, arms, max_new_tokens=128):
        """Plain decoding, then each arm in `arms` {name: (make_controller, copy_k)}."""
        from specaudit.equivalence import compare
        from specaudit.fast_engine import fast_autoregressive, fast_generate
        ids = self.prompt_ids(question, max_new_tokens)
        # One short untimed decode per arm first. `[OURS]` Without it the first arm timed
        # (plain decoding) absorbed one-off costs - showing 111 words/s instead of ~140 on
        # the first question - which inflated every speed-up shown after it.
        fast_autoregressive(self.target, ids, 16, self.eos)
        for make, copy_k in arms.values():
            fast_generate(self.draft, self.target, ids, make(), 16, self.eos, copy_k=copy_k)
        base = fast_autoregressive(self.target, ids, max_new_tokens, self.eos)
        runs = [ArmRun("Normal decoding (big model alone)", base.tokens,
                       self.tok.decode(base.tokens, skip_special_tokens=True),
                       base.seconds, target_calls=base.target_calls,
                       message="the reference answer")]
        for name, (make, copy_k) in arms.items():
            res = fast_generate(self.draft, self.target, ids, make(), max_new_tokens,
                                self.eos, copy_k=copy_k)
            level, message = verdict(compare(self.pair.target, ids, res.tokens,
                                             base.tokens, noise=self.noise))
            runs.append(ArmRun(name, res.tokens,
                               self.tok.decode(res.tokens, skip_special_tokens=True),
                               res.seconds, res.steps, res.proposals, res.target_calls,
                               res.draft_calls, base.seconds / res.seconds, level, message))
        return ids, runs
