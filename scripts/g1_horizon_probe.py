"""Why does G1 fail at 48 tokens? Decompose the two paths into their differences.

THE QUESTION
------------

`docs/audits/g1-token-horizon-2026-08-28.md`: on the self-pair (Qwen2.5-0.5B against
itself, fp16), `scripts/g1_exact_match.py --pair small --max-new-tokens 48` fails on one
prompt of eight, at a top-2 gap of **1.13** - twenty times the measured fp16 noise floor -
with **100% acceptance**, so the rollback path never runs. It passes at 16, 24 and 32.

The audit narrowed it to "the two paths compute the same logits through different kernels"
and stopped there. That is not one difference, it is **two**, and they are separable:

    speculative cached : k+1 tokens per forward, KV cache carried across steps
    HF generate        : 1 token per forward,    KV cache carried across steps

WHAT THIS SCRIPT DOES
---------------------

Four decoding paths over one prompt, differing in one variable at a time:

    A  speculative, CACHED     k+1 per forward, cache      (what G1 tests)
    C  speculative, UNCACHED   k+1 per forward, no cache   (specaudit's own oracle)
    B  HF generate             1 per forward,   cache      (what G1 compares against)
    D  pure recompute          1 per forward,   no cache   (ground truth, no cache anywhere)

and reads the four contrasts:

    A vs C   isolates OUR KV cache          (same chunk size, cache or not)
    C vs D   isolates CHUNK SIZE            (no cache in either, k+1 vs 1)
    B vs D   isolates HF's KV cache         (same chunk size, cache or not)
    A vs B   the G1 gate itself

`[OURS]` The point of the decomposition is that "it is a numerical difference between
kernels" is not a cause, it is a category. If C == D, chunk size is exonerated and the
cache is the whole story; if A == C, our cache is exonerated. Each contrast can retire a
suspect on its own, and the audit's own §4 warns against writing down either reading
before one has been tested.

`D` is the honest ground truth and neither path is assumed correct against it. It is
what plain greedy decoding means with no optimisation of any kind: recompute the whole
context every token, take the argmax.

Run:
    python scripts/g1_horizon_probe.py --max-new-tokens 48
    python scripts/g1_horizon_probe.py --max-new-tokens 48 --dtype fp32   # audit §5 exp. 4
"""
import argparse
import sys
from functools import partial

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from specaudit.draft import propose as draft_propose            # noqa: E402
from specaudit.engine import (generate, speculate_step,         # noqa: E402
                              speculate_step_uncached)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# The one prompt of eight that fails at 48 tokens. `[OURS]` Kept verbatim from
# scripts/g1_exact_match.py rather than retyped: a probe that measures a DIFFERENT prompt
# and reports on this bug would be worse than no probe.
FAILING = "Q: If a train travels 60 km in 45 minutes, what is its speed? A:"
PASSING = "The capital of France is"


def neutralise(model):
    """ADR-0004: Qwen ships repetition_penalty=1.1, applied even under do_sample=False."""
    cfg = model.generation_config
    cfg.repetition_penalty = 1.0
    cfg.temperature = None
    cfg.top_p = None
    cfg.top_k = None
    cfg.do_sample = False
    assert cfg.repetition_penalty == 1.0
    return model


@torch.no_grad()
def recompute_greedy(model, ids, n):
    """Path D: the ground truth. No cache, one token at a time, full recompute."""
    out = []
    context = ids
    for _ in range(n):
        logits = model(input_ids=context, use_cache=False).logits[0, -1]
        nxt = int(torch.argmax(logits))
        out.append(nxt)
        context = torch.cat(
            [context, torch.tensor([[nxt]], device=ids.device, dtype=ids.dtype)], dim=1)
    return out


@torch.no_grad()
def hf_generate(model, ids, n, eos):
    """Path B: what G1 compares against. Cached, one token per forward."""
    ref = model.generate(ids, max_new_tokens=n, do_sample=False,
                         repetition_penalty=1.0, pad_token_id=eos)
    return ref[0, ids.shape[1]:].tolist()


@torch.no_grad()
def speculative(model, ids, n, k, step_fn):
    """Paths A and C: k+1 tokens per forward, with or without the cache."""
    result = generate(partial(draft_propose, model), model, ids, max_new_tokens=n,
                      k=k, rng=np.random.default_rng(0), step_fn=step_fn)
    return [int(t) for t in result.tokens], result


@torch.no_grad()
def gap_at(model, ids, sequence, idx):
    """The target's own top-2 logit gap at position `idx`, on `sequence`'s own context.

    `[FACT]` This is what `specaudit.equivalence.compare` measures, and the number the
    audit quotes as 1.13. Recomputed here so the probe does not have to trust it.
    """
    context = torch.cat(
        [ids, torch.as_tensor(sequence[:idx], device=ids.device,
                              dtype=ids.dtype).unsqueeze(0)], dim=1)
    logits = model(input_ids=context, use_cache=False).logits[0, -1].float()
    top2 = torch.topk(logits, 2).values
    return (top2[0] - top2[1]).item()


def first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def contrast(name, a, b, isolates, model, ids):
    idx = first_divergence(a, b)
    if idx is None and len(a) == len(b):
        print("  %-9s IDENTICAL   (%s)" % (name, isolates))
        return None
    if idx is None:
        print("  %-9s same prefix, different LENGTH %d vs %d   (%s)"
              % (name, len(a), len(b), isolates))
        return None
    g = gap_at(model, ids, b, idx)
    print("  %-9s diverges at token %-3d gap %8.5f   (%s)" % (name, idx, g, isolates))
    return idx, g


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--prompt", choices=("failing", "passing"), default="failing")
    args = ap.parse_args()

    text = FAILING if args.prompt == "failing" else PASSING
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32

    print("=" * 78)
    print("G1 HORIZON PROBE  -  decomposing the two paths")
    print("=" * 78)
    print("model        : %s  (%s, self-pair)" % (MODEL, args.dtype))
    print("prompt       : %r" % text)
    print("tokens       : %d,  k = %d,  greedy" % (args.max_new_tokens, args.k))

    tok = AutoTokenizer.from_pretrained(MODEL)
    # ONE model instance, used as both draft and target. `[OURS]` load_pair() would load
    # two copies of identical weights; on a 4.29 GB card that is the difference between
    # fp32 fitting and not, and the self-pair means they are the same object anyway.
    model = neutralise(AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype).to("cuda").eval())
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    print("device       : %s" % torch.cuda.get_device_name(0))

    n = args.max_new_tokens
    A, res_a = speculative(model, ids, n, args.k, speculate_step)
    C, res_c = speculative(model, ids, n, args.k, speculate_step_uncached)
    B = hf_generate(model, ids, n, tok.eos_token_id)
    D = recompute_greedy(model, ids, n)

    acc = sum(int(s.n_accepted) for s in res_a.steps)
    print("acceptance   : %.1f%% (%d of %d), %d steps"
          % (100.0 * acc / max(1, args.k * len(res_a.steps)), acc,
             args.k * len(res_a.steps), len(res_a.steps)))
    print("allocator pk : %.2f GB" % (torch.cuda.max_memory_allocated(0) / 1e9))
    print()
    print("-" * 78)
    print("CONTRASTS  (each isolates ONE difference)")
    print("-" * 78)
    contrast("A vs C", A, C, "our KV cache; chunk size held at k+1", model, ids)
    contrast("C vs D", C, D, "chunk size k+1 vs 1; no cache in either", model, ids)
    contrast("B vs D", B, D, "HF's KV cache; chunk size held at 1", model, ids)
    contrast("A vs B", A, B, "THE G1 GATE: both differences at once", model, ids)
    contrast("A vs D", A, D, "our path against the ground truth", model, ids)
    print()
    print("-" * 78)
    print("READING")
    print("-" * 78)
    print("`[OURS]` A vs D is the claim that matters. G1 compares A against B, but B is")
    print("itself an optimised path - if B differs from D, the gate has been holding our")
    print("engine to a reference that is not the ground truth.")
    print()
    for label, seq in (("A cached spec", A), ("C uncached spec", C),
                       ("B hf generate", B), ("D recompute", D)):
        print("  %-16s %s" % (label, seq[:24]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
