"""Measure the inter-path logit difference for a configuration.

ADR-0005's tie tolerance needs a number, and that number is NOT universal: it depends on
the model pair, the quantisation and the kernels. Hard-coding one measured on Qwen fp16
and applying it to Llama NF4 would be fitting the constant to the answer.

This measures the actual max |logit difference| between the two paths speculative decoding
compares: a forward over a k+1 token WINDOW, versus incremental decoding with a cache.

Run: python scripts/measure_noise_floor.py --pair tier-l
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
from specaudit.engine import _crop
from specaudit.loading import load_pair

sys.path.insert(0, "scripts")
from g1_exact_match import PAIRS, PROMPTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tier-l", choices=sorted(PAIRS))
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()

    draft_name, target_name, quant = PAIRS[args.pair]
    pair = load_pair(draft_name, target_name, quantisation=quant)
    tok, target = pair.tokenizer, pair.target
    print("pair: %s  quant: %s\n" % (args.pair, quant))

    diffs, gaps = [], []
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        seq = target.generate(ids, max_new_tokens=40, do_sample=False,
                              repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
        prefix_len = ids.shape[1]
        # Walk the sequence the way speculation does: commit a chunk, then verify a
        # k+1 window against a cache, and compare with a fresh full forward.
        past, cached = None, 0
        for start in range(prefix_len, seq.shape[1] - args.k, args.k):
            window = seq[:, :start + args.k]
            out = target(input_ids=window[:, cached:], past_key_values=past,
                         use_cache=True)
            windowed = out.logits[0].float()
            fresh = target(input_ids=window, use_cache=False).logits[0].float()
            rows = range(start - 1 - cached, min(windowed.shape[0], start - 1 - cached + args.k + 1))
            for r in rows:
                absolute = r + cached
                d = (windowed[r] - fresh[absolute]).abs().max().item()
                diffs.append(d)
                t2 = torch.topk(fresh[absolute], 2).values
                gaps.append((t2[0] - t2[1]).item())
            # `_crop` is the engine's single funnel for KV-cache truncation (specaudit/
            # engine.py) - the `crop` API's argument convention is trap #6, and this call
            # used to bypass the funnel with the same expression duplicated by hand. Routed
            # through `_crop` so there is exactly one place that hazard is handled.
            past = _crop(out.past_key_values, start)
            cached = start

    diffs.sort()
    n = len(diffs)
    print("inter-path |logit difference| over %d positions" % n)
    print("  median : %.5f" % diffs[n // 2])
    print("  p95    : %.5f" % diffs[int(n * 0.95)])
    print("  p99    : %.5f" % diffs[int(n * 0.99)])
    print("  max    : %.5f" % diffs[-1])
    print("\nRECOMMENDED NOISE_FLOOR (p99, rounded up): %.3f"
          % (round(diffs[int(n * 0.99)] + 0.005, 3)))
    below = sum(1 for g in gaps if g < diffs[int(n * 0.99)])
    print("positions whose top-2 gap falls under it: %d/%d (%.2f%%)"
          % (below, len(gaps), 100.0 * below / len(gaps)))


if __name__ == "__main__":
    main()
