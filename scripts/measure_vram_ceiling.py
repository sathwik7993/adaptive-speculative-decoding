"""What context length does the Tier L pair ACTUALLY fit in 4 GB?

plan/04 section 3 budgets the Llama-3.2 1B->3B NF4 pair at 3.0-3.2 GB and caps context at
1024 tokens. The G1 run measured 4.17 GB after load and a 4.22 GB peak of 4.29 GB total,
on prompts of ~15 tokens - so the budget is already wrong before the KV cache does any
real work, and the 1024-token cap has never been tested.

This measures the ceiling instead of estimating it: run the real engine - both caches
live, rollback exercised - at increasing context lengths until CUDA refuses.

Trap #9: one process on the GPU at a time, or these numbers mean nothing.

Run: python scripts/measure_vram_ceiling.py [--pair tier-l]
"""
import argparse
import sys
import time
from functools import partial

import numpy as np
import torch

sys.path.insert(0, ".")
from specaudit.draft import propose as draft_propose
from specaudit.engine import generate
from specaudit.loading import load_pair

PAIRS = {
    "tier-l": ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "nf4"),
    "small":  ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "fp16"),
}
LENGTHS = [64, 128, 256, 512, 768, 1024, 1536, 2048]


def used_total():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9, total / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tier-l", choices=sorted(PAIRS))
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    args = ap.parse_args()

    draft_name, target_name, quant = PAIRS[args.pair]
    baseline, total = used_total()
    print("pair: %s  quant: %s" % (args.pair, quant))
    print("VRAM total          : %.2f GB" % total)
    print("used before loading : %.2f GB" % baseline)

    pair = load_pair(draft_name, target_name, quantisation=quant)
    tok, draft, target = pair.tokenizer, pair.draft, pair.target
    after_load, _ = used_total()
    print("used after load     : %.2f GB  (weights + CUDA context)" % after_load)
    print()
    # mem_get_info reports the caching allocator's RESERVED pool, which saturates at the
    # device total and is never returned - so it says "0.00 headroom" at every length while
    # nothing is actually near OOM. The growth curve has to come from allocator stats.
    print("%8s  %12s  %12s  %10s  %s"
          % ("context", "alloc peak", "resv peak", "sec/token", "result"), flush=True)

    propose = partial(draft_propose, draft)
    ceiling = None
    for length in LENGTHS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # A real prompt padded with real tokens: synthetic ids can index outside the
        # embedding table and would not exercise the same kernels.
        base = tok("The capital of France is", return_tensors="pt").input_ids
        ids = base.repeat(1, length // base.shape[1] + 1)[:, :length].to("cuda")
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = generate(propose, target, ids, max_new_tokens=args.max_new_tokens,
                              k=args.k, rng=np.random.default_rng(0),
                              eos_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            per_token = (time.perf_counter() - t0) / max(1, len(result.tokens))
        except torch.cuda.OutOfMemoryError:
            print("%8d  %12s  %12s  %10s  OOM" % (length, "-", "-", "-"), flush=True)
            break
        allocated = torch.cuda.max_memory_allocated() / 1e9
        reserved = torch.cuda.max_memory_reserved() / 1e9
        ceiling = length
        print("%8d  %12.3f  %12.3f  %10.3f  ok"
              % (length, allocated, reserved, per_token), flush=True)

    print()
    if ceiling is None:
        print("VERDICT: the pair does not fit at any tested context length.")
    else:
        print("VERDICT: largest context that fits = %d tokens "
              "(plan/04 section 3 assumes 1024)." % ceiling)
        print("Read the ALLOC PEAK column for the real requirement; DEV USED is the")
        print("allocator's reserved pool and saturates at %.2f GB by design." % total)


if __name__ == "__main__":
    main()
