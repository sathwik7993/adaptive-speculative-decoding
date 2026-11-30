"""Milliseconds per draft token and per target verification of k drafts, on THIS machine.

`[OURS]` The input to `specaudit.policy_sim.step_cost(table=...)`. A policy search scored
with the linear `1 + c*k` model assumes verification costs the same at every k; this
measures the curve instead. It times exactly the two calls a speculation step makes: a
one-token draft forward on a warm cache, and a target forward over (1 + k) new tokens on
a warm cache, cropping the cache back after every repeat so the context stays fixed.

One process on the GPU (trap #9); a burn-in first (trap #19); medians, not means.

    python scripts/measure_step_ms.py --out tier_l_results/policy_search/step_ms.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tier_l")
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--k", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--burn-in", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from collect_traces import PAIRS
    from specaudit.engine import _crop
    from specaudit.loading import load_pair

    pair = load_pair(*PAIRS[args.pair])
    dev = next(pair.target.parameters()).device
    torch.manual_seed(0)
    ctx = torch.randint(100, 20000, (1, args.context), device=dev)

    def timed(model, past, new, base):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            model(input_ids=new, past_key_values=past, use_cache=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) * 1000
        _crop(past, base)
        return dt

    with torch.no_grad():
        dpast = pair.draft(input_ids=ctx, use_cache=True).past_key_values
        tpast = pair.target(input_ids=ctx, use_cache=True).past_key_values
    end = time.time() + args.burn_in
    while time.time() < end:
        timed(pair.target, tpast, ctx[:, :4], args.context)

    one = ctx[:, :1]
    draft = [timed(pair.draft, dpast, one, args.context) for _ in range(args.repeats)]
    target = {}
    for k in args.k:
        new = ctx[:, :k + 1]
        target[k] = float(np.median([timed(pair.target, tpast, new, args.context)
                                     for _ in range(args.repeats)]))
    ar = float(np.median([timed(pair.target, tpast, one, args.context)
                          for _ in range(args.repeats)]))
    d = float(np.median(draft))
    res = {"pair": args.pair, "context": args.context, "device": torch.cuda.get_device_name(),
           "draft_ms": d, "target_ar_ms": ar, "target_ms": target, "c": d / ar,
           "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    print(json.dumps(res, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
