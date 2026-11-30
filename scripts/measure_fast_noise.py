"""ADR-0005 noise floor for the graphed int4 engine: width-(k+1) verify vs width-1 decode.

`[OURS]` The two paths the fast engine compares are a target pass over a k+1 token
window (verification) and the width-1 pass plain decoding uses. Both run on the same
graphs and int4 kernels, but tinygemm tiles a 1-row and a k-row input differently, so
the logits differ by rounding. ADR-0005 needs that difference MEASURED for this
configuration before any divergence can be called a tie. This reports the per-position
max |logit difference| (median, p95, p99, max) over the unseen questions.

    python scripts/measure_fast_noise.py --out tier_l_results/fast_engine/noise_floor.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="laptop")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from app.demo_core import encode
    from collect_traces import PAIRS
    from specaudit.fast_engine import GraphModel, fast_autoregressive
    from specaudit.loading import load_pair
    from unseen_questions import QUESTIONS

    pair = load_pair(*PAIRS[args.pair])
    g = GraphModel(pair.target, max_len=1024, widths=(1, args.k + 1))
    eos = pair.target.generation_config.eos_token_id
    diffs = []
    for _, q in QUESTIONS:
        ids = encode(pair.tokenizer, q).to("cuda")
        toks = fast_autoregressive(g, ids, args.tokens, eos).tokens
        n = ids.shape[1]
        g.prefill(ids)
        single = []
        with torch.no_grad():
            for i, t in enumerate(toks[:-1]):
                single.append(g.step(n + i, [t])[-1].float().clone())
            w = args.k + 1
            for p in range(0, len(toks) - w, w):
                rows = g.step(n + p, toks[p:p + w]).float()
                for j in range(w):
                    diffs.append((rows[j] - single[p + j]).abs().max().item())
    d = np.array(diffs)
    res = {"pair": args.pair, "k": args.k, "positions": int(d.size),
           "median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
           "p99": float(np.percentile(d, 99)), "max": float(d.max())}
    print(json.dumps(res, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
