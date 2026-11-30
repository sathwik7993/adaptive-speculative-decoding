"""Per-step cost on the CUDA-graph engine: draft variants and the target's width curve.

`[OURS]` The eager numbers (measure_step_ms.py) are launch overhead, not the models.
These are what the graphed engine actually pays, and they decide which draft is worth
running: speculation needs the draft step to be a small fraction of the target step.

    python scripts/measure_graph_ms.py --out tier_l_results/fast_engine/graph_ms.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def timed_ms(g, pos, tokens, repeats):
    import torch
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        g.step(pos, tokens)[-1].argmax().item()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--pair", default="tier_l")
    ap.add_argument("--drafts", nargs="+", default=["pair"],
                    help="'pair' = the pair's own draft; fp16 / nf4 load a variant")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM
    from collect_traces import PAIRS
    from specaudit.fast_engine import GraphModel
    from specaudit.loading import load_pair, nf4_config

    pair = load_pair(*PAIRS[args.pair])
    torch.manual_seed(0)
    ctx = torch.randint(100, 20000, (1, args.context), device="cuda")
    tok = ctx[0, :args.k + 1].tolist()

    target = GraphModel(pair.target, max_len=1024, widths=range(1, args.k + 2))
    target.prefill(ctx)
    for w in range(1, args.k + 2):                             # capture every width first
        target.step(args.context, tok[:w])
    for _ in range(40):
        target.step(args.context, tok[:1])                     # clock burn-in
    torch.cuda.reset_peak_memory_stats()
    t_ms = {w - 1: timed_ms(target, args.context, tok[:w], args.repeats)
            for w in range(1, args.k + 2)}
    res = {"pair": args.pair, "device": torch.cuda.get_device_name(), "context": args.context,
           "target_ar_ms": t_ms[0], "target_ms": {k: t_ms[k] for k in range(1, args.k + 1)},
           "drafts": {}}

    for quant in args.drafts:
        if quant in ("pair", "fp16") and (quant == "pair" or pair.quantisation != "int4"):
            model = pair.draft
        else:
            model = AutoModelForCausalLM.from_pretrained(
                pair.draft_name, quantization_config=nf4_config(), dtype=torch.float16,
                device_map={"": 0}).eval()
        g = GraphModel(model, max_len=1024, widths=(1,))
        g.prefill(ctx)
        for _ in range(20):
            g.step(args.context, tok[:1])
        d = timed_ms(g, args.context, tok[:1], args.repeats)
        res["drafts"][quant] = {"draft_ms": d, "c": d / t_ms[0]}
        del g
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(json.dumps(res, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
