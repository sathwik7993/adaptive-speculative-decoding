"""Wall-clock benchmark on the graphed engine: plain decoding vs fixed k vs adaptive.

`[OURS]` Every arm runs on the SAME CUDA-graph engine (app.demo_core.FastDemo), so the
only difference between them is the draft-length policy. Plain decoding on graphs is
the baseline: crediting speculation with the graph's own speed-up would inflate every
ratio. All graphs are captured before anything is timed. Arms run back to back per
question, and the whole pass is repeated `--repeats` times with the arm order rotated,
so clock drift lands on every arm alike; each question's time per arm is the median.

    python scripts/fast_bench.py --out tier_l_results/fast_engine/unseen_bench.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def arms_from(spec):
    """'fixed:3', 'conf:0.5,8', 'conf:0.5,8,copy8', 'copy:8' (PLD alone) -> arms dict."""
    from specaudit import controller as C

    class _Never:                         # PLD alone: no model drafting ever
        k_max = 1

    arms = {}
    for item in spec:
        kind, _, arg = item.partition(":")
        parts = arg.split(",") if arg else []
        copy_k = 0
        if parts and parts[-1].startswith("copy"):
            copy_k = int(parts.pop()[4:])
        if kind == "fixed":
            k = int(parts[0])
            arms["fixed k=%d%s" % (k, " +copy" if copy_k else "")] = (
                lambda k=k: C.FixedK(k), copy_k)
        elif kind == "conf":
            tau, km = float(parts[0]), int(parts[1])
            arms["adaptive tau=%.2f k<=%d%s" % (tau, km, " +copy" if copy_k else "")] = (
                lambda t=tau, m=km: C.ConfidenceStop(t, m), copy_k)
        else:
            raise ValueError(item)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="laptop")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arms", nargs="+",
                    default=["fixed:2", "fixed:3", "fixed:4", "conf:0.5,8",
                             "conf:0.5,8,copy8"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from app.demo_core import FastDemo
    from collect_traces import PAIRS
    from specaudit.loading import load_pair
    from unseen_questions import QUESTIONS

    demo = FastDemo(load_pair(*PAIRS[args.pair]))
    demo.warm()
    arms = arms_from(args.arms)
    names = list(arms)
    questions = QUESTIONS[:args.limit] if args.limit else QUESTIONS

    rows = []
    for qi, (kind, q) in enumerate(questions):
        times = {n: [] for n in ["plain"] + names}
        level = {}
        for r in range(args.repeats):
            order = names[r % len(names):] + names[:r % len(names)]
            _, runs = demo.run(q, {n: arms[n] for n in order}, args.tokens)
            times["plain"].append(runs[0].seconds)
            for run in runs[1:]:
                times[run.name].append(run.seconds)
                level[run.name] = run.level
            n_tok = len(runs[0].tokens)
        plain = statistics.median(times["plain"])
        row = {"kind": kind, "question": q, "n_tokens": n_tok,
               "plain_tps": n_tok / plain, "arms": {}}
        for n in names:
            t = statistics.median(times[n])
            row["arms"][n] = {"speedup": plain / t, "tps": n_tok / t, "level": level[n]}
        rows.append(row)
        best = max(row["arms"].items(), key=lambda kv: kv[1]["speedup"])
        print("%2d %-9s plain %5.1f tok/s | best %-26s %.2fx" % (
            qi, kind, row["plain_tps"], best[0], best[1]["speedup"]), flush=True)

    summary = {}
    for n in names:
        sp = [r["arms"][n]["speedup"] for r in rows]
        summary[n] = {"geo_mean_speedup": statistics.geometric_mean(sp),
                      "same": sum(r["arms"][n]["level"] in ("identical", "tie")
                                  for r in rows),
                      "wins_vs_plain": sum(s > 1 for s in sp)}
    for n, s in summary.items():
        print("%-28s %.3fx  same answer %d/%d  faster than plain on %d" % (
            n, s["geo_mean_speedup"], s["same"], len(rows), s["wins_vs_plain"]))
    res = {"pair": args.pair, "device": torch.cuda.get_device_name(), "tokens": args.tokens,
           "repeats": args.repeats, "summary": summary, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
