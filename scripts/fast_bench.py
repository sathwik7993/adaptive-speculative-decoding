"""Compare greedy methods on the same target and retain every timed repeat.

    python scripts/fast_bench.py --out tier_l_results/fast_engine/december.json

The headline pair uses raw prompts on a T4, with a graphed draft and eager INT8
target. The laptop uses chat prompts and two graphed int4 models.
"""
import argparse
import hashlib
import platform
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def arms_from(spec):
    """Parse fixed:2, conf:0.8,4 and optional ,copy8 suffixes."""
    from specaudit import controller as C

    arms = {}
    for item in spec:
        kind, _, arg = item.partition(":")
        parts = arg.split(",") if arg else []
        copy_k = 0
        if parts and parts[-1].startswith("copy"):
            copy_k = int(parts.pop()[4:])
        before = len(arms)
        if kind == "fixed":
            k = int(parts[0])
            arms["fixed k=%d%s" % (k, f" +copy{copy_k}" if copy_k else "")] = (
                lambda k=k: C.FixedK(k), copy_k)
        elif kind == "conf":
            tau, km = float(parts[0]), int(parts[1])
            arms["adaptive tau=%g k<=%d%s" % (tau, km, f" +copy{copy_k}" if copy_k else "")] = (
                lambda t=tau, m=km: C.ConfidenceStop(t, m), copy_k)
        else:
            raise ValueError(item)
        if len(arms) == before:
            raise ValueError("duplicate method label: " + item)
    return arms


def evaluate(demo, questions, arms, tokens, repeats, chat=True):
    """Return one paired row per prompt. A mismatch on any repeat invalidates speed."""
    names = ["plain", *arms]
    rows = []
    for qi, (kind, question) in enumerate(questions):
        trials = []
        for r in range(repeats):
            shift = (qi + r) % len(names)
            ids, runs = demo.run(question, arms, tokens, rotation=shift, chat=chat)
            trial = {"order": names[shift:] + names[:shift], "methods": {}}
            for name, run in zip(names, runs):
                digest = hashlib.sha256(json.dumps(run.tokens).encode()).hexdigest()
                trial["methods"][name] = {
                    "seconds": run.seconds, "tokens": len(run.tokens), "sha256": digest,
                    "level": run.level, "target_calls": run.target_calls,
                    "draft_calls": run.draft_calls,
                    "copy_steps": sum(s.source == "copy" for s in run.steps),
                    "drafted": sum(s.k for s in run.steps if s.source == "draft"),
                    "accepted": sum(s.accepted for s in run.steps),
                    "proposed": sum(s.k for s in run.steps)}
            trials.append(trial)
        reference = trials[0]["methods"]["plain"]
        n_tok = reference["tokens"]
        medians = {name: statistics.median(t["methods"][name]["seconds"] for t in trials)
                   for name in names}
        row = {"kind": kind, "question": question, "n_tokens": n_tok,
               "prompt_tokens": ids.shape[1], "trials": trials,
               "plain_tps": n_tok / medians["plain"], "arms": {}}
        for name in arms:
            same = all(t["methods"][key]["sha256"] == reference["sha256"]
                       for t in trials for key in ("plain", name))
            row["arms"][name] = {
                "speedup": medians["plain"] / medians[name] if same else None,
                "tps": n_tok / medians[name] if same else None,
                "level": "identical" if same else "mismatch"}
        rows.append(row)
        print("%d/%d %s %.1f plain tokens/s" %
              (qi + 1, len(questions), kind, row["plain_tps"]), flush=True)
    summary = {}
    for name in arms:
        ratios = [r["arms"][name]["speedup"] for r in rows]
        same = sum(x is not None for x in ratios)
        summary[name] = {"same": same, "geo_mean_speedup":
                         statistics.geometric_mean(ratios) if same == len(rows) else None,
                         "wins_vs_plain": sum(x is not None and x > 1 for x in ratios)}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=["laptop", "headline"], default="laptop")
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--arms", nargs="+")
    ap.add_argument("--eager-draft-prefill", action="store_true")
    ap.add_argument("--separate-draft-prompt", action="store_true",
                    help="use the previous chunked draft prefill without its first proposal")
    ap.add_argument("--reference", type=Path, help="saved benchmark with plain output hashes")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new --out to preserve the existing evaluation")
    if any(x is not None and x < 1 for x in (args.tokens, args.limit, args.repeats)):
        ap.error("tokens, limit and repeats must be positive")

    import torch
    import transformers
    from app.demo_core import FastDemo
    from collect_traces import PAIRS
    from specaudit import _native, workloads
    from specaudit.loading import load_pair

    headline = args.pair == "headline"
    if headline:
        if "T4" not in torch.cuda.get_device_name() or torch.cuda.mem_get_info()[0] < 11e9:
            ap.error("headline requires a T4 with 11 GB free on cuda:0")
        prompts = workloads.load_all(["gsm8k", "math", "mt_bench", "humaneval"], 24, seed=0)
        if workloads.digest(prompts) != "5350891e88557e59":
            ap.error("prompt digest differs from the v14 workload")
        questions = [(p["workload"], p["text"]) for p in prompts]
        defaults = ["fixed:4", "conf:0.8,8"]
    else:
        from unseen_questions import QUESTIONS
        questions = QUESTIONS
        defaults = ["fixed:2", "fixed:2,copy8", "conf:0.8,4", "conf:0.8,4,copy8"]
    questions = questions[:args.limit]
    arms = arms_from(args.arms or defaults)
    tokens = args.tokens or (40 if headline else 128)
    reference_path = args.reference
    if reference_path is None and not headline and tokens == 128 and args.limit is None:
        reference_path = ROOT / "tier_l_results/fast_engine/december_controller.json"
    reference = None
    if reference_path:
        from eval_report import compare_reference, read_benchmark
        reference = read_benchmark(reference_path)
        if not reference or not all("trials" in row for row in reference["rows"]):
            ap.error("missing reference benchmark or raw trial hashes")
        if (reference["tokens"] != tokens or reference["pair"] != args.pair or
                reference.get("models") != list(PAIRS[args.pair]) or
                reference.get("chat") != (not headline) or
                [(r["kind"], r["question"]) for r in reference["rows"]] != questions):
            ap.error("reference workload differs")
    repeats = args.repeats or len(arms) + 1
    started = datetime.now(timezone.utc).isoformat()
    files = ["scripts/fast_bench.py", "app/demo_core.py", "specaudit/fast_engine.py",
             "specaudit/controller.py", "specaudit/ngram.py", "specaudit/loading.py"]
    hashes = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    demo = FastDemo(load_pair(*PAIRS[args.pair]), confidence_only=True,
                    graph_prefill=not args.eager_draft_prefill,
                    fused_draft_prompt=not (headline or args.separate_draft_prompt),
                    max_len=1024 if headline else 768, eager_target=headline)
    longest = max(demo.prompt_ids(q, tokens, chat=not headline).shape[1] for _, q in questions)
    demo.warm(upto=longest + tokens)
    rows, summary = evaluate(demo, questions, arms, tokens, repeats, chat=not headline)
    res = {"pair": args.pair, "models": list(PAIRS[args.pair]), "started_utc": started,
           "device": torch.cuda.get_device_name(), "tokens": tokens, "chat": not headline,
           "torch": torch.__version__, "transformers": transformers.__version__,
           "python": platform.python_version(), "backend": _native.backend(),
           "source_sha256": hashes, "graph_prefill": not args.eager_draft_prefill,
           "fused_draft_prompt": demo.draft.graph_prompt,
           "methods": args.arms or defaults, "repeats": repeats, "summary": summary, "rows": rows}
    if reference:
        try:
            res["reference_check"] = dict(compare_reference(res, reference),
                                          file=reference_path.name)
        except ValueError as error:
            res["reference_check"] = {"file": reference_path.name, "error": str(error)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(res, file, indent=1, ensure_ascii=False, allow_nan=False)
    if reference and (res["reference_check"].get("error") or
                      res["reference_check"]["different_indices"]):
        raise SystemExit("plain output changed, speed results withheld. See saved reference_check")
    print(json.dumps(summary, indent=2))
    if any(s["same"] != len(rows) for s in summary.values()):
        raise SystemExit("token mismatch, inspect saved trials before using timings")


if __name__ == "__main__":
    main()
