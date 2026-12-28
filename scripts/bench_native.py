"""CPU timings for the Rust-extension work (concepts_brief.md, stages 1 and 7).

`[OURS]` Everything here runs on the CPU only. Run it with the charger plugged in and no
GPU job (or LM Studio model) loaded, so the numbers are not disturbed. These are not
Tier L engine timings: they time offline Python code, so the "Tier L timings never
appear in results" rule does not apply to them.

Subcommands
  freeze   Re-encode prompt_ids once and save corpora that carry them, so timing runs
           and parity tests never need the tokenizer.
  search   Wall time of scripts/policy_search.py (subprocess) and a cProfile breakdown
           of one split, in-process.
  golden   Record simulate_hybrid's full step lists on every corpus prompt, for the
           parity test (tests/test_policy_sim_golden.py). Run it BEFORE changing the
           simulator; it refuses to overwrite an existing golden without --force.
  index    Per-step cost of prompt lookup three ways: stateless `lookup` (old), the
           Python NgramIndex (stage 2) and the Rust NgramIndex (stage 4).
  lookup   Per-call time of specaudit.ngram.lookup against context length.
  plans    Compare complete offline copy plans, including input conversion.

Each subcommand writes JSON into tier_l_results/native/, stamped with the machine,
the Python version, the backend and the sha256 of every input file.
"""
import argparse
import cProfile
import hashlib
import json
import os
import platform
import pstats
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "tier_l_results" / "native"
SRC = ROOT / "tier_l_results" / "policy_search"
COST = ROOT / "tier_l_results" / "fast_engine" / "graph_ms_laptop.json"
FROZEN = {"positions": OUT / "positions_laptop_ids.npz",
          "holdout": OUT / "pos_laptop_unseen_ids.npz"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(inputs):
    return {"machine": platform.node(), "cpu": platform.processor(),
            "python": sys.version.split()[0], "backend": "python",
            "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "inputs": {str(Path(p).relative_to(ROOT)): sha256(p) for p in inputs}}


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(obj, indent=1))
    print("wrote", path.relative_to(ROOT))


def cmd_freeze(_args):
    import numpy as np
    from policy_search import load
    for key, src in (("positions", SRC / "positions_laptop.npz"),
                     ("holdout", SRC / "pos_laptop_unseen.npz")):
        t = time.perf_counter()
        data = load(str(src))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(FROZEN[key], **data)
        print("%s: %d prompts, prompt_ids encoded in %.1f s -> %s"
              % (key, len(data["match"]), time.perf_counter() - t,
                 FROZEN[key].relative_to(ROOT)))


def search_cmd(splits, json_out):
    return [sys.executable, str(ROOT / "scripts" / "policy_search.py"),
            "--positions", str(FROZEN["positions"]), "--cost", str(COST),
            "--holdout", str(FROZEN["holdout"]), "--splits", str(splits),
            "--json", str(json_out)]


# Which part of the work each profiled function belongs to.
BUCKETS = {
    "lookup (ngram.py)": ("ngram.py", "lookup"),
    "simulate_hybrid body": ("policy_sim.py", "simulate_hybrid"),
    "simulate body": ("policy_sim.py", "simulate"),
    "_window": ("policy_sim.py", "_window"),
    "controller should_continue": (None, "should_continue"),
    "controller observe": (None, "observe"),
    "Calibrator.prob": ("policy_search.py", "prob"),
    "Calibrator.fit": ("policy_search.py", "fit"),
    "DraftView construction": (None, "__init__"),
    "cost summing (_cost, step_cost)": (None, "_cost"),
}


def bucket_times(stats):
    """Self time (tottime) per bucket, in seconds; the rest is reported as 'other'."""
    out = {k: 0.0 for k in BUCKETS}
    total = 0.0
    for (fname, _line, func), (_cc, _nc, tt, _ct, _callers) in stats.stats.items():
        total += tt
        for name, (file_part, fn) in BUCKETS.items():
            if func == fn and (file_part is None or fname.endswith(file_part)):
                out[name] += tt
                break
            if name == "cost summing (_cost, step_cost)" and func == "step_cost":
                out[name] += tt
                break
    out["other"] = total - sum(out.values())
    out["total self time"] = total
    return {k: round(v, 3) for k, v in out.items()}


def cmd_search(args):
    for p in FROZEN.values():
        if not p.exists():
            sys.exit("run `bench_native.py freeze` first")
    inputs = [FROZEN["positions"], FROZEN["holdout"], COST]
    result = stamp(inputs)
    from specaudit import _native
    result["backend"] = _native.backend()

    # 1. cProfile of one split (plus the holdout pass), in-process.
    prof_json = OUT / "profile_split1_summary.json"
    sys.argv = search_cmd(1, prof_json)[1:]
    import policy_search
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.runcall(policy_search.main)
    result["profile_1split_wall_s"] = round(time.perf_counter() - t, 2)
    stats = pstats.Stats(prof)
    result["profile_1split_self_time_s"] = bucket_times(stats)
    stats.sort_stats("tottime").dump_stats(str(OUT / "profile_split1.prof"))
    top = []
    for (fname, line, func), (cc, nc, tt, ct, _) in sorted(
            stats.stats.items(), key=lambda kv: -kv[1][2])[:15]:
        top.append({"func": "%s:%d(%s)" % (Path(fname).name, line, func),
                    "calls": nc, "self_s": round(tt, 3), "cum_s": round(ct, 3)})
    result["profile_1split_top15"] = top

    # 2. Wall time of the full run, unprofiled, in a fresh process.
    full_json = OUT / ("search_%dsplits_summary.json" % args.splits)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t = time.perf_counter()
    run = subprocess.run(search_cmd(args.splits, full_json), cwd=ROOT, env=env,
                         capture_output=True, text=True, encoding="utf-8")
    wall = time.perf_counter() - t
    if run.returncode:
        sys.exit(run.stderr)
    (OUT / ("search_%dsplits.log" % args.splits)).write_text(run.stdout, encoding="utf-8")
    result["full_run"] = {"splits": args.splits, "wall_s": round(wall, 2)}

    # 3. Does the frozen-corpus run reproduce the 22 Oct result? (the golden file)
    golden = SRC / "laptop_search.json"
    if args.splits == 10 and golden.exists():
        same = golden.read_bytes() == full_json.read_bytes()
        result["full_run"]["matches_laptop_search_json_bytes"] = same
        print("summary JSON byte-identical to 22 Oct laptop_search.json:", same)
    write("search_timing.json", result)
    print(json.dumps({k: result[k] for k in ("profile_1split_wall_s", "full_run",
                                             "profile_1split_self_time_s")}, indent=1))


HYBRID_GOLDEN = OUT / "hybrid_golden.npz"


def hybrid_configs():
    """(label, controller factory or None, ngram_k) covering every hybrid family."""
    from specaudit.controller import ConfidenceStop, FixedK
    out = []
    for nk in (4, 8, 12):
        out.append(("pld copy<=%d" % nk, None, nk))
    for k in (1, 2, 4):
        out.append(("copy + fixed k=%d" % k, lambda k=k: FixedK(k), 8))
    for tau, km in ((0.8, 4), (0.5, 8)):
        out.append(("copy + conf tau=%.1f kmax=%d" % (tau, km),
                    lambda tau=tau, km=km: ConfidenceStop(tau, km), 8))
    return out


def hybrid_steps(data, i, make, nk):
    from specaudit.policy_sim import simulate_hybrid
    steps = simulate_hybrid(make() if make else None, data["match"][i],
                            data["confidence"][i], data["entropy"][i], data["margin"][i],
                            prompt=data["prompt_ids"][i], tokens=data["tokens"][i],
                            ngram_k=nk)
    code = {"draft": 0, "copy": 1, "plain": 2}
    return [(s.start, s.k, s.accepted, s.emitted, code[s.source]) for s in steps]


def cmd_golden(args):
    import numpy as np
    if HYBRID_GOLDEN.exists() and not args.force:
        sys.exit("%s exists: it records the simulator BEFORE the stage-2 change; "
                 "re-recording would make its test pass by construction. Use --force "
                 "only if that is intended." % HYBRID_GOLDEN.relative_to(ROOT))
    arrays = {}
    for key in ("positions", "holdout"):
        data = np.load(FROZEN[key], allow_pickle=True)
        for label, make, nk in hybrid_configs():
            rows, offsets = [], [0]
            for i in range(len(data["match"])):
                rows += hybrid_steps(data, i, make, nk)
                offsets.append(len(rows))
            arrays["%s|%s|steps" % (key, label)] = np.array(rows, dtype=np.int64)
            arrays["%s|%s|offsets" % (key, label)] = np.array(offsets, dtype=np.int64)
            print(key, label, len(rows), "steps", flush=True)
    np.savez(HYBRID_GOLDEN, **arrays)
    print("wrote", HYBRID_GOLDEN.relative_to(ROOT))


def time_call(fn, repeats):
    best = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(repeats):
            fn()
        best.append((time.perf_counter() - t) / repeats)
    best.sort()
    return best[len(best) // 2]   # median of 5


def cmd_lookup(args):
    import numpy as np
    from specaudit.ngram import lookup
    data = np.load(FROZEN["positions"], allow_pickle=True)
    # Real text: every prompt followed by its answer, end to end, so long contexts
    # have the repetition real long prompts have.
    real = []
    for ids, toks in zip(data["prompt_ids"], data["tokens"]):
        real += [int(t) for t in ids] + [int(t) for t in toks]
    rng = random.Random(0)
    rows = []
    for size in args.sizes:
        ctx_real = real[:size]
        # Worst case: no earlier copy of any suffix, so every start is scanned for
        # every n. Distinct tokens guarantee that.
        ctx_none = list(range(10_000_000, 10_000_000 + size))
        # Typical case: the context of a real step, at a random cut in real text.
        starts = [rng.randrange(0, len(real) - size) for _ in range(20)]
        ctxs = [real[s:s + size] for s in starts]
        repeats = max(3, 2000 // max(1, size // 64))
        row = {"context_tokens": size,
               "worst_case_us": round(1e6 * time_call(lambda: lookup(ctx_none, k=8), repeats), 2),
               "real_text_us": round(1e6 * sum(
                   time_call(lambda c=c: lookup(c, k=8), repeats) for c in ctxs) / len(ctxs), 2),
               "real_text_hit_rate": sum(bool(lookup(c, k=8)) for c in ctxs) / len(ctxs),
               "prefix_real_us": round(1e6 * time_call(lambda: lookup(ctx_real, k=8), repeats), 2)}
        rows.append(row)
        print(row, flush=True)
    result = stamp([FROZEN["positions"]])
    result["note"] = ("per-call time of the stateless Python lookup; one call per "
                      "speculation step; one engine step is about 7300 us of GPU time "
                      "(graph_ms_laptop.json target_ar_ms)")
    result["rows"] = rows
    write("lookup_timing.json", result)


def cmd_index(args):
    import numpy as np
    from specaudit import _native
    from specaudit.ngram import NgramIndex, lookup
    if _native.NATIVE is None:
        sys.exit("Rust backend not in use: " + _native.backend())
    RustIndex = _native.NATIVE.NgramIndex
    data = np.load(FROZEN["positions"], allow_pickle=True)
    real = []
    for ids, toks in zip(data["prompt_ids"], data["tokens"]):
        real += [int(t) for t in ids] + [int(t) for t in toks]
    window = 256                      # steps timed after a context of `size` tokens

    def steps(make, stream, size):
        """us per step (propose(8), then append one token), over `window` steps, after
        the index already holds `size` tokens; best of 5 repeats."""
        best = float("inf")
        for _ in range(5):
            index = make(stream[:size])
            nxt = stream[size:size + window]
            t = time.perf_counter()
            for tok in nxt:
                index.propose(8)
                index.extend([tok])
            best = min(best, (time.perf_counter() - t) / window)
        return round(1e6 * best, 2)

    def build(make, stream, size):
        t = time.perf_counter(); make(stream[:size])
        return round(1e3 * (time.perf_counter() - t), 2)

    def stateless(stream, size):
        ctx = stream[:size]
        return round(1e6 * time_call(lambda: lookup(ctx, k=8), 20), 2)

    py = lambda toks: NgramIndex(toks)          # noqa: E731
    rs = lambda toks: RustIndex(list(toks))     # noqa: E731
    worst = list(range(10_000_000, 10_000_000 + max(args.sizes) + window))
    rows = []
    for size in args.sizes:
        row = {"context_tokens": size}
        for name, stream in (("real", real), ("worst", worst)):
            row[name] = {"old_lookup_us": stateless(stream, size),
                         "python_index_us": steps(py, stream, size),
                         "rust_index_us": steps(rs, stream, size),
                         "python_build_ms": build(py, stream, size),
                         "rust_build_ms": build(rs, stream, size)}
        rows.append(row)
        print(row, flush=True)
    result = stamp([FROZEN["positions"]])
    result["backend"] = _native.backend()
    result["note"] = ("us per speculation step, k = 8. Index columns: one propose plus one "
                      "single-token append, timed over 256 steps after `context_tokens`. "
                      "Build columns: one-off cost of indexing the context (once per prompt).")
    result["rows"] = rows
    write("index_timing.json", result)


def cmd_plans(args):
    import statistics
    import numpy as np
    from specaudit import _native

    if _native.NATIVE is None:
        sys.exit(_native.backend())
    prompts = []
    for path in FROZEN.values():
        with np.load(path, allow_pickle=True) as data:
            prompts.extend(zip(data["prompt_ids"], data["tokens"]))

    def python_plan(prompt, tokens):
        return _native.python_lookup_plan(list(map(int, prompt)), list(map(int, tokens)))

    methods = {"python": python_plan, "rust": _native.lookup_plan}
    times = {name: [] for name in methods}
    reference = None
    for repeat in range(6):
        for name in list(methods)[::1 if repeat % 2 == 0 else -1]:
            start = time.perf_counter()
            plans = [methods[name](prompt, tokens) for prompt, tokens in prompts]
            times[name].append(time.perf_counter() - start)
            if reference is None:
                reference = plans
            elif plans != reference:
                raise AssertionError("offline copy lengths or accepted prefixes differ")
            del plans
    result = stamp(FROZEN.values())
    result.update(backend=_native.backend(), prompts=len(prompts),
                  positions=sum(map(len, reference)), identical=True, seconds=times,
                  speedup=statistics.median(times["python"]) / statistics.median(times["rust"]))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    p = sub.add_parser("plans")
    p.add_argument("--out", required=True, type=Path)
    g = sub.add_parser("golden")
    g.add_argument("--force", action="store_true")
    s = sub.add_parser("search")
    s.add_argument("--splits", type=int, default=10)
    i = sub.add_parser("index")
    i.add_argument("--sizes", type=int, nargs="+", default=[256, 1024, 4096, 8192, 32768])
    l = sub.add_parser("lookup")
    l.add_argument("--sizes", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    args = ap.parse_args()
    {"freeze": cmd_freeze, "golden": cmd_golden, "index": cmd_index,
     "search": cmd_search, "lookup": cmd_lookup, "plans": cmd_plans}[args.cmd](args)


if __name__ == "__main__":
    main()
