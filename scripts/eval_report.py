"""Paired changes within a saved fast_bench run, including historical files."""
import argparse
import json
import statistics
import math
from pathlib import Path

import numpy as np


def _verify_trials(row, names, repeats):
    """Recompute each exactness decision and time ratio from raw repeats."""
    trials = row["trials"]
    if len(trials) != repeats:
        raise ValueError("missing repeat")
    methods = {"plain", *names}
    reference = trials[0]["methods"]["plain"]
    for t in trials:
        if sorted(t["order"]) != sorted(methods) or set(t["methods"]) != methods:
            raise ValueError("incomplete method order")
        for m in t["methods"].values():
            if (not math.isfinite(m["seconds"]) or m["seconds"] <= 0 or
                    len(m["sha256"]) != 64 or m["tokens"] < 1):
                raise ValueError("invalid trial")
            for field in ("target_calls", "draft_calls", "copy_steps"):
                if not isinstance(m[field], int) or m[field] < 0:
                    raise ValueError("invalid call count")

    def elapsed(name):
        return statistics.median(t["methods"][name]["seconds"] for t in trials)

    for name in names:
        same = all(t["methods"][key][field] == reference[field]
                   for t in trials for key in ("plain", name) for field in ("tokens", "sha256"))
        arm = row["arms"][name]
        if same != (arm["level"] == "identical"):
            raise ValueError("output verdict disagrees with trial digests")
        if same and not math.isclose(arm["speedup"], elapsed("plain") / elapsed(name)):
            raise ValueError("speed ratio disagrees with trial timings")


def compare_reference(bench, reference):
    """Catch a shared change to plain and speculative outputs across builds."""
    if any(bench.get(k) != reference.get(k) for k in ("pair", "models", "chat", "tokens")):
        raise ValueError("reference model or generation settings differ")
    rows = bench["rows"]
    different = []
    for i, (row, old) in enumerate(zip(rows, reference["rows"], strict=True)):
        if any(row[k] != old[k] for k in ("question", "kind", "prompt_tokens")):
            raise ValueError(f"reference question or prompt length differs at index {i}")
        if not row.get("trials") or not old.get("trials"):
            raise ValueError("reference comparison needs raw trial hashes")
        hashes = {trial["methods"]["plain"]["sha256"]
                  for r in (row, old) for trial in r["trials"]}
        if len(hashes) != 1:
            different.append(i)
    return {"same": len(rows) - len(different), "questions": len(rows),
            "different_indices": different}


def prompt_summary(bench):
    """Recompute paired first-token ratios, omitting actual eager fallbacks."""
    ab = bench.get("prompt_comparison")
    if not ab:
        return None
    indices = list(ab.get("fallback_indices", []))
    ratios = []
    for i, row in enumerate(ab["rows"]):
        index = row.get("index", i)
        indices.append(index)
        if row["prompt_tokens"] != bench["rows"][index]["prompt_tokens"]:
            raise ValueError("prompt comparison misaligned")
        times = row["seconds"]
        for method in ("graph", "eager"):
            if len(times[method]) != ab["repeats"] or not all(
                    math.isfinite(t) and t > 0 for t in times[method]):
                raise ValueError("invalid prompt timing")
        ratios.append(statistics.median(times["eager"]) / statistics.median(times["graph"]))
    if sorted(indices) != list(range(len(bench["rows"]))):
        raise ValueError("missing or duplicate comparison")
    if not ratios:
        return None
    speedup = statistics.geometric_mean(ratios)
    wins = sum(r > 1 for r in ratios)
    if not math.isclose(speedup, ab["geo_mean_speedup"]) or wins != ab["wins"]:
        raise ValueError("first-token summary disagrees with timings")
    return {"speedup": speedup, "wins": wins, "compared": len(ratios),
            "fallback": len(indices) - len(ratios), "repeats": ab["repeats"]}


def read_benchmark(path):
    """Skip incomplete writes and unrelated JSON files in the results directory."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary, rows = data["summary"], data["rows"]
        if (not isinstance(summary, dict) or not summary or not isinstance(rows, list)
                or not rows or not data["pair"] or not data["device"]
                or data["tokens"] < 1 or data["repeats"] < 1):
            return None
        for row in rows:
            if (not isinstance(row["question"], str) or not row["kind"]
                    or set(row["arms"]) != set(summary)):
                return None
            if "source_sha256" in data or "trials" in row:
                _verify_trials(row, summary, data["repeats"])
        for name, stats in summary.items():
            matches = 0
            for row in rows:
                a = row["arms"][name]
                if a["level"] == "identical":
                    if not math.isfinite(a["speedup"]) or a["speedup"] <= 0:
                        return None
                    matches += 1
            ratio = stats["geo_mean_speedup"]
            if matches != stats["same"] or (matches == len(rows) and
                    (not math.isfinite(ratio) or ratio <= 0)):
                return None
            if matches != len(rows):
                stats["geo_mean_speedup"] = None
            elif not math.isclose(ratio, statistics.geometric_mean(
                    row["arms"][name]["speedup"] for row in rows)):
                return None
        prompt_summary(data)
        return data
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
        return None


def comparisons(bench):
    """Only pair methods that differ in one setting. Include every prompt."""
    # Historical runs used a single "+copy" suffix for both copy8 arms.
    for name in bench["summary"]:
        plain, _, suffix = name.partition(" +")
        if suffix.startswith("copy"):
            yield name, plain
        if name.startswith("adaptive "):
            for baseline in bench["summary"]:
                if (baseline.startswith("fixed ") and
                        baseline.partition(" +")[2] == suffix):
                    yield name, baseline


def paired_gain(rows, method, baseline):
    """Bootstrap whole questions. The interval describes question mix, not clock noise."""
    ratios = []
    for row in rows:
        a, b = row["arms"][method], row["arms"][baseline]
        if a["level"] != "identical" or b["level"] != "identical":
            return {"status": "output mismatch"}
        ratios.append(a["speedup"] / b["speedup"])
    values = np.asarray(ratios)
    rng = np.random.default_rng(0)
    samples = rng.choice(np.log(values), size=(4000, len(rows)))
    lo, hi = np.percentile(100 * np.expm1(samples.mean(axis=1)), [2.5, 97.5])
    return {"gain_pct": 100 * (statistics.geometric_mean(ratios) - 1),
            "low_pct": float(lo), "high_pct": float(hi),
            "wins": int(sum(values > 1)), "questions": len(rows),
            "worst_pct": 100 * (min(ratios) - 1)}


def report(bench):
    return [{"method": name, "baseline": base, **paired_gain(bench["rows"], name, base)}
            for name, base in comparisons(bench) if base in bench["summary"]]


def diagnostics(bench):
    """Count model calls and show timing variability across repeats."""
    rows = bench["rows"]
    if not all("trials" in row for row in rows):
        return []
    result = []
    for name, summary in bench["summary"].items():
        if summary["same"] != len(rows):
            continue
        repeats = bench["repeats"]
        times = [r["trials"] for r in rows]
        speeds = []
        for i in range(repeats):
            speeds.append(statistics.geometric_mean(
                trials[i]["methods"]["plain"]["seconds"] /
                trials[i]["methods"][name]["seconds"] for trials in times))
        worst = min(rows, key=lambda r: r["arms"][name]["speedup"])
        item = {"method": name, "slowest_kind": worst["kind"],
                "slowest_ratio": worst["arms"][name]["speedup"],
                "min_repeat_ratio": min(speeds), "max_repeat_ratio": max(speeds)}
        for field in ("target_calls", "draft_calls", "copy_steps"):
            item[field] = sum(t["methods"][name][field] for trials in times
                              for t in trials) / repeats
        result.append(item)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    reference = read_benchmark(args.reference) if args.reference else None
    if args.reference and reference is None:
        parser.error("invalid reference benchmark")
    failed = False
    for path in args.runs:
        data = read_benchmark(path)
        if data is None:
            parser.error(f"invalid or incomplete evaluation in {path}")
        print(path, data["pair"], data["device"], "repeats", data["repeats"])
        if (data.get("reference_check", {}).get("error") or
                data.get("reference_check", {}).get("different_indices")):
            print("Failed reference check", data["reference_check"])
            failed = True
            continue
        baseline = reference
        if (not baseline and "trials" in data["rows"][0] and
                data["pair"] == "laptop" and data["tokens"] == 128 and
                len(data["rows"]) == 30 and path.name != "december_controller.json"):
            baseline = read_benchmark(Path(__file__).resolve().parents[1] /
                                      "tier_l_results/fast_engine/december_controller.json")
            if not baseline:
                parser.error("missing laptop reference benchmark")
        if baseline:
            comparison = compare_reference(data, baseline)
            print("Reference check", json.dumps(comparison))
            if comparison["different_indices"]:
                failed = True
                continue
        print(json.dumps(data["summary"], indent=2))
        if prompt := prompt_summary(data):
            print("First token vs eager", json.dumps(prompt))
        print(json.dumps(report(data), indent=2))
        if detail := diagnostics(data):
            print(json.dumps(detail, indent=2))
    if failed:
        raise SystemExit("target output changed, speed comparison withheld")
