"""Compare two `measure_alpha.py` runs that differ in exactly one condition.

WHY PAIRED, AND WHY IT MATTERS HERE
-----------------------------------

Both conditions run the SAME prompts - same workloads, same seed, same indices - so each
prompt appears once in each arm. That makes the comparison **paired**, and a paired test is
the right one: it removes between-prompt variance, which is by far the largest source of
noise in E[L].

`[OURS]` The size of that difference is not cosmetic. On the plan/06 corpus the per-prompt
spread in E[L] is large enough that two independent 95% intervals can overlap comfortably
while the paired difference is unambiguous. Comparing two unpaired intervals and concluding
"no significant difference" would therefore be a real error, not a conservative one - the
kind that turns a measurable effect into a shrug.

The bootstrap resamples PROMPTS (not steps), for the reason `measure_alpha.py` gives:
steps within one prompt share a context and are not independent.

Run:
    python scripts/compare_conditions.py --baseline raw.json --variant templated.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measure_alpha import b_for, summarise                      # noqa: E402


def index_by_prompt(data, k, key="group_and_index"):
    """Map a prompt key -> that prompt's per-step accepted counts.

    `key="source_index"` pairs on the dataset row alone, ignoring how each run chose to
    group it. `[OURS]` Needed because a run that groups MT-Bench BY CATEGORY and one that
    groups it by benchmark describe the same prompts under different group names: pairing
    on the group finds nothing in common and reports "the two runs share no prompts",
    which is true of the keys and false of the data. Only safe when the source indices are
    unique within a run - which is why it is opt-in rather than the default, and why the
    duplicate check below is not relaxed.
    """
    out = {}
    for record in data["raw_by_prompt"][str(k)]:
        if key == "source_index":
            prompt_key = record.get("source_index")
        else:
            prompt_key = (record["group"], record.get("source_index"))
        if prompt_key in out:
            raise ValueError("duplicate prompt key %r; cannot pair" % (prompt_key,))
        out[prompt_key] = record["accepts"]
    return out


def paired(baseline, variant, k, c, draws=20000, seed=0, key="group_and_index"):
    """Point estimates and a bootstrap interval for the DIFFERENCE in IF."""
    a, b_ = index_by_prompt(baseline, k, key), index_by_prompt(variant, k, key)
    keys = sorted(set(a) & set(b_),
                  key=(lambda t: (t if t is not None else -1)) if key == "source_index"
                  else (lambda t: (t[0], t[1] if t[1] is not None else -1)))
    if not keys:
        raise ValueError("the two runs share no prompts at k=%d" % k)
    bk, _ = b_for(k)
    denom = k * c + bk

    def pooled(groups):
        steps = [x for g in groups for x in g]
        return (sum(steps) / len(steps) + 1.0) / denom

    base_if, var_if = pooled([a[x] for x in keys]), pooled([b_[x] for x in keys])
    rng = np.random.default_rng(seed)
    n = len(keys)
    diffs = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, n, size=n)
        chosen = [keys[j] for j in pick]
        diffs[i] = pooled([b_[x] for x in chosen]) - pooled([a[x] for x in chosen])
    return {
        "n_prompts": n, "baseline_IF": base_if, "variant_IF": var_if,
        "delta": var_if - base_if,
        "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
        "p_positive": float((diffs > 0).mean()),
        "baseline_EL": pooled([a[x] for x in keys]) * denom,
        "variant_EL": pooled([b_[x] for x in keys]) * denom,
        # `[OURS]` Strictly stronger than a zero delta, and a different claim. Two runs
        # can agree exactly on every aggregate while producing different step sequences -
        # same tokens accepted, in a different order. This project has claimed
        # "identical per-prompt, not merely identical in aggregate" three times and
        # checked it by hand each time; a tool that states it can also be wrong out loud.
        "identical": all(a[x] == b_[x] for x in keys),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--label", nargs=2, default=["baseline", "variant"], metavar="NAME")
    ap.add_argument("--gate", type=float, default=1.5)
    ap.add_argument("--match-on", choices=("group-and-index", "source-index"),
                    default="group-and-index",
                    help="how prompts are paired. `source-index` ignores the group, which "
                         "is what pairs a run grouped by MT-Bench CATEGORY against one "
                         "grouped by benchmark - the same prompts under different group "
                         "names. Only safe when source indices are unique within a run.")
    args = ap.parse_args()

    base = json.loads(pathlib.Path(args.baseline).read_text(encoding="utf-8"))
    var = json.loads(pathlib.Path(args.variant).read_text(encoding="utf-8"))
    if base["c"] != var["c"]:
        raise SystemExit("the two runs divide by different c (%s vs %s); refusing to compare"
                         % (base["c"], var["c"]))
    c = base["c"]
    shared_k = sorted(set(base["raw_by_prompt"]) & set(var["raw_by_prompt"]), key=int)

    lo_name, hi_name = args.label
    print("=" * 78)
    print("PAIRED COMPARISON  %s  vs  %s" % (lo_name, hi_name))
    print("=" * 78)
    print("%-10s %s" % (lo_name, base["prompt_set"]))
    print("%-10s %s" % (hi_name, var["prompt_set"]))
    print("c = %.3f, shared k = %s" % (c, ", ".join(shared_k)))
    print()

    match_key = "source_index" if args.match_on == "source-index" else "group_and_index"
    for k in shared_k:
        r = paired(base, var, int(k), c, key=match_key)
        print("-" * 78)
        print("k = %s   (%d prompts paired)" % (k, r["n_prompts"]))
        print("-" * 78)
        print("  %-12s E[L] %.3f   IF %.3f" % (lo_name, r["baseline_EL"], r["baseline_IF"]))
        print("  %-12s E[L] %.3f   IF %.3f" % (hi_name, r["variant_EL"], r["variant_IF"]))
        print("  delta IF     %+.3f   95%% CI [%+.3f, %+.3f]   P(delta > 0) = %.1f%%"
              % (r["delta"], r["lo"], r["hi"], 100 * r["p_positive"]))
        if r["identical"]:
            print("  -> EXACT REPRODUCTION: the same integer step sequence for every one")
            print("     of the %d paired prompts, not merely the same aggregate."
                  % r["n_prompts"])
        if r["lo"] > 0:
            print("  -> %s is BETTER, and the whole interval is above zero." % hi_name)
        elif r["hi"] < 0:
            print("  -> %s is WORSE, and the whole interval is below zero." % hi_name)
        else:
            print("  -> the interval spans zero: no effect established at this k.")

        # Per workload. `[OURS]` This is the point of the whole experiment: an effect that
        # appears everywhere is about the FORMAT, and one confined to a single workload is
        # about that workload. Reporting only the pooled delta could not tell them apart.
        groups = sorted({g for g, _ in index_by_prompt(base, int(k))})
        print()
        print("  %-11s %9s %9s %9s %20s" % ("workload", lo_name[:9], hi_name[:9],
                                            "delta", "95% CI"))
        for g in groups:
            sub_base = dict(base, raw_by_prompt={
                str(k): [r2 for r2 in base["raw_by_prompt"][str(k)] if r2["group"] == g]})
            sub_var = dict(var, raw_by_prompt={
                str(k): [r2 for r2 in var["raw_by_prompt"][str(k)] if r2["group"] == g]})
            rg = paired(sub_base, sub_var, int(k), c, key=match_key)
            mark = ""
            if rg["lo"] > 0:
                mark = "  better"
            elif rg["hi"] < 0:
                mark = "  worse"
            print("  %-11s %9.3f %9.3f %+9.3f   [%+.3f, %+.3f]%s"
                  % (g, rg["baseline_IF"], rg["variant_IF"], rg["delta"],
                     rg["lo"], rg["hi"], mark))
            if int(k) == 4:
                for name, value in ((lo_name, rg["baseline_IF"]), (hi_name, rg["variant_IF"])):
                    if (value >= args.gate) != (rg["baseline_IF"] >= args.gate):
                        break
        print()

    print("=" * 78)
    print("`[OURS]` A pooled delta says whether the change helped ON AVERAGE. It is the")
    print("PER-WORKLOAD rows that say what kind of thing the change is: an effect present")
    print("in every workload is about prompt FORMAT, and one confined to a single workload")
    print("is about that workload. Read the rows before the total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
