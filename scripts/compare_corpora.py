"""Compare two corpora that share a prompt set and differ in ONE factor.

    python scripts/compare_corpora.py corpora/gsm8k-n80-t07 corpora/gsm8k-n80-int8-d0 \
        --labels nf4 int8

WHY THIS EXISTS RATHER THAN REUSING `audit_signals.py`'s PAIRING

`paired_cluster_bootstrap` requires the two arms to share a unit of observation and
an n - true for draft-vs-target (same rows, different columns) and for
mean-vs-extremal (same steps, different reduction). It is NOT true here: changing
the target's quantisation changes which proposals are accepted, so the two corpora
have different accept vectors, different evaluated masks, and different numbers of
steps per prompt.

`[OURS]` What they DO share is the prompt set, and prompts are the cluster this
project bootstraps over. So the comparison resamples PROMPTS once per replicate and
recomputes each arm's statistic on its own rows for those prompts. Between-prompt
variance - the dominant term - cancels, exactly as in the same-n case, without
pretending the observations line up.

WHAT IT REFUSES

- corpora whose prompt sets differ: there is nothing to pair on
- corpora that differ in more than one recorded factor, unless `--allow-multi`:
  a two-factor difference cannot be attributed and the output would invite it to be
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

import numpy as np

from audit_signals import (SIGNALS, evaluated_mask, observations, _pearson,
                           _spearman)
from specaudit.corpus import verify_corpus

# Recorded settings that make two corpora different experiments.
FACTORS = ["model_pair", "target_quant", "draft_quant", "temperature", "structure",
           "tier", "k", "seed"]


def alphas_by_prompt(df):
    """(accepted, evaluated) per prompt - the numerator and denominator kept apart.

    `[OURS]` A ratio of sums, not a mean of ratios: the alpha estimator is
    `sum j / sum min(j+1, k)`, and averaging per-prompt alphas would weight a
    3-step prompt like a 20-step one.
    """
    out = {}
    for pid, sub in df.groupby("prompt_id"):
        acc = int(sum(sum(v) for v in sub["accept_vector"]))
        ev = int(sum(min(sum(v) + 1, k) for v, k in zip(sub["accept_vector"], sub["k"])))
        out[pid] = (acc, ev)
    return out


def bootstrap_difference(prompts, a_fn, b_fn, n=4000, seed=0):
    """CI for `b - a` where each arm computes its own statistic on the same prompts."""
    rng = np.random.default_rng(seed)
    prompts = np.asarray(prompts)
    point = b_fn(prompts) - a_fn(prompts)
    draws = []
    for _ in range(n):
        pick = rng.choice(prompts, size=len(prompts), replace=True)
        va, vb = a_fn(pick), b_fn(pick)
        if np.isfinite(va) and np.isfinite(vb):
            draws.append(vb - va)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi), float(np.mean(np.array(draws) > 0))


def _alpha_fn(table):
    def fn(prompts):
        acc = sum(table[p][0] for p in prompts if p in table)
        ev = sum(table[p][1] for p in prompts if p in table)
        return acc / ev if ev else np.nan
    return fn


def _rho_fn(df, side, signal, aggregation, stat):
    x, y, g = observations(df, side, signal, aggregation)
    index = {p: np.flatnonzero(g == p) for p in np.unique(g)}

    def fn(prompts):
        idx = np.concatenate([index[p] for p in prompts if p in index]) \
            if any(p in index for p in prompts) else np.array([], dtype=int)
        if len(idx) < 3:
            return np.nan
        return stat(x[idx], y[idx])
    return fn


def _leak_fn(df, column, stat):
    xs, ys, gs = [], [], []
    for _, row in df.iterrows():
        mask = evaluated_mask(row["accept_vector"], int(row["k"]))
        xs.extend(np.asarray(row[column], dtype=np.float64)[mask].tolist())
        ys.extend(np.asarray(row["accept_vector"], dtype=np.float64)[mask].tolist())
        gs.extend([row["prompt_id"]] * int(mask.sum()))
    x, y, g = np.array(xs), np.array(ys), np.array(gs)
    finite = np.isfinite(x)
    x, y, g = x[finite], y[finite], g[finite]
    index = {p: np.flatnonzero(g == p) for p in np.unique(g)}

    def fn(prompts):
        idx = np.concatenate([index[p] for p in prompts if p in index]) \
            if any(p in index for p in prompts) else np.array([], dtype=int)
        if len(idx) < 3:
            return np.nan
        return stat(x[idx], y[idx])
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("variant")
    ap.add_argument("--labels", nargs=2, default=["baseline", "variant"])
    ap.add_argument("--resamples", type=int, default=4000)
    ap.add_argument("--allow-multi", action="store_true",
                    help="proceed even though more than one factor differs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a, _ = verify_corpus(Path(args.baseline))
    b, _ = verify_corpus(Path(args.variant))
    la, lb = args.labels

    shared = sorted(set(a["prompt_id"]) & set(b["prompt_id"]))
    only_a = set(a["prompt_id"]) - set(b["prompt_id"])
    only_b = set(b["prompt_id"]) - set(a["prompt_id"])
    if not shared:
        raise SystemExit("the two corpora share no prompts - there is nothing to pair on")
    if only_a or only_b:
        raise SystemExit("prompt sets differ: %d only in %s, %d only in %s. A paired "
                         "comparison needs the same prompts in both arms."
                         % (len(only_a), la, len(only_b), lb))

    differs = [f for f in FACTORS if f in a.columns and f in b.columns
               and str(a[f].iloc[0]) != str(b[f].iloc[0])]
    print("%d prompts shared. Factors that differ: %s"
          % (len(shared), ", ".join(differs) or "NONE"))
    for f in differs:
        print("   %-14s %-28s -> %s" % (f, a[f].iloc[0], b[f].iloc[0]))
    if len(differs) > 1 and not args.allow_multi:
        raise SystemExit("more than one factor differs, so a difference below could not "
                         "be attributed to any of them. Pass --allow-multi only if you "
                         "intend to report it as a combined effect.")
    if not differs:
        print("`[OURS]` No recorded factor differs. If these are two DECODE SEEDS of the "
              "same cell that is expected, and the comparison below is trap #44's check.")

    rows = []

    def report(name, a_fn, b_fn):
        pt, lo, hi, p = bootstrap_difference(shared, a_fn, b_fn, n=args.resamples)
        flag = "" if (lo > 0 or hi < 0) else "   (includes zero)"
        print("  %-34s %+8.4f   [%+7.4f, %+7.4f] %6.1f%%%s"
              % (name, pt, lo, hi, 100 * p, flag))
        rows.append({"quantity": name, "diff": pt, "ci_lo": lo, "ci_hi": hi,
                     "p_gt_0": p})

    ta, tb = alphas_by_prompt(a), alphas_by_prompt(b)
    print("\nALPHA  (%s -> %s), paired over prompts" % (la, lb))
    print("  %s %.4f    %s %.4f"
          % (la, _alpha_fn(ta)(shared), lb, _alpha_fn(tb)(shared)))
    report("alpha", _alpha_fn(ta), _alpha_fn(tb))

    print("\nSIGNAL-ACCEPTANCE rho  (%s -> %s), Spearman, paired over prompts" % (la, lb))
    print("  %-34s %8s   %-20s %6s" % ("", "change", "95% CI (prompts)", "P(>0)"))
    for side in ("draft", "target"):
        for signal in SIGNALS:
            for agg in ("per_token", "step_mean"):
                report("%s %s %s" % (side, signal, agg),
                       _rho_fn(a, side, signal, agg, _spearman),
                       _rho_fn(b, side, signal, agg, _spearman))

    print("\nLEAKAGE REFERENCE  (analysis only, never a controller feature)")
    for col, label in (("p_target_over_draft", "raw"),
                       ("p_target_over_draft_sampling", "sampling")):
        if col in a.columns and col in b.columns:
            report("leakage %s" % label, _leak_fn(a, col, _spearman),
                   _leak_fn(b, col, _spearman))

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"baseline": args.baseline, "variant": args.variant,
             "labels": args.labels, "n_prompts": len(shared),
             "factors_differing": differs, "rows": rows}, indent=2), encoding="utf-8")
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
