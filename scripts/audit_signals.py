"""E5, offline: which draft-time signal predicts acceptance, and how much side and
aggregation change the answer.

This is the script plan/06 section 7's economy was bought for. It takes ONE corpus and
crosses **entropy side** (draft / target) with **aggregation** (per-token / step-mean /
step-extremal) with no GPU at all. If it runs, the design's central claim is true; if the
corpus were missing the target side, this file could not exist.

Three rules from CONTEXT.md are enforced here rather than remembered:

- **A correlation is written with its sign, its statistic AND its aggregation.** Reporting
  a bare magnitude is what produced this project's original sign error, so the output
  carries all three on every row and there is no way to print one without them.
- **The window rule DIFFERS by aggregation, and getting it backwards is silent.**
  PER-TOKEN observations stop at the first rejection: acceptance is undefined past it, and
  counting the abandoned tail would score positions that were never judged. Position j is
  evaluated iff j < min(n_accepted + 1, k), the rule the alpha estimator uses. STEP-LEVEL
  features do the opposite and aggregate over ALL k - a controller sees every draft signal
  before verification happens, and aggregating over the evaluated prefix would make the
  feature's own sample size a function of the label. Doing exactly that produced a 6-of-6
  result with every interval clear of zero for an effect that does not exist; see trap #38
  and `docs/audits/e5-pilot-grid-2026-09-07.md` section 1.
- **Intervals are CLUSTER bootstraps over prompts**, never over steps. Steps within a
  prompt share a context and are not independent draws.

`p_target/p_draft` is reported in a separate, labelled block. It is a LEAKAGE reference
(CONTEXT.md): analysis-only, never a controller feature. At temperature 0 it is not itself
the label (Spearman +0.64 on the pilot), but the label IS recoverable from logged columns -
`p_target_over_draft * draft_confidence == target_confidence` on 99.13% of positions - so
the boundary is the SIDE, not that column, and `corpus.controller_features()` enforces it.
See `docs/audits/corpus-schema-gap-2026-09-07.md` section 3.

    python scripts/audit_signals.py corpora/pilot-tier-l
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np

from specaudit.corpus import verify_corpus

SIGNALS = ["entropy", "confidence", "margin"]
SIDES = ["draft", "target"]
# Extremal aggregation takes the WORST value in the step, which differs by signal: high
# entropy is bad, low confidence and low margin are bad. CONTEXT.md, "Extremal signal".
WORST = {"entropy": np.max, "confidence": np.min, "margin": np.min}


def evaluated_mask(accept_vector, k):
    """Positions the target actually judged: up to and including the first rejection."""
    n_accepted = int(sum(accept_vector))
    m = np.zeros(k, dtype=bool)
    m[:min(n_accepted + 1, k)] = True
    return m


def observations(df, side, signal, aggregation):
    """(x, y, prompt_id) triples for one cell of the grid."""
    col = "%s_%s" % (side, signal)
    xs, ys, groups = [], [], []
    for _, row in df.iterrows():
        k = int(row["k"])
        allk = np.asarray(row[col], dtype=np.float64)
        if aggregation == "per_token":
            # Acceptance is only DEFINED up to the first rejection, so per-token
            # observations stop there.
            mask = evaluated_mask(row["accept_vector"], k)
            values = allk[mask]
            accepted = np.asarray(row["accept_vector"], dtype=np.float64)[mask]
            if len(values) == 0:
                continue
            xs.extend(values.tolist())
            ys.extend(accepted.tolist())
            groups.extend([row["prompt_id"]] * len(values))
        else:
            # Step-level features aggregate over ALL k. `[OURS]` Aggregating over the
            # evaluated prefix instead would make the feature's own sample size a
            # function of the label - min(n_accepted + 1, k) values - so the correlation
            # would partly be measuring the window length. A controller sees all k draft
            # signals before any verification happens; that is the honest feature.
            xs.append(float(np.mean(allk) if aggregation == "step_mean"
                            else WORST[signal](allk)))
            # The step-level outcome is how many proposals survived, normalised by k so
            # steps with different k are comparable.
            ys.append(int(sum(row["accept_vector"])) / k)
            groups.append(row["prompt_id"])
    return np.array(xs), np.array(ys), np.array(groups)


def _pearson(x, y):
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rank(a):
    order = a.argsort()
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    # Average ties, or a signal with many equal values gets a spurious ordering.
    _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


def _spearman(x, y):
    return _pearson(_rank(x), _rank(y))


def cluster_bootstrap(x, y, groups, stat, n=2000, seed=0):
    """Resample PROMPTS with replacement, not observations."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    out = []
    for _ in range(n):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        v = stat(x[idx], y[idx])
        if not np.isnan(v):
            out.append(v)
    if not out:
        return (float("nan"), float("nan"))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def paired_cluster_bootstrap(a, b, stat, n=4000, seed=0):
    """CI for `|stat(a)| - |stat(b)|` where both are measured on the SAME prompts.

    `a` and `b` are each `(x, y, groups)`. Every resample draws one set of prompts
    and recomputes BOTH statistics on it, so between-prompt variance - by far the
    largest source of noise here - cancels instead of being counted twice.

    `[OURS]` Two independent intervals that overlap do NOT mean the difference
    includes zero, and treating them as if they did turns a measurable effect into
    a shrug. That is why every side/aggregation comparison in this project is
    paired, and why the two arms must share a unit of observation and an n - which
    is exactly true for draft vs target (same rows, different columns) and for mean
    vs extremal (same steps, different reduction).
    """
    xa, ya, ga = a
    xb, yb, gb = b
    if len(ga) != len(gb) or not np.array_equal(ga, gb):
        raise ValueError("paired comparison needs the same observations in both arms")
    rng = np.random.default_rng(seed)
    unique = np.unique(ga)
    index = {g: np.flatnonzero(ga == g) for g in unique}
    point = abs(stat(xa, ya)) - abs(stat(xb, yb))
    out = []
    for _ in range(n):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in pick])
        v = abs(stat(xa[idx], ya[idx])) - abs(stat(xb[idx], yb[idx]))
        if not np.isnan(v):
            out.append(v)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return point, float(lo), float(hi), float(np.mean(np.array(out) > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workload", default=None,
                    help="restrict every number below to one workload")
    args = ap.parse_args()

    df, manifest = verify_corpus(Path(args.corpus))
    if args.workload:
        available = sorted(df["workload"].unique())
        if args.workload not in available:
            raise SystemExit("no workload %r in this corpus; it has %s"
                             % (args.workload, ", ".join(available)))
        df = df[df["workload"] == args.workload].reset_index(drop=True)
    prompts = df["prompt_id"].nunique()
    print("corpus %s" % args.corpus)
    print("%d records, %d prompts, pair %s, T=%s, tier %s"
          % (len(df), prompts, df["model_pair"].iloc[0], df["temperature"].iloc[0],
             df["tier"].iloc[0]))
    by_workload = sorted(df["workload"].unique())
    if len(by_workload) > 1:
        # `[OURS]` Pooling four domains and reporting one number would hide exactly
        # the between-workload variation NFR-3 turns on. The pooled grid below is
        # still pooled; this table is what says whether pooling was honest.
        print("")
        print("%-11s %8s %8s %9s" % ("workload", "prompts", "records", "alpha"))
        for name in by_workload:
            sub = df[df["workload"] == name]
            acc = int(sum(sum(v) for v in sub["accept_vector"]))
            ev = int(sum(min(sum(v) + 1, r) for v, r in zip(sub["accept_vector"], sub["k"])))
            print("%-11s %8d %8d %9.4f"
                  % (name, sub["prompt_id"].nunique(), len(sub), acc / max(ev, 1)))
        print("")
    if prompts < 8:
        print("`[OURS]` %d prompts is a PILOT. The cluster bootstrap resamples prompts, so "
              "its interval cannot be narrower than %d clusters allow - read the sign, not "
              "the width." % (prompts, prompts))

    rows = []
    for side in SIDES:
        for signal in SIGNALS:
            for aggregation in ("per_token", "step_mean", "step_extremal"):
                x, y, g = observations(df, side, signal, aggregation)
                if len(x) < 3:
                    continue
                for name, stat in (("pearson", _pearson), ("spearman", _spearman)):
                    lo, hi = cluster_bootstrap(x, y, g, stat, n=args.resamples)
                    rows.append({"side": side, "signal": signal,
                                 "aggregation": aggregation, "statistic": name,
                                 "rho": stat(x, y), "ci_lo": lo, "ci_hi": hi,
                                 "n_observations": int(len(x)), "n_prompts": prompts})

    print("\nSignal-acceptance correlation. Sign, statistic and aggregation on every row.")
    print("%-7s %-11s %-14s %-9s %8s %20s %8s"
          % ("side", "signal", "aggregation", "statistic", "rho", "95% CI (prompts)", "n"))
    for r in rows:
        print("%-7s %-11s %-14s %-9s %+8.4f   [%+7.4f, %+7.4f] %8d"
              % (r["side"], r["signal"], r["aggregation"], r["statistic"], r["rho"],
                 r["ci_lo"], r["ci_hi"], r["n_observations"]))

    # --- the leakage reference, kept apart on purpose ---
    print("")
    print("LEAKAGE REFERENCE - analysis only, never a controller feature (CONTEXT.md).")
    print("Two ratios, because they are the same number only at T = 1:")
    print("  raw      p_target/p_draft from the RAW softmaxes - the models' own quantity,")
    print("           comparable across temperature cells.")
    print("  sampling the same ratio on the TEMPERATURE-SCALED distributions - what the")
    print("           acceptance test actually thresholds, so the one A5 is priced against.")
    temperature = float(df["temperature"].iloc[0])
    for col, label in (("p_target_over_draft", "raw"),
                       ("p_target_over_draft_sampling", "sampling")):
        if col not in df.columns:
            print("  %-9s NOT IN THIS CORPUS (collected before the column existed)" % label)
            continue
        xs, ys, gs = [], [], []
        for _, row in df.iterrows():
            k = int(row["k"])
            mask = evaluated_mask(row["accept_vector"], k)
            xs.extend(np.asarray(row[col], dtype=np.float64)[mask].tolist())
            ys.extend(np.asarray(row["accept_vector"], dtype=np.float64)[mask].tolist())
            gs.extend([row["prompt_id"]] * int(mask.sum()))
        x, y, g = np.array(xs), np.array(ys), np.array(gs)
        finite = np.isfinite(x)
        if not finite.all():
            print("  %-9s %d of %d values non-finite (q = 0 at an impossible proposal); "
                  "dropped" % (label, int((~finite).sum()), len(x)))
            x, y, g = x[finite], y[finite], g[finite]
        lo, hi = cluster_bootstrap(x, y, g, _spearman, n=args.resamples)
        note = ""
        if label == "sampling" and temperature == 0.0:
            note = "   <- DEGENERATE at T=0: both distributions are one-hot"
        print("  %-9s per_token spearman %+.4f  [%+.4f, %+.4f]  n=%d%s"
              % (label, _spearman(x, y), lo, hi, len(x), note))
    if temperature == 0.0:
        print("`[OURS]` T=0: acceptance IS 'the target's argmax equals the proposal', a "
              "deterministic function of the two distributions. The raw ratio is not "
              "itself the label, but ratio x draft_confidence == target_confidence "
              "recovers it, so no target-side column may reach a controller. A5's "
              "headline must come from a T>0 cell; this one is the greedy extreme.")

    # ------------------------------------------------------------------
    # Paired comparisons. These are the numbers the design's factors turn on,
    # and they used to be computed in a scratchpad - which is the traceability
    # failure `docs/audits/number-traceability-2026-08-28.md` was written about.
    # ------------------------------------------------------------------
    print("")
    print("SIDE, PAIRED: |rho_target| - |rho_draft| on the same prompts.")
    print("Positive favours the TARGET side, which a controller may NOT use.")
    print("%-11s %-14s %-9s %9s %22s %8s"
          % ("signal", "aggregation", "statistic", "diff", "95% CI (prompts)", "P(>0)"))
    side_rows = []
    for signal in SIGNALS:
        for aggregation in ("per_token", "step_mean", "step_extremal"):
            t = observations(df, "target", signal, aggregation)
            d = observations(df, "draft", signal, aggregation)
            if len(t[0]) < 3 or len(t[0]) != len(d[0]):
                continue
            for name, stat in (("pearson", _pearson), ("spearman", _spearman)):
                pt, lo, hi, p_gt = paired_cluster_bootstrap(t, d, stat, n=args.resamples)
                flag = "" if lo > 0 or hi < 0 else "   (includes zero)"
                print("%-11s %-14s %-9s %+9.4f   [%+7.4f, %+7.4f] %7.1f%%%s"
                      % (signal, aggregation, name, pt, lo, hi, 100 * p_gt, flag))
                side_rows.append({"comparison": "side", "signal": signal,
                                  "aggregation": aggregation, "statistic": name,
                                  "diff": pt, "ci_lo": lo, "ci_hi": hi, "p_gt_0": p_gt})

    print("")
    print("AGGREGATION, PAIRED: |rho_mean| - |rho_extremal| on the same prompts.")
    for side in SIDES:
        for signal in SIGNALS:
            m = observations(df, side, signal, "step_mean")
            e = observations(df, side, signal, "step_extremal")
            if len(m[0]) < 3 or len(m[0]) != len(e[0]):
                continue
            pt, lo, hi, p_gt = paired_cluster_bootstrap(m, e, _spearman, n=args.resamples)
            flag = "" if lo > 0 or hi < 0 else "   (includes zero)"
            print("%-7s %-11s %-9s %+9.4f   [%+7.4f, %+7.4f] %7.1f%%%s"
                  % (side, signal, "spearman", pt, lo, hi, 100 * p_gt, flag))
            side_rows.append({"comparison": "aggregation", "side": side, "signal": signal,
                              "statistic": "spearman", "diff": pt, "ci_lo": lo,
                              "ci_hi": hi, "p_gt_0": p_gt})

    # --- A5: the leakage reference against the best draft-time signal ---
    print("")
    print("A5, PAIRED: leakage rho - best draft-time rho, per token, same prompts.")
    best, best_rho = None, -1.0
    for signal in SIGNALS:
        x, y, g = observations(df, "draft", signal, "per_token")
        r = abs(_spearman(x, y))
        if r > best_rho:
            best, best_rho = signal, r
    for col, label in (("p_target_over_draft", "raw"),
                       ("p_target_over_draft_sampling", "sampling")):
        if col not in df.columns:
            continue
        xs, ys, gs = [], [], []
        for _, row in df.iterrows():
            mask = evaluated_mask(row["accept_vector"], int(row["k"]))
            xs.extend(np.asarray(row[col], dtype=np.float64)[mask].tolist())
            ys.extend(np.asarray(row["accept_vector"], dtype=np.float64)[mask].tolist())
            gs.extend([row["prompt_id"]] * int(mask.sum()))
        leak = (np.array(xs), np.array(ys), np.array(gs))
        draft = observations(df, "draft", best, "per_token")
        finite = np.isfinite(leak[0])
        if not finite.all():
            leak = (leak[0][finite], leak[1][finite], leak[2][finite])
            draft = (draft[0][finite], draft[1][finite], draft[2][finite])
        pt, lo, hi, p_gt = paired_cluster_bootstrap(leak, draft, _spearman, n=args.resamples)
        print("  %-9s vs draft %-11s gap %+8.4f   [%+7.4f, %+7.4f] %7.1f%%"
              % (label, best, pt, lo, hi, 100 * p_gt))
        side_rows.append({"comparison": "a5", "ratio": label, "vs": best,
                          "diff": pt, "ci_lo": lo, "ci_hi": hi, "p_gt_0": p_gt})

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"rows": rows, "paired": side_rows,
             "corpus": args.corpus, "n_prompts": prompts}, indent=2), encoding="utf-8")
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
