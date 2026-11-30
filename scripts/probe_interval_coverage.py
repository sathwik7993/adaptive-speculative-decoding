"""Does the cluster bootstrap in `audit_signals.py` actually cover 95%?

    python scripts/probe_interval_coverage.py corpora/gsm8k-n80-t07

Every interval this project publishes comes from one estimator, and the estimator
has never been checked against a known truth. Two GSM8K samples then produced
per-token intervals that do NOT overlap - 0.073 apart against a combined SE of
~0.021, about 3.5 SE - which is either a very unlucky draw or a miscalibrated
procedure. This tells them apart. No GPU.

TEST A - empirical, on the real corpus
    Treat the 80 prompts as the population, so its statistic is the truth by
    definition. Draw many subsamples of m prompts, build the ordinary
    cluster-bootstrap CI from each, and count how often it contains that truth.

    `[FACT]` This test is BIASED IN THE PROCEDURE'S FAVOUR: sampling m of 80
    without replacement has a finite-population correction of sqrt(1 - m/80),
    which the bootstrap does not apply, so its intervals are about 15% too wide at
    m = 20. Under-coverage measured here is therefore strong evidence; coverage at
    or above nominal proves much less.

TEST B - synthetic, where the truth is known exactly
    Generate data matching the corpus's measured structure - cluster sizes, ICC,
    the correlation between the draft and target signals, the acceptance rate -
    with a true paired difference of EXACTLY ZERO, then count how often the
    interval excludes zero. A calibrated procedure gives 5%.

    `[OURS]` Test B is the one that matters, because it is the only one that can
    speak about n = 80 itself: Test A can only ever ask about subsamples of the
    population it borrows. And n = 80 is where A5 lives.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

import numpy as np

from audit_signals import _spearman, observations, paired_cluster_bootstrap
from specaudit.corpus import verify_corpus


def measure_structure(x_draft, x_target, y, groups):
    """The generator's parameters, taken from the data rather than invented."""
    unique = np.unique(groups)
    sizes = np.array([int((groups == g).sum()) for g in unique])
    grand = x_draft.mean()
    between = sum(n * (x_draft[groups == g].mean() - grand) ** 2
                  for g, n in zip(unique, sizes))
    within = sum(((x_draft[groups == g] - x_draft[groups == g].mean()) ** 2).sum()
                 for g in unique)
    return {
        "n_prompts": len(unique),
        "sizes": sizes,
        "icc_signal": float(between / (between + within)),
        "signal_corr": float(_spearman(x_draft, x_target)),
        "accept_rate": float(y.mean()),
        "rho_draft": float(_spearman(x_draft, y)),
        "rho_target": float(_spearman(x_target, y)),
    }


def subsample_coverage(x_d, x_t, y, groups, m, trials, resamples, seed=0):
    """TEST A. Fraction of m-prompt intervals containing the full-sample truth."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    truth, _, _, _ = paired_cluster_bootstrap(
        (x_t, y, groups), (x_d, y, groups), _spearman, n=2, seed=0)
    covered, widths, points = 0, [], []
    for t in range(trials):
        pick = rng.choice(unique, size=m, replace=False)
        idx = np.concatenate([index[g] for g in pick])
        a = (x_t[idx], y[idx], groups[idx])
        b = (x_d[idx], y[idx], groups[idx])
        pt, lo, hi, _ = paired_cluster_bootstrap(a, b, _spearman, n=resamples, seed=t)
        covered += int(lo <= truth <= hi)
        widths.append(hi - lo)
        points.append(pt)
    return {"m": m, "truth": truth, "trials": trials,
            "coverage": covered / trials,
            "mean_width": float(np.mean(widths)),
            "point_sd": float(np.std(points, ddof=1))}


# Noise between the latent quality and the accept/reject outcome. Set so the
# generated rho_draft lands near the corpus's measured +0.47.
ACCEPT_NOISE = 0.9


def generate_null(structure, rng, sizes=None):
    """One dataset in which the two sides are EXACTLY equally predictive.

    Both signals are noisy views of one latent per-token quality `z` with equal
    noise, so the true paired difference is zero by construction. `[OURS]` The
    noise scale is solved for so the two signals correlate as strongly as the real
    ones do - that matters because the disputed quantity is a small contrast
    between highly correlated statistics, and a simulation with independent
    signals would be an easier problem than the real one.
    """
    sizes = structure["sizes"] if sizes is None else sizes
    icc = structure["icc_signal"]
    # corr(z + e1, z + e2) = 1 / (1 + var_e) for unit-variance z.
    var_e = max(1.0 / structure["signal_corr"] - 1.0, 1e-6)
    sd_e = np.sqrt(var_e)
    # The acceptance latent is `z + N(0, ACCEPT_NOISE)` with var(z) = 1, so its SD
    # is sqrt(1 + ACCEPT_NOISE**2), not 1. `[FACT]` Thresholding it at a STANDARD
    # normal quantile gave an accept rate of 0.717 where 0.789 was asked for - a
    # 7-point error that changes the correlation structure the study is supposed to
    # be calibrated to. Caught by `tests/test_interval_coverage.py`, which measures
    # what the generator produces rather than what it was handed.
    latent_sd = np.sqrt(1.0 + ACCEPT_NOISE ** 2)
    threshold = latent_sd * np.quantile(rng.standard_normal(200000),
                                        1 - structure["accept_rate"])
    xs_d, xs_t, ys, gs = [], [], [], []
    for p, size in enumerate(sizes):
        u = rng.normal(0, np.sqrt(icc))
        z = u + rng.normal(0, np.sqrt(1 - icc), size)
        xs_d.append(z + rng.normal(0, sd_e, size))
        xs_t.append(z + rng.normal(0, sd_e, size))
        # Acceptance depends on z alone, so both sides are equally informative.
        ys.append((z + rng.normal(0, ACCEPT_NOISE, size) > threshold).astype(float))
        gs.append(np.full(size, p))
    return (np.concatenate(xs_d), np.concatenate(xs_t),
            np.concatenate(ys), np.concatenate(gs))


def synthetic_null(structure, trials, resamples, seed=0, n_prompts=None):
    """TEST B. A world where the two sides are exactly equally predictive.

    Both signals are noisy views of ONE latent per-token quality `z`, with equal
    noise, so neither side can predict acceptance better than the other: the true
    paired difference is exactly zero by construction. The prompt effect `u`
    reproduces the measured ICC; the noise scale is set so the two signals
    correlate as strongly as the real ones do. `[OURS]` Getting that correlation
    right is the point - the disputed quantity is a small contrast between two
    highly correlated statistics, and a simulation with independent signals would
    be an easier problem than the real one.
    """
    rng = np.random.default_rng(seed)
    sizes = structure["sizes"]
    if n_prompts is not None:
        sizes = rng.choice(sizes, size=n_prompts, replace=True)
    icc = structure["icc_signal"]

    # Solve for the noise scale that reproduces the measured signal-signal
    # correlation. corr(z + e1, z + e2) = 1 / (1 + var_e) for unit-variance z.
    target_corr = structure["signal_corr"]
    var_e = max(1.0 / target_corr - 1.0, 1e-6)
    sd_e = np.sqrt(var_e)
    threshold = np.quantile(rng.normal(size=20000), 1 - structure["accept_rate"])

    excluded, points = 0, []
    for t in range(trials):
        x_d, x_t, y, g = generate_null(structure, rng, sizes)
        if len(np.unique(y)) < 2:
            continue
        pt, lo, hi, _ = paired_cluster_bootstrap(
            (x_t, y, g), (x_d, y, g), _spearman, n=resamples, seed=t)
        excluded += int(lo > 0 or hi < 0)
        points.append(pt)
    points = np.asarray(points, dtype=np.float64)
    return {"n_prompts": len(sizes), "trials": int(points.size),
            "false_positive_rate": excluded / max(points.size, 1),
            # The mean point estimate is the generator's OWN calibration check: the
            # true difference is zero by construction, so a drift here would mean
            # the study is measuring power rather than false positives.
            "mean_point": float(points.mean()) if points.size else float("nan"),
            "point_sd": float(np.std(points, ddof=1)) if points.size > 1 else float("nan"),
            "signal_corr_target": target_corr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--signal", default="confidence")
    ap.add_argument("--aggregation", default="per_token",
                    choices=("per_token", "step_mean", "step_extremal"))
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--resamples", type=int, default=800)
    ap.add_argument("--subsample-m", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df, _ = verify_corpus(Path(args.corpus))
    x_d, y, g = observations(df, "draft", args.signal, args.aggregation)
    x_t, _, _ = observations(df, "target", args.signal, args.aggregation)

    s = measure_structure(x_d, x_t, y, g)
    print("corpus %s  signal=%s  aggregation=%s" % (args.corpus, args.signal, args.aggregation))
    print("  %d observations over %d prompts, %d-%d each"
          % (len(x_d), s["n_prompts"], s["sizes"].min(), s["sizes"].max()))
    print("  ICC(signal) %.4f   corr(draft,target) %.4f   accept rate %.4f"
          % (s["icc_signal"], s["signal_corr"], s["accept_rate"]))
    print("  rho_draft %+.4f  rho_target %+.4f" % (s["rho_draft"], s["rho_target"]))

    print("\nTEST A - subsample coverage of the full-sample truth")
    print("  `[FACT]` biased IN FAVOUR of the procedure: no finite-population")
    print("  correction, so these intervals are ~15% too wide at m=20.")
    print("  %-6s %10s %10s %12s %10s" % ("m", "coverage", "truth", "mean width", "sd(point)"))
    a_rows = []
    for m in args.subsample_m:
        r = subsample_coverage(x_d, x_t, y, g, m, args.trials, args.resamples)
        a_rows.append(r)
        print("  %-6d %9.1f%% %+10.4f %12.4f %10.4f"
              % (m, 100 * r["coverage"], r["truth"], r["mean_width"], r["point_sd"]))

    print("\nTEST B - synthetic null, true paired difference EXACTLY zero")
    print("  A calibrated procedure excludes zero 5% of the time.")
    print("  %-12s %18s %12s" % ("n prompts", "false positives", "sd(point)"))
    b_rows = []
    for n in (20, len(np.unique(g))):
        r = synthetic_null(s, args.trials, args.resamples, n_prompts=n)
        b_rows.append(r)
        verdict = "" if r["false_positive_rate"] <= 0.08 else "   <-- TOO NARROW"
        print("  %-12d %17.1f%% %12.4f%s"
              % (n, 100 * r["false_positive_rate"], r["point_sd"], verdict))

    if args.out:
        payload = {"structure": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                 for k, v in s.items()},
                   "test_a": a_rows, "test_b": b_rows,
                   "corpus": args.corpus, "signal": args.signal,
                   "aggregation": args.aggregation}
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
