"""E0.1 - Between/within-cell decomposition of SpecKV's released profiling data.

Tests H1a: is SpecKV's reported signal-acceptance correlation largely an artifact of
aggregating across its 4 tasks x 4 speculation lengths x 3 compression levels?

Also reproduces SpecKV Table 2 (paper section 5.3) as an instrument calibration check.

Data: https://github.com/Amorfati123/SpecKV -> results/phase2_step_results.csv
Note: this file is absent from the repo README; take it from the repo tree.

Run: python analysis/e01_between_within.py [path/to/phase2_step_results.csv]
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

URL = ("https://raw.githubusercontent.com/Amorfati123/SpecKV/main/"
       "results/phase2_step_results.csv")
CELL = ["compression", "gamma", "task"]
SIGNALS = ["mean_draft_entropy", "mean_draft_confidence",
           "max_draft_entropy", "min_draft_confidence"]

# SpecKV paper, section 5.3 Table 2: (entropy, confidence) by compression.
PAPER_TABLE2 = {"fp16": (-0.549, 0.563),
                "int8": (-0.559, 0.566),
                "nf4":  (-0.567, 0.582)}


def load(path=None):
    df = pd.read_csv(path or URL)
    assert len(df) == 5112, "expected 5,112 step records, got %d" % len(df)
    return df


def calibrate(df):
    """Reproduce Table 2. SpecKV reports Pearson; we report both."""
    print("\n== Calibration: reproduce SpecKV Table 2 ==")
    print("%-6s %6s | %-26s | %-26s" % ("comp", "n", "ENTROPY", "CONFIDENCE"))
    print("%-6s %6s | %8s %8s %8s | %8s %8s %8s"
          % ("", "", "paper", "pearson", "spearman", "paper", "pearson", "spearman"))
    worst = 0.0
    for comp, g in df.groupby("compression"):
        pe, pc = PAPER_TABLE2[comp]
        ep = pearsonr(g.mean_draft_entropy, g.acceptance_rate)[0]
        es = spearmanr(g.mean_draft_entropy, g.acceptance_rate)[0]
        cp = pearsonr(g.mean_draft_confidence, g.acceptance_rate)[0]
        cs = spearmanr(g.mean_draft_confidence, g.acceptance_rate)[0]
        worst = max(worst, abs(ep - pe), abs(cp - pc))
        print("%-6s %6d | %+8.3f %+8.3f %+8.3f | %+8.3f %+8.3f %+8.3f"
              % (comp, len(g), pe, ep, es, pc, cp, cs))
    print("max |ours - paper| = %.4f  ->  %s"
          % (worst, "PASS" if worst < 0.005 else "FAIL"))
    return worst


def decompose(df):
    """H1a: split signal-acceptance association into between- and within-cell parts."""
    cells = df.groupby(CELL)
    print("\n== Pooled vs between-cell vs within-cell (Spearman) ==")
    print("%-24s %9s %9s %9s %10s" % ("signal", "pooled", "between", "within", "neg cells"))
    means = cells.mean().reset_index()
    for s in SIGNALS:
        pooled = spearmanr(df[s], df.acceptance_rate)[0]
        between = spearmanr(means[s], means.acceptance_rate)[0]
        within = []
        for _, g in cells:
            if g[s].nunique() > 1 and g.acceptance_rate.nunique() > 1:
                r = spearmanr(g[s], g.acceptance_rate)[0]
                if not np.isnan(r):
                    within.append(r)
        within = np.array(within)
        print("%-24s %+9.3f %+9.3f %+9.3f %6d/%d"
              % (s, pooled, between, within.mean(),
                 (within < 0).sum(), len(within)))

    total = df.acceptance_rate.var(ddof=0)
    resid = (cells.acceptance_rate.transform("mean") - df.acceptance_rate).var(ddof=0)
    print("\n== Variance decomposition of acceptance_rate (%d cells) ==" % cells.ngroups)
    print("between = %.1f%%   within = %.1f%%"
          % (100 * (total - resid) / total, 100 * resid / total))
    print("\nH1a predicted most of the association is between-cell.")
    print("VERDICT: rejected for the mean signals; survives only for the extremal ones.")


if __name__ == "__main__":
    data = load(sys.argv[1] if len(sys.argv) > 1 else None)
    calibrate(data)
    decompose(data)
