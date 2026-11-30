"""How much does a result move if you re-decode the SAME prompts? (trap #44)

    python scripts/decode_variance.py corpora/gsm8k-n80-t07 corpora/gsm8k-n80-decode1 \
        corpora/gsm8k-n80-nf4-d2 corpora/gsm8k-n80-nf4-d3 ... \
        --out tier_l_results/decode_variance.json

WHAT THIS MEASURES AND WHY NOTHING ELSE HERE CAN

Every interval this project reports is a cluster bootstrap over PROMPTS. It answers
"if I had drawn different prompts, how much would this move?". At T = 0 that is the
whole question: decoding is deterministic, so the corpus is a fixed function of the
prompt set.

`[OURS]` At T > 0 it is not. The corpus is a sample in a second sense - the sampled
tokens themselves are a draw - and the prompt bootstrap models none of it. Holding
the prompt set FIXED and varying only the decode seed isolates that second component
exactly: the statistic is then a deterministic function of the decode draw, so the
spread across seeds IS the decoding variance and nothing else.

The two are combined as `SE_total = sqrt(SE_prompt^2 + SD_decode^2)`, which assumes
independence. `--split-check` tests the shape that assumption relies on: if decode
noise is prompt-local it averages down with the number of prompts, so the SD measured
on random halves should be about sqrt(2) times the full-set SD. A ratio near 1.0 would
mean the draw shifts every prompt together and variance addition describes the wrong
structure.

WHAT IT REFUSES

- **T = 0 corpora.** Decoding is deterministic there; the quantity is not small, it
  is undefined, and reporting a 0.0 would read as a measurement.
- **corpora whose prompt sets differ.** Then the spread mixes prompt sampling back in
  and the isolation the whole design rests on is gone.
- **any recorded factor other than the decode seed differing** - see `FACTORS`.
- **repeated decode seeds.** Two copies of one draw are one draw, and counting them
  twice shrinks the SD toward zero, which is the direction that flatters the project.
- **fewer than four seeds.** An SD from three points has a 95% interval spanning
  roughly a factor of four; trap #44 exists precisely because two points looked like
  a measurement.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

import numpy as np
from scipy import stats as sps

from audit_signals import SIGNALS, evaluated_mask, observations, _spearman
from compare_corpora import FACTORS, alphas_by_prompt, _alpha_fn
from specaudit.corpus import verify_corpus

AUDIT = str(Path("scripts/audit_signals.py").resolve())


def decode_seed_of(path, df):
    """The decode seed a corpus was collected at, or `seed` for pre-flag corpora."""
    meta = json.loads((Path(path) / "collection.json").read_text(encoding="utf-8"))
    if "decode_seed" in meta:
        return int(meta["decode_seed"])
    # Corpora collected before --decode-seed existed used --seed for both roles.
    return int(df["seed"].iloc[0])


def run_audit(corpus, cache, resamples, reuse):
    """The published instrument, per corpus. Its JSON is the source of every value."""
    if reuse and Path(cache).exists():
        return json.loads(Path(cache).read_text(encoding="utf-8"))
    r = subprocess.run([sys.executable, AUDIT, str(corpus), "--out", str(cache),
                        "--resamples", str(resamples)],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("audit_signals failed on %s:\n%s" % (corpus, r.stdout + r.stderr))
    return json.loads(Path(cache).read_text(encoding="utf-8"))


# --- statistics recomputed on a PROMPT SUBSET, for the split check only -------------
# `[OURS]` These duplicate audit_signals' subsetting, not its estimators - `_spearman`,
# `observations` and `evaluated_mask` are imported from it. `check_agreement` asserts
# the duplication is faithful by requiring the whole-set value to match the published
# JSON to 1e-9, so a divergence is a failed run and not a quietly different number.

def _leak_observations(df, column):
    xs, ys, gs = [], [], []
    for _, row in df.iterrows():
        mask = evaluated_mask(row["accept_vector"], int(row["k"]))
        xs.extend(np.asarray(row[column], dtype=np.float64)[mask].tolist())
        ys.extend(np.asarray(row["accept_vector"], dtype=np.float64)[mask].tolist())
        gs.extend([row["prompt_id"]] * int(mask.sum()))
    return np.array(xs), np.array(ys), np.array(gs)


def build_index(df, best_signal):
    """Every observation the split check needs, grouped by prompt, computed ONCE.

    `[OURS]` The naive form recomputes `observations` per subset, which is 200 splits
    x 8 seeds x a full `iterrows` pass - hours. Indexing once and selecting rows makes
    the split check a matter of array slicing, and the statistic is unchanged because
    `_spearman` is still handed exactly the same values.
    """
    index = {"alpha": alphas_by_prompt(df), "cells": {}}
    for side in ("draft", "target"):
        for signal in SIGNALS:
            x, y, g = observations(df, side, signal, "per_token")
            index["cells"]["rho_%s_%s" % (side, signal)] = (x, y, _by_prompt(g))
    lx, ly, lg = _leak_observations(df, "p_target_over_draft")
    dx, dy, _ = observations(df, "draft", best_signal, "per_token")
    finite = np.isfinite(lx)
    index["leak"] = (lx[finite], ly[finite], _by_prompt(lg[finite]))
    index["draft_best"] = (dx[finite], dy[finite], _by_prompt(lg[finite]))
    return index


def _by_prompt(groups):
    return {p: np.flatnonzero(groups == p) for p in np.unique(groups)}


def _pick(cell, prompts):
    x, y, index = cell
    parts = [index[p] for p in prompts if p in index]
    if not parts:
        return np.array([]), np.array([])
    idx = np.concatenate(parts)
    return x[idx], y[idx]


def stats_from_index(index, prompts):
    """alpha, the six per-token rho, and A5, on a chosen subset of prompts."""
    table = index["alpha"]
    acc = sum(table[p][0] for p in prompts if p in table)
    ev = sum(table[p][1] for p in prompts if p in table)
    out = {"alpha": acc / ev if ev else np.nan}
    for name, cell in index["cells"].items():
        x, y = _pick(cell, prompts)
        out[name] = _spearman(x, y) if len(x) >= 3 else np.nan
    lx, ly = _pick(index["leak"], prompts)
    dx, dy = _pick(index["draft_best"], prompts)
    out["a5_raw"] = (abs(_spearman(lx, ly)) - abs(_spearman(dx, dy))
                     if len(lx) >= 3 else np.nan)
    return out


def subset_stats(df, best_signal, prompts):
    """Convenience wrapper - builds the index and takes one subset from it."""
    return stats_from_index(build_index(df, best_signal), prompts)


def check_agreement(df, best_signal, published, tol=1e-9):
    """The subset path on ALL prompts must reproduce the published numbers exactly."""
    whole = subset_stats(df, best_signal, list(df["prompt_id"].unique()))
    problems = []
    for row in published["rows"]:
        if row["aggregation"] == "per_token" and row["statistic"] == "spearman":
            key = "rho_%s_%s" % (row["side"], row["signal"])
            if abs(whole[key] - row["rho"]) > tol:
                problems.append("%s: %.12f vs published %.12f"
                                % (key, whole[key], row["rho"]))
    for row in published["paired"]:
        if row["comparison"] == "a5" and row["ratio"] == "raw":
            if abs(whole["a5_raw"] - row["diff"]) > tol:
                problems.append("a5_raw: %.12f vs published %.12f"
                                % (whole["a5_raw"], row["diff"]))
    return problems


# --- aggregation across seeds --------------------------------------------------------

def sd_interval(sd, n):
    """95% interval for an SD from n observations - chi-square, df = n - 1.

    `[OURS]` Printed beside every SD because the whole point of this run is that a
    spread estimated from a handful of draws is itself an estimate. At n = 8 the
    interval spans roughly 0.66x to 2.0x.
    """
    df = n - 1
    return (sd * np.sqrt(df / sps.chi2.ppf(0.975, df)),
            sd * np.sqrt(df / sps.chi2.ppf(0.025, df)))


def summarise(name, values, prompt_se):
    v = np.asarray(values, dtype=np.float64)
    sd = float(v.std(ddof=1))
    lo, hi = sd_interval(sd, len(v))
    ratio = sd / prompt_se if prompt_se else np.nan
    total = float(np.sqrt(prompt_se ** 2 + sd ** 2))
    mean = float(v.mean())
    return {"quantity": name, "n_seeds": len(v), "values": v.tolist(), "mean": mean,
            "sd_decode": sd, "sd_lo": float(lo), "sd_hi": float(hi),
            "se_prompt": float(prompt_se), "ratio": float(ratio),
            "inflation": float(np.sqrt(1 + ratio ** 2)) if prompt_se else None,
            "se_total": total,
            "ci_lo_total": mean - 1.96 * total, "ci_hi_total": mean + 1.96 * total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="+")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--cache-dir", default="tier_l_results/decode_seed_audits")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse a cached audit JSON for a corpus if one is present")
    ap.add_argument("--split-check", type=int, default=200,
                    help="random half-splits for the independence check; 0 to skip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if len(args.corpora) < 4:
        raise SystemExit("fewer than four decode seeds: an SD from %d points is not a "
                         "measurement (its own 95%% interval spans a factor of ~4). "
                         "Trap #44 exists because two points looked like one."
                         % len(args.corpora))

    frames, seeds = {}, {}
    for path in args.corpora:
        df, _ = verify_corpus(Path(path))
        frames[path] = df
        seeds[path] = decode_seed_of(path, df)

    first = args.corpora[0]
    base = frames[first]
    if float(base["temperature"].iloc[0]) == 0.0:
        raise SystemExit("temperature is 0: decoding is deterministic, so there is no "
                         "decode draw to vary. The quantity is undefined here, not zero.")
    base_prompts = set(base["prompt_id"])
    for path in args.corpora[1:]:
        df = frames[path]
        if set(df["prompt_id"]) != base_prompts:
            raise SystemExit("%s has a different prompt set from %s. Holding the prompts "
                             "FIXED is what isolates the decode draw; without it the "
                             "spread below mixes prompt sampling back in." % (path, first))
        differs = [f for f in FACTORS if f in df.columns and f in base.columns
                   and str(df[f].iloc[0]) != str(base[f].iloc[0])]
        if differs:
            raise SystemExit("%s differs from %s in %s. Only the decode seed may vary."
                             % (path, first, ", ".join(differs)))
    if len(set(seeds.values())) != len(seeds):
        raise SystemExit("repeated decode seeds %s: two copies of one draw are one draw, "
                         "and counting them twice shrinks the SD toward zero."
                         % sorted(seeds.values()))

    order = sorted(args.corpora, key=lambda p: seeds[p])
    print("%d corpora, %d prompts each, decode seeds %s, T = %.2f"
          % (len(order), len(base_prompts), [seeds[p] for p in order],
             float(base["temperature"].iloc[0])))

    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    audits, alphas = {}, {}
    for path in order:
        cache = Path(args.cache_dir) / ("d%d.json" % seeds[path])
        print("  auditing seed %d ..." % seeds[path], flush=True)
        audits[path] = run_audit(path, cache, args.resamples, args.reuse)
        table = alphas_by_prompt(frames[path])
        alphas[path] = _alpha_fn(table)(list(table))

    # --- collect the per-seed values and the prompt SEs the published instrument gave --
    def rows_of(path):
        return {("rho", r["side"], r["signal"]): r
                for r in audits[path]["rows"]
                if r["aggregation"] == "per_token" and r["statistic"] == "spearman"}

    def paired_of(path):
        out = {}
        for r in audits[path]["paired"]:
            if r["comparison"] == "a5":
                out[("a5", r["ratio"])] = r
            elif r["comparison"] == "side" and r["aggregation"] == "per_token" \
                    and r["statistic"] == "spearman":
                out[("side", r["signal"])] = r
            elif r["comparison"] == "aggregation":
                out[("agg", r["side"], r["signal"])] = r
        return out

    keys = sorted(rows_of(first)) + sorted(paired_of(first))
    series, se_prompt = {"alpha": [alphas[p] for p in order]}, {"alpha": 0.0}
    for key in keys:
        vals, ses = [], []
        for path in order:
            r = (rows_of(path) | paired_of(path))[key]
            vals.append(r.get("rho", r.get("diff")))
            ses.append((r["ci_hi"] - r["ci_lo"]) / 3.92)
        name = " ".join(str(k) for k in key)
        series[name] = vals
        se_prompt[name] = float(np.mean(ses))

    # alpha has no published bootstrap SE in the audit JSON; the decode SD stands alone.
    summary = [summarise(name, series[name], se_prompt[name]) for name in series]

    print("\nDECODE-DRAW SPREAD AT A FIXED PROMPT SET")
    print("  %-26s %8s %9s %9s %7s %7s" %
          ("", "mean", "SD_decode", "SE_prompt", "ratio", "infl."))
    for s in summary:
        print("  %-26s %+8.4f %9.4f %9.4f %7.2f %7.2f"
              % (s["quantity"], s["mean"], s["sd_decode"], s["se_prompt"],
                 s["ratio"], s["inflation"] or float("nan"))
              if s["se_prompt"] else
              "  %-26s %+8.4f %9.4f %9s %7s %7s"
              % (s["quantity"], s["mean"], s["sd_decode"], "-", "-", "-"))

    print("\nSIGN STABILITY ACROSS SEEDS (does any single draw flip a conclusion?)")
    for s in summary:
        signs = {np.sign(v) for v in s["values"] if v == v}
        flag = "STABLE" if len(signs) == 1 else "*** FLIPS ***"
        print("  %-26s %-14s min %+8.4f  max %+8.4f"
              % (s["quantity"], flag, min(s["values"]), max(s["values"])))

    # --- trap #45's base-rate scaling, applied to the decode draw -------------------
    # `[OURS]` `sqrt(p(1-p))` explains movement caused by alpha MOVING between cells.
    # A decode draw moves alpha too, so the question is whether the same correction
    # applies at this much finer scale, or whether decode noise is a genuinely
    # separate component that normalising cannot touch. Reported either way: if
    # normalising helps here, trap #45 is broader than the compression audit claimed;
    # if it does not, that audit's scope was right.
    normalisation = None
    if "a5 raw" in series:
        av = np.asarray(series["alpha"], dtype=np.float64)
        a5 = np.asarray(series["a5 raw"], dtype=np.float64)
        scale = np.sqrt(av * (1 - av))
        norm = a5 / scale
        rel_raw = float(a5.std(ddof=1) / a5.mean())
        rel_norm = float(norm.std(ddof=1) / norm.mean())
        corr = float(np.corrcoef(av, a5)[0, 1])
        normalisation = {"rel_spread_raw": rel_raw, "rel_spread_normalised": rel_norm,
                         "reduction": 1 - rel_norm / rel_raw,
                         "corr_alpha_a5": corr,
                         "alpha_range": [float(av.min()), float(av.max())],
                         "scale_range": [float(scale.min()), float(scale.max())]}
        print("\nBASE-RATE NORMALISATION ACROSS DECODE SEEDS (trap #45 at a finer scale)")
        print("  alpha ranges %.4f - %.4f, so sqrt(p(1-p)) ranges %.4f - %.4f"
              % (av.min(), av.max(), scale.min(), scale.max()))
        print("  relative spread of A5      raw %.2f%%   normalised %.2f%%   "
              "reduction %.0f%%"
              % (100 * rel_raw, 100 * rel_norm, 100 * (1 - rel_norm / rel_raw)))
        print("  corr(alpha, A5) across the %d draws: %+.3f" % (len(av), corr))

    split = None
    if args.split_check:
        best = paired_of(first)[("a5", "raw")]["vs"]
        problems = check_agreement(base, best, audits[first])
        if problems:
            raise SystemExit("the subset path disagrees with the published audit on the "
                             "WHOLE prompt set, so the split check would be measuring a "
                             "different statistic:\n  " + "\n  ".join(problems))
        rng = np.random.default_rng(args.seed)
        prompts = sorted(base_prompts)
        indexes = [build_index(frames[p], best) for p in order]
        keys = ["alpha", "a5_raw"] + ["rho_%s_%s" % (s_, g)
                                      for s_ in ("draft", "target") for g in SIGNALS]
        half_sd = {k: [] for k in keys}
        for _ in range(args.split_check):
            pick = rng.permutation(prompts)[:len(prompts) // 2]
            per_seed = [stats_from_index(ix, pick) for ix in indexes]
            for key in keys:
                half_sd[key].append(np.std([d[key] for d in per_seed], ddof=1))
        full_stats = [stats_from_index(ix, prompts) for ix in indexes]
        split = {}
        print("\nSPLIT CHECK: decode SD on random halves vs on all %d prompts"
              % len(prompts))
        print("  `[OURS]` sqrt(2) = 1.414 if the decode noise is prompt-local and "
              "averages down; 1.00 would mean the draw shifts every prompt together.")
        for key in keys:
            full = float(np.std([d[key] for d in full_stats], ddof=1))
            ratio = float(np.mean(half_sd[key])) / full if full else float("nan")
            split[key] = {"sd_half_mean": float(np.mean(half_sd[key])),
                          "sd_full": full, "ratio": ratio}
            print("  %-22s half %9.5f   full %9.5f   ratio %5.2f"
                  % (key, np.mean(half_sd[key]), full, ratio))

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"corpora": order, "decode_seeds": [seeds[p] for p in order],
             "n_prompts": len(base_prompts), "summary": summary,
             "split_check": split, "normalisation": normalisation},
            indent=2), encoding="utf-8")
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
