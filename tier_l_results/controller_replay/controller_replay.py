"""Legal draft-side controller policies, replayed offline against the k = 4 corpora.

`[OURS]` This is the analysis behind section 4 of
`docs/audits/oracle-k-gap-2026-09-09.md`. It is archived HERE, beside its output,
rather than in `scripts/`, because it carries no unit tests: promoting it to a
published instrument is owed work, and the repo's rule is that a number must be
reproducible, not that every script is finished. Run it from the repo root.

Two policy classes, both DRAFT-TIME-AVAILABLE and so legal for a controller:

  lag-1 map      k for this step is a fitted function of the PREVIOUS step's
                 acceptance count. Exhaustive search over all 4^5 assignments.

  early stop     keep drafting while the just-proposed token's own draft-side
                 signal passes a threshold; stop otherwise.

`[FACT]` Both are exactly replayable from a k = 4 corpus. The draft proposes
autoregressively, so stopping after j tokens yields precisely the prefix that was
recorded, and the accept decision at position j never depends on k. `[OURS]` What is
NOT exact is the trajectory: a different k changes the context every later step sees.
Same caveat as the oracle in `scripts/oracle_k.py`, and it is not removable offline.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from specaudit.corpus import verify_corpus          # noqa: E402
from oracle_k import oracle_gap                     # noqa: E402

CORPORA = ["corpora/gsm8k-n80-t07", "corpora/n80-t07"]
COSTS = (0.10, 0.20, 0.30)
SPLITS = 200


def improvement_factor(n, kp, c):
    """IF = sum(emitted) / sum(cost) - a ratio of sums over steps, never a mean of ratios."""
    kp = np.asarray(kp, dtype=float)
    return float((np.minimum(n, kp) + 1).sum() / (1.0 + c * kp).sum())


def best_fixed_if(n, cand, c):
    return max(improvement_factor(n, np.full(len(n), q, dtype=float), c) for q in cand)


def best_lag1_map(n, bucket, combos, c):
    """The best possible map from the previous step's n to this step's k, by exhaustion."""
    best, arg = -1.0, None
    for combo in combos:
        v = improvement_factor(n, combo[bucket], c)
        if v > best:
            best, arg = v, combo
    return best, arg


def kp_from_threshold(sig, k, tau, stop_when_below):
    """kp per step: draft on while every token proposed so far has passed the threshold.

    `run.sum(axis=1)` counts the leading run of passing tokens, and the step drafts one
    token beyond it - the token that FAILS is still proposed before the rule can see it.
    """
    ok = (sig >= tau) if stop_when_below else (sig <= tau)
    run = ok.cumprod(axis=1)
    return np.minimum(run.sum(axis=1) + 1, k).astype(float)


def main():
    out = {}
    for name in CORPORA:
        df, _ = verify_corpus(ROOT / name)
        k = int(df["k"].iloc[0])
        cand = list(range(1, k + 1))
        n_all = np.array([int(sum(v)) for v in df["accept_vector"]], dtype=float)
        pid_all = df["prompt_id"].to_numpy()
        sigs = {s: np.vstack([np.asarray(v, dtype=float) for v in df["draft_" + s]])
                for s in ("confidence", "margin", "entropy")}

        # The lag-1 arm drops each prompt's first step, which has no predecessor.
        srt = df.sort_values(["prompt_id", "step"])
        nt, npv, pidl = [], [], []
        for p, sub in srt.groupby("prompt_id"):
            v = np.array([int(sum(x)) for x in sub["accept_vector"]])
            nt.append(v[1:])
            npv.append(v[:-1])
            pidl.append(np.array([p] * (len(v) - 1)))
        n_lag = np.concatenate(nt).astype(float)
        bucket = np.concatenate(npv).astype(int)
        pid_lag = np.concatenate(pidl)
        combos = [np.array(x, dtype=float) for x in itertools.product(cand, repeat=k + 1)]

        cell = {"n_steps": len(n_all), "n_prompts": int(len(np.unique(pid_all))),
                "collected_k": k, "lag1_pairs": len(n_lag),
                "lag1_corr": float(np.corrcoef(n_lag, bucket)[0, 1]), "by_c": {}}
        print("==", name, cell["n_steps"], "steps, lag-1 corr %+.4f" % cell["lag1_corr"])

        for c in COSTS:
            gap, oracle_if, bk, bif = oracle_gap(n_all, cand, c)
            row = {"oracle_gap": gap, "best_fixed_k": int(bk), "best_fixed_if": bif,
                   "oracle_if": oracle_if, "policies": {}}
            print("  c=%.2f  best_fixed_k=%d IF=%.4f  oracle gap %+.2f%%"
                  % (c, bk, bif, 100 * gap))

            # --- lag-1 map, in-sample and held out on unseen prompts
            gap_l, _, _, bif_l = oracle_gap(n_lag, cand, c)
            ins, combo = best_lag1_map(n_lag, bucket, combos, c)
            rng = np.random.default_rng(0)
            prompts_l = np.unique(pid_lag)
            held = []
            for _ in range(SPLITS):
                sh = rng.permutation(prompts_l)
                m = np.isin(pid_lag, sh[:len(sh) // 2])
                _, cm = best_lag1_map(n_lag[m], bucket[m], combos, c)
                te = ~m
                held.append(improvement_factor(n_lag[te], cm[bucket[te]], c)
                            / best_fixed_if(n_lag[te], cand, c) - 1)
            row["policies"]["lag1_map"] = {
                "map": [int(x) for x in combo], "in_sample": ins / bif_l - 1,
                "share_of_ceiling": (ins / bif_l - 1) / gap_l,
                "held_out_mean": float(np.mean(held)), "held_out_sd": float(np.std(held)),
                "ceiling_on_lag1_subset": gap_l}
            print("     lag1_map  k(n_prev)=%s in-sample %+.2f%% (%.0f%%) | held-out %+.3f%%"
                  % ([int(x) for x in combo], 100 * (ins / bif_l - 1),
                     100 * (ins / bif_l - 1) / gap_l, 100 * float(np.mean(held))))

            # --- early-stop rule on each draft-side signal
            for s, stop_below in (("confidence", True), ("margin", True), ("entropy", False)):
                sig = sigs[s]
                grid = np.quantile(sig.ravel(), np.linspace(0.01, 0.99, 99))
                ins_v, tau = max((improvement_factor(n_all, kp_from_threshold(sig, k, t, stop_below), c), t)
                                 for t in grid)
                rng = np.random.default_rng(0)
                prompts = np.unique(pid_all)
                held = []
                for _ in range(SPLITS):
                    sh = rng.permutation(prompts)
                    m = np.isin(pid_all, sh[:len(sh) // 2])
                    _, tt = max((improvement_factor(n_all[m], kp_from_threshold(sig[m], k, t, stop_below), c), t)
                                for t in grid)
                    te = ~m
                    held.append(improvement_factor(n_all[te], kp_from_threshold(sig[te], k, tt, stop_below), c)
                                / best_fixed_if(n_all[te], cand, c) - 1)
                row["policies"]["early_stop_" + s] = {
                    "threshold": float(tau), "in_sample": ins_v / bif - 1,
                    "share_of_ceiling": (ins_v / bif - 1) / gap,
                    "held_out_mean": float(np.mean(held)), "held_out_sd": float(np.std(held))}
                print("     draft_%-10s in-sample %+.2f%% (%3.0f%% of ceiling) | held-out %+.3f%% (SD %.3f)"
                      % (s, 100 * (ins_v / bif - 1), 100 * (ins_v / bif - 1) / gap,
                         100 * float(np.mean(held)), 100 * float(np.std(held))))
            cell["by_c"]["%.2f" % c] = row
        out[name] = cell

    dest = Path(__file__).resolve().parent / "controller_replay.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote", dest)


if __name__ == "__main__":
    main()
