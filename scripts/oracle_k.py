"""G3 gate: the oracle-k gap, offline, on an already-collected trace corpus.

    python scripts/oracle_k.py corpora/pilot-tier-l --out tier_l_results/oracle_k.json

WHAT THIS MEASURES AND WHY IT DECIDES THE NEXT MILESTONE

A corpus is collected at one fixed speculation length k (k=4 in practice): every
step proposes k draft tokens and the target verifies them, recording `accept_vector`
- a prefix of ones of length k, `n = sum(accept_vector)` of which were accepted
before the first rejection.

`[OURS]` A per-step draft-length CONTROLLER would pick a candidate `kp` (1<=kp<=k)
before drafting, trading proposal cost against expected acceptance. Before building
one, the question this instrument answers is an upper bound: replayed against the
already-collected steps, how much could an ORACLE that knows the true outcome of
every candidate kp - something no real controller can know in advance - win over the
single best constant kp? If that gap is small, no controller, however good, can do
much better than picking one fixed k and leaving it alone, and the controller is not
worth building. This is the G3 gate.

WITHIN-STEP REPLAY, EXACT, VS. TRAJECTORY, NOT SIMULATED

`[OURS]` Replay at a candidate kp <= k, within one step:
    accepted tokens = min(n, kp)
    tokens emitted  = min(n, kp) + 1          (the target's bonus token always lands)
    cost            = 1 + c*kp                (target-forward-pass units; c = draft/target
                                                cost ratio)
This truncation is EXACT, not approximate: the accept decision at position j depends
only on the prefix up to j (whatever the target and draft distributions were there),
never on k itself. Truncating a k=4 step's accept_vector to its first kp entries
tells you exactly what would have been accepted had only kp tokens been proposed.

What is NOT exact is the TRAJECTORY. A different kp changes how many tokens are
emitted this step, which changes the context every LATER step sees - a later step's
own draft and target distributions, and so its own accept_vector, would have been
different. This instrument replays each step in isolation and never claims otherwise:
see the LIMITS section printed at the end, always.

STATISTICS - ALL RATIOS OF SUMS, NEVER MEANS OF RATIOS

Same discipline as `compare_corpora.alphas_by_prompt`: a 3-step prompt does not get
the same vote as a 200-step prompt.
    E_L(kp)        = sum over steps of (min(n,kp)+1)                    / n_steps
    IF(kp, c)      = sum over steps of (min(n,kp)+1)                    / sum over steps of (1+c*kp)
    best_fixed_k(c) = argmax over kp of IF(kp, c)
    per-step oracle: independently, per step, the kp maximising
                     (min(n,kp)+1) / (1+c*kp); oracle_IF(c) = sum(chosen emitted) / sum(chosen cost)
    oracle_gap(c)  = oracle_IF(c) / best_fixed_IF(c) - 1

`c` is a swept PARAMETER (default 0.05 .. 0.50), never read from the corpus. The
corpus's `seconds` field is collection wall-clock on a laptop GPU, not a benchmark,
and this instrument never touches it.

UNCERTAINTY

A cluster bootstrap over `prompt_id`, never over steps (steps within a prompt share a
context and are not independent draws). Both arms - the oracle and best-fixed-k,
including its argmax - are recomputed on the SAME resample of prompts, so the
comparison is paired.

WHAT IT REFUSES

- k not constant across rows: the replay ceiling is undefined.
- collected k < 2: nothing to choose between.
- a requested `--max-k` above the collected k: cannot extrapolate above the ceiling
  that was paid for.
- an accept_vector that is not a prefix of ones: the truncation identity above does
  not hold.
- c <= 0: c is a ratio of forward-pass times.
- fewer than 2 distinct prompt_id values: a cluster bootstrap over prompts needs
  clusters.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np

from specaudit.corpus import verify_corpus

# `[OURS]` Default sweep: covers a c range from "draft nearly free" (0.05) to "draft
# half the cost of a target pass" (0.50). `--c` appends extra values on top of this.
DEFAULT_C = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


# --- refusals -------------------------------------------------------------------

def check_constant_k(df):
    """The collected speculation length, or a refusal naming the values it varies over."""
    ks = sorted(int(v) for v in df["k"].unique())
    if len(ks) != 1:
        raise SystemExit(
            "k is not constant across rows: %s. The replay ceiling is undefined when "
            "the collected speculation length changes mid-corpus." % ks)
    return ks[0]


def check_min_k(k):
    if k < 2:
        raise SystemExit(
            "collected k=%d is below 2: there is nothing to choose between when the "
            "corpus never proposed more than one draft token." % k)


def check_max_k(max_k, k):
    if max_k > k:
        raise SystemExit(
            "--max-k=%d exceeds the collected k=%d: you cannot extrapolate a candidate "
            "length above the ceiling that was paid for." % (max_k, k))
    if max_k < 1:
        raise SystemExit("--max-k=%d must be at least 1." % max_k)


def check_accept_prefix(df):
    """Every accept_vector must be a prefix of ones - the truncation identity's premise.

    `[OURS]` `specaudit.corpus.write_corpus`/`verify_corpus` already enforce this at
    the schema level (ADR-0002), so a corpus that reaches this point through a real
    file on disk cannot violate it. This check exists anyway because the reason this
    instrument cares is its own: replay at kp < k is only exact because acceptance
    stops at the first rejection, never resuming past it.
    """
    for i, row in df.iterrows():
        acc = list(row["accept_vector"])
        if acc != sorted(acc, reverse=True):
            raise SystemExit(
                "row %s: accept_vector %s is not a prefix of ones: the truncation "
                "identity (replay at kp<=k is exact only because the accept decision "
                "at position j depends solely on the evaluated prefix up to j) does "
                "not hold." % (i, acc))


def check_min_prompts(df):
    n = df["prompt_id"].nunique()
    if n < 2:
        raise SystemExit(
            "only %d distinct prompt_id value(s): a cluster bootstrap over prompts "
            "needs at least 2 clusters to resample." % n)


def check_c_positive(c_values):
    bad = [c for c in c_values if c <= 0]
    if bad:
        raise SystemExit(
            "c must be > 0 (c is a ratio of forward-pass times, draft cost / target "
            "cost): got %s" % sorted(bad))


# --- the replay statistics --------------------------------------------------------

def emitted_tokens(ns, kp):
    """Tokens emitted at candidate kp: accepted-up-to-kp, plus the target's bonus token."""
    return np.minimum(ns, kp) + 1


def step_cost(kp, c):
    """Target-forward-pass-unit cost of proposing kp draft tokens."""
    return 1.0 + c * kp


def e_l_table(ns, candidates):
    """E_L(kp) = mean emitted tokens per step, at each candidate kp."""
    ns = np.asarray(ns, dtype=np.float64)
    n_steps = len(ns)
    return {kp: float(np.sum(emitted_tokens(ns, kp))) / n_steps for kp in candidates}


def if_table(ns, candidates, c):
    """IF(kp, c) = sum(emitted) / sum(cost), a ratio of sums over steps, at fixed kp."""
    ns = np.asarray(ns, dtype=np.float64)
    n_steps = len(ns)
    return {kp: float(np.sum(emitted_tokens(ns, kp))) / (n_steps * step_cost(kp, c))
            for kp in candidates}


def best_fixed(ns, candidates, c):
    """The constant kp maximising IF(kp, c), and its IF. Ties favour the smaller kp."""
    table = if_table(ns, candidates, c)
    best_kp = max(candidates, key=lambda kp: table[kp])
    return best_kp, table[best_kp]


def oracle_if_and_choices(ns, candidates, c):
    """Per-step oracle: independently pick the kp maximising emitted/cost each step.

    `oracle_IF = sum(chosen emitted) / sum(chosen cost)` - a ratio of sums over
    steps, never a mean of per-step ratios. Ties favour the smaller (cheaper) kp,
    since candidates are walked in increasing order and only a STRICT improvement in
    ratio replaces the current choice.
    """
    ns = np.asarray(ns, dtype=np.float64)
    best_ratio = np.full(ns.shape, -np.inf)
    chosen_emitted = np.zeros(ns.shape)
    chosen_cost = np.zeros(ns.shape)
    chosen_kp = np.zeros(ns.shape, dtype=int)
    for kp in candidates:
        emitted = emitted_tokens(ns, kp)
        cost = step_cost(kp, c)
        ratio = emitted / cost
        better = ratio > best_ratio
        best_ratio = np.where(better, ratio, best_ratio)
        chosen_emitted = np.where(better, emitted, chosen_emitted)
        chosen_cost = np.where(better, cost, chosen_cost)
        chosen_kp = np.where(better, kp, chosen_kp)
    oracle_if = float(chosen_emitted.sum()) / float(chosen_cost.sum())
    return oracle_if, chosen_kp


def oracle_gap(ns, candidates, c):
    """oracle_IF(c) / best_fixed_IF(c) - 1, plus the two IFs and the winning fixed kp.

    Both arms come from the SAME step set passed in, so a caller resampling steps
    (or, correctly, prompts) gets a paired comparison for free.
    """
    best_kp, best_if = best_fixed(ns, candidates, c)
    oracle_if, _ = oracle_if_and_choices(ns, candidates, c)
    gap = oracle_if / best_if - 1.0
    return gap, oracle_if, best_kp, best_if


def cluster_bootstrap_gap(ns, prompt_ids, candidates, c, n_resamples=4000, seed=0):
    """CI for oracle_gap(c) via a cluster bootstrap over prompt_id, never over steps.

    Every resample draws whole prompts with replacement (all of a prompt's steps
    travel together) and recomputes BOTH arms - including best_fixed_k's own argmax -
    on that resample, so the argmax is treated as part of the statistic rather than
    fixed from the full-data point estimate.
    """
    ns = np.asarray(ns)
    prompt_ids = np.asarray(prompt_ids)
    unique = np.unique(prompt_ids)
    index = {p: np.flatnonzero(prompt_ids == p) for p in unique}
    point_gap, _, _, _ = oracle_gap(ns, candidates, c)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        pick = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[p] for p in pick])
        g, _, _, _ = oracle_gap(ns[idx], candidates, c)
        if np.isfinite(g):
            draws.append(g)
    if not draws:
        return point_gap, float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p_gt0 = float(np.mean(np.array(draws) > 0))
    return point_gap, float(lo), float(hi), p_gt0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus")
    ap.add_argument("--c", type=float, nargs="*", default=[],
                    help="extra c values appended to the default sweep %s" % DEFAULT_C)
    ap.add_argument("--max-k", type=int, default=None,
                    help="highest candidate kp to consider (default: the collected k)")
    ap.add_argument("--resamples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df, manifest = verify_corpus(Path(args.corpus))

    k = check_constant_k(df)
    check_min_k(k)
    max_k = args.max_k if args.max_k is not None else k
    check_max_k(max_k, k)
    check_accept_prefix(df)
    check_min_prompts(df)

    c_values = sorted(set(DEFAULT_C) | set(args.c))
    check_c_positive(c_values)

    candidates = list(range(1, max_k + 1))
    ns = df["accept_vector"].apply(lambda v: int(sum(v))).to_numpy()
    prompt_ids = df["prompt_id"].to_numpy()
    n_steps = len(ns)
    n_prompts = int(df["prompt_id"].nunique())

    print("CEILING")
    print("  corpus %s" % args.corpus)
    print("  collected k=%d, candidate kp in 1..%d, n_steps=%d, n_prompts=%d"
          % (k, max_k, n_steps, n_prompts))

    e_l = e_l_table(ns, candidates)
    print("\nE[L] BY k")
    for kp in candidates:
        print("  kp=%d  E[L]=%.6f" % (kp, e_l[kp]))

    print("\nIF BY k AND c")
    if_rows, best_rows = [], []
    best_by_c = {}
    for c in c_values:
        table = if_table(ns, candidates, c)
        for kp in candidates:
            if_rows.append({"c": c, "kp": kp, "IF": table[kp]})
        best_kp, best_if = best_fixed(ns, candidates, c)
        best_by_c[c] = (best_kp, best_if)
        best_rows.append({"c": c, "kp": best_kp, "IF": best_if})
        print("  c=%.2f  " % c
              + "  ".join("kp=%d:%.4f" % (kp, table[kp]) for kp in candidates)
              + "   best_fixed_k=%d (IF=%.4f)" % (best_kp, best_if))

    print("\nORACLE GAP")
    print("  %-6s %10s %10s %10s %10s %20s %8s"
          % ("c", "best_k", "best_IF", "oracle_IF", "gap", "95% CI (prompts)", "P(>0)"))
    oracle_if_rows, gap_rows = [], []
    for c in c_values:
        best_kp, best_if = best_by_c[c]
        oracle_if, _ = oracle_if_and_choices(ns, candidates, c)
        point, lo, hi, p_gt0 = cluster_bootstrap_gap(
            ns, prompt_ids, candidates, c, n_resamples=args.resamples, seed=args.seed)
        oracle_if_rows.append({"c": c, "IF": oracle_if})
        gap_rows.append({"c": c, "gap": point, "ci_lo": lo, "ci_hi": hi,
                         "p_gt_0": p_gt0})
        print("  %-6.2f %10d %10.4f %10.4f %+10.4f   [%+7.4f, %+7.4f] %7.1f%%"
              % (c, best_kp, best_if, oracle_if, point, lo, hi, 100 * p_gt0))

    print("\nLIMITS")
    print("  [OURS] Truncating a k=%d step's accept_vector to a candidate kp<=%d is "
          "EXACT within that step: the accept decision at position j depends only on "
          "the prefix up to j, never on k." % (k, k))
    print("  [OURS] This is a WITHIN-STEP REPLAY, NOT A SIMULATION. A different kp "
          "changes how many tokens are emitted, which changes the context every "
          "LATER step would have seen - its own draft/target distributions and its "
          "own accept_vector. That trajectory effect is not modelled here.")
    print("  [OURS] The corpus's `seconds` field is collection wall-clock on a "
          "laptop GPU, not a benchmark, and is not read anywhere in this instrument. "
          "`c` is always a swept parameter, never derived from the corpus.")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "corpus": str(args.corpus),
            "collected_k": k,
            "max_k": max_k,
            "n_steps": int(n_steps),
            "n_prompts": n_prompts,
            "c_sweep": c_values,
            "E_L": [{"kp": kp, "E_L": e_l[kp]} for kp in candidates],
            "IF": if_rows,
            "best_fixed_k": best_rows,
            "oracle_IF": oracle_if_rows,
            "oracle_gap": gap_rows,
            "resamples": args.resamples,
            "seed": args.seed,
        }, indent=2), encoding="utf-8")
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
