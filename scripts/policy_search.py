"""Which draft-length policy beats best-fixed-k? Exact T = 0 replay, held-out prompts.

Input: a per-position corpus (`scripts/position_corpus.py`) and a measured step-cost
table (`scripts/measure_step_ms.py`). Every policy is replayed with
`specaudit.policy_sim.simulate`; speed is tokens / predicted milliseconds.

`[OURS]` Rules carried over from the audits:
- the comparator is BEST-fixed-k, re-chosen on the same training prompts as each policy's
  own parameters (trap #47), and also best-fixed-k chosen IN HINDSIGHT on the test
  prompts - the strongest fixed baseline there is;
- parameters are fitted on half the prompts and scored on the other half, over many
  random splits, stratified by workload;
- the interval is a paired cluster bootstrap over test prompts.

    python scripts/policy_search.py --positions tier_l_results/policy_search/positions.npz \
        --cost tier_l_results/policy_search/step_ms.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from specaudit.controller import ConfidenceStop, FixedK   # noqa: E402
from specaudit.policy_sim import simulate, simulate_hybrid, step_cost  # noqa: E402


# ---------------------------------------------------------------- literature policies
class SVIPStop:
    """SVIP (Zhang et al., EMNLP 2025): stop once sqrt(entropy) > h."""

    def __init__(self, h, k_max):
        self.h, self.k_max = float(h), int(k_max)

    def should_continue(self, view):
        return view.n_proposed < self.k_max and math.sqrt(max(view.entropy, 0.0)) <= self.h


class AdaEDLStop:
    """AdaEDL (Agrawal et al., 2024): stop once 1 - sqrt(gamma * H) < lambda, with lambda
    adapted from an EMA of the acceptance rate (paper defaults)."""

    def __init__(self, k_max, lam0=0.5, gamma=0.2, alpha=0.9, b1=0.5, b2=0.9, eps=0.01):
        self.k_max, self.lam, self.gamma = int(k_max), float(lam0), gamma
        self.alpha, self.b1, self.b2, self.eps, self.ar = alpha, b1, b2, eps, alpha

    def should_continue(self, view):
        if view.n_proposed >= self.k_max:
            return False
        return 1.0 - math.sqrt(self.gamma * max(view.entropy, 0.0)) >= self.lam

    def observe(self, k, accepted):
        self.ar = self.b1 * self.ar + (1 - self.b1) * (accepted / k)
        if self.ar < self.alpha:
            new = self.lam + self.eps
        elif accepted != self.k_max:
            new = self.lam - self.eps
        else:
            new = self.lam
        self.lam = self.b2 * self.lam + (1 - self.b2) * new


# ---------------------------------------------------------------- our candidates
class CumulativeStop:
    """Stop once the product of draft confidences in this window falls below theta: the
    window's chance of being accepted IN FULL, if confidence were calibrated."""

    def __init__(self, theta, k_max, signal="confidence"):
        self.theta, self.k_max, self.prod = float(theta), int(k_max), 1.0

    def should_continue(self, view):
        if view.index == 0:
            self.prod = 1.0
        self.prod *= view.confidence
        return view.n_proposed < self.k_max and self.prod >= self.theta


class Calibrator:
    """P(draft token accepted | draft signals), a 3-feature logistic fit by Newton steps."""

    def __init__(self, w=None):
        self.w, self._memo = w, {}

    @staticmethod
    def features(conf, ent, mar):
        conf = np.clip(np.asarray(conf, float), 1e-6, 1 - 1e-6)
        return np.stack([np.ones_like(conf), np.log(conf / (1 - conf)),
                         np.log1p(np.asarray(ent, float)), np.asarray(mar, float)], -1)

    def fit(self, conf, ent, mar, y, l2=1e-3, iters=30):
        X, y = self.features(conf, ent, mar), np.asarray(y, float)
        w = np.zeros(X.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-X @ w))
            g = X.T @ (p - y) + l2 * w
            H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
            w -= np.linalg.solve(H, g)
        self.w, self._memo = w, {}
        return self

    def prob(self, conf, ent, mar):
        # Memoized: the search asks about the same corpus position once per policy
        # setting. The answer is computed by the same code the first time, so it is
        # bit-identical; `fit` clears the memo when it changes `w`.
        key = (conf, ent, mar)
        memo = self._memo
        a = memo.get(key)
        if a is None:
            x = self.features([conf], [ent], [mar])[0]
            a = float(1 / (1 + math.exp(-x @ self.w)))
            if not any(v != v for v in key):   # a NaN key never matches itself again,
                memo[key] = a                  # so storing it would only grow the memo
        return a


class CostAwareStop:
    """Ours. Keep drafting while the EXPECTED value of one more draft token beats its cost.

    One more token is worth +1 emitted token only if every token so far in the window
    AND it are accepted: P_next ~= P_window * a_next, with a from a calibrated model.
    Its price is the draft time plus the extra verification time, in units of what one
    emitted token is worth at the current rate (Dinkelbach: lambda = ms per token).
    So: continue iff P_window * a_next * ms_per_token >= draft_ms + dverify_ms(k).
    `[OURS]` The threshold is not tuned - it is the machine's measured costs and the
    running speed - and `slack` is the only knob, default 1.
    """

    def __init__(self, cal, table, k_max, ms_per_token, slack=1.0):
        self.cal, self.table, self.k_max = cal, table, int(k_max)
        self.ms_tok, self.slack, self.prod = float(ms_per_token), float(slack), 1.0

    def should_continue(self, view):
        if view.index == 0:
            self.prod = 1.0
        a = self.cal.prob(view.confidence, view.entropy, view.margin)
        self.prod *= a
        k = view.n_proposed
        if k >= self.k_max:
            return False
        t = self.table["target_ms"]
        price = self.table["draft_ms"] + (t[k + 1] - t[k])
        # Next token's acceptance is unknown until drafted; this token's is the best
        # draft-side forecast of it (signals are autocorrelated).
        return self.prod * a * self.ms_tok * self.slack >= price


# ---------------------------------------------------------------- scoring
class Hybrid:
    """Marker: try a prompt-lookup copy first, then `make()` (None = plain target step)."""

    def __init__(self, make, ngram_k=8):
        self.make, self.ngram_k = make, ngram_k

    def __call__(self):
        return self


def _cost(s, table):
    """One step's ms. A copy step makes no draft call; a plain step is one AR pass.

    `[OURS]` After copy steps the draft model's cache lags; the engine catches it up in
    the next draft call by feeding the missing tokens in one wider pass. On this GPU a
    draft pass is latency-bound, so that wider pass costs about the same as a 1-token
    one, and it is charged as nothing extra here - an approximation the live benchmark
    (scripts/fast_bench.py) checks.
    """
    if s.k == 0:
        return table["ar_ms"]
    return step_cost(s.k, table=table, draft_calls=0 if s.source == "copy" else None)


def score(make, data, idx, table, cache=None):
    """(total tokens, total ms) for a fresh policy per prompt over prompts `idx`.

    `cache`, if given, maps prompt index -> (tokens, ms) for THIS policy on THIS data and
    is filled as prompts are replayed. A policy with no fitted parameters replays a prompt
    the same way in every split, so the search keeps one cache per such policy. Totals are
    still summed in `idx` order, so they are bit-identical to an uncached call.
    """
    tok = ms = 0.0
    per = []
    for i in idx:
        if cache is not None and i in cache:
            e, m = cache[i]
            per.append((e, m))
            tok += e; ms += m
            continue
        pol = make()
        budget = data.get("max_new_tokens")
        if isinstance(pol, Hybrid):
            inner = pol.make() if pol.make is not None else None
            plans = data.get("lookup_plans")
            steps = simulate_hybrid(inner, data["match"][i], data["confidence"][i],
                                    data["entropy"][i], data["margin"][i],
                                    prompt=data["prompt_ids"][i], tokens=data["tokens"][i],
                                    ngram_k=pol.ngram_k,
                                    max_new_tokens=budget,
                                    lookup_plan=plans[i] if plans is not None else None)
        else:
            steps = simulate(pol, data["match"][i], data["confidence"][i],
                             data["entropy"][i], data["margin"][i], max_new_tokens=budget)
        e = sum(s.emitted for s in steps)
        m = sum(_cost(s, table) for s in steps)
        if cache is not None:
            cache[i] = (e, m)
        per.append((e, m))
        tok += e; ms += m
    return tok, ms, per


def speed(tok, ms):
    return 1000.0 * tok / ms


def load(path, *, prepare_lookup=False):
    z = np.load(path, allow_pickle=True)
    data = {k: z[k] for k in z.files}
    if "max_new_tokens" in data:
        data["max_new_tokens"] = int(data["max_new_tokens"])
    if "prompt_ids" not in data:
        data["prompt_ids"] = prompt_ids(data)
    if len(data["prompt_ids"]) != len(data["tokens"]):
        raise ValueError("missing prompt IDs for replay")
    if prepare_lookup:
        from specaudit import _native
        data["lookup_plans"] = [_native.lookup_plan(prompt, tokens)
                                for prompt, tokens in zip(data["prompt_ids"], data["tokens"])]
    return data


def prompt_ids(data):
    """Re-encode each prompt exactly as position_corpus.py did (same draw, same template)."""
    from transformers import AutoTokenizer
    sys.path.insert(0, str(ROOT / "scripts"))
    from app.demo_core import encode
    from collect_traces import PAIRS
    from specaudit import workloads
    tok = AutoTokenizer.from_pretrained(PAIRS[str(data["pair"])][1])
    texts = {}
    for w in np.unique(data["workload"]):
        if w == "unseen":
            from unseen_questions import QUESTIONS
            texts.update({"unseen:%d" % i: q for i, (_, q) in enumerate(QUESTIONS)})
            continue
        count = int((data["workload"] == w).sum())
        for p in workloads.load(str(w), count, seed=int(data.get("seed", 0))):
            texts["%s:%d" % (w, p["index"])] = p["text"]
    out = []
    for pid, plen in zip(data["prompt_id"], data["prompt_len"]):
        ids = encode(tok, texts[str(pid)])[0].tolist()
        if len(ids) != int(plen):
            raise RuntimeError("prompt %s re-encoded to %d tokens, corpus says %d"
                               % (pid, len(ids), plen))
        out.append(ids)
    return np.array(out, dtype=object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--cost", required=True)
    ap.add_argument("--k-max", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-cache", action="store_true",
                    help="replay every policy in every split (slow; for checking the cache)")
    ap.add_argument("--holdout", default=None,
                    help="a second corpus (e.g. the unseen questions): every family is "
                         "tuned on ALL of --positions and scored once on this")
    args = ap.parse_args()

    if args.splits < 1:
        ap.error("--splits must be positive")
    from specaudit import _native
    data = load(args.positions, prepare_lookup=not args.no_cache)
    print("lookup: %s, split seed: %d" % (
        "uncached Python" if args.no_cache else _native.backend(), args.split_seed))
    raw = json.loads(Path(args.cost).read_text())
    draft_ms = raw["draft_ms"] if "draft_ms" in raw else raw["drafts"]["pair"]["draft_ms"]
    table = {"draft_ms": draft_ms, "ar_ms": raw["target_ar_ms"],
             "target_ms": {int(k): v for k, v in raw["target_ms"].items()}}
    ks = sorted(table["target_ms"])
    kmaxes = [k for k in args.k_max if k + 1 in table["target_ms"] or k == ks[-1]]
    n = len(data["match"])
    ar_ms = raw["target_ar_ms"]
    workloads = data["workload"]
    print("%d prompts, %d positions; draft %.2f ms, target AR %.2f ms, c = %.3f"
          % (n, sum(len(m) for m in data["match"]), table["draft_ms"], ar_ms,
             table["draft_ms"] / ar_ms))

    def ar_speed(idx):
        tok = sum(len(data["match"][i]) for i in idx)
        return speed(tok, tok * ar_ms)

    def fixed_fam():
        return {"fixed k=%d" % k: (lambda k=k: FixedK(k)) for k in ks if k <= max(kmaxes)}

    def families(train):
        """Candidate policies, each a dict label -> factory; parameters fitted on train."""
        conf = np.concatenate([data["confidence"][i] for i in train])
        ent = np.concatenate([data["entropy"][i] for i in train])
        mar = np.concatenate([data["margin"][i] for i in train])
        y = np.concatenate([data["match"][i] for i in train])
        cal = Calibrator().fit(conf, ent, mar, y)
        fam = {name: {} for name in FAMILIES}
        for nk in (4, 8, 12):
            if nk in table["target_ms"]:
                fam["PLD alone"]["copy<=%d" % nk] = lambda nk=nk: Hybrid(None, nk)
        for km in kmaxes:
            for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97):
                fam["ConfidenceStop"]["tau=%g kmax=%d" % (t, km)] = \
                    lambda t=t, km=km: ConfidenceStop(t, km)
            for h in (0.3, 0.5, 0.6, 0.7, 0.8, 1.0):
                fam["SVIP"]["h=%.1f kmax=%d" % (h, km)] = lambda h=h, km=km: SVIPStop(h, km)
            for l0 in (0.5, 0.7, 0.8, 0.9):
                fam["AdaEDL"]["lam0=%.1f kmax=%d" % (l0, km)] = \
                    lambda l0=l0, km=km: AdaEDLStop(km, lam0=l0)
            for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                fam["CumulativeStop"]["theta=%.1f kmax=%d" % (th, km)] = \
                    lambda th=th, km=km: CumulativeStop(th, km)
            for sl in (0.5, 0.75, 1.0, 1.5, 2.0):
                # ms per token at the target rate the policy is aiming for: start from
                # the train-set best fixed speed, the honest running estimate.
                fam["CostAware (ours)"]["slack=%.2f kmax=%d" % (sl, km)] = \
                    lambda sl=sl, km=km: CostAwareStop(cal, table, km, MS_TOK[0], sl)
                fam["copy + CostAware (ours)"]["slack=%.2f kmax=%d" % (sl, km)] = \
                    lambda sl=sl, km=km: Hybrid(
                        lambda: CostAwareStop(cal, table, km, MS_TOK[0], sl))
            for t in (0.5, 0.7, 0.8, 0.9, 0.95):
                fam["copy + ConfidenceStop"]["tau=%g kmax=%d" % (t, km)] = \
                    lambda t=t, km=km: Hybrid(lambda: ConfidenceStop(t, km))
        for k in ks:
            if k <= max(kmaxes):
                fam["copy + fixed k"]["k=%d" % k] = lambda k=k: Hybrid(lambda: FixedK(k))
        return fam

    rng = np.random.default_rng(args.split_seed)
    by_w = {w: np.flatnonzero(workloads == w) for w in np.unique(workloads)}
    results = {}
    MS_TOK = [None]
    # Per-prompt replays of the TRAINING corpus, kept across splits for every policy whose
    # replay cannot depend on the split. FITTED lists the families that can: they read
    # the calibrator and MS_TOK, both fitted on each split's training half.
    replays = {}

    def cache(name, lab):
        if args.no_cache or name in FITTED:
            return None
        return replays.setdefault((name, lab), {})

    for split in range(args.splits):
        train, test = [], []
        for w, ix in by_w.items():
            perm = rng.permutation(ix)
            train += list(perm[: len(ix) // 2]); test += list(perm[len(ix) // 2:])
        fixed = fixed_fam()
        tr_fixed = {lab: speed(*score(f, data, train, table, cache("fixed", lab))[:2])
                    for lab, f in fixed.items()}
        best_lab = max(tr_fixed, key=tr_fixed.get)
        MS_TOK[0] = 1000.0 / tr_fixed[best_lab]
        te_fixed = {lab: score(f, data, test, table, cache("fixed", lab))
                    for lab, f in fixed.items()}
        hind_lab = max(te_fixed, key=lambda l: speed(*te_fixed[l][:2]))
        row = {"AR": ar_speed(test), "best fixed (train-chosen)": speed(*te_fixed[best_lab][:2]),
               "best fixed (hindsight on test)": speed(*te_fixed[hind_lab][:2]),
               "_fixed_choice": best_lab, "_hind_choice": hind_lab}
        for name, fam in families(train).items():
            tr = {lab: speed(*score(f, data, train, table, cache(name, lab))[:2])
                  for lab, f in fam.items()}
            lab = max(tr, key=tr.get)
            tok, ms, _ = score(fam[lab], data, test, table, cache(name, lab))
            row[name] = speed(tok, ms)
            row["_" + name] = lab
        for key, val in row.items():
            results.setdefault(key, []).append(val)
        print("split %2d  fixed %s %.1f  " % (split, best_lab, row["best fixed (train-chosen)"])
              + "  ".join("%s %.1f" % (k, row[k]) for k in FAMILIES), flush=True)

    print("\nHELD-OUT tokens/sec (mean over %d splits), gain vs best fixed-k chosen on train"
          % args.splits)
    base = np.array(results["best fixed (train-chosen)"])
    summary = {"split_seed": args.split_seed, "splits": args.splits,
               "max_new_tokens": data.get("max_new_tokens"), "draft_caps": kmaxes,
               "fixed_choices": results["_fixed_choice"]}
    for key in ("AR", "best fixed (train-chosen)", "best fixed (hindsight on test)") + FAMILIES:
        v = np.array(results[key])
        gain = 100 * (v / base - 1)
        extra = ""
        if key in FAMILIES:
            # Splits reuse prompts. Report observed variation, not an independent-sample CI.
            extra = "  split range [%+.2f%%, %+.2f%%]  choices: %s" % (
                gain.min(), gain.max(), most_common(results["_" + key]))
        summary[key] = {"tok_s": float(v.mean()), "gain_pct": float(gain.mean())}
        if key in FAMILIES:
            summary[key].update(choices=results["_" + key], gains_pct=gain.tolist())
        print("  %-32s %7.1f tok/s  %+6.2f%%%s" % (key, v.mean(), gain.mean(), extra))
    print("  fixed-k chosen on train: %s" % most_common(results["_fixed_choice"]))

    if args.holdout:
        hold = load(args.holdout, prepare_lookup=not args.no_cache)
        allidx = list(range(n))
        hidx = list(range(len(hold["match"])))
        fixed = fixed_fam()
        tr_fixed = {lab: speed(*score(f, data, allidx, table, cache("fixed", lab))[:2])
                    for lab, f in fixed.items()}
        best_lab = max(tr_fixed, key=tr_fixed.get)
        MS_TOK[0] = 1000.0 / tr_fixed[best_lab]
        base_tok, base_ms, base_per = score(fixed[best_lab], hold, hidx, table)
        base = speed(base_tok, base_ms)
        htok = sum(len(m) for m in hold["match"])
        print("\nOUT-OF-DOMAIN (%s, %d prompts): tuned on all %d training prompts"
              % (args.holdout, len(hidx), n))
        print("  %-32s %7.1f tok/s  %+6.2f%%" % ("AR", speed(htok, htok * ar_ms),
                                                100 * (speed(htok, htok * ar_ms) / base - 1)))
        print("  %-32s %7.1f tok/s  (%s)" % ("best fixed (train-chosen)", base, best_lab))
        summary["holdout"] = {"best_fixed": best_lab, "best_fixed_tok_s": base}
        for name, fam in families(allidx).items():
            tr = {lab: speed(*score(f, data, allidx, table, cache(name, lab))[:2])
                  for lab, f in fam.items()}
            lab = max(tr, key=tr.get)
            tok, ms, per = score(fam[lab], hold, hidx, table)
            lo, hi = boot(per, base_per)
            v = speed(tok, ms)
            wins = sum((a[0] / a[1]) > (b[0] / b[1]) for a, b in zip(per, base_per))
            summary["holdout"][name] = {"choice": lab, "tok_s": v, "gain_pct": 100 * (v / base - 1),
                                        "ci": [lo, hi], "prompts_faster": int(wins)}
            print("  %-32s %7.1f tok/s  %+6.2f%%  CI [%+.2f%%, %+.2f%%]  faster on %d/%d  (%s)"
                  % (name, v, 100 * (v / base - 1), lo, hi, wins, len(hidx), lab))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, indent=1))


FAMILIES = ("ConfidenceStop", "SVIP", "AdaEDL", "CumulativeStop", "CostAware (ours)",
            "PLD alone", "copy + fixed k", "copy + ConfidenceStop", "copy + CostAware (ours)")
# Families whose policies are fitted on each split's training half (they read the
# calibrator or MS_TOK). Their replays are never reused across splits. A new family that
# reads anything fitted MUST be listed here; tests/test_policy_search.py compares a
# cached search with a --no-cache one byte for byte.
FITTED = ("CostAware (ours)", "copy + CostAware (ours)")


def boot(per_policy, per_base, n=2000, seed=1):
    """Paired cluster bootstrap over independent holdout prompts."""
    rng = np.random.default_rng(seed)
    a = np.array(per_policy)
    b = np.array(per_base)
    m = len(a)
    out = []
    for _ in range(n):
        ix = rng.integers(0, m, m)
        sa = a[ix].sum(0); sb = b[ix].sum(0)
        out.append(100 * ((sa[0] / sa[1]) / (sb[0] / sb[1]) - 1))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def most_common(xs):
    vals, counts = np.unique(np.array(xs), return_counts=True)
    order = np.argsort(-counts)[:2]
    return ", ".join("%s (%d)" % (vals[i], counts[i]) for i in order)


if __name__ == "__main__":
    main()
