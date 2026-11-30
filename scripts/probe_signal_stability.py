"""How far does a traced SIGNAL move when only the computation path changes?

`[OURS]` ADR-0005 established that the target's ARGMAX is discontinuous, so two paths that
differ only in rounding can emit different tokens at a near-tie. Entropy, confidence and
margin are continuous, so they never "diverge" - they drift. That makes the failure mode
quieter and, for this project, more dangerous: every correlation in the audit is computed
from these numbers, and a signal that moves under an irrelevant change bounds how finely
the audit can slice.

Trap #8's rule applied to signals rather than logits: MEASURE the floor per configuration,
never assume one. This probe holds the token stream fixed (the cached path drives it) and
recomputes each step through the uncached oracle, so the ONLY variable is the KV cache.

    python scripts/probe_signal_stability.py --steps 12 --k 4
"""
import argparse
import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np

SIGNALS = ["entropy", "confidence", "margin",
           "target_entropy", "target_confidence", "target_margin",
           "p_target_over_draft"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", default="tier_l_results/signal_stability.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from specaudit.draft import propose
    from specaudit.engine import speculate_step, speculate_step_uncached

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    model = model.to("cuda").eval()
    prop = functools.partial(propose, model)

    prompts = ["The capital of France is",
               "def fibonacci(n):",
               "Q: What is 17 times 24? A: Let's think step by step.",
               "Write a haiku about the sea."]

    diffs = {s: [] for s in SIGNALS}
    scales = {s: [] for s in SIGNALS}
    token_mismatches = 0
    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        state = None
        for _ in range(args.steps):
            # ONE variable: the same context, the same k, the same rng draw.
            a = speculate_step(prop, model, ids, k=args.k,
                               rng=np.random.default_rng(0), state=state, trace=True)
            b = speculate_step_uncached(prop, model, ids, k=args.k,
                                        rng=np.random.default_rng(0), trace=True)
            if list(a.proposed_tokens) != list(b.proposed_tokens):
                token_mismatches += 1
            for s in SIGNALS:
                x, y = np.asarray(getattr(a, s)), np.asarray(getattr(b, s))
                diffs[s].extend(np.abs(x - y).tolist())
                scales[s].extend(np.abs(y).tolist())
            ids = torch.cat(
                [ids, torch.as_tensor(a.tokens, device=ids.device).unsqueeze(0)], dim=1)
            state = a.state

    report = {"model": args.model, "k": args.k, "steps_per_prompt": args.steps,
              "prompts": len(prompts), "proposal_token_mismatches": token_mismatches,
              "n_observations": len(diffs["entropy"]), "signals": {}}
    for s in SIGNALS:
        d, sc = np.array(diffs[s]), np.array(scales[s])
        rel = d / np.maximum(sc, 1e-12)
        report["signals"][s] = {
            "abs_median": float(np.median(d)), "abs_p95": float(np.percentile(d, 95)),
            "abs_max": float(d.max()),
            "rel_median": float(np.median(rel)), "rel_p95": float(np.percentile(rel, 95)),
            "rel_max": float(rel.max()),
            # A tail matters more than a median here: a signal that is stable on
            # average and unstable exactly where it is informative is worse than a
            # signal that is noisy everywhere.
            "frac_rel_over_1pct": float((rel > 0.01).mean()),
            "frac_rel_over_10pct": float((rel > 0.10).mean()),
            "value_median_all": float(np.median(sc)),
            "value_median_when_rel_over_10pct": (
                float(np.median(sc[rel > 0.10])) if (rel > 0.10).any() else None),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSignal drift under a CACHE-ONLY change (tokens held identical)")
    print("model %s  k=%d  %d observations per signal"
          % (args.model, args.k, report["n_observations"]))
    print("proposal token mismatches: %d  (must be 0, or the comparison is confounded)"
          % token_mismatches)
    header = ("signal", "|d| med", "|d| p95", "rel med", "rel max", ">1%", ">10%")
    print("")
    print("%-22s %10s %10s %9s %9s %8s %8s" % header)
    for s in SIGNALS:
        r = report["signals"][s]
        print("%-22s %10.6f %10.6f %8.3f%% %8.2f%% %7.1f%% %7.1f%%"
              % (s, r["abs_median"], r["abs_p95"], 100 * r["rel_median"],
                 100 * r["rel_max"], 100 * r["frac_rel_over_1pct"],
                 100 * r["frac_rel_over_10pct"]))
    print("")
    print("Where relative drift exceeds 10%, how big is the signal itself?")
    print("%-22s %16s %16s" % ("signal", "median value", "median when >10%"))
    for s in SIGNALS:
        r = report["signals"][s]
        v = r["value_median_when_rel_over_10pct"]
        print("%-22s %16.6f %16s"
              % (s, r["value_median_all"], "-" if v is None else "%.6f" % v))
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
