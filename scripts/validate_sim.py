"""Does the exact simulator predict what the live graphed engine actually does?

`[OURS]` `scripts/policy_search.py` ranks policies by replaying a per-position corpus
(`specaudit.policy_sim`). That ranking is only worth something if the replay matches the
live engine (`specaudit.fast_engine.fast_generate`) step for step. Two things can make
them differ, both measured here rather than assumed away:

- the corpus scores the draft teacher-forced (one forward over the whole text) while the
  engine drafts incrementally on a static cache: a near-tie can resolve differently;
- the engine's verify pass runs at width k+1 while the corpus reference decodes at width
  1: a target near-tie can resolve differently too (then the texts diverge from there).

Reported: the share of prompts whose step sequence (k, accepted) is identical, and the
share of steps that agree before the first difference.

    python scripts/validate_sim.py --positions tier_l_results/policy_search/positions_laptop.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--pair", default="laptop")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from app.demo_core import encode
    from collect_traces import PAIRS
    from specaudit import workloads
    from specaudit.controller import ConfidenceStop, FixedK
    from specaudit.fast_engine import GraphModel, fast_generate
    from specaudit.loading import load_pair
    from specaudit.policy_sim import simulate

    z = np.load(args.positions, allow_pickle=True)
    pair = load_pair(*PAIRS[args.pair])
    target = GraphModel(pair.target, max_len=1024, widths=range(1, 10))
    draft = GraphModel(pair.draft, max_len=1024, widths=(1, 2))
    eos = pair.target.generation_config.eos_token_id
    n_tok = int(z["max_new_tokens"])

    texts = {}
    for w in np.unique(z["workload"]):
        # Same call, same count, same seed as position_corpus.py, so the same prompts.
        count = int((z["workload"] == w).sum())
        for p in workloads.load(str(w), count, seed=0):
            texts["%s:%d" % (w, p["index"])] = p["text"]

    rng = np.random.default_rng(0)
    pick = rng.choice(len(z["prompt_id"]), size=min(args.limit, len(z["prompt_id"])),
                      replace=False)
    report = {}
    for name, make in (("fixed k=4", lambda: FixedK(4)),
                       ("conf tau=0.5 k<=8", lambda: ConfidenceStop(0.5, 8))):
        same_prompt, agree_steps, total_steps, same_text = 0, 0, 0, 0
        live_steps = live_acc = live_draft = sim_acc = sim_draft = 0
        conf_diff = []
        for i in pick:
            ids = encode(pair.tokenizer, texts[str(z["prompt_id"][i])]).to("cuda")
            live = fast_generate(draft, target, ids, make(), n_tok, eos)
            # The live run's first token comes from the prefill; the corpus's position 0
            # is that same token, so the live steps start at position 1.
            sim = simulate(make(), z["match"][i][1:], z["confidence"][i][1:],
                           z["entropy"][i][1:], z["margin"][i][1:])
            a = [(s.k, s.accepted) for s in live.steps]
            b = [(s.k, s.accepted) for s in sim]
            same_text += list(live.tokens) == list(z["tokens"][i])
            live_steps += len(live.steps)
            live_acc += sum(s.accepted for s in live.steps)
            live_draft += sum(s.k for s in live.steps)
            sim_acc += sum(s.accepted for s in sim)
            sim_draft += sum(s.k for s in sim)
            same_prompt += a == b
            first = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            agree_steps += first
            total_steps += len(b)
        report[name] = {"prompts": len(pick), "identical_step_sequence": same_prompt,
                        "steps_agreeing_before_first_difference": agree_steps / total_steps,
                        "identical_text": same_text,
                        # The totals the speed ranking depends on.
                        "target_calls_live": live_steps, "target_calls_sim": total_steps,
                        "drafted_live": live_draft, "drafted_sim": sim_draft,
                        "accepted_live": live_acc, "accepted_sim": sim_acc}
        print(name, json.dumps(report[name]), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
