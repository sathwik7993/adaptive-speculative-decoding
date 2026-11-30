"""The controller on a REAL pair: 0.5B fp16 draft, 1.5B NF4 target (`tier_l`).

`[OURS]` Counts only - draft forwards, steps, tokens. Wall-clock on Tier L is never a
benchmark (traps #9, #12). IF is the model quantity emitted / (steps + c * drafts),
with c a swept PARAMETER, exactly as in scripts/oracle_k.py.
"""
import sys
from functools import partial

import numpy as np

ROOT = r"C:\Productivity\major project ideas"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + r"\scripts")
from collect_traces import PAIRS                       # noqa: E402
from specaudit.loading import load_pair                # noqa: E402
from specaudit.controller import ConfidenceStop, FixedK  # noqa: E402
from specaudit.engine import generate                  # noqa: E402
from specaudit.draft import propose as real_propose    # noqa: E402
from specaudit import workloads               # noqa: E402

draft_name, target_name, quant = PAIRS["tier_l"]
pair = load_pair(draft_name, target_name, quant)
tok, draft, target = pair.tokenizer, pair.draft, pair.target
prompts = workloads.load("gsm8k", 12, seed=0)
prompts = [p["text"] if isinstance(p, dict) else p for p in prompts]

def run(ctrl, k_max=4):
    out, drafts, steps, emitted = [], 0, 0, 0
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to("cuda")
        r = generate(partial(real_propose, draft, controller=ctrl), target, ids,
                     max_new_tokens=48, k=k_max, rng=np.random.default_rng(0),
                     eos_token_id=target.generation_config.eos_token_id)
        out.append(tuple(int(t) for t in r.tokens))
        drafts += sum(len(s.accept_vector) for s in r.steps)
        steps += len(r.steps); emitted += len(r.tokens)
    return out, drafts, steps, emitted

rows = {}
for label, ctrl in [("fixed k=4", FixedK(4))] + \
        [("stop tau=%.2f" % t, ConfidenceStop(tau=t, k_max=4)) for t in
         (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)]:
    rows[label] = run(ctrl)

b_o, b_d, b_s, b_e = rows["fixed k=4"]
print("\n%-16s %7s %6s %8s  %s" % ("policy", "drafts", "steps", "emitted", "IF at c ="))
print("%-16s %7s %6s %8s  %8s %8s %8s" % ("", "", "", "", "0.20", "0.30", "0.40"))
for label, (o, d, s, e) in rows.items():
    vs = [e / (s + c * d) for c in (0.20, 0.30, 0.40)]
    base = [b_e / (b_s + c * b_d) for c in (0.20, 0.30, 0.40)]
    delta = "  ".join("%+6.2f%%" % (100 * (v / bb - 1)) for v, bb in zip(vs, base))
    ok = "IDENTICAL" if o == b_o else "*** DIFFERENT ***"
    print("%-16s %7d %6d %8d  %8.4f %8.4f %8.4f   %s  %s"
          % (label, d, s, e, vs[0], vs[1], vs[2], ok, "" if label.startswith("fixed") else delta))
