"""Is the controller's output change a DEFECT, or the tie-breaking ADR-0005 documents?

`[OURS]` The question is not "did the tokens change" - changing k changes the chunk
sizes the target is evaluated in, and at a near-tie an argmax is a coin flip between
computation paths. That is ADR-0005, and it is why G1 itself is tie-tolerant. The
question is whether every divergence sits at such a position.
"""
import sys
from functools import partial

import numpy as np
import torch

ROOT = r"C:\Productivity\major project ideas"
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + r"\scripts")
from collect_traces import PAIRS                        # noqa: E402
from specaudit import workloads                         # noqa: E402
from specaudit.loading import load_pair                 # noqa: E402
from specaudit.controller import ConfidenceStop, FixedK  # noqa: E402
from specaudit.engine import generate                   # noqa: E402
from specaudit.draft import propose as real_propose     # noqa: E402
from specaudit.equivalence import compare, noise_floor_for  # noqa: E402

d_name, t_name, quant = PAIRS["tier_l"]
pair = load_pair(d_name, t_name, quant)
tok, draft, target = pair.tokenizer, pair.draft, pair.target
noise = noise_floor_for(quant, "qwen2.5")
prompts = [p["text"] for p in workloads.load("gsm8k", 12, seed=0)]
print("noise floor for %s: %.4f" % (quant, noise))


def gen(ctrl, ids):
    r = generate(partial(real_propose, draft, controller=ctrl), target, ids,
                 max_new_tokens=48, k=4, rng=np.random.default_rng(0),
                 eos_token_id=target.generation_config.eos_token_id)
    return [int(x) for x in r.tokens]


@torch.no_grad()
def pure_target(ids, n):
    out = target.generate(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.0,
                          pad_token_id=tok.eos_token_id)
    return [int(x) for x in out[0, ids.shape[1]:]]


for tau in (0.3, 0.6, 0.9):
    exact = tie = defect = 0
    gaps = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to("cuda")
        ours = gen(ConfidenceStop(tau=tau, k_max=4), ids)
        ref = pure_target(ids, len(ours))
        rep = compare(target, ids, ours, ref, noise=noise)
        if rep.exact:
            exact += 1
        elif rep.tie_explained:
            tie += 1
            gaps.append(rep.gap)
        else:
            defect += 1
            gaps.append(rep.gap)
    print("tau=%.1f vs PURE TARGET: exact %2d/12, tie-explained %2d, DEFECT %2d   gaps %s"
          % (tau, exact, tie, defect,
             " ".join("%.4f" % g for g in gaps if g is not None) or "-"))

# And the same question for fixed k=4, so the controller is judged against the
# comparator's own rate rather than against perfection.
exact = tie = defect = 0
gaps = []
for p in prompts:
    ids = tok(p, return_tensors="pt").input_ids.to("cuda")
    ours = gen(FixedK(4), ids)
    rep = compare(target, ids, ours, pure_target(ids, len(ours)), noise=noise)
    exact += rep.exact
    tie += (not rep.exact) and rep.tie_explained
    defect += not rep.ok
    if rep.gap is not None:
        gaps.append(rep.gap)
print("fixed k=4  vs PURE TARGET: exact %2d/12, tie-explained %2d, DEFECT %2d   gaps %s"
      % (exact, tie, defect, " ".join("%.4f" % g for g in gaps) or "-"))
