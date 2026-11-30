"""Diagnose the G1 mismatch on 'import numpy as np / def softmax(x):'.

Hypotheses, in the order ADR-0004 established:
  1. generation_config      - neutralised AND asserted at load, so ruled out already.
  2. KV rollback            - test by re-running with the uncached oracle.
  3. fp16/NF4 non-associativity - the target computes logits over a k+1 token WINDOW when
     verifying, but one token at a time when decoding as a reference. Different reduction
     orders give slightly different logits, and where the top-2 are nearly tied, argmax
     flips. That is arithmetic, not a bug.
"""
import sys
from functools import partial

import numpy as np
import torch

sys.path.insert(0, ".")
from specaudit.draft import propose as draft_propose
from specaudit.engine import generate, speculate_step, speculate_step_uncached
from specaudit.loading import load_pair

PROMPT = "import numpy as np\ndef softmax(x):"
N = 48

pair = load_pair("meta-llama/Llama-3.2-1B-Instruct",
                 "meta-llama/Llama-3.2-3B-Instruct", quantisation="nf4")
tok, target = pair.tokenizer, pair.target
propose = partial(draft_propose, pair.draft)
ids = tok(PROMPT, return_tensors="pt").input_ids.to("cuda")
eos = tok.eos_token_id

ref = target.generate(ids, max_new_tokens=N, do_sample=False, repetition_penalty=1.0,
                      pad_token_id=eos)[0, ids.shape[1]:].tolist()

for label, fn in (("cached", speculate_step), ("uncached oracle", speculate_step_uncached)):
    out = generate(propose, target, ids, max_new_tokens=N, k=6,
                   rng=np.random.default_rng(0), eos_token_id=eos, step_fn=fn)
    ours = [int(t) for t in out.tokens]
    diff = next((i for i, (a, b) in enumerate(zip(ours, ref)) if a != b), None)
    print("%-16s first divergence at index %s" % (label, diff))
    if diff is not None:
        print("   ours: %r" % tok.decode(ours[max(0, diff - 3):diff + 3]))
        print("   ref : %r" % tok.decode(ref[max(0, diff - 3):diff + 3]))
        first_bad, bad_tok, ref_tok = diff, ours[diff], ref[diff]

print("\n--- is the divergence a near-tie in the target's own logits? ---")
prefix = torch.cat([ids, torch.as_tensor(ref[:first_bad], device=ids.device).unsqueeze(0)], dim=1)
logits = target(input_ids=prefix, use_cache=False).logits[0, -1].float()
top = torch.topk(logits, 5)
print("top-5 logits at the divergent position:")
for score, idx in zip(top.values.tolist(), top.indices.tolist()):
    mark = "  <- ours" if idx == bad_tok else ("  <- reference" if idx == ref_tok else "")
    print("   %-12r %.6f%s" % (tok.decode([idx]), score, mark))
gap = abs(logits[ref_tok].item() - logits[bad_tok].item())
print("\nlogit gap between the two candidates: %.6f" % gap)
print("fp16 resolution near this magnitude  : ~%.6f"
      % abs(np.float32(logits[ref_tok].item()).astype(np.float16).astype(np.float32)
            - logits[ref_tok].item()))
print("\nVERDICT:", "NEAR-TIE - arithmetic, not a logic bug" if gap < 0.05
      else "NOT a tie - genuine logic divergence")
