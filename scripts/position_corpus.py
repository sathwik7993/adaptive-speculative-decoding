"""Per-POSITION corpus at T = 0: the input to an exact draft-length policy simulator.

`[OURS]` At T = 0 the emitted text is the target's greedy continuation whatever k is
(G1). And a draft token proposed at position p is accepted exactly when the draft's own
greedy choice on the TRUE prefix equals the target's token there - because every earlier
token in the same window was accepted, so the draft was conditioned on the true prefix.
So one target generation plus ONE teacher-forced draft forward gives, for every
position, the two things any draft-length policy needs:

    match[p]       did the draft's greedy token at p equal the target's?
    confidence[p], entropy[p], margin[p]   the draft's signals at p

and a policy's step boundaries, acceptances and costs can then be replayed EXACTLY,
trajectory included - unlike the within-step replay of `oracle_k.py`, which holds the
collected step boundaries fixed (oracle-k audit section 6). `scripts/policy_search.py`
does the replay; `tests/test_policy_search.py` checks it against the live engine.

Caveat, measured rather than assumed: a teacher-forced forward and an incremental cached
one are different computation paths, so a near-tie can resolve differently (ADR-0005).
The live check reports how often that moves a step count.

    python scripts/position_corpus.py --per 60 --tokens 128 --out tier_l_results/policy_search/positions.npz
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

# Before torch is imported: lets the allocator grow segments instead of fragmenting,
# which is what pushed long HumanEval prompts over the 3 GB cap.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

WORKLOADS = ("gsm8k", "math", "humaneval", "mt_bench")


def positions_for(pair, ids, max_new_tokens, graphed=None):
    """(tokens, match, confidence, entropy, margin) for one prompt, all length n.

    `graphed` (a `specaudit.fast_engine.GraphModel` of the target) decodes the reference
    on CUDA graphs - the same path the laptop demo verifies with - instead of eager
    `generate`. Signals are computed on the GPU in float32 with the definitions of
    `specaudit.draft.token_signals`: copying (n, 151936) float64 rows to the host ran the
    laptop out of RAM mid-run.
    """
    import torch

    target, draft, tok = pair.target, pair.draft, pair.tokenizer
    eos = target.generation_config.eos_token_id
    with torch.no_grad():
        if graphed is not None:
            from specaudit.fast_engine import fast_autoregressive
            gen = torch.tensor(fast_autoregressive(graphed, ids, max_new_tokens, eos).tokens,
                               device=ids.device)
            out = torch.cat([ids[0], gen]).unsqueeze(0)
        else:
            out = target.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  repetition_penalty=1.0, pad_token_id=tok.eos_token_id,
                                  eos_token_id=eos)
            gen = out[0, ids.shape[1]:]
        n = int(gen.shape[0])
        # Only the last n+1 rows are needed: rows prompt_len-1 .. prompt_len+n-2 predict
        # the generated tokens. Keeping every row of a long prompt cost 892 MB of logits
        # and hit the 3 GB cap (loading.cap_gpu_memory) on HumanEval and MATH.
        logits = draft(input_ids=out, use_cache=False, logits_to_keep=n + 1).logits[0]
        # In chunks of 32 rows: four float32 (n, 151936) temporaries at once were the
        # last ~400 MB over the 3 GB cap on long prompts.
        parts = []
        for r in range(0, n, 32):
            probs = torch.softmax(logits[r:min(n, r + 32)].float(), dim=-1)
            top = torch.topk(probs, 2, dim=-1)
            parts.append(torch.stack([top.indices[:, 0].float(), top.values[:, 0],
                                      torch.special.entr(probs).sum(-1),
                                      top.values[:, 0] - top.values[:, 1]], -1))
            del probs, top
        sig = torch.cat(parts)
        match = (sig[:, 0].long() == gen).to(torch.int8)
        confidence, entropy, margin = sig[:, 1], sig[:, 2], sig[:, 3]
    host = lambda t: t.cpu().numpy()
    return (host(gen).astype(np.int64), host(match), host(confidence).astype(np.float64),
            host(entropy).astype(np.float64), host(margin).astype(np.float64))


def save(out, rec, args):
    import hashlib
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for prompt in rec["prompt_ids"]:
        digest.update(len(prompt).to_bytes(8, "little"))
        digest.update(np.asarray(prompt, dtype="<i8").tobytes())
    np.savez_compressed(
        out, prompt_id=np.array(rec["prompt_id"]), workload=np.array(rec["workload"]),
        prompt_len=np.array(rec["prompt_len"]),
        **{k: np.array(rec[k], dtype=object) for k in
           ("match", "confidence", "entropy", "margin", "tokens")},
        prompt_ids=np.array(rec["prompt_ids"], dtype=object), seed=np.array(args.seed),
        prompt_sha256=np.array(digest.hexdigest()),
        pair=np.array(args.pair), max_new_tokens=np.array(args.tokens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tier_l")
    ap.add_argument("--per", type=int, default=60, help="prompts per workload")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workloads", nargs="+", default=list(WORKLOADS),
                    help="benchmark workloads, and/or 'unseen' (scripts/unseen_questions.py)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from collect_traces import PAIRS
    from app.demo_core import encode
    from specaudit import workloads
    from specaudit.loading import load_pair

    pair = load_pair(*PAIRS[args.pair])
    device = next(pair.target.parameters()).device
    graphed = None
    if pair.quantisation == "int4":
        from specaudit.fast_engine import GraphModel
        # 640 covers the longest prompt (349 tokens) + 160 new; fewer buckets, less memory.
        graphed = GraphModel(pair.target, max_len=640, widths=(1,))
    rec = {k: [] for k in ("prompt_id", "prompt_ids", "workload", "match", "confidence", "entropy",
                           "margin", "tokens", "prompt_len")}
    t0 = time.time()
    for w in args.workloads:
        if w == "unseen":
            from unseen_questions import QUESTIONS
            prompts = [{"index": i, "text": q} for i, (_, q) in enumerate(QUESTIONS)]
        else:
            n_avail = workloads.load(w, None) if w == "mt_bench" else None
            n = min(args.per, len(n_avail)) if n_avail is not None else args.per
            prompts = workloads.load(w, n, seed=args.seed)
        n = len(prompts)
        for p in prompts:
            ids = encode(pair.tokenizer, p["text"]).to(device)
            gen, match, conf, ent, mar = positions_for(pair, ids, args.tokens, graphed)
            # HF outputs sit in reference cycles; until collected their GPU tensors stay
            # allocated, and on HumanEval that drifted to 2.8 GB and over the 3 GB cap.
            gc.collect()
            torch.cuda.empty_cache()
            rec["prompt_id"].append("%s:%d" % (w, p["index"]))
            rec["prompt_ids"].append(ids[0].tolist())
            rec["workload"].append(w)
            rec["prompt_len"].append(int(ids.shape[1]))
            for key, val in (("match", match), ("confidence", conf), ("entropy", ent),
                             ("margin", mar), ("tokens", gen)):
                rec[key].append(np.asarray(val))
        print("%-10s %3d prompts  %.0fs" % (w, n, time.time() - t0), flush=True)
        # Saved after EVERY workload: on 22 Oct 2026 a run was killed for low RAM at
        # 300 of 380 prompts and, saving only at the end, kept nothing.
        save(args.out, rec, args)

    save(args.out, rec, args)
    allm = np.concatenate(rec["match"])
    print("saved %s: %d prompts, %d positions, draft match rate %.3f"
          % (args.out, len(rec["match"]), allm.size, allm.mean()))


if __name__ == "__main__":
    main()
