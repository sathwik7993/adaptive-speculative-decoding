"""Collect the trace corpus: one record per speculation step, per-token arrays only.

This is the M4 path. plan/12 section 3 names collecting the corpus once, wrong, as the top
risk in the project, so the script is built to be run FIRST as a pilot on Tier L with a
self-pair - the whole pipeline, tiny - and only then on Tier C for the real cells.

What it guarantees, and why each one is here:

- **Both entropy sides, per token.** plan/06 section 7 buys its design economy with the
  claim that entropy side and aggregation are free post-hoc factors. `corpus.trace_record`
  REFUSES an untraced step, so a corpus that cannot answer that factor cannot be written.
- **`prompt_id` on every row.** Every interval this project reports is a cluster bootstrap
  over prompts. A corpus without prompt identity cannot produce one at all.
- **No aggregates** (ADR-0002), enforced at write time by `check_constraints`.
- **Exported and verified before the session ends** (plan/04 section 4): Kaggle sessions
  are ephemeral, and `write_corpus` emits the manifest `verify_corpus` reads back.

    python scripts/collect_traces.py --pair small --workloads gsm8k --per-workload 4 \
        --k 4 --max-new-tokens 32 --out corpora/pilot

BOTH KAGGLE T4s, FOR COLLECTION ONLY

    python scripts/collect_traces.py ... --device cuda:0 --shard 0/2 --out corpora/x-s0 &
    python scripts/collect_traces.py ... --device cuda:1 --shard 1/2 --out corpora/x-s1 &
    wait && python scripts/merge_corpora.py corpora/x-s0 corpora/x-s1         --out corpora/x --expect-shards 2

`[FACT]` Verified on Tier L, 4 GSM8K prompts at T = 0.7: the merged corpus is identical
to the unsharded one in **every column except `run_id`** - same sampled tokens, same
probabilities, same accept vectors, same alpha (0.8421 over 57 evaluated positions).

`[OURS]` This is legitimate BECAUSE COLLECTION IS NOT A TIMING MEASUREMENT. The timing
steps in `scripts/kaggle_m2_session.py` must stay strictly sequential: batch-1 decode is
bound by per-layer HOST dispatch and the Kaggle box has 2 vCPUs, so two concurrent
processes contend for exactly the resource under measurement (trap #9). There the second
card is a labelled experimental condition - draft on cuda:1 - never a speedup. Two cards
also do not halve the wall clock here for the same host-bound reason; how much they help
is unmeasured and should not be promised.

`[OURS]` `--pair small` is the self-pair: draft and target are the same model, so every
proposal is accepted and the acceptance signal is degenerate. That is exactly what a
PIPELINE pilot wants - it exercises write, hash, export and read-back without spending
target-model time - and exactly what a SIGNAL pilot must not use. The corpus records the
pair, so the distinction survives into analysis.
"""
import argparse
import functools
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np
import pandas as pd

from specaudit import workloads
from specaudit.corpus import check_constraints, trace_record, verify_corpus, write_corpus

PAIRS = {
    "headline": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "int8"),
    "speckv":   ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "nf4"),
    "small":    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "fp16"),
    # A REAL pair small enough for Tier L's 4 GB: 0.5B fp16 draft, 1.5B NF4 target.
    # `[OURS]` Not a headline configuration and never a timing one (traps #9 and #12).
    # It exists so the acceptance signal in a pilot corpus is a real signal rather than
    # the self-pair's constant 1, which no amount of pipeline testing can substitute for.
    "tier_l":   ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "nf4"),
    # The COMPRESSION arm: identical to `tier_l` in every respect except the target's
    # quantisation. `[OURS]` plan/06 lists compression as a core factor and it is the
    # last one untouched. Pairing it against `tier_l` on the same prompts, temperature,
    # k and decode seed makes quantisation the only variable - which is the only way
    # the factor can be read, since alpha and the target's own signals both move with
    # it and an unpaired comparison could not tell those apart.
    "tier_l_int8": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "int8"),
    # The LAPTOP DEMO pair: tier_l's models, both packed to int4 for the tinygemm kernel
    # (specaudit.int4) and run on CUDA graphs (specaudit.fast_engine). A different target
    # from tier_l's NF4 one, so its reference output is its own greedy decode.
    "laptop":   ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "int4"),
}


def prompt_rng(seed, prompt_id):
    """A random stream determined by (seed, prompt_id) and NOTHING else.

    `[OURS]` The first version drew from one stream consumed across the whole prompt
    list, which makes prompt i's sampled tokens depend on how many steps prompts
    0..i-1 happened to take. Three consequences, all bad and none visible in the
    corpus: adding a prompt changes every later prompt's data; raising
    --max-new-tokens changes it too; and two shards of the same list cannot
    reproduce the unsharded run, so the work cannot be split across two cards.

    Deriving per prompt makes a prompt's trace independent of collection order,
    shard assignment and neighbours - which is also what the cluster bootstrap
    already assumes when it resamples prompts as exchangeable units. `blake2b`
    rather than `hash()`, which is salted per process and would silently make
    every run irreproducible.
    """
    digest = hashlib.blake2b(prompt_id.encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng([seed, int.from_bytes(digest, "big")])


def collect_prompt(pair, prompt, k, max_new_tokens, rng, temperature, provenance):
    """Every speculation step for one prompt, as trace records.

    `temperature` is passed EXPLICITLY rather than read out of `provenance`, and the
    caller is required to keep the two consistent. `[FACT]` The first version of this
    function took only `provenance`, so `--temperature 0.7` stamped the corpus and never
    reached `generate()`: a T = 0.7 label on greedy data. `[OURS]` Nothing downstream can
    catch that - the label is the only record of what was run - so the check lives here
    and in `tests/test_collect_traces.py`.
    """
    import torch
    import specaudit.engine
    from specaudit.draft import propose

    if provenance.get("temperature") != temperature:
        raise ValueError("provenance says temperature %r, run is %r - a corpus mislabelled "
                         "this way is undetectable after collection"
                         % (provenance.get("temperature"), temperature))

    ids = pair.tokenizer(prompt["text"], return_tensors="pt").input_ids
    ids = ids.to(next(pair.target.parameters()).device)
    prompt_len = int(ids.shape[1])

    result = specaudit.engine.generate(
        functools.partial(propose, pair.draft), pair.target, ids,
        max_new_tokens=max_new_tokens, k=k, rng=rng, temperature=temperature,
        eos_token_id=pair.target.generation_config.eos_token_id, trace=True)

    rows, pos = [], prompt_len
    for step, outcome in enumerate(result.steps):
        rows.append(trace_record(
            outcome, step=step, k=k, prompt_len=prompt_len, step_start_pos=pos,
            prompt_id="%s:%d" % (prompt["workload"], prompt["index"]),
            workload=prompt["workload"], context_len=prompt_len + max_new_tokens,
            **provenance))
        # A step commits n_accepted proposals plus the one emitted token.
        pos += outcome.n_accepted + 1
    return rows, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="small", choices=sorted(PAIRS))
    ap.add_argument("--workloads", nargs="+", default=["gsm8k"])
    ap.add_argument("--per-workload", type=int, default=4,
                    help="prompts per workload; 0 means the whole benchmark")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode-seed", type=int, nargs="+", default=None,
                    help="randomness for SAMPLING only, leaving the prompt set alone. "
                         "Defaults to --seed. `[OURS]` --seed drives BOTH prompt "
                         "selection and decoding, so it cannot answer 'how much does "
                         "this result move if I re-decode the same prompts?' - and at "
                         "T > 0 that is a real variance component (trap #44). Give "
                         "SEVERAL to collect one corpus per seed from a SINGLE model "
                         "load, written to <out>-d<seed>: on Tier C the 7B target costs "
                         "far more to load than to run, and loading it twice also risks "
                         "the host RAM ceiling.")
    ap.add_argument("--tier", default="L", choices=["L", "C"])
    ap.add_argument("--out", default="corpora/pilot")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default="cuda:0",
                    help="card for BOTH models. On a 2xT4 box, run one shard per card.")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="collect only slice I of N of the prompt list, e.g. 0/2. "
                         "Each shard writes its own corpus; merge with "
                         "scripts/merge_corpora.py.")
    args = ap.parse_args()

    import torch
    from specaudit.loading import load_pair

    draft_name, target_name, quant = PAIRS[args.pair]
    run_id = args.run_id or "%s-%s" % (args.pair, time.strftime("%Y%m%dT%H%M%SZ",
                                                               time.gmtime()))
    n_per = None if args.per_workload == 0 else args.per_workload
    prompts = []
    for name in args.workloads:
        prompts.extend(workloads.load(name, n_per, seed=args.seed))

    # The digest is of the WHOLE list, before sharding, so every shard records the
    # same prompt_digest and a merged corpus is provably the intended prompt set.
    full_digest = workloads.digest(prompts)
    shard_i = shard_n = None
    if args.shard:
        shard_i, shard_n = (int(v) for v in args.shard.split("/"))
        if not 0 <= shard_i < shard_n:
            raise SystemExit("--shard I/N needs 0 <= I < N, got %s" % args.shard)
        # Stride, not contiguous blocks: workloads are contiguous in the list, so
        # blocks would put a whole workload on one card and any per-card effect
        # would be perfectly confounded with workload.
        prompts = prompts[shard_i::shard_n]

    print("collecting %d prompts x k=%d, max_new_tokens=%d, pair=%s (%s) on %s%s"
          % (len(prompts), args.k, args.max_new_tokens, args.pair, quant, args.device,
             "" if not args.shard else "  [shard %d of %d]" % (shard_i, shard_n)))
    pair = load_pair(draft_name, target_name, quantisation=quant, device=args.device)

    provenance = dict(run_id=run_id, model_pair="%s->%s" % (draft_name, target_name),
                      target_quant=quant, draft_quant="fp16",
                      temperature=args.temperature, structure="chain", tier=args.tier,
                      seed=args.seed)

    seeds = [args.seed] if args.decode_seed is None else list(args.decode_seed)
    outputs = []
    for decode_seed in seeds:
        out_dir = (Path(args.out) if len(seeds) == 1
                   else Path("%s-d%d" % (args.out, decode_seed)))
        code = collect_one(pair, prompts, args, provenance, decode_seed, out_dir,
                           full_digest)
        if code:
            return code
        outputs.append(out_dir)
    if len(outputs) > 1:
        print("\n%d corpora written, one per decode seed:" % len(outputs))
        for o in outputs:
            print("   %s" % o)
        print("`[OURS]` They share a prompt set and differ only in sampling randomness,")
        print("which is the comparison trap #44 exists for. They are NOT shards and must")
        print("NOT be merged - merging them would count every prompt twice.")
    return 0


def collect_one(pair, prompts, args, provenance, decode_seed, out, full_digest):
    """One corpus, from an already-loaded pair, at one decoding seed."""
    rows, tokens, t0 = [], 0, time.time()
    for i, prompt in enumerate(prompts):
        prompt_id = "%s:%d" % (prompt["workload"], prompt["index"])
        r, result = collect_prompt(pair, prompt, args.k, args.max_new_tokens,
                                   prompt_rng(decode_seed, prompt_id),
                                   args.temperature, provenance)
        rows.extend(r)
        tokens += len(result.tokens)
        print("  [%3d/%3d] %-10s idx %-5d %3d steps  %3d tokens"
              % (i + 1, len(prompts), prompt["workload"], prompt["index"], len(r),
                 len(result.tokens)))
    elapsed = time.time() - t0

    df = pd.DataFrame(rows)
    problems = check_constraints(df)
    if problems:
        print("\nCORPUS REJECTED - %d constraint violations:" % len(problems))
        for p in problems[:20]:
            print("   ", p)
        return 1

    out = Path(out)
    manifest = write_corpus(df, out)
    manifest_path = out / "manifest.json"
    # Prove the round trip in the SAME process that wrote it. plan/04 section 4: a corpus
    # that is not verified before the session dies costs a week, and "it wrote without
    # raising" is not verification.
    back, _ = verify_corpus(out)
    assert len(back) == len(df), "read-back row count differs from what was written"

    extra = {"prompt_digest": full_digest,
             "shard_prompt_digest": workloads.digest(prompts),
             "shard": args.shard, "device": args.device,
             # Named so a corpus says how its randomness was drawn. Corpora collected
             # before 7 Sep 2026 used one stream across the whole list and carry no
             # such field; their T > 0 tokens are not reproducible under this scheme.
             "rng_scheme": "per-prompt-blake2b",
             "decode_seed": decode_seed,
             "n_prompts": len(prompts),
             "workloads": args.workloads, "k": args.k, "pair": args.pair,
             "max_new_tokens": args.max_new_tokens, "seconds": round(elapsed, 1),
             "tokens_emitted": tokens}
    (out / "collection.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")

    accepted = int(sum(sum(v) for v in df["accept_vector"]))
    evaluated = int(sum(min(sum(v) + 1, r) for v, r in zip(df["accept_vector"], df["k"])))
    print("\n%d records, %d prompts, %d tokens in %.1fs" % (len(df), len(prompts),
                                                            tokens, elapsed))
    print("alpha (sum j / sum min(j+1, k)) = %.4f over %d evaluated positions"
          % (accepted / max(evaluated, 1), evaluated))
    print("content_sha256 %s" % manifest["content_sha256"][:16])
    print("wrote %s and %s" % (out, manifest_path.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
