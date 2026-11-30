"""Combine shard corpora into one, refusing every merge that would be dishonest.

    python scripts/merge_corpora.py corpora/n80-s0 corpora/n80-s1 --out corpora/n80

`[OURS]` A merge is the easiest place in this project to manufacture a corpus that
looks fine and is not. Four ways it can go wrong, all of which produce a file that
loads, passes `check_constraints`, and analyses without complaint:

  - **shards collected under different settings** - one at T = 0.7 and one at T = 0,
    or different k, or different pairs. The pooled alpha would then be an average
    over a factor the design treats as controlled.
  - **overlapping prompts** - a prompt collected twice enters the cluster bootstrap
    twice, and the interval narrows for a reason that is not more evidence.
  - **a missing shard** - 1 of 2 merged silently becomes "n = 40 reported as 80".
  - **different RNG schemes** - corpora collected before 7 Sep 2026 drew from one
    stream across the whole prompt list, so their T > 0 tokens depend on collection
    order and cannot be reproduced by a sharded run.

Each is checked and each is fatal. The output is verified by read-back before this
script exits, the same rule `collect_traces.py` follows: "it wrote without raising"
is not verification.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

import pandas as pd

from specaudit.corpus import check_constraints, verify_corpus, write_corpus

# Settings that must agree across shards, because pooling over any of them would
# average over a factor plan/06 treats as controlled.
MUST_MATCH = ["model_pair", "target_quant", "draft_quant", "temperature",
              "structure", "tier", "k", "seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-shards", type=int, default=None,
                    help="fail unless exactly this many shards are given")
    args = ap.parse_args()

    if args.expect_shards and len(args.shards) != args.expect_shards:
        raise SystemExit("expected %d shards, got %d - a missing shard silently "
                         "becomes a smaller n reported as the full one"
                         % (args.expect_shards, len(args.shards)))

    frames, sidecars = [], []
    for path in args.shards:
        df, _ = verify_corpus(Path(path))
        side = Path(path) / "collection.json"
        sidecars.append(json.loads(side.read_text(encoding="utf-8"))
                        if side.is_file() else {})
        frames.append(df)
        print("  %-28s %5d records  %3d prompts"
              % (path, len(df), df["prompt_id"].nunique()))

    # --- every controlled setting must agree ---
    for column in MUST_MATCH:
        seen = {str(f[column].iloc[0]) for f in frames if column in f.columns}
        if len(seen) > 1:
            raise SystemExit("shards disagree on %s: %s - merging them would average "
                             "over a controlled factor" % (column, sorted(seen)))

    # --- and so must the way randomness was drawn ---
    schemes = {s.get("rng_scheme", "sequential-stream(pre-2026-09-07)") for s in sidecars}
    if len(schemes) > 1:
        raise SystemExit("shards used different RNG schemes: %s - at T > 0 their "
                         "sampled tokens are not from one procedure" % sorted(schemes))

    # --- no prompt may appear twice ---
    merged = pd.concat(frames, ignore_index=True)
    owners = {}
    for path, df in zip(args.shards, frames):
        for pid in df["prompt_id"].unique():
            if pid in owners:
                raise SystemExit("prompt %s is in both %s and %s - a prompt counted "
                                 "twice narrows the cluster bootstrap for a reason "
                                 "that is not more evidence" % (pid, owners[pid], path))
            owners[pid] = path

    # --- the shards must together be the prompt set that was intended ---
    digests = {s.get("prompt_digest") for s in sidecars if s.get("prompt_digest")}
    if len(digests) > 1:
        raise SystemExit("shards were cut from different prompt lists: %s" % sorted(digests))

    # Sort so the merge is ORDER-INDEPENDENT: `merge a b` and `merge b a` must give
    # the same bytes. `[OURS]` Without this the content hash records the order the
    # shards were listed on the command line, which is not a property of the data,
    # and two people merging the same shards would report different corpora.
    merged = merged.sort_values(["prompt_id", "step"], kind="mergesort").reset_index(drop=True)

    problems = check_constraints(merged)
    if problems:
        print("MERGE REJECTED - %d constraint violations:" % len(problems))
        for p in problems[:20]:
            print("   ", p)
        return 1

    out = Path(args.out)
    manifest = write_corpus(merged, out)
    back, _ = verify_corpus(out)
    assert len(back) == len(merged), "read-back row count differs from what was written"

    accepted = int(sum(sum(v) for v in merged["accept_vector"]))
    evaluated = int(sum(min(sum(v) + 1, r)
                        for v, r in zip(merged["accept_vector"], merged["k"])))
    combined = dict(sidecars[0])
    combined.update({"merged_from": list(args.shards), "shard": None,
                     "device": sorted({s.get("device") for s in sidecars}),
                     "n_prompts": int(merged["prompt_id"].nunique()),
                     "seconds": round(sum(s.get("seconds", 0) for s in sidecars), 1),
                     "wall_clock_is_a_sum_not_a_measurement": True})
    combined.pop("shard_prompt_digest", None)
    (out / "collection.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print("\n%d records, %d prompts from %d shards"
          % (len(merged), merged["prompt_id"].nunique(), len(frames)))
    print("alpha (sum j / sum min(j+1, k)) = %.4f over %d evaluated positions"
          % (accepted / max(evaluated, 1), evaluated))
    print("content_sha256 %s" % manifest["content_sha256"][:16])
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
