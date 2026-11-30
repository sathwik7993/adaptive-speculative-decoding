"""Trace corpus write/read and the session-export round trip.

Two constraints from the plan are enforced here rather than trusted:

- **ADR-0002**: records store PER-TOKEN ARRAYS. No aggregate is ever written. Means,
  maxima, minima and step acceptance rates are derived at analysis time.
- **plan/04 section 4**: Kaggle sessions are ephemeral. A corpus that is not exported and
  verified before the session dies costs a week.

`p_target_over_draft` is logged for offline analysis and is a leakage hazard
(CONTEXT.md, "Leakage"). It must never reach a controller feature set.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Per-token array columns. Variable length: k varies per step.
#
# `[OURS]` The target side is here because plan/06 section 7 spends its design budget on
# one claim - that ENTROPY SIDE and AGGREGATION are free, computed offline from a single
# corpus. They are free only if both sides are written per token. The first version of
# this schema carried the draft side alone, which would have turned a free factor into a
# re-run of every cell, discovered after the corpus was paid for. `draft_margin` is here
# for the same reason: top-2 margin is one of the seven signals section 7 evaluates in
# every cell and it cannot be recovered from entropy or confidence.
ARRAY_COLUMNS = ["draft_entropy", "draft_confidence", "draft_margin",
                 "target_entropy", "target_confidence", "target_margin",
                 "accept_vector", "proposed_tokens", "p_target_over_draft",
                 "p_target_over_draft_sampling"]

# Provenance. Six confounds means these are control variables, not metadata.
#
# `prompt_id` is load-bearing, not descriptive: every interval this project reports is a
# CLUSTER bootstrap over prompts, so a corpus without a prompt identity cannot produce a
# confidence interval at all. `step_start_pos` makes POSITION a column rather than a
# reconstruction from step and n_accepted.
PROVENANCE = ["run_id", "step", "k", "model_pair", "target_quant", "draft_quant",
              "temperature", "structure", "tier", "workload", "seed", "context_len",
              "prompt_id", "prompt_len", "step_start_pos"]

FORBIDDEN_AGGREGATES = ["mean_draft_entropy", "max_draft_entropy",
                        "min_draft_confidence", "mean_draft_confidence",
                        "mean_target_entropy", "max_target_entropy",
                        "min_target_confidence", "mean_target_confidence",
                        "acceptance_rate"]

# Which side of the speculation each signal comes from. The split is the leakage
# boundary (CONTEXT.md, "Draft-time-available"), enforced by `controller_features`.
DRAFT_SIDE = ["draft_entropy", "draft_confidence", "draft_margin"]
TARGET_SIDE = ["target_entropy", "target_confidence", "target_margin",
               "p_target_over_draft", "p_target_over_draft_sampling"]


def controller_features(columns):
    """The columns a run-time controller may legally read, or a refusal naming the rest.

    `[FACT]` Measured on the Tier L pilot, 7 Sep 2026: at temperature 0,
    `p_target_over_draft * draft_confidence == target_confidence` reconstructs the accept
    vector on **342 of 345** evaluated positions (99.13%). All three columns are logged.

    `[OURS]` So the hazard is not the one column CONTEXT.md names. A controller does not
    need `p_target/p_draft` to cheat; it needs any two target-side columns and a little
    arithmetic. At greedy this is not a statistical leak at all - acceptance is a
    deterministic function of the two distributions - so the boundary has to be drawn at
    the SIDE, not at a column.

    It refuses rather than filters. Silently dropping an illegal feature would let a
    feature set that looks strong on paper quietly become a different, weaker one, and
    the ablation table would report the wrong thing.
    """
    illegal = [c for c in columns if c in TARGET_SIDE]
    if illegal:
        raise ValueError(
            "target-side columns cannot be controller features: %s. They are logged for "
            "ANALYSIS (plan/06 s7, ablation A5) and are unavailable at draft time by "
            "construction. At T=0 two of them recover the accept vector exactly."
            % ", ".join(illegal))
    return list(columns)


# Every per-token array a trace record carries, and where it comes from on a StepOutcome.
_RECORD_FIELDS = {
    "draft_entropy": "entropy",
    "draft_confidence": "confidence",
    "draft_margin": "margin",
    "target_entropy": "target_entropy",
    "target_confidence": "target_confidence",
    "target_margin": "target_margin",
    "accept_vector": "accept_vector",
    "proposed_tokens": "proposed_tokens",
    "p_target_over_draft": "p_target_over_draft",
    "p_target_over_draft_sampling": "p_target_over_draft_sampling",
}


def trace_record(outcome, **provenance):
    """One StepOutcome plus its configuration becomes one trace record.

    Refuses an untraced outcome. `[OURS]` That refusal is the point: a collection run
    that quietly wrote records with no target side would SUCCEED, and the corpus would
    read as complete until someone tried to compute the entropy-side factor months later.
    A missing column is only cheap while the GPU time has not been spent.
    """
    missing = [c for c, f in _RECORD_FIELDS.items() if getattr(outcome, f, None) is None]
    if missing:
        raise ValueError(
            "outcome was not traced - no %s. Call the step with trace=True; a corpus "
            "written without the target side cannot answer plan/06 s7's entropy-side "
            "factor and the run would have to be paid for again."
            % ", ".join(sorted(missing)))
    absent = [c for c in PROVENANCE if c not in provenance]
    if absent:
        raise ValueError("missing provenance: %s" % ", ".join(absent))

    row = {c: provenance[c] for c in PROVENANCE}
    k = int(provenance["k"])
    for col, field in _RECORD_FIELDS.items():
        values = np.asarray(getattr(outcome, field))
        if values.shape != (k,):
            raise ValueError("%s has shape %s, expected (%d,)" % (col, values.shape, k))
        row[col] = values.tolist()
    return row


def make_dummy_corpus(n_steps=2000, seed=0):
    """A corpus with the real schema and fake numbers, for drilling the export loop."""
    rng = np.random.default_rng(seed)
    rows = []
    for step in range(n_steps):
        k = int(rng.integers(1, 9))
        accept = rng.random(k) < 0.65
        n_acc = int(np.argmin(accept)) if not accept.all() else k
        rows.append({
            "run_id": "dummy-drill",
            "step": step,
            "k": k,
            "model_pair": "qwen2.5-0.5b->7b",
            "target_quant": "int8",
            "draft_quant": "fp16",
            "temperature": 0.0,
            "structure": "chain",
            "tier": "C",
            "workload": "gsm8k",
            "seed": seed,
            "context_len": 2048,
            "prompt_id": "gsm8k:%d" % (step % 20),
            "prompt_len": 41,
            "step_start_pos": 41 + step,
            "draft_entropy": rng.random(k).astype(np.float32).tolist(),
            "draft_confidence": rng.random(k).astype(np.float32).tolist(),
            "draft_margin": rng.random(k).astype(np.float32).tolist(),
            "target_entropy": rng.random(k).astype(np.float32).tolist(),
            "target_confidence": rng.random(k).astype(np.float32).tolist(),
            "target_margin": rng.random(k).astype(np.float32).tolist(),
            # accept_vector is a prefix of 1s then 0s: acceptance stops at first reject.
            "accept_vector": ([1] * n_acc + [0] * (k - n_acc)),
            "proposed_tokens": rng.integers(0, 150000, size=k).tolist(),
            "p_target_over_draft": rng.random(k).astype(np.float32).tolist(),
            "p_target_over_draft_sampling": rng.random(k).astype(np.float32).tolist(),
        })
    return pd.DataFrame(rows)


def check_constraints(df):
    """Write-time assertions. Cheap, and they run on every write."""
    problems = []
    for col in FORBIDDEN_AGGREGATES:
        if col in df.columns:
            problems.append("aggregate column written, violates ADR-0002: %s" % col)
    for col in PROVENANCE + ARRAY_COLUMNS:
        if col not in df.columns:
            problems.append("missing required column: %s" % col)
    if problems:
        return problems
    for i, r in df.iterrows():
        k = r["k"]
        for col in ARRAY_COLUMNS:
            if len(r[col]) != k:
                problems.append("row %d: len(%s)=%d != k=%d" % (i, col, len(r[col]), k))
        acc = list(r["accept_vector"])
        n_acc = sum(acc)
        if not 0 <= n_acc <= k:
            problems.append("row %d: n_accepted=%d outside [0, %d]" % (i, n_acc, k))
        # Acceptance stops at the first rejection, so the vector is 1s then 0s.
        if acc != sorted(acc, reverse=True):
            problems.append("row %d: accept_vector is not a prefix of ones: %s" % (i, acc))
    return problems


def content_digest(df):
    """A hash of the DATA, independent of how Parquet serialised it.

    pyarrow 12 and pyarrow 23 write the same corpus to different bytes, so a file hash
    cannot answer "is this still the data I collected?" across environments. This can.
    Columns are hashed in sorted order so column ordering cannot change the result.
    """
    h = hashlib.sha256()
    for col in sorted(df.columns):
        h.update(col.encode("utf-8"))
        series = df[col]
        if col in ARRAY_COLUMNS:
            for value in series:
                arr = np.asarray(value)
                arr = arr.astype(np.float64) if arr.dtype.kind == "f" else arr.astype(np.int64)
                h.update(arr.tobytes())
        else:
            for value in series:
                h.update(repr(value).encode("utf-8"))
    return h.hexdigest()


def write_corpus(df, out_dir):
    """Write the corpus plus a manifest carrying a content hash of the data."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = check_constraints(df)
    if problems:
        raise ValueError("corpus failed write-time constraints:\n  " +
                         "\n  ".join(problems[:10]))
    path = out_dir / "steps.parquet"
    df.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"n_steps": len(df),
                "sha256": digest,                       # bytes on disk: detects transit damage
                "content_sha256": content_digest(df),   # the data: stable across writers
                "columns": list(df.columns), "bytes": path.stat().st_size}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def verify_corpus(out_dir, strict_bytes=True):
    """Re-read after a round trip and prove nothing changed.

    This is what makes the export drill meaningful: an export you have not read back is
    not a backup.

    Two distinct failures are separated deliberately:
      - content_sha256 differs -> the DATA changed. Always fatal.
      - sha256 differs but content matches -> the file was re-encoded (e.g. a different
        pyarrow). Fatal only when strict_bytes, which is what a transit check wants.
    """
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    path = out_dir / "steps.parquet"
    df = pd.read_parquet(path)

    expected = manifest.get("content_sha256")
    if expected is not None and content_digest(df) != expected:
        raise ValueError("content_sha256 mismatch: the corpus DATA changed")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["sha256"] and strict_bytes:
        raise ValueError("sha256 mismatch: file bytes changed in transit "
                         "(data is intact; pass strict_bytes=False if the corpus was "
                         "legitimately re-encoded by a different writer)")
    if len(df) != manifest["n_steps"]:
        raise ValueError("row count changed: %d != %d" % (len(df), manifest["n_steps"]))
    problems = check_constraints(df)
    if problems:
        raise ValueError("corpus violates constraints after round trip:\n  " +
                         "\n  ".join(problems[:10]))
    return df, manifest
