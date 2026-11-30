# Adaptive Speculative Decoding — Draft-Side Acceptance Signals

The domain language for a B.Tech major project auditing which draft-time signals predict token acceptance in speculative decoding, and building a per-step draft-length controller on the vindicated signal.

This file is a glossary. Design lives in `plan/`, decisions in `docs/adr/`.

## Core mechanism

**Draft**:
The small model that proposes tokens. Its outputs are the only signals a run-time controller may read.
_Avoid_: draft model (when used as a modifier), proposer, small model

**Target**:
The large model whose output distribution the system must reproduce exactly.
_Avoid_: base model, verifier, large model

**Speculation length (k)**:
The number of tokens the draft proposes before the target verifies them. Written **k** in our own text; **γ** appears only when quoting a paper that uses it.
_Avoid_: gamma, γ, lookahead, window size

**Pure target decoding**:
Decoding from the target alone using its **raw softmax**, with every logits post-processor
disabled. The reference the G1 exact-match gate compares against. Not the same as
`model.generate()`, which applies the repo's shipped `generation_config` — see ADR-0004.
_Avoid_: baseline decoding, vanilla decoding, target-only generation

**Acceptance rule**:
Modified rejection sampling, which makes output provably identical to the target's own sampling. **Never modified by this project** — that exclusion is the safety property: a bad controller costs time, never correctness.
_Avoid_: verification rule, acceptance criterion

**Speculation step**:
One cycle of draft proposal, target verification, and rollback. The unit a trace record describes.
_Avoid_: iteration, round, decode step

**Prompt-lookup drafting**:
Proposing, at no model cost, the tokens that followed the most recent earlier occurrence of the context's last n tokens (n from 4 down to 2). Defined by `specaudit.ngram.lookup`; `NgramIndex` is its incremental form (same proposals, constant work per token). The target verifies every copied token, so a wrong copy costs time, never correctness.
_Avoid_: copy drafting, PLD (both survive in code and result labels as `copy` / `PLD alone`)

## Signals

**Signal**:
A scalar or vector read at draft time and offered to the controller as a predictor of acceptance.
_Avoid_: feature (reserve "feature" for the controller's assembled input vector), predictor

**Draft-time-available**:
Computable before the target forward pass. The boundary that defines what a controller may legally use; enforced structurally, not by discipline.
_Avoid_: online, runtime-available

**Leakage**:
Any target-side quantity reaching the controller. `p_target/p_draft` is the canonical hazard: it is the strongest known predictor and is unavailable at draft time by construction, so it is logged for analysis and structurally excluded from every feature set. **The boundary is the SIDE, not that column** — measured 7 Sep 2026: `p_target_over_draft x draft_confidence == target_confidence` recovers the accept vector on 99.13% of evaluated positions at T=0, so excluding one column leaves the hazard open. `specaudit.corpus.controller_features()` refuses every target-side column.
_Avoid_: contamination, cheating

**Extremal signal**:
The worst-case value within a speculation step — `min_draft_confidence`, `max_draft_entropy`. Distinct from the mean signals because their between-cell and within-cell behaviour diverges sharply. SpecKV's own feature importances rank them 1st (30.0%) and 2nd (24.1%).
_Avoid_: worst-case feature, min/max features

## Measurement

**Signal–acceptance correlation**:
The correlation between one signal and acceptance. **Always written with its sign, its statistic, and its aggregation.** Entropy is **negative**, confidence is **positive**. Quoting a bare magnitude is what produced this project's sign error.
_Avoid_: ρ unqualified, "the correlation"

**Predictor correlation**:
The correlation between a trained model's predicted acceptance and actual acceptance — a multi-feature model-fit statistic, not a signal property. SpecKV's MLP-16 reports 0.685. Never comparable to a signal–acceptance correlation.
_Avoid_: ρ, accuracy, model correlation

**Aggregation**:
Whether a measurement is **per-token** (one observation per proposed token, binary outcome) or **step-aggregated** (one observation per speculation step, rate outcome). Changes the outcome's type, not merely its precision. The primary surviving explanation for the published magnitude gap.
_Avoid_: granularity, resolution

**Cell**:
One combination of controlled dimensions — model pair × temperature × aggregation × side, and so on. The unit the audit reports.
_Avoid_: configuration, condition, setting

**Between-cell / within-cell**:
Between-cell variation is across cell means; within-cell is inside a fixed cell. Only within-cell signal is exploitable by a run-time controller. On SpecKV's released data, acceptance variance is **10.3% between / 89.7% within**.
_Avoid_: inter/intra, global/local

**Anchor cell**:
A cell reproducing a published configuration, used to calibrate our instrument against that paper's reported number. SpecKV's anchor is already banked: its Table 2 reproduces exactly (d = 0.000) from released data.
_Avoid_: control cell, reference cell, baseline cell

**Tie-breakable position**:
A position where the target's own top-2 logits are closer together than the numerical
difference between computation paths (~0.05 at fp16). Argmax there is a coin flip, so a
divergence at one is not a defect. ~3% of greedy positions. See ADR-0005.
_Avoid_: near-tie, numerical noise, floating-point error

**Trace record**:
One row describing one speculation step, carrying per-token signal arrays, the accept vector, and full configuration provenance. Aggregates are derived offline, never written.
_Avoid_: log entry, sample, observation

**Best-fixed-k**:
The strongest constant k for a given configuration — the honest comparator for any controller. Default k=4 is not a baseline.
_Avoid_: baseline, fixed baseline

**Oracle-k**:
The offline upper bound from choosing k with hindsight over collected traces. Bounds what any controller could achieve; a small oracle gap kills the controller before it is built.
_Avoid_: upper bound, ceiling, optimal-k

**Cost ratio (c)**:
Draft forward pass time ÷ target forward pass time. Measured with CUDA events, never estimated from parameter counts. Every improvement-factor calculation depends on it.
_Avoid_: speed ratio, draft cost

## Compute

**Tier L**:
The local RTX 3050 (4 GB, sm_86). Development, correctness, offline analysis, and the demo. **Its timings never appear in results.**
_Avoid_: local, laptop, dev machine

**Tier C**:
Kaggle T4 (16 GB, sm_75). The source of every wall-clock number. Kernel availability differs from Tier L, so the tiers are not comparable.
_Avoid_: cloud, Kaggle, remote

**Backend**:
Which implementation of a component ran: `python` (the reference, always available) or `native` (the optional Rust extension `specaudit_rs`, ADR-0007). Named by `specaudit._native.backend()`, which every timing of a backend records.
_Avoid_: Rust mode, fast path, accelerated
