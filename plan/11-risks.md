# 11 — Risk and Feasibility Review (Phase 9)

**Purpose:** challenge the whole design before implementation starts. Every major risk carries a mitigation and, where possible, an **early-detection signal** — a risk you cannot detect early is a risk you cannot manage.

---

## 1. The single biggest reason this project could fail

> ### Collecting the trace corpus once, wrong — and not discovering it until analysis.

`[OURS]` Not the hardware. Not being scooped. Not the controller underperforming — that outcome is already a publishable finding.

The corpus is a **single point of failure that everything downstream shares.** C1, C2, C3 and C4 all read the same trace records. A missing provenance column, a misaligned hidden-state array, a subtly wrong entropy (computed post-softmax-temperature instead of pre-, say), a leaked target-side feature, or an off-by-one in `accept_vector` would not announce itself. It would produce a corpus that loads cleanly, analyses cleanly, and yields a **confident, wrong reconciliation** — which for a project whose entire contribution is measurement rigour is worse than producing nothing.

The proposal identified this in §5.2: *"a bad trace corpus poisons the entire project."* It is right.

### Early detection

| Signal | When | Cost |
|---|---|---|
| **Pilot corpus of ~2,000 records, run through the *entire* downstream pipeline before scaling** | M4, before the full collection | An afternoon vs a week of Kaggle quota |
| **G1 exact-match at T=0 = 100%** | M1, before any corpus exists | Already a hard halt |
| Write-time constraint assertions (list lengths, `0 ≤ n_accepted ≤ k`, row alignment) | Every write | Negligible |
| Leakage test on `StepSignals` | CI, every push | Negligible |
| Tokenizer-identity assertion | Every run start | Negligible |
| A6: tracing on vs off | M2 | One extra sweep |
| **Anchor-cell agreement** — our reproduction of each paper's own configuration lands near their published ρ | M5 | Free; it is already a planned cell |

`[OURS]` The last row is the strongest check available and it is free. **If our reproduction of SpecKV's exact configuration does not land near ρ ≈ +0.56, and our reproduction of Acceptance Dynamics' does not land near ρ ≈ −0.18, the instrument is wrong — not the papers.** Two independent external calibration points, built into the experimental design rather than bolted on.

---

## 2. Research risk

| Risk | Severity | Mitigation | Early signal |
|---|---|---|---|
| The contradiction dissolves trivially — one dimension explains everything | Low | `[OURS]` **That *is* the result.** "SpecKV's ρ is an aggregation artifact" is a clean, publishable finding, arguably cleaner than a messy multi-factor one. | M5 |
| The audit merely confirms SpecKV | Medium | Still a replication plus a novel decomposition across five further dimensions. Weaker paper, not a failed one. | M5 |
| Both papers are too small/flawed to be worth reconciling | Medium | `[OURS]` Real concern — both are single-author preprints. Defence: the *signal*, not the papers, is what a wider body of work (AdaEDL, GammaTune, DSpark, SVIP, EDSD) depends on. Frame the audit as about the premise, not the two papers. | Reviewer feedback |
| No draft-time signal predicts acceptance at all | Low harm | **This is the negative-result fallback and it is the more interesting paper.** | M5 |

---

## 3. Novelty risk

| Risk | Severity | Mitigation | Early signal |
|---|---|---|---|
| Someone publishes the reconciliation first | **Medium–high** | `[OURS]` The genuine strategic risk. **Monthly arXiv checks** (M-standing practice). Front-loading C1 means the result exists early. If pre-empted, pivot to the reasoning-domain controller and the leakage-bound quantification (A5), neither of which a reconciliation paper would cover. | Monthly check |
| A dimension we claim is uncontrolled turns out to be controlled somewhere | Medium | Verification found all six by reading both full texts; re-check on each monthly sweep | Monthly check |
| Reviewers see the whole thing as incremental | Medium | **Lead with the contradiction, never the controller.** Target workshops where measurement papers are welcome. | Submission |

`[OURS]` The mitigation that actually matters: **the original proposal died from an unverified claim about what did not exist.** That failure mode is now a standing monthly practice, not a one-off check.

---

## 4. Technical risk

| Risk | Severity | Mitigation | Early signal |
|---|---|---|---|
| **KV-cache rollback bug** | **High → Medium** (see note) | Highest-risk code in the project. Brute-force reference test on synthetic distributions; invariant tests; G1 as a hard halt; `speculate_step_uncached` retained permanently as an oracle; `scripts/mutate_rollback.py` proves the oracle test still kills injected defects. | **G1, M1** |
| Feature leakage — target-side info reaching the controller | High | Structural: `StepSignals` cannot carry a target-side field (FR-11); CI test. | CI |
| Tracing distorts the timing it measures | Medium | `bench` and `tracing` separable; timing runs with tracing off; ablation A6. | **A6, M2** |
| Entropy computed inconsistently (pre- vs post-temperature) | **Medium, easy to miss** | `[OURS]` Exactly the class of error this project accuses the literature of. Define once, test against a hand-computed value, log the definition in the schema. | Pilot corpus |
| Tokenizer mismatch corrupts acceptance statistics | High if it happens | Startup assertion, hard abort (FR-15) | Every run |
| Controller overhead eats the gain | Medium | < 0.5 ms budget measured with CUDA events from day one; SpecKV's 0.34 ms proves it is achievable | M7 |

`[OURS]` **Correction, 26 Aug 2026 — the rollback is dangerous in one direction only.** Mutation
testing of `_crop` (`scripts/mutate_rollback.py`) shows:

| Mutant | Outcome |
|---|---|
| no rollback at all | **caught** |
| crops one token too few (one stale entry retained) | **caught** |
| crops one token **too many** (cache left shorter than the committed path) | **survives, correctly** |

`speculate_step` feeds `input_ids[:, cached:]`, so a cache that is too **short** is simply
recomputed — the length is self-healing downward, and an under-crop costs time, never correctness.
Only **over-retention** corrupts, and it fails loudly (a zero-length reshape), not silently. That is
a much better failure mode than this row assumed, and it is why the severity drops. The remaining
risk is not the crop arithmetic but a *silently* stale cache — which is what the oracle test exists
to catch.

`[OURS]` **Also corrected:** a G1 failure is not "almost certainly KV rollback". The measured order
of suspicion is now (1) `generation_config` (ADR-0004, a 30-second check), (2) the noise floor
(ADR-0005), (3) the cache. Both of the first two produced a G1 failure in practice on 26 Aug; the
cache produced none.

---

## 5. Dataset and workload risk

| Risk | Severity | Mitigation |
|---|---|---|
| Benchmark contamination in the target model | Low | Irrelevant — we measure *acceptance*, i.e. draft/target agreement, not task accuracy |
| GSM8K/MATH generations too short for meaningful k variation | Medium | Enforce a minimum `max_new_tokens`; verify step counts per prompt in the pilot |
| Prompt subset unrepresentative | Low | Fixed, recorded subsets; report subset size and selection rule |
| MT-Bench licensing/access friction | Low | All four are public; substitute an equivalent chat set if needed and record the substitution |

`[OURS]` Worth stating for a viva: **contamination does not threaten this project.** A contaminated target still has a well-defined next-token distribution, and acceptance is a property of two distributions agreeing — not of either being correct.

---

## 6. Computational risk

| Risk | Severity | Mitigation | Early signal |
|---|---|---|---|
| Kaggle quota exhausted (30 h/week) | **Medium–high** | Weekly quota log; corpus collected once (pilot-first); Tier L absorbs all development and analysis; AdaEAGLE optional precisely as quota relief | Weekly |
| Session dies mid-collection | High if unmitigated | Checkpoint every N steps; resume from partial; export at session end (FR-16) | M0 dummy-data drill |
| P100 allocated instead of T4 | Low | Detect GPU name at startup; refuse timing runs; restart session | Every run |
| 4 GB VRAM insufficient even for the Tier L pair | Medium | Sized at ≈3.0–3.2 GB with 1024 context; fall back to 512 context or a smaller pair | M1 |
| Free-tier policy changes | Low | Colab T4 as fallback; all configurations fit 16 GB | — |

`[OURS]` Compute stopped being the top risk once verification revealed both papers' actual model pairs. **Neither disputed paper used a large model** — Llama-3.2-3B and Llama-2-7B-GPTQ. What looked like a hardware crisis turned out to be a plan that fits free hardware.

---

## 7. Implementation complexity

| Risk | Severity | Mitigation |
|---|---|---|
| Tree speculation (FR-22) is heavier than expected | Medium | **Optional by design.** If it slips, report 24 cells and note the limitation — do not delay M5. |
| SpecKV reproduction diverges from their reported numbers | Medium | Their code and data are public; if divergence persists, report it as a finding with our configuration stated |
| Dashboard consumes time better spent on results | **Medium** | `[OURS]` A real trap. Time-box it, build it at M8 from working components, and never let it become a measurement instrument. |
| Scope creep into a serving system | Medium | [`05`](05-requirements.md) §3 and [`09`](09-data-api-uml.md) §5 list exclusions in writing so creep must argue against a decision |

---

## 8. Evaluation risk

| Risk | Severity | Mitigation |
|---|---|---|
| Gains within seed noise | **Medium–high** | 3 seeds minimum, mean ± std reported always, paired bootstrap CIs. **A 5% gain with 8% variance is not a gain** — report it as such |
| Cherry-picking cells | High to credibility | [`06`](06-experimental-design.md) is the **pre-registration**; all 26 cells reported including nulls; BH–FDR correction |
| Multiple-comparison inflation (~7 signals × 26 cells) | Medium | BH–FDR across the audit family, stated explicitly |
| Overfitting the controller to the corpus | Medium | Prompt-level train/test split; test-set results only |
| `c` estimated rather than measured, corrupting every IF calculation | Medium | **Measure `c` with CUDA events at M2**; recompute E0.2 afterwards |
| Comparing across tiers | High if it happens | Hard rule (NFR-19); tier recorded on every trace row |

---

## 9. Time risk

| Risk | Severity | Mitigation |
|---|---|---|
| M1 engine takes longer than planned | **High probability** | `[OURS]` Assume it will. KV rollback deserves the time. Buffer: E0 runs in parallel and needs no engine. |
| Coursework, PRC reviews, placements compress the schedule | High | April–May kept as buffer; M5 is the natural PRC-2 deliverable and needs no controller |
| Everything slips and only C1 completes | Medium | **The plan is ordered so this is an acceptable outcome.** C1 alone is a workshop paper. |

`[OURS]` The roadmap's ordering is itself the primary time mitigation: **the headline contribution completes at M5, mid-schedule, with four months to spare.** Everything after M5 improves the paper rather than creating it.

---

## 10. Dependency risk

| Risk | Severity | Mitigation |
|---|---|---|
| HuggingFace model access (gated Llama repos) | **Medium** | `[OURS]` Llama-2 and Llama-3.2 require accepting a licence on HF. **Request access at M0**, not at M4 when a session is running. Qwen and TinyLlama are ungated. |
| Library breakage across versions | Medium | Exact pins; versions recorded per trace |
| bitsandbytes / gptqmodel on the Kaggle image | Medium | Verified at M0 as a gate, not assumed |
| SpecKV repo removed or changed | Low | **Fork and archive it at M0** |
| Kaggle Datasets size limits | Low | ~90 MB per corpus — far inside limits |

---

## 11. Feasibility verdict

**Feasible.** The plan fits free hardware, uses only public data, and its headline contribution is CPU-analysable.

Three properties do most of the de-risking:

1. **No null outcome exists.** Signal works → a faster system. No signal works → a line of published controllers rests on an unsound premise. Both publishable.
2. **The headline completes at M5**, with buffer, and needs no controller.
3. **Two external calibration points are built in** — reproducing each paper's own configuration checks our instrument against their published numbers.

The honest weaknesses, stated plainly: the *method* is incremental and only the *measurement* is novel; the two papers under audit are single-author preprints; and the realistic venue is a workshop, not a main conference track. None of these is disqualifying for a B.Tech major project targeting an IEEE/Scopus-indexed venue — but none should be hidden from a reviewer either.

**The one thing to get right above all others:** collect the corpus once, correctly, after proving the pipeline on a pilot.
