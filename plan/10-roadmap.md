# 10 — Implementation Roadmap (Phase 8)

> **⚠ SUPERSEDED 26 August 2026** by [`12-revised-plan-january.md`](12-revised-plan-january.md).
> This roadmap was written without a stated time budget. The real budget is **solo, ~12 h/week**, and the
> college requires the working project first with the paper afterwards, so delivery is now **degree scope by
> January, paper scope Feb–April**. The M0–M9 windows below are retained for their gate definitions and
> rationale only — **the dates and the contingency ordering are no longer current.**


**Depends on:** all prior phases.
**Ordering principle:** dependencies, not convenience. **The baseline lands before the controller is built**, so "no improvement is measurable" surfaces at month 3 rather than month 6.

`[OURS]` Calendar months below assume a start of late August 2026 and a ~9-month run to a May 2027 submission, leaving April–May as buffer. **PRC-2 / PRC-3 dates are unknown to me** — map them onto this yourself; M5 (the signal audit) is the natural PRC-2 story and M8 the natural PRC-3 one.

---

## Critical path

```
M0 setup ──┬── M1 engine ── M2 baselines ── M3 oracle ── M4 corpus ── M5 AUDIT ──┬── M6 probe ── M7 controller ── M8 audit+baselines ── M9 writing
           │                                                                      │
           └── E0 (CPU-only, parallel from day 1) ─────────────────────────────────┘
```

`[OURS]` **E0 runs in parallel from day one and depends on nothing.** It is CPU-only analysis of public data and could produce a real finding before the engine compiles. It also de-risks M5 by exercising the analysis code against a real dataset months early.

---

## M0 — Setup and the free experiment · *late Aug – mid Sep*

**Objective.** Establish both tiers, and extract everything obtainable from public data before writing engine code.

**Deliverables**
- Repo skeleton, pinned `requirements.txt`, pytest + GitHub Action.
- Kaggle account verified for GPU quota; T4 allocation confirmed; all three configurations from [`04`](04-compute-and-constraints.md) §3 load inside 16 GB.
- Trace export → Kaggle Dataset → local pull loop demonstrated **with dummy data**.
- **E0.1** — between/within-cell variance decomposition of SpecKV's released 5,112 records.
- **E0.2** — realised γ distribution recovered from `phase3_policy_comparison.csv`; wall-clock translation computed.

**Dependencies.** None.

**Validation.** All three model configs load; a dummy corpus survives a session kill and reloads locally; E0.1 and E0.2 produce numbers with bootstrap CIs.

**Definition of done.** A written result for H1a from public data, and a cloud loop proven on data you can afford to lose.

**Risks.** Kaggle verification delays (start immediately); SpecKV's CSVs may lack the fields E0.2 needs — if so, record that and move on, it does not block anything.

---

## M1 — Engine and correctness · *mid Sep – mid Oct*

**Objective.** A correct chain speculative decoder, instrumented.

**Deliverables**
- `engine`, `models`, `policies` (`ar`, `fixed_k`), `tracing`, `config`.
- Rejection sampler with a **brute-force reference test on synthetic distributions**.
- KV rollback for both models, with invariant tests.
- Tokenizer-identity assertion (FR-15); leakage-guard test (FR-11).

**Dependencies.** M0 repo.

**Validation — GATE G1.** **100% exact-match against pure target sampling at T=0**, over ≥200 prompts, both tiers.

**Definition of done.** G1 passes and the smoke test (NFR-25) runs end-to-end in under 5 minutes on Tier L.

**Risks.** `[OURS]` **KV-cache rollback is the highest-risk code in the project.** An off-by-one produces fluent output that silently violates losslessness. Budget for this taking longer than expected; it is the one place where slow and careful is unambiguously correct. Do not proceed past G1 — every downstream result depends on it.

---

## M2 — Baselines and measured `c` · *mid Oct – early Nov*

**Objective.** Establish the honest comparator and the real cost ratios.

**Deliverables**
- Fixed-k sweep k ∈ {1…8} × 4 workloads × 3 seeds on Tier C → **best-fixed-k per workload**.
- **Measured `c`** for all three pairs via CUDA events — not estimated from parameter counts.
- `bench` harness: warm-up discard, per-phase timing, mean ± std, run summaries.
- Ablation A6 (tracing on vs off) — validates that instrumentation does not distort timing.

**Dependencies.** M1 (G1 passed).

**Validation — GATE G2.** ≥1.5× over autoregressive at best-fixed-k on the Tier C headline pair. **GATE A6:** tracing overhead ≈ 0 in timing runs, or all timings are suspect.

**Definition of done.** A best-fixed-k table with error bars, and measured `c` values feeding every subsequent IF calculation — including a corrected E0.2.

**Risks.** If G2 fails, the pair or the engine is wrong — re-check `c` before assuming a bug. Kaggle quota: this is the first quota-hungry milestone; budget ~10 h.

---

## M3 — Oracle ceiling · *early – mid Nov*

**Objective.** Determine whether adaptive-k has headroom **before building a controller.**

**Deliverables.** `oracle_k` computed offline over a pilot corpus; oracle gap over best-fixed-k per workload and per pair.

**Dependencies.** M2 baselines + a pilot corpus from M4's first slice.

**Validation — GATE G3.** Oracle gap measured with CIs.

**Definition of done.** A defensible answer to "how much can *any* controller gain here?"

`[OURS]` **This is the project's most important early decision point and it costs almost nothing** — analysis over traces already collected. If the oracle gap is small on every reachable configuration, **pivot immediately to C1-only**, which is already the headline. That pivot at month 3 is a manageable scope change; the same discovery at month 6, after building a controller, is a crisis.

---

## M4 — Trace corpus · *mid Nov – early Dec*

**Objective.** Collect the corpus every remaining experiment depends on.

**Deliverables**
- **Pilot corpus first: ~2,000 records.** Run the *entire* downstream analysis pipeline on it end to end.
- Then the full corpus: **≥50,000 step records**, 4 workloads, 3 model pairs, 2 temperatures, full provenance.
- Exported as versioned Kaggle Datasets and pulled locally.

**Dependencies.** M1 (G1), M2 (measured `c`).

**Validation — GATE G4.** ≥50k records; every provenance column populated; list-length and row-alignment constraints hold; hidden-state rows align with Parquet rows.

**Definition of done.** A corpus that has already been proven analysable by the pilot.

`[OURS]` **The pilot-first rule is non-negotiable.** The proposal's own §5.2 warns that a bad trace corpus poisons the entire project. Collecting 50k records and *then* discovering a missing column, a misaligned hidden-state array, or a leakage bug costs a week of quota. Running the full pipeline on 2,000 records costs an afternoon.

---

## M5 — The signal audit (C1) · *early Dec – late Jan*

**Objective.** The headline contribution.

**Deliverables**
- The **24-cell core factorial** (entropy side × aggregation × temperature × model pair), with Spearman ρ and ROC-AUC plus bootstrap CIs in every cell.
- OFAT extensions: compression (INT8 vs NF4), structure (chain vs tree).
- Variance decomposition combining our corpus with E0.1.
- BH–FDR correction across the audit family.
- **The deliverable table:** which cell SpecKV measured, which cell Acceptance Dynamics measured, and how much of the +0.56 → −0.18 gap each dimension explains.

**Dependencies.** M4 corpus; analysis code already exercised in M0/E0.1.

**Validation — GATE G5.** All 26 cells reported **including null ones**, per the pre-registration in [`06`](06-experimental-design.md).

**Definition of done.** H1 and H1a answered with confidence intervals. `[OURS]` **A paper exists at this point regardless of what happens next.**

**Risks.** Tree-structure reproduction (FR-22) is the most implementation-heavy cell — if it slips, report the other 24 and note the limitation. Do not delay M5 for it.

---

## M6 — Hidden-state probe (C2) · *late Jan – mid Feb*

**Objective.** Test whether representations carry signal that scalars discard.

**Deliverables.** Linear probe on draft last hidden state; ROC-AUC vs scalar features with CIs; **measured** per-step latency via CUDA events; prompt-level train/test split.

**Dependencies.** M4 corpus, M5 (which signals are worth probing).

**Validation.** Probe AUC vs scalar AUC with CIs; latency against NFR-2.

**Definition of done.** H2 answered. `[OURS]` **Try linear first and stop there if it works** — linear decodability is a stronger, more interpretable claim than an MLP's.

---

## M7 — Controller and ablations (C3) · *mid Feb – late Mar*

**Objective.** Build the controller on the vindicated signal and test it honestly.

**Deliverables.** MLP controller; ablations A1–A5; wall-clock benchmark vs best-fixed-k, 3 seeds, paired bootstrap.

**Dependencies.** M5 (the signal), M6 (the probe), M2 (best-fixed-k), M3 (headroom).

**Validation.** Beats best-fixed-k on GSM8K/MATH with CIs excluding zero; controller overhead < 0.5 ms (NFR-1); **H3's cross-domain prediction** — a larger margin on reasoning than on chat — tested explicitly.

**Definition of done.** H3 answered either way, with A5's leakage bound quantifying what the unavailable signal would have been worth.

**Risks.** Overfitting the corpus — enforce the prompt-level split and report test-set results only. If the gain is inside the seed spread, **say so**; that is a result, not a failure.

---

## M8 — Equivalence audit, live baselines, dashboard · *late Mar – late Apr*

**Objective.** Close C4 and complete the comparison set.

**Deliverables.** Exact-match at T=0; TV distance + KS at T>0; SpecKV reproduction and AdaEDL run live on our hardware, 3 seeds; Streamlit dashboard on Tier L; all figures and paper tables.

**Dependencies.** M7 controller; M0 SpecKV artifacts.

**Validation.** 100% exact-match at T=0 (NFR-14); every baseline number from our own GPU, none quoted from a paper.

**Definition of done.** Complete results set; dashboard demonstrable for the departmental review.

**Risks.** Kaggle quota is tightest here — budget it in M7 and prioritise SpecKV over AdaEAGLE (FR-23 is optional for exactly this reason).

---

## M9 — Writing and submission · *late Apr – May*

**Deliverables.** Paper (lead with the contradiction, never the controller); artifact release per NFR-20 — code, configs, corpus or regeneration script, notebooks, result CSVs; project report and viva deck.

**Validation.** Every number traceable to a config hash and a run summary; every claim carrying its epistemic tag.

**Definition of done.** Submitted, with the artifact public. `[OURS]` SpecKV releasing its data is the only reason this project's reconciliation is possible — release yours.

---

## Standing practices

| Practice | Cadence | Why |
|---|---|---|
| **arXiv prior-art check** | **Monthly** | `[OURS]` The original proposal's fatal error was an unverified claim about what did not exist. This field produced ≥6 relevant papers in H1 2026 alone. |
| Kaggle quota log | Weekly | 30 h/week is the binding resource from M2 |
| Corpus export | End of every session | A dead session must never cost data |
| Update the decision log | On every change to a frozen decision | [`00-INDEX.md`](00-INDEX.md) |

---

## Milestone summary

| M | Window | Gate | If the gate fails |
|---|---|---|---|
| M0 | Aug–Sep | E0 results produced | Not blocking |
| M1 | Sep–Oct | **G1: 100% exact-match at T=0** | **Halt — fix the bug** |
| M2 | Oct–Nov | **G2: ≥1.5× over AR**; A6 clean | Re-check `c`, then the engine |
| M3 | Nov | **G3: oracle headroom** | **Pivot to C1-only** |
| M4 | Nov–Dec | **G4: ≥50k, full provenance** | Re-collect after fixing the pilot |
| M5 | Dec–Jan | **G5: all 26 cells reported** | This is the paper — do not compromise |
| M6 | Jan–Feb | Probe AUC + latency | Report the null; C2 becomes a negative result |
| M7 | Feb–Mar | Beats best-fixed-k | Report honestly; C1 still carries the paper |
| M8 | Mar–Apr | 100% exact-match; live baselines | Halt on exact-match failure |
| M9 | Apr–May | Submitted | — |
