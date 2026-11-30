# 05 — Requirements (Phase 3)

**Depends on:** [`03-project-definition.md`](03-project-definition.md), [`04-compute-and-constraints.md`](04-compute-and-constraints.md)
**Rule applied:** requirements exist to *implement the methodology, run the experiments, collect the measurements, and demonstrate the system*. Nothing is included to make the project look larger.

---

## 1. Functional Requirements

### 1.1 Core research functionality — the project fails without these

| ID | Requirement | Serves |
|---|---|---|
| **FR-1** | Chain speculative decoding engine: draft proposes k tokens autoregressively; target verifies all k in **one** forward pass. | All |
| **FR-2** | Modified rejection sampling: accept with `min(1, p(x)/q(x))`; on rejection resample from normalised `(p − q)₊`; append one bonus token on full acceptance. **This rule is never modified or made configurable.** | C4, safety |
| **FR-3** | Correct **KV-cache rollback** for *both* models to the accepted prefix length after every verification round. | Correctness |
| **FR-4** | Pluggable k-policy interface with implementations: `fixed_k`, `oracle_k` (offline), `adaptive` (ours), `speckv_repro`, `adaedl`. Policies must be swappable **without touching the engine**. | E2, E5, C3 |
| **FR-5** | Per-step trace logging (schema in [`09`](09-data-api-uml.md)): draft entropy, draft top-1 confidence, draft top-2 margin, draft last hidden state, **target** entropy, per-token accept/reject vector, `p_target`/`p_draft` for each proposed token, recent acceptance history, position index, k used, CUDA-event timings for draft and target passes. | C1, C2, C3 |
| **FR-6** | **Full configuration provenance on every trace record** — model pair, target quantisation, draft quantisation, structure (chain/tree), temperature, top-p, context length, seed, tier, GPU name, library versions. Six confounds means six control columns, minimum. | C1 |
| **FR-7** | Signal audit analysis: Spearman ρ and ROC-AUC per signal per cell, with bootstrap confidence intervals, across the factorial design in [`06`](06-experimental-design.md). | C1 |
| **FR-8** | **Between-cell vs within-cell variance decomposition** of the entropy-acceptance correlation, runnable on both our traces and SpecKV's released `phase2_experiment_results.csv`. | H1a |
| **FR-9** | Linear probe on the draft last hidden state → acceptance, with AUC comparison against scalar features and measured inference latency. | C2 |
| **FR-10** | Draft-length controller: small MLP mapping draft-time features → k, with **symmetric and asymmetric** loss variants (asymmetric credited to AdaEAGLE). | C3 |
| **FR-11** | **Feature-leakage guard**: `p_target/p_draft` and any target-side quantity are logged for analysis but **structurally excluded** from every controller and probe feature set. Must be enforced by code and covered by a test that fails if a target-side field reaches a policy. | Validity |
| **FR-12** | Distributional-equivalence auditor: exact-match rate at T=0; total-variation distance and Kolmogorov–Smirnov tests at T>0 against pure target sampling on matched prompts and seeds. | C4 |
| **FR-13** | Benchmark harness: CUDA-event timing, warm-up iterations discarded, ≥3 seeds, reports mean ± std. | All wall-clock |
| **FR-14** | Vanilla autoregressive decoding path (no speculation) as the reference floor. | E2 |

### 1.2 Supporting functionality — needed to run the work reliably

| ID | Requirement | Why it is not optional |
|---|---|---|
| **FR-15** | **Tokenizer-identity verification at startup** — assert draft and target vocabularies are identical; abort otherwise. | `[OURS]` Vocabulary mismatch silently corrupts acceptance statistics, which are the entire measurement. Cheap check, catastrophic failure mode. |
| **FR-16** | Trace checkpoint + export: flush to disk every N steps; package a session's traces for export as a versioned dataset; resume from a partial corpus. | Kaggle sessions are ephemeral ([`04`](04-compute-and-constraints.md) §4). A lost corpus costs a week. |
| **FR-17** | Deterministic seeding across Python, NumPy, and PyTorch (CPU + CUDA), recorded in the trace. | C4 needs matched-seed comparison; reproducibility needs it generally. |
| **FR-18** | Config-file-driven runs (single YAML per experiment) with the resolved config written into the output directory. | Six confounds are unmanageable via CLI flags; provenance must be automatic. |
| **FR-19** | Workload loaders for GSM8K, MATH, MT-Bench, HumanEval with a fixed prompt subset and fixed ordering. | Comparability across runs and tiers. |
| **FR-20** | Structured run logging (config hash, step counts, timings, warnings) to a per-run log file. | Diagnosing a bad corpus after the fact. |

### 1.3 Optional functionality — build only if time permits

| ID | Requirement | Condition |
|---|---|---|
| **FR-21** | Streamlit dashboard: live baseline-vs-adaptive decode on the Tier L pair, showing tokens/sec, accepted length, k over time, and per-step accept/reject. | Required for the departmental demo; runs on Tier L only. **Not a measurement instrument.** |
| **FR-22** | Tree-structured speculation path. | Only to reproduce the Acceptance Dynamics anchor cell (confound #4). Not a system contribution. |
| **FR-23** | AdaEAGLE baseline. | Requires EAGLE infrastructure; drop if M8 is tight. The loss ablation (FR-10) covers the credited part. |
| **FR-24** | Figure-generation scripts producing paper-ready plots from result CSVs. | Nice-to-have until writing starts; then mandatory. |

---

## 2. Non-Functional Requirements

`[OURS]` **No performance target below is invented.** Values are either measured, taken from a cited paper, or marked **TBD — determined during baseline experimentation.**

### 2.1 Performance and latency

| ID | Requirement | Value | Basis |
|---|---|---|---|
| **NFR-1** | Controller inference overhead per decision | **< 0.5 ms** | Proposal budget; SpecKV reports 0.34 ms for a comparable MLP — so the budget is known-achievable |
| **NFR-2** | Probe inference overhead per step | **TBD** — target ≤ NFR-1, measured with CUDA events in M5 | Not yet measured |
| **NFR-3** | End-to-end speedup, adaptive vs vanilla AR, Tier C headline pair, **on [`06`](06-experimental-design.md) §6's four workloads at equal weight, prompts fed raw (no chat template)** | **≥ 1.5×** at best-fixed-k | Proposal gate; `[OURS]` applies to **Tier C only** — Tier L's c ≈ 0.33 caps IF near 1.2× by construction. Corpus and format added 28 Aug 2026; **the threshold is unchanged** — see the amendment note below |

> ⛔ **SUPERSEDED, 28 Aug 2026 — the headline pair is re-measured and this gate is REACHABLE.**
> `[FACT]` `c` = **0.201** at INT8, not 0.619. With `b(k)` measured (1.20–1.44), best-fixed-k IF is
> **1.68× at α=0.80, 2.07× at α=0.90, 2.43× at α=0.95**, and the 1.5× gate clears for
> **α ≥ 0.743** — see [`14`](14-m2-cost-ratio.md) §4a and
> [`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md).
>
> **NFR-3 IS MET on the specified corpus — decisively — and it FAILS on MT-Bench.**
> `[FACT]` Measured 28 Aug (version 14) on [`06`](06-experimental-design.md) §6's four workloads,
> 24 prompts each, indices recorded, digest `5350891e88557e59`. At best-fixed-k = **4**:
> **IF = 1.697**, two-sided 95% CI **[1.612, 1.784]**, P(IF > 1.5) = **100%**. On the two
> **primary** workloads alone (GSM8K + MATH): **1.771**.
> [`../docs/audits/workloads-nfr3-2026-08-28.md`](../docs/audits/workloads-nfr3-2026-08-28.md).
>
> `[OURS]` **Decisively** is used deliberately: the *two-sided* interval clears the gate, so this
> verdict does not depend on the one-sided/two-sided question that qualified the earlier pilot
> result (α = 0.80, IF = 1.643, CI [1.494, 1.794], recorded in
> [`../docs/audits/alpha-and-nfr3-2026-08-28.md`](../docs/audits/alpha-and-nfr3-2026-08-28.md)).
>
> **Two clauses travel with it, and neither is optional.**
> 1. **MT-Bench fails: 1.398, CI [1.242, 1.575], P(IF > 1.5) = 13.5%.** GSM8K (1.712), MATH
>    (1.835) and HumanEval (1.947) all clear with their whole intervals above the gate; the chat
>    control does not. The pooled pass is real and so is the failure inside it.
> 2. ~~**The most likely alternative explanation is untested.**~~ **TESTED 28 Aug and REJECTED.**
>    `[FACT]` Applying the chat template moves MT-Bench 1.398 → 1.509 — onto the gate, not over
>    it — with a paired 95% CI of [−0.024, +0.266] spanning zero, and P(IF > 1.5) = 56% even
>    templated. MT-Bench's failure is a property of the **workload**.
>    [`../docs/audits/chat-template-2026-08-28.md`](../docs/audits/chat-template-2026-08-28.md).
> 3. **Prompt format must be stated wherever this verdict is.** `[FACT]` The same experiment found
>    the template significantly **helps** MATH (+0.244) and GSM8K (+0.190) and significantly
>    **hurts** HumanEval (−0.236) — up to **±0.24 in IF**, comparable to NFR-3's whole margin.
>    `[OURS]` NFR-3 passes in both conditions (1.697 raw, 1.774 templated), so the gate's verdict
>    does not turn on it — but a speedup quoted without its prompt format is under-specified, and
>    this requirement should name the format alongside the corpus.
>
> ✅ **AMENDED 28 Aug 2026 — NFR-3 now names its corpus AND its prompt format. The threshold is
> untouched.** `[OURS]` As written the requirement specified a pair and a number and nothing else,
> and both missing clauses are now **measured to change the answer**: the corpus by **0.55 in IF**
> across workloads (1.398 MT-Bench to 1.947 HumanEval) and the format by up to **0.24** (§3 of the
> chat-template audit). A gate that names neither is not a testable requirement — it is a number
> attached to whichever prompts the person quoting it happened to run.
>
> **What it now names, and why each choice is the unflattering one.**
>
> | clause | chosen | the alternative, and what it would have given |
> |---|---|---|
> | corpus | **all four workloads, equal weight** → **1.697** | primaries only (GSM8K + MATH) → **1.771** |
> | format | **raw, no chat template** → **1.697** | templated → **1.774** |
>
> `[OURS]` **Both clauses were fixed after the numbers were known, so both were chosen against the
> project's interest, deliberately.** Naming the primaries alone is defensible on the experimental
> design's own terms — [`06`](06-experimental-design.md) §6 designates GSM8K and MATH primary and
> the other two controls, and letting a control decide a gate is a category error — and it is also
> the higher number. When a principled argument and self-interest point the same way after the data
> is in, the argument cannot be audited, so the conservative reading is taken instead and the
> primaries figure is recorded as secondary rather than as the gate. The same reasoning picks raw
> over templated. **NFR-3 passes under all four combinations** (1.697 / 1.771 / 1.774 / 1.987), so
> nothing whatever turns on the choice — which is precisely why it was safe to make it this way,
> and why it would not have been safe to make it the other way.
>
> `[FACT]` **Secondary figures, reported but not gating:** primaries only **1.771** (CI
> [1.690, 1.855]); templated **1.774** (CI [1.687, 1.863]); templated primaries **1.987**.
>
> `[OURS]` **This is contribution C5's argument turned on ourselves.** The complaint this project
> makes about the literature is that speedups are reported without the conditions that produced
> them. NFR-3 was such a number for four months. It is not enough to amend it quietly.
>
> The struck-through arithmetic below is kept because it was cited in four files.
>
> ~~⚠ **CORRECTION, 27 Aug 2026 — this gate is currently unreachable.**~~ `c` for the headline
> pair is **measured at 0.619**, not the assumed 0.07 ([`14`](14-m2-cost-ratio.md)). Best-fixed-k
> IF is then **1.29× at α=0.95** and **0.98× at α=0.60** — below 1.0, i.e. slower than not
> speculating. Clearing 1.5× would need `c ≤ 0.323` at α=0.80, **1.9× cheaper than measured**.
> `[OURS]` Retained unchanged rather than quietly relaxed: a gate edited to match the result it
> failed is not a gate.
>
> ~~**DECIDED 27 Aug 2026 — NFR-3 is recorded as NOT MET, and the reason becomes a contribution.**~~
> **REOPENED 28 Aug 2026.** `[OURS]` The three numbered points below survive intact and are the
> reason this block is kept rather than rewritten — especially point 1's principle, that a gate
> edited to match the result it failed is not a gate. **The threshold has not moved and will not.**
> What changed is only the verdict applied to it, and the premise underneath: "measurement shows no
> pair on this hardware reaches it" was true of a measurement since withdrawn. C5's cost-ratio leg
> must be restated accordingly ([`03`](03-project-definition.md) §7), and its depth leg **did not
> reproduce** on this pair — layer ratio 0.857 against `c` = 0.201.
>
> **The 27 Aug decision, as recorded then:**
> The gate assumed `c = 0.07`; measurement shows no pair on this hardware reaches it. The project
> reports **why** the speedup is unavailable — at batch 1 the cost ratio tracks depth, not
> parameter count, so optimal draft length collapses to 1–2 and adaptive-γ selection has almost
> no range to work in. That is [`03`](03-project-definition.md) §7 **C5**.
>
> `[OURS]` Three things follow, and they are the point of keeping the gate visible:
> 1. **NFR-3 stays in this table as a failed gate**, with its original threshold. The failure is
>    evidence for C5, so hiding it would remove the evidence.
> 2. **No speedup claim is made anywhere in the project** that is not backed by a measured `c`.
> 3. **If [`14`](14-m2-cost-ratio.md) §5's depth hypothesis is confirmed and a shallow-draft or
>    CUDA-graph configuration later clears 1.5×, that is a NEW result under the corrected cost
>    model** — not a retroactive pass of this gate.
| **NFR-4** | Adaptive vs **best-fixed-k** wall-clock gain | **TBD — determined during baseline experimentation.** Bounded above by the oracle-k gap measured in E3. | The honest target cannot be set before the ceiling is known |
| **NFR-5** | Trace-logging overhead | Must not distort timing: logging is buffered, hidden states copied asynchronously, and **timing runs are executed with tracing disabled** | `[OURS]` Instrumentation that changes the measurement is a classic self-inflicted error here |

### 2.2 Throughput and scale

| ID | Requirement | Value |
|---|---|---|
| **NFR-6** | Trace corpus size | **≥ 50,000 step records** across 4 workloads (proposal target; ≈1,000 prompts at ~50 steps each) |
| **NFR-7** | Trace collection wall-time | **≤ 12 h** per full corpus — one Kaggle session |
| **NFR-8** | Batch size | **1** throughout — in scope by design |
| **NFR-9** | Context length | **1024** on Tier L; **2048–4096** on Tier C. Fixed within any comparison. |

### 2.3 Resource usage

| ID | Requirement | Value |
|---|---|---|
| **NFR-10** | Tier L peak VRAM | **≤ 3.2 GB** (4096 MiB card, ~0.4–0.8 GB reserved by the desktop) |
| **NFR-11** | Tier C peak VRAM | **≤ 15 GB** (16 GB T4, headroom for fragmentation) |
| **NFR-12** | Trace corpus on disk | **TBD** — estimated ≈ 90 MB for 50k records at hidden size 896, fp16; measured at M3 |
| **NFR-13** | System RAM | ≤ 12 GB of 16 GB during local analysis |

### 2.4 Reliability

| ID | Requirement |
|---|---|
| **NFR-14** | **Exact-match rate at T=0 must be 100%.** Any deviation is an implementation bug — almost certainly KV rollback — and **halts the project until fixed**. Not a tunable threshold. |
| **NFR-15** | A run must survive OOM by reducing context and retrying once, then fail loudly with the config recorded. Silent degradation is forbidden. |
| **NFR-16** | Trace writes are atomic per flush; a killed session must leave a readable partial corpus. |

### 2.5 Reproducibility

| ID | Requirement |
|---|---|
| **NFR-17** | Every reported number regenerable from a config file + seed + a pinned environment, with **no manual steps**. |
| **NFR-18** | Pinned dependency versions (`requirements.txt` with exact pins); versions recorded in each trace. |
| **NFR-19** | **Wall-clock numbers from a single tier and, where possible, a single session.** Tier L timings never appear in results — sm_86 has bf16 and FlashAttention-2, the T4 (sm_75) has neither. |
| **NFR-20** | Released artifacts on completion: engine code, configs, trace corpus (or a regeneration script), analysis notebooks, result CSVs. `[OURS]` SpecKV released theirs, which is what makes reproducing them possible; we owe the next person the same. |

### 2.6 Observability

| ID | Requirement |
|---|---|
| **NFR-21** | Every run emits a machine-readable summary (JSON): resolved config, step counts, all metrics with mean ± std, environment. |
| **NFR-22** | Timing breakdown per step: draft time, target time, controller time, logging time — separable, since NFR-1 cannot be verified otherwise. |

### 2.7 Maintainability and testability

| ID | Requirement |
|---|---|
| **NFR-23** | Engine, policy, tracing, and analysis are separate modules; a new k-policy requires **no engine change**. |
| **NFR-24** | Unit tests for: rejection-sampling correctness against a brute-force reference on synthetic distributions; KV rollback invariants; the leakage guard (FR-11); tokenizer identity (FR-15). |
| **NFR-25** | An end-to-end smoke test runnable on Tier L in **< 5 minutes** covering engine → trace → analysis. |

### 2.8 Security

| ID | Requirement |
|---|---|
| **NFR-26** | Load model weights in **safetensors** format only; no `pickle`-backed checkpoints from untrusted sources. |
| **NFR-27** | The dashboard binds to **localhost only** and is never exposed publicly. There is no authentication because there is no multi-user surface — `[OURS]` adding auth here would be exactly the invented complexity the brief forbids. |
| **NFR-28** | No credentials, tokens, or personal data in configs, traces, or the repository. |

---

## 3. Explicitly excluded

`[OURS]` Recorded so scope creep has to argue against a written decision:

| Excluded | Why |
|---|---|
| REST API / FastAPI service | Nothing consumes it; the dashboard runs in-process |
| Database server (Postgres/Mongo) | Traces are append-only columnar data — Parquet is strictly better and needs no server |
| Message broker, task queue, Celery | One process, one GPU, sequential experiments |
| Docker / Kubernetes | Kaggle and Colab supply the environment; a pinned `requirements.txt` gives reproducibility |
| User accounts, auth, RBAC | Single-user research tool |
| Multi-GPU / distributed training | Out of scope per [`03`](03-project-definition.md) §8 |
| Model training or distillation | Out of scope; only a few-hundred-parameter controller is trained |
| CI/CD pipeline | `[OURS]` A GitHub Action running the unit tests is cheap and worth it. A deployment pipeline is not — nothing deploys. |
