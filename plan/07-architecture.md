# 07 — System Architecture (Phase 5)

**Depends on:** [`05`](05-requirements.md) (what must exist), [`06`](06-experimental-design.md) (what must be measured)
**Governing rule:** every component answers *why does this exist?* and every technology answers *why not the simplest alternative?* Complexity must be earned by a requirement, not by convention.

---

## 1. Shape of the system

`[OURS]` **One Python package, one process, no services.** This is a single-user, single-GPU, batch-size-1 research instrument that runs experiments sequentially and writes files. There is no concurrency to manage, no multi-user state, no availability requirement, and nothing to deploy.

The architecture's real job is not scale — it is **making the six confounds impossible to lose track of.** Every design choice below serves that.

```
specaudit/
├── engine/        speculative decoding loop, KV rollback, rejection sampling
├── models/        loading, quantisation, tokenizer-identity verification
├── policies/      k-selection strategies (the only thing that varies)
├── tracing/       trace schema, writer, provenance capture
├── analysis/      rho, AUC, bootstrap CIs, variance decomposition
├── probe/         linear probe on draft hidden states
├── control/       MLP controller + loss variants
├── audit/         distributional equivalence tests
├── bench/         CUDA-event harness, seeding, warm-up
├── io/            checkpoint, export, session recovery
└── config/        YAML schema, resolution, hashing
app/dashboard.py   Streamlit demo (Tier L only)
configs/*.yaml     one file per experiment
```

---

## 2. Components

| Component | Responsibility | **Why does this exist?** |
|---|---|---|
| **`engine`** | The draft→verify→accept→rollback loop. Owns the rejection sampler and both KV caches. | The correctness core. `[OURS]` It must be **ours, not a library's**, because the project's entire contribution is instrumenting quantities (per-token entropies, `p_target/p_draft`, per-phase timings) that vLLM and TensorRT-LLM deliberately do not expose. Using their SD implementation would make C1 impossible. |
| **`models`** | Load draft + target, apply quantisation, **assert tokenizer identity**, report parameter counts and measured `c`. | Confounds 5 and 6 live here. The tokenizer assertion (FR-15) is cheap and prevents silent corruption of the only thing being measured. |
| **`policies`** | `ar`, `fixed_k`, `oracle_k`, `adaedl`, `speckv_repro`, `adaptive`. One interface: `next_k(signals) -> int`. | **The single axis of variation in every experiment.** Isolating it behind one interface is what lets [`06`](06-experimental-design.md) §3 claim baseline and proposed differ in exactly one thing. |
| **`tracing`** | Append-only per-step records + hidden-state arrays, with full config provenance stamped on every row. | One corpus feeds E5–E8. `[OURS]` A corpus without provenance is worthless — with six confounds, an unlabelled trace cannot be assigned to a cell. |
| **`analysis`** | Spearman ρ, ROC-AUC, bootstrap CIs, BH-FDR correction, between/within variance decomposition. | This **is** C1. Runs on CPU, including over SpecKV's released CSVs (E0.1). |
| **`probe`** | Train and evaluate a linear probe on the draft last hidden state; measure its latency. | C2. Separate from `control` because the probe is a *measurement* (does the signal exist?) while the controller is a *system* (can we exploit it?). Conflating them would let a controller's success hide a weak signal. |
| **`control`** | MLP k-predictor; symmetric and asymmetric losses; train/eval split by prompt. | C3. Asymmetric loss credited to AdaEAGLE. |
| **`audit`** | Exact-match at T=0; TV distance and KS at T>0 against pure target sampling. | C4, and the G1 correctness gate. |
| **`bench`** | CUDA-event timing per phase, seeding, warm-up discard, multi-seed aggregation, run summaries. | Wall-clock is the primary metric; it needs a dedicated, trusted path. `[OURS]` Kept separate from `tracing` so timing runs can execute with tracing **off** (NFR-5) — the instrument must not perturb the measurement. |
| **`io`** | Flush/checkpoint, package a session for export, resume from a partial corpus. | Kaggle sessions are ephemeral ([`04`](04-compute-and-constraints.md) §4). Without this, a dead session costs a week. |
| **`config`** | YAML schema, defaults, resolution, config hashing. | Six confounds cannot be managed as CLI flags. The resolved config is written beside every output. |
| **`app/dashboard.py`** | Live baseline-vs-adaptive decode with tokens/sec, accepted length, k over time. | Departmental demo requirement. **Explicitly not a measurement instrument** — Tier L only, and its numbers never enter results. |

### Deliberately absent

| Not built | Simplest viable alternative that wins |
|---|---|
| Database server | Parquet files. Append-only columnar data, no server, portable across tiers, readable by pandas. |
| REST API / FastAPI | In-process calls. Nothing external consumes the engine. |
| Message queue / task runner | A `for` loop over configs. Experiments are sequential by nature — one GPU. |
| Docker / K8s | Pinned `requirements.txt`. Kaggle and Colab supply the environment. |
| Auth / user accounts | Single user, localhost-bound dashboard. |
| Experiment-tracking service (W&B/MLflow) | JSON run summaries + CSVs. `[OURS]` Defensible either way — but an offline-first format survives a dead Kaggle session and a lost login, and the result set is small enough to read directly. |

---

## 3. Data flow

```mermaid
flowchart TD
    CFG[configs/*.yaml] --> RES[config.resolve + hash]
    RES --> MOD[models.load<br/>quantise · assert tokenizer identity · measure c]
    MOD --> ENG[engine: draft k → verify 1 pass<br/>→ rejection sample → KV rollback]
    POL[policies.next_k] <-->|signals in, k out| ENG
    ENG -->|per-step record| TRC[tracing.writer]
    ENG -->|CUDA events| BEN[bench.timer]
    TRC --> PQ[(traces/*.parquet<br/>+ hidden_states.npy)]
    PQ --> IOX[io.export → Kaggle Dataset → local]
    IOX --> ANA[analysis: rho · AUC · CIs<br/>variance decomposition]
    PQ --> PRB[probe: train + latency]
    PQ --> ORC[oracle_k offline]
    ANA -->|winning signal| CTL[control: MLP + loss variants]
    PRB --> CTL
    CTL -->|trained controller| POL
    ENG --> AUD[audit: exact-match · TV · KS]
    BEN --> RPT[(results/*.csv + run_summary.json)]
    ANA --> RPT
    AUD --> RPT
    RPT --> FIG[figures + paper tables]
    MOD --> DASH[app/dashboard.py<br/>Tier L only]
```

`[OURS]` The loop that matters is **`analysis` → `control` → `policies` → `engine`**. The audit picks the signal; the controller consumes only that signal; the engine executes it. C1 gates C3 by construction — it is not possible to build the controller on an unaudited signal without editing code in two places.

---

## 4. Control flow — one speculation round

1. `policies.next_k(signals)` returns k. *(Timed separately — NFR-1.)*
2. Draft generates k tokens autoregressively, caching `q(x)`, entropy, confidence, margin, hidden state per position.
3. Target verifies all k+1 positions in **one** forward pass, yielding `p(x)`.
4. Rejection sampling walks the k positions: accept token i with `min(1, p_i/q_i)`; on first rejection, resample from normalised `(p − q)₊` and stop.
5. **Roll both KV caches back** to the accepted prefix length.
6. Emit one trace record; update acceptance history.
7. Repeat until EOS or `max_new_tokens`.

`[OURS]` **Step 5 is the highest-risk line of code in the project.** An off-by-one there produces output that still looks fluent while silently violating the losslessness guarantee — the failure is invisible without G1. This is why exact-match at T=0 is a hard halt (NFR-14) rather than a metric, and why the rejection sampler gets a unit test against a brute-force reference on synthetic distributions (NFR-24).

---

## 5. Storage

| Data | Format | Location | Why |
|---|---|---|---|
| Per-step traces | **Parquet** (pyarrow) | `traces/{config_hash}/steps.parquet` | Columnar, compressed, typed; analysis reads columns not rows |
| Hidden states | **`.npy`** memmap, aligned by row index | `traces/{config_hash}/hidden.npy` | `[OURS]` Kept out of Parquet — a 896-dim fp16 vector per row bloats the columnar file and slows every scalar query; ≈88 MB for 50k records as a flat array |
| Resolved config | YAML + hash | `traces/{config_hash}/config.yaml` | Provenance; the hash is the join key |
| Run summaries | JSON | `results/{run_id}/run_summary.json` | NFR-21 |
| Result tables | CSV | `results/*.csv` | Paper tables and figures |
| Trained models | safetensors | `models/controller/`, `models/probe/` | NFR-26 |

**Lifecycle** — traces are immutable once written; analysis never mutates a corpus. A re-run under a changed config produces a new hash directory. `[OURS]` Immutability plus content-hashed directories is the cheapest defence against the classic research failure of analysing a corpus you have since silently overwritten.

---

## 6. Interfaces

Two internal interfaces carry the whole design; both are deliberately narrow.

```python
class KPolicy(Protocol):
    def next_k(self, sig: StepSignals) -> int: ...
    def update(self, outcome: StepOutcome) -> None: ...

@dataclass(frozen=True)
class StepSignals:
    draft_entropy: float
    draft_confidence: float
    draft_margin: float
    accept_history: tuple[int, ...]
    position: int
    draft_hidden: np.ndarray | None
    # NOTE: no target-side field may ever appear here (FR-11)
```

`[OURS]` **`StepSignals` is the leakage guard made structural.** Because `p_target/p_draft` and target entropy are not fields on the type a policy receives, leakage cannot happen by accident — it would require editing the dataclass, which the test in NFR-24 detects. Enforcing the project's central methodological constraint in the type system rather than in a code review is worth the small rigidity.

Trace records carry the full field set including target-side quantities; **`StepSignals` is the restricted view handed to policies.** That separation is the architecture's load-bearing idea.

---

## 7. Failure handling

| Failure | Handling |
|---|---|
| **CUDA OOM** | Reduce context once, retry, then fail loudly with the resolved config logged. Never silently degrade — a run at a different context is a different cell. |
| **Kaggle session death** | `io` flushes every N steps; resume detects a partial corpus and continues. Export as a versioned dataset at session end. |
| **Tokenizer mismatch** | Hard abort at startup (FR-15). |
| **Exact-match < 100% at T=0** | **Halt the project.** Bug, not a result (NFR-14). |
| **NaN / inf entropy** | Guard with epsilon; log and count occurrences. `[OURS]` Silently dropping them would bias the correlation this project exists to measure. |
| **P100 allocated instead of T4** | Detect GPU name at startup; refuse to run a timing experiment and tell the user to restart the session. |
| **Tracing overhead detected (A6)** | Invalidate affected timing runs and re-run with tracing off. |

---

## 8. Security boundaries

`[OURS]` Minimal by construction, and that is the correct answer here rather than a gap:

- **No network service.** The dashboard binds `127.0.0.1` only (NFR-27).
- **No untrusted input.** Prompts come from fixed public benchmark files, not users.
- **Model weights**: safetensors only, from HuggingFace canonical repos; no pickle deserialisation (NFR-26).
- **No secrets** in configs, traces, or the repo (NFR-28). Kaggle API tokens live in the platform's secret store, never in the repository.

Adding authentication, rate limiting, or input sanitisation would be inventing threat surface that does not exist.

---

## 9. What this architecture buys

1. **The six confounds cannot be lost** — provenance is stamped at write time and the config hash is the join key.
2. **Leakage is structurally impossible** — enforced by the type handed to policies, not by discipline.
3. **The audit gates the controller** — the dependency runs one way through `analysis → control → policies`.
4. **The instrument does not perturb the measurement** — `bench` and `tracing` are separable, and A6 verifies it.
5. **A dead cloud session costs minutes, not a week** — checkpoint and resume are first-class.
6. **Nothing is built that no requirement asked for.**
