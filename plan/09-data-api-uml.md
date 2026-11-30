# 09 — Data Model, Interfaces, and Design Diagrams (Phase 7)

**Depends on:** [`07`](07-architecture.md) (architecture), [`08`](08-tech-stack.md) (stack)
**Rule applied:** define only the diagrams that communicate something. A diagram that restates a paragraph is not documentation.

---

## 1. Which diagrams are worth drawing

| Diagram | Verdict | Why |
|---|---|---|
| **Sequence** | **Yes — highest value** | One speculation round is inherently a timed interaction between draft, target, sampler and cache. It is the clearest way to show *where the KV rollback happens* — the project's highest-risk step. |
| **Class** | **Yes** | `KPolicy`, `StepSignals`, `TraceRecord`, `Engine` are the real design. Shows the leakage guard as structure. |
| **Activity** | **Yes** | The accept/reject/resample/rollback decision flow has genuine branching that prose handles badly. |
| **Component** | **Yes** | Shows the one-way dependency `analysis → control → policies`, i.e. that C1 gates C3 by construction. |
| **Deployment** | **Yes — unusually meaningful here** | The two-tier split is a real constraint, not boilerplate: which artifacts cross between the 4 GB laptop and the ephemeral T4 session, and in which direction. |
| **Use Case** | **Thin, include if required** | One human actor with four use cases. `[OURS]` Honest note: for a single-user research instrument a use-case diagram carries little information. Include it if the department's rubric demands one; do not pretend it drove the design. |
| **State** | **No** | No entity has a meaningful lifecycle. The engine loop is better shown as an activity diagram; a state machine would be invented structure. |
| **ER** | **No** | There is no relational store. `[OURS]` The *data model* below is real and must be specified — but as a columnar schema with a join key, not as entities and cardinalities. Drawing an ER diagram for Parquet files would misrepresent the system. |
| **DFD Level 1+** | **No** | Fully subsumed by the component and sequence diagrams. A Level-0 context diagram is trivial (one user, one GPU, public benchmark files) — include only if required. |
| **System architecture** | Already drawn | [`07`](07-architecture.md) §3 |

---

## 2. Data model

Three artifacts, joined by **`config_hash`**. No server, no foreign-key enforcement — integrity comes from immutability and content addressing.

```
traces/{config_hash}/
├── config.yaml        the resolved configuration (provenance)
├── steps.parquet      one row per speculation step
└── hidden.npy         float16 [n_steps, hidden_dim], row-aligned to steps.parquet
results/{run_id}/
└── run_summary.json   metrics, environment, timings
```

### 2.1 `steps.parquet` — the core table

One row per **speculation step** (not per token); per-token quantities are list columns of length `k_proposed`.

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int8 | **API versioning for the data** (§4) |
| `config_hash` | string | Join key; content hash of the resolved config |
| `run_id` | string | One generation run |
| `step_idx` | int32 | Step within the run |
| `prompt_id` | string | Benchmark item identifier |
| `token_pos` | int32 | Absolute position in the generated sequence |
| **— provenance: the six confounds —** | | |
| `draft_model`, `target_model` | string | Confound 5 |
| `draft_quant`, `target_quant` | string | `fp16` / `int8` / `nf4` / `gptq4` — confound 6 |
| `structure` | string | `chain` / `tree` — confound 4 |
| `temperature`, `top_p` | float32 | Confound 3 |
| `context_len`, `seed`, `tier`, `gpu_name` | mixed | Control variables |
| `torch_version`, `transformers_version` | string | Reproducibility (NFR-18) |
| **— policy —** | | |
| `policy_name` | string | `fixed_k` / `oracle` / `adaptive` / `adaedl` / `speckv_repro` / `ar` |
| `k_proposed` | int8 | Length of every per-token list below |
| **— draft-side signals (controller-visible) —** | | |
| `draft_entropy` | list\<float32\> | Per proposed token — **confound 1, draft side** |
| `draft_confidence` | list\<float32\> | Top-1 probability |
| `draft_margin` | list\<float32\> | Top-1 − top-2 |
| `accept_history` | list\<int8\> | Last 4 step outcomes |
| `hidden_row` | int64 | Index into `hidden.npy`; −1 if not captured |
| **— target-side (ANALYSIS ONLY) —** | | |
| `target_entropy` | list\<float32\> | **Confound 1, target side** |
| `p_target`, `p_draft` | list\<float32\> | For each proposed token |
| `ratio` | list\<float32\> | `p_target / p_draft` — **the leakage-bounded reference** |
| **— outcome —** | | |
| `accept_vector` | list\<int8\> | Per-token accept (1) / reject (0) |
| `n_accepted` | int8 | Prefix length accepted |
| `bonus_token` | bool | Full acceptance → free extra token |
| `resampled` | bool | Rejection triggered residual resampling |
| **— timing (CUDA events, ms) —** | | |
| `t_draft`, `t_target`, `t_policy`, `t_logging` | float32 | `t_policy` verifies NFR-1 |
| **— guards —** | | |
| `nan_guard_hits` | int16 | Count of clamped entropies — `[OURS]` never silently dropped |

`[OURS]` **`target_entropy`, `p_target`, `p_draft` and `ratio` are the leakage-critical columns.** They are recorded because C1 needs them and because A5 measures the value of the signal speculation cannot have. They must never reach a policy — see §3.

### 2.2 Keys, constraints, indexes

- **Primary key:** (`config_hash`, `run_id`, `step_idx`)
- **Join:** `hidden.npy[hidden_row]` ↔ `steps.parquet` row
- **Partitioning:** one directory per `config_hash`; within it, sorted by (`run_id`, `step_idx`)
- **Constraints (asserted at write, not by a database):** every per-token list has length `k_proposed`; `0 ≤ n_accepted ≤ k_proposed`; `t_policy < 0.5` when `policy_name == 'adaptive'` (NFR-1)
- **Indexes:** none needed. Parquet row-group statistics plus column pruning handle the analysis access pattern; the corpus is ~50k rows.

### 2.3 Lifecycle

`[OURS]` **Traces are immutable once written.** Analysis never mutates a corpus; a changed config produces a new hash directory. This is the cheapest defence against the classic research failure of analysing a corpus that has since been silently overwritten — and it makes every figure traceable to exactly the bytes that produced it.

Retention: keep every corpus until submission. At ~90 MB each this is not a storage question.

---

## 3. Interfaces

`[OURS]` **There is no REST API, and that is a design decision, not an omission.** Nothing external consumes the engine; the dashboard runs in-process. Adding HTTP would mean serialising tensors across a loopback socket to serve one local user.

The interfaces that matter are internal Python contracts, and one of them carries the project's central methodological constraint.

### 3.1 The policy boundary — the leakage guard

```python
@dataclass(frozen=True)
class StepSignals:
    """Everything a k-policy may see. Draft-time-available ONLY."""
    draft_entropy: float
    draft_confidence: float
    draft_margin: float
    accept_history: tuple[int, ...]
    position: int
    draft_hidden: np.ndarray | None
    # No target-side field may ever be added here. See FR-11.

class KPolicy(Protocol):
    def next_k(self, sig: StepSignals) -> int: ...
    def update(self, outcome: StepOutcome) -> None: ...
```

`[OURS]` The trace record carries **all** fields including target-side ones; `StepSignals` is the **restricted view** handed to policies. Leakage cannot happen by accident — it would require adding a field to a frozen dataclass, which the NFR-24 test detects. **This is the single most important interface in the system**: it enforces in the type system what the literature enforces only by convention.

### 3.2 Engine

```python
class SpeculativeEngine:
    def generate(self, prompt: str, policy: KPolicy,
                 max_new_tokens: int, seed: int) -> GenerationResult: ...
```

Returns text, per-step trace records, and timing. The engine never inspects which policy it holds — that is what makes baseline and proposed differ in exactly one thing ([`06`](06-experimental-design.md) §3).

### 3.3 Errors

Exceptions, not error codes: `TokenizerMismatchError` (hard abort, FR-15), `LeakageError` (a policy touched a target-side field), `CorpusIntegrityError` (list-length or row-alignment violation), `OOMRetryExhausted` (after one context reduction). All fail loudly with the resolved config logged — **silent degradation is forbidden** (NFR-15), because a run that quietly changed context is a different experimental cell.

### 3.4 Versioning

- **Trace schema:** `schema_version` on every row; analysis asserts a supported version. A breaking schema change bumps it and old corpora stay readable.
- **Code:** git tags at each milestone; the resolved config records the commit SHA.
- **No API versioning** — there is no API.

---

## 4. Diagrams

### 4.1 Sequence — one speculation round

```mermaid
sequenceDiagram
    participant P as KPolicy
    participant E as Engine
    participant D as Draft model
    participant T as Target model
    participant S as RejectionSampler
    participant C as KV caches
    participant L as TraceLogger

    E->>P: next_k(StepSignals)
    Note right of P: draft-side fields only
    P-->>E: k
    loop k times
        E->>D: forward(1 token)
        D-->>E: q(x), entropy, confidence, hidden
    end
    E->>T: forward(k+1 positions) — ONE pass
    T-->>E: p(x) for all positions
    E->>S: accept/reject with min(1, p/q)
    alt rejection at position i
        S-->>E: resample from (p-q)+, stop
    else all k accepted
        S-->>E: accept all + bonus token
    end
    E->>C: rollback BOTH caches to accepted length
    Note over C: highest-risk step in the system
    E->>L: TraceRecord (incl. target-side fields)
```

### 4.2 Activity — accept / reject / rollback

```mermaid
flowchart TD
    A[Policy returns k] --> B[Draft proposes k tokens]
    B --> C[Target verifies all k+1 in one pass]
    C --> D{i = 0}
    D --> E{r < min 1, p_i/q_i ?}
    E -->|accept| F[append token i]
    F --> G{i < k ?}
    G -->|yes| E
    G -->|no| H[all accepted: append bonus token]
    E -->|reject| I["resample from normalised (p − q)+"]
    I --> J[append resampled token, discard rest]
    H --> K[Roll back both KV caches<br/>to accepted length]
    J --> K
    K --> L[Emit trace record]
    L --> M{EOS or max_new_tokens ?}
    M -->|no| A
    M -->|yes| N[Return generation]
```

### 4.3 Component — note the one-way dependency

```mermaid
flowchart LR
    subgraph runtime
        CFG[config] --> MOD[models]
        MOD --> ENG[engine]
        POL[policies] --> ENG
        ENG --> TRC[tracing]
        ENG --> BEN[bench]
    end
    subgraph offline
        TRC --> ANA[analysis]
        TRC --> PRB[probe]
        ANA --> CTL[control]
        PRB --> CTL
    end
    CTL -.trained controller.-> POL
    ENG --> AUD[audit]
    TRC --> IOX[io: checkpoint/export]
    MOD --> DASH[dashboard · Tier L only]
```

`[OURS]` `analysis → control → policies` runs one way. **The audit selects the signal before the controller exists**, so C3 cannot be built on an unaudited signal without editing two modules — a deliberate structural obstacle.

### 4.4 Deployment — the two tiers

```mermaid
flowchart TD
    subgraph L["Tier L — RTX 3050, 4 GB, sm_86"]
        L1[engine development]
        L2[unit + smoke tests]
        L3[analysis, probe, controller training]
        L4[Streamlit dashboard]
        L5[figures and paper tables]
    end
    subgraph C["Tier C — Kaggle T4, 16 GB, sm_75, ephemeral"]
        C1[trace corpus collection]
        C2[ALL wall-clock benchmarks]
        C3[SpecKV + Acceptance Dynamics reproductions]
    end
    GH[(GitHub: code)] --> L1
    GH --> C1
    C1 --> KD[(Kaggle Dataset:<br/>trace corpus)]
    KD --> L3
    L3 -->|trained controller<br/>via GitHub| C2
    C2 --> KD

    style C fill:#fff4e6,stroke:#d9822b
```

`[OURS]` Two rules the diagram makes visible. **Wall-clock numbers only ever originate in Tier C** — sm_86 has bf16 and FlashAttention-2, the T4 has neither, so cross-tier timings compare kernels rather than policies. And **the corpus must round-trip out of the ephemeral session before it dies**; that export arrow is a first-class requirement (FR-16), not plumbing.

### 4.5 Use case — thin, as promised

```mermaid
flowchart LR
    R((Researcher))
    R --- U1[Run a baseline sweep]
    R --- U2[Collect a trace corpus]
    R --- U3[Run the signal audit]
    R --- U4[Train + benchmark the controller]
    R --- U5[Demonstrate live decoding]
```

`[OURS]` One actor, five use cases, no alternate flows, no secondary actors. Recorded honestly: this diagram documents the system rather than having shaped it.

---

## 5. What was not designed

| Not designed | Why |
|---|---|
| REST endpoints, request/response schemas, HTTP error codes | No API exists (§3) |
| Authentication, authorisation, sessions, tokens | Single user, localhost-bound dashboard (NFR-27) |
| Database tables, ER model, migrations | No relational store; Parquet + content hashing (§2) |
| Caching layer | Traces are read once per analysis pass; the OS page cache suffices |
| State machines | No entity has a lifecycle worth modelling |

`[OURS]` Each row is a decision recorded so scope creep must argue against something written down — not an oversight.
