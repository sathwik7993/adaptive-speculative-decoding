# 08 — Technology Stack (Phase 6)

**Depends on:** [`05`](05-requirements.md), [`06`](06-experimental-design.md), [`07`](07-architecture.md)
**Selection rule:** open source, free, mature, well documented, reproducible, feasible for one student on a 4 GB laptop plus free cloud. Every important choice states **chosen → alternative → reason → trade-off**.

`[OURS]` A constraint that governs several rows below: **the stack must run unchanged on the Kaggle image.** A dependency that needs a custom build is not "slightly inconvenient" here — it costs a session, and sessions are the scarce resource.

---

## 1. Core

### Language — **Python 3.11**

- **Alternative:** Python 3.12/3.13; C++ for the engine.
- **Reason:** The entire ML ecosystem is Python, and the engine is not compute-bound in Python — it dispatches CUDA kernels and waits. Python overhead per step is microseconds against milliseconds of GPU work.
- **Trade-off:** Python's per-step overhead is non-zero and lands inside the controller-latency budget (NFR-1). Mitigated by timing the policy call in isolation with CUDA events.
- `[OURS]` **Pin to whatever the Kaggle image ships**, and match it locally. A version mismatch between tiers is a silent reproducibility break.

### ML framework — **PyTorch**

- **Alternative:** JAX, TensorFlow.
- **Reason:** HuggingFace, bitsandbytes and every reference implementation in this field are PyTorch. Preinstalled on Kaggle and Colab. `torch.cuda.Event` gives the timing primitive the primary metric depends on.
- **Trade-off:** JAX would give cleaner functional determinism, but nothing in this field is written in it.

### Model loading — **HuggingFace Transformers**

- **Alternative:** vLLM, TensorRT-LLM, SGLang, llama.cpp, a hand-rolled loader.
- **Reason:** It is the only option that exposes **full logits, hidden states, and mutable `past_key_values` under our control** — exactly the three things C1 measures.
- **Trade-off:** Slower than a production engine. Irrelevant: we compare our own baseline against our own proposed system on the same stack, so the constant factor cancels.
- `[OURS]` **vLLM is rejected on principle, not convenience.** Its speculative decoding is faster than anything we will write, but it does not expose per-token draft/target probabilities or per-phase timings. Building on it would make the headline contribution impossible. This is worth being able to say aloud in a viva: *we implemented it ourselves because the measurement requires access the production frameworks deliberately hide.*

### Quantisation — **bitsandbytes** (NF4, INT8) **+ GPTQ support**

- **Alternative:** AWQ, llama.cpp GGUF, FP16 only.
- **Reason:** bitsandbytes integrates directly into `from_pretrained` via `BitsAndBytesConfig`, covering **NF4 for Tier L** (fits the 4 GB card) and **INT8 for the Tier C headline pair**. Both are levels SpecKV itself profiled.
- `[OURS]` **A GPTQ loader is also required** — `gptqmodel` or `auto-gptq`. Acceptance Dynamics' target is `Llama-2-7B-Chat-GPTQ`, and reproducing their anchor cell means loading their exact quantisation. Do not substitute NF4 and call it the same cell; compression is confound #6.
- **Trade-off:** Two quantisation paths to maintain. Accepted — it is the price of an honest reproduction.

---

## 2. Data

### Trace storage — **Parquet via pyarrow**

- **Alternative:** CSV, SQLite, HDF5, a database server, W&B.
- **Reason:** Typed, compressed, columnar, supports **list columns** (per-token entropy and accept vectors are naturally lists), and reads column-wise — the analysis touches 3 of 40 columns at a time. No server, portable between tiers, one file per config.
- **Trade-off:** Not human-readable. Mitigated by a `--peek` utility.
- **Why not SQLite:** append-heavy analytical scans over a few hundred thousand rows are precisely the workload columnar formats exist for; SQLite would win only if we needed transactions or random updates, and traces are immutable.
- **Why not a database server:** nothing about this system justifies a running daemon ([`07`](07-architecture.md) §2).

### Hidden states — **NumPy `.npy` memmap**

- **Alternative:** store inside Parquet; HDF5; `torch.save`.
- **Reason:** A 896-dim fp16 vector per row bloats the Parquet file and slows every scalar query. A flat memmapped array joined by row index keeps the columnar file small (~90 MB for 50k records as a separate array) and lets the probe stream without loading everything.
- **Trade-off:** Two files to keep in sync. Enforced by writing both under one content-hashed directory and never mutating either.

### Analysis — **pandas · NumPy · SciPy · statsmodels · scikit-learn**

- **Reason:** `scipy.stats.spearmanr` (the audit metric, directly comparable to both papers), `sklearn.metrics.roc_auc_score` (AUC), `statsmodels` for BH–FDR correction and variance decomposition, NumPy for bootstrap resampling.
- **Trade-off:** None material. All preinstalled on Kaggle.

---

## 3. Models

### Controller and probe — **PyTorch `nn.Module`, plain**

- **Alternative:** scikit-learn `MLPRegressor`, XGBoost, PyTorch Lightning.
- **Reason:** The controller is a few hundred parameters and must run **inside the decode loop on GPU** — it has to be a torch module or it pays a device transfer every step, which would blow NFR-1. Lightning adds abstraction for training loops that take seconds.
- **Trade-off:** Hand-written training loop. It is ~30 lines for a model this small.
- `[OURS]` The probe is deliberately a **linear** layer first. If a linear probe on the hidden state works, that is a *stronger and more interpretable* result than an MLP — it says the information is linearly decodable. Reach for capacity only if linear fails (ablation A3).

---

## 4. Interface

### Dashboard — **Streamlit**

- **Alternative:** Gradio, Flask + React, Dash, a Jupyter notebook.
- **Reason:** Pure Python, no JavaScript, no build step, live-updating widgets, runs in one command. Reaches a demonstrable UI in hours, not days.
- **Trade-off:** Rerun-on-interaction model is awkward for streaming token-by-token output; handled with `st.empty()` placeholders and a generator.
- **Why not Flask + React:** it would add a build toolchain, a second language, and an API layer to serve one local user — the scope inflation [`05`](05-requirements.md) §3 explicitly excludes.
- `[OURS]` The dashboard **runs on Tier L and its numbers never enter results.** It is a demonstration surface. Keeping that boundary explicit prevents the classic error of quoting a demo's throughput in a paper.

### Plotting — **matplotlib**

- **Alternative:** seaborn, plotly, Altair.
- **Reason:** Deterministic vector output for paper figures; no JS runtime; total control over axes and error bars, which matters when every figure must show mean ± std.
- **Trade-off:** Verbose. Accepted; figures are written once.

---

## 5. Engineering

### Configuration — **YAML + Python dataclasses**

- **Alternative:** Hydra, argparse, OmegaConf, JSON.
- **Reason:** One YAML per experiment, parsed into a frozen dataclass, hashed to produce the trace directory name. Simple, greppable, and the resolved config is written beside every output (FR-18).
- **Trade-off:** Hydra's `--multirun` sweep is genuinely convenient for a 24-cell factorial, and this is the closest call in the stack. Rejected because Hydra's config composition and working-directory magic add debugging surface, and **a 24-cell sweep is a `for` loop over a list of YAML paths**. Revisit only if the cell count grows substantially.

### Testing — **pytest**

- **Reason:** Covers NFR-24: rejection sampling against a brute-force reference on synthetic distributions, KV-rollback invariants, the leakage guard, tokenizer identity.
- `[OURS]` **The rejection-sampling test is the most important code in the repository after the engine itself.** It is the only thing standing between a subtle off-by-one and results that look fluent while being silently wrong.

### Environment — **pip + pinned `requirements.txt`**

- **Alternative:** conda, poetry, uv, Docker.
- **Reason:** Kaggle and Colab are pip environments. An exactly pinned `requirements.txt` is the highest-fidelity thing that works identically on both tiers.
- **Trade-off:** No lockfile-grade transitive pinning. Mitigated by recording resolved versions in every trace (FR-6), so a result can always be traced to the environment that produced it.
- **Why not Docker:** the cloud platforms supply the image and do not accept a custom one on the free tier. Containerising would produce a artifact that only runs where it is not needed.

### Version control — **git + GitHub**

- **Reason:** Standard; also the release vehicle for NFR-20. `[OURS]` SpecKV releasing its code and data is the only reason reproducing it is feasible — we owe the next person the same.
- **Note:** trace corpora are **not** committed to git (too large, and immutable by design). They ship as a Kaggle Dataset or a release asset.

### CI — **one GitHub Action running pytest on push**

- **Alternative:** none; or a full pipeline with builds and deployment.
- **Reason:** Cheap, catches a broken engine before a Kaggle session is wasted on it.
- **Trade-off:** GPU tests cannot run in CI (no GPU on free runners), so CI covers the CPU-testable core — the sampler, rollback logic, leakage guard, config resolution. The GPU smoke test (NFR-25) runs manually on Tier L.
- `[OURS]` **No deployment pipeline.** Nothing deploys. A CD stage here would be ceremony.

### Weights format — **safetensors only**

- **Reason:** NFR-26; avoids pickle deserialisation from remote repositories.

---

## 6. Deliberately not used

| Rejected | Why |
|---|---|
| **vLLM / TensorRT-LLM / SGLang** as the engine | Do not expose per-token draft/target probabilities, hidden states, or per-phase timings. Would make C1 impossible. Cite them as *where this work applies*, not as infrastructure. |
| **FastAPI / REST** | Nothing external consumes the engine; the dashboard runs in-process |
| **Postgres / MongoDB** | Traces are immutable columnar data; Parquet is strictly better and needs no daemon |
| **Celery / RabbitMQ / Airflow** | Experiments are sequential on one GPU — a `for` loop |
| **Docker / Kubernetes** | Free cloud tiers supply the image and reject custom ones |
| **Weights & Biases / MLflow** | `[OURS]` A defensible call either way. Rejected because JSON summaries plus CSVs survive a dead Kaggle session and a lost login, and the result set is small enough to read directly. Offline-first beats a service here. |
| **PyTorch Lightning** | Abstraction for training loops that take seconds |
| **Hydra** | Closest call; see §5 |
| **DeepSpeed / accelerate multi-GPU** | Out of scope — batch size 1, single GPU |

---

## 7. Summary

| Layer | Choice |
|---|---|
| Language | Python 3.11 (matched to the Kaggle image) |
| Framework | PyTorch + HuggingFace Transformers |
| Quantisation | bitsandbytes (NF4, INT8) + gptqmodel (for the Acceptance Dynamics repro) |
| Trace store | Parquet (pyarrow) + `.npy` memmap for hidden states |
| Analysis | pandas · NumPy · SciPy · statsmodels · scikit-learn |
| Models | PyTorch `nn.Module` — linear probe, small MLP controller |
| Dashboard | Streamlit (Tier L only) |
| Figures | matplotlib |
| Config | YAML + frozen dataclasses, content-hashed |
| Testing | pytest + one GitHub Action |
| Environment | pip, exactly pinned `requirements.txt` |
| Weights | safetensors |

`[OURS]` Everything above is free, open source, preinstalled or pip-installable on Kaggle, and runs on a 4 GB laptop. **There is no paid dependency and no component that requires hardware the project does not have.**
