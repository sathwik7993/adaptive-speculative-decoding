# Adaptive Speculative Decoding for Efficient LLM Inference

B.Tech (AI & ML) major project, CMR College of Engineering & Technology.

Speculative decoding speeds up a large language model without changing its output. A
small *draft* model proposes several tokens. The large *target* model then checks all of
them in a single forward pass and keeps the longest correct prefix. The number of tokens
drafted per step (**k**) is usually fixed.

This project chooses **k** at every step instead. It does so with a controller that reads
only the draft model's own confidence. The acceptance rule is standard modified
rejection sampling and is never changed. So the output is identical to the target model
decoding alone, and a poor choice of k can only cost time, never correctness.

The project has three parts:

1. **An audit** of which draft-time signals actually predict token acceptance.
2. **A per-step draft-length controller**, built on the signal that holds up.
3. **A live demo** on a 4 GB laptop GPU. It answers any question three ways and checks
   that every answer matches the target model's own output word for word.

## Results

| Measurement | Result | Source |
|---|---|---|
| Improvement factor over plain decoding, Kaggle T4 (Qwen2.5 0.5B → 7B, int8), k = 4, four workloads pooled | **1.70x** [1.61, 1.78] (MT-Bench alone: 1.40) | [`docs/audits/workloads-nfr3-2026-08-28.md`](docs/audits/workloads-nfr3-2026-08-28.md) |
| Draft/target cost ratio c on the T4 | 0.201 | [`docs/audits/headline-int8-c-2026-08-28.md`](docs/audits/headline-int8-c-2026-08-28.md) |
| Target step on the laptop, eager PyTorch → CUDA-graph int4 engine | 62 ms → **7.3 ms** | [`docs/adr/0006-laptop-demo-runs-on-a-graphed-int4-engine.md`](docs/adr/0006-laptop-demo-runs-on-a-graphed-int4-engine.md) |
| Adaptive controller vs best fixed k, held-out prompts (simulated, exact) | **+7.0%**; with prompt-lookup drafting **+13.9%** | `tier_l_results/policy_search/laptop_search.log` |
| Laptop wall-clock, 30 unseen questions | fixed k = 2: 1.09x, adaptive: **1.14x**, adaptive + prompt lookup: **1.16x** | `tier_l_results/fast_engine/unseen_bench.json` |
| Output identical to the target model alone | **30 / 30** questions, every method | same file |
| Oracle headroom (best k chosen in hindsight) over best fixed k | +18.5% to +20.4% | [`docs/audits/oracle-k-gap-2026-09-09.md`](docs/audits/oracle-k-gap-2026-09-09.md) |

Laptop results use an RTX 3050 Laptop GPU (4 GB) with Qwen2.5-0.5B drafting for
Qwen2.5-1.5B, both in int4. There a draft step costs about half a target step
(c ≈ 0.50), which limits any speculative method to about 1.1–1.2x. On the T4, c = 0.20,
and the speed-up is 1.70x. The cost ratio c, not the language or the framework, sets the
ceiling. See [`DEMO.md`](DEMO.md) for the full set of numbers and their caveats.

## How it works

```
 ┌──────────── one speculation step ────────────┐
 │ 1. Draft   small model proposes tokens       │
 │ 2. Decide  controller: draft one more?       │  ← reads only draft-side signals
 │ 3. Verify  big model scores all in one pass  │
 │ 4. Keep    longest agreeing prefix + 1 token │  ← standard acceptance rule
 └───────────────────────────────────────────────┘
```

* **Draft-time signals only.** The controller sees only what the draft model knows
  before verification: confidence, entropy and margin. Target-side quantities are
  structurally excluded (`specaudit.corpus.controller_features`). One of them,
  `p_target / p_draft`, recovers the accept decision on 99% of positions, so letting it
  through would leak the answer.
* **Prompt-lookup drafting.** When the recent context repeats earlier text, the tokens
  that followed it are proposed at no model cost (`specaudit/ngram.py`).
* **Laptop engine.** Every model call replays a captured CUDA graph on a static KV
  cache. Weights are int4 (PyTorch tinygemm), and attention reads only the length
  bucket in use (`specaudit/fast_engine.py`, `specaudit/int4.py`).

## Quick start

**Requirements:**

* Windows or Linux.
* An NVIDIA GPU with CUDA. The demo is tested on a 4 GB RTX 3050 Laptop GPU.
* Python 3.13.
* Tested with PyTorch 2.13 (CUDA 12.6), transformers 5.16, Streamlit 1.55 and NumPy 2.2.
* Model weights download from Hugging Face on first run.

**Run the demo:**

```bash
python -m streamlit run app/dashboard.py      # or double-click run_demo.bat on Windows
```

Open http://localhost:8501. The first run loads both models and records the CUDA graphs,
which takes about 70 s; later runs take a few seconds. [`DEMO.md`](DEMO.md) explains
each tab and gives a five-minute presentation script.

**Run the tests:**

```bash
python -m unittest discover -s tests -t .     # 289 tests; GPU tests skip without CUDA
```

## Optional Rust extension

`rust/specaudit_rs` is a PyO3 extension. It holds one component, the incremental
prompt-lookup index. Nothing requires it: without a build, every caller uses the Python
implementation, which is the reference.

```bash
python scripts/build_native.py                # needs rustup (stable) and maturin
python -c "from specaudit import _native; print(_native.backend())"
```

It is about 3x faster than the Python index (0.6 µs vs 1.8 µs per step). Both versions
cost the same at any context length, while the original lookup reached 9.6 ms per step
at 32k tokens. The larger gains in this work came from algorithms in plain Python.
Offline policy search went from 633 s to 77 s, with byte-identical output. The decision
and its trade-offs are in
[`docs/adr/0007-python-is-the-reference-rust-is-an-optional-speed-up.md`](docs/adr/0007-python-is-the-reference-rust-is-an-optional-speed-up.md),
and the timings in [`tier_l_results/native/RESULT.md`](tier_l_results/native/RESULT.md).

## Repository layout

| Path | Contents |
|---|---|
| [`app/`](app/) | Streamlit demo: `dashboard.py` (UI) and `demo_core.py` (logic) |
| [`specaudit/`](specaudit/) | Core library: CUDA-graph engine, int4 kernels, draft model, rejection sampler, controllers, simulator, prompt lookup, trace corpus, equivalence checks |
| [`rust/specaudit_rs/`](rust/specaudit_rs/) | Optional Rust extension (prompt-lookup index) |
| [`tests/`](tests/) | Unit, parity and GPU tests |
| [`scripts/`](scripts/) | Measurement and experiment scripts: correctness gates, trace collection, signal audit, oracle k, policy search, Kaggle runs |
| [`analysis/`](analysis/) | Offline analysis for the first experiments (E0) |
| [`tier_l_results/`](tier_l_results/) | Results measured on the laptop |
| [`m2_results/`](m2_results/), `my results/` | Results measured on the Kaggle T4 |
| [`docs/`](docs/) | Architecture decisions ([`adr/`](docs/adr/)), audits ([`audits/`](docs/audits/)), results log |
| [`plan/`](plan/) | Project plan, requirements, design and risks |
| [`college/`](college/) | College submissions: abstract, review decks, documentation |

## Documentation

| Document | Read it for |
|---|---|
| [`HANDOFF.md`](HANDOFF.md) | Current state of the project, open items, and how to re-verify everything |
| [`DEMO.md`](DEMO.md) | Running and presenting the demo, headline numbers, honest caveats |
| [`CONTEXT.md`](CONTEXT.md) | Glossary of project terms (draft, target, k, signal, leakage, c, …) |
| [`docs/adr/`](docs/adr/) | The seven recorded design decisions and their reasons |
| [`docs/audits/README.md`](docs/audits/README.md) | Index of finished results, one per file |
| [`KAGGLE_RUN_CHECKLIST.md`](KAGGLE_RUN_CHECKLIST.md) | Steps for a Kaggle T4 measurement run |

## Correctness guarantees

* **G1, exact match.** At temperature 0, speculative output equals pure target decoding
  on every position, tie-tolerant ([ADR-0005](docs/adr/0005-g1-is-tie-tolerant-exact-match.md)).
  The gate is itself tested: a mutation harness injects four rollback defects, and each
  behaves exactly as predicted (`scripts/mutate_rollback.py`).
* **The acceptance rule is never modified.** Any controller only changes how many tokens
  are proposed, never which tokens are kept.
* **No leakage.** No target-side quantity can reach a controller's features. This is
  enforced in code, not left to convention.
* **Every number has a source.** Each headline figure links to the file or audit that
  produced it ([`docs/audits/number-traceability-2026-08-28.md`](docs/audits/number-traceability-2026-08-28.md)).

## Status

| Milestone | Status |
|---|---|
| Engine with exact-match gate (G1), baselines (G2 ≥ 1.5x on T4), oracle headroom (G3) | Done |
| Draft-length controller beats best fixed k | Done on the laptop; T4 wall-clock and a second seed pending |
| Live demo dashboard | Done |
| Signal audit across model pairs (paper) | In progress: 4 of 26 cells at reportable sample size |
| Paper write-up | Planned, February–April 2027 |

## Acknowledgements

This project audits and builds on published work, including:

* SpecKV (its released data reproduces exactly as our anchor cell).
* Prompt Lookup Decoding (Saxena, 2023).
* SVIP (Zhang et al., EMNLP 2025).
* AdaEDL (Agrawal et al., 2024).

It uses the Qwen2.5 and Llama 3.2 model families. Third-party code and data are fetched
into `external/` and are not redistributed here.
