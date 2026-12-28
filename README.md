# Adaptive Speculative Decoding for Efficient LLM Inference

B.Tech (AI & ML) major project, CMR College of Engineering & Technology.

Speculative decoding speeds up a large language model without changing its output. A
small *draft* model proposes several tokens. The large *target* model then checks all of
them in a single forward pass and keeps the longest correct prefix. The number of tokens
drafted per step (**k**) is usually fixed.

This project chooses **k** at every step using the draft model's confidence.
The target still decides which tokens to keep. The greedy demo checks token IDs
against the target decoding alone. For sampling, modified rejection sampling
preserves the target distribution.

The project has three parts:

1. **An audit** of which draft-time signals actually predict token acceptance.
2. **A per-step draft-length controller**, built on the signal that holds up.
3. **A live demo** on a 4 GB laptop GPU. It answers any question three ways and checks
   that every answer matches the target model's own output word for word.

## Results

See the [evaluation log](EVALS.md) for timing conditions, saved runs and reproduction commands.

On 28 December the [draft prompt optimization](tier_l_results/fast_engine/dec28_fused_draft.json)
reached **1.178×** plain decoding without lookup and **1.209×** with lookup
in a single pass over 30 regression questions. All 90 speculative answers
matched the saved target output. The three-repeat controller result and
the earlier four-method comparison remain in the evaluation log.

| Measurement | Result | Source |
|---|---|---|
| Modeled improvement from measured T4 costs and acceptance (Qwen2.5 0.5B → 7B, int8), fixed k = 4, four workloads pooled | **1.70x** [1.61, 1.78] (MT-Bench alone: 1.40) | [`docs/audits/workloads-nfr3-2026-08-28.md`](docs/audits/workloads-nfr3-2026-08-28.md) |
| Draft/target cost ratio c on the T4 | 0.201 | [`docs/audits/headline-int8-c-2026-08-28.md`](docs/audits/headline-int8-c-2026-08-28.md) |
| Target step on the laptop, eager PyTorch → CUDA-graph int4 engine | 62 ms → **7.3 ms** | [`docs/adr/0006-laptop-demo-runs-on-a-graphed-int4-engine.md`](docs/adr/0006-laptop-demo-runs-on-a-graphed-int4-engine.md) |
| ConfidenceStop vs fixed k = 2 without lookup, held-out simulation across 10 splits | **+6.87%** alone, **+13.88%** with lookup | [Search log](tier_l_results/policy_search/laptop_search.log) |
| Laptop wall-clock vs plain decoding, 30 questions, one repeat per method in December | fixed k = 2 **1.076×**, adaptive **1.121×**, fixed with lookup **1.117×**, adaptive with lookup **1.153×** | [Benchmark](tier_l_results/fast_engine/december_prefill.json) |
| Output identical to the target model alone | **30 / 30** questions, every method | same file |
| Oracle headroom (best k chosen in hindsight) over best fixed k | +18.5% to +20.4% | [`docs/audits/oracle-k-gap-2026-09-09.md`](docs/audits/oracle-k-gap-2026-09-09.md) |

Laptop results use an RTX 3050 Laptop GPU (4 GB) with Qwen2.5-0.5B drafting for
Qwen2.5-1.5B, both in int4. A draft step costs about half a target step.
In that run, **adaptive drafting beat fixed k = 2 by 4.14%** with lookup off
(25/30 wins) and **3.23%** with lookup enabled for both (23/30 wins).
The 1.5× goal still needs a direct T4 measurement.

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
* **Laptop engine.** Decoding and short draft prompts use CUDA graphs on a static KV
  cache. The target processes its initial prompt eagerly. The short-prompt
  draft graph reads the target's first token together with the prompt and
  produces the first proposal in that same call. Weights are int4
  (PyTorch tinygemm), and attention reads only the length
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
python -m unittest discover -s tests -t .     # GPU tests skip without CUDA
```

## Optional Rust extension

`rust/specaudit_rs` provides the incremental prompt-lookup index and builds
reusable lookup plans for policy search. It built those plans
[4.89× faster](tier_l_results/native/december_plans.json) across 62,295 positions.
The Python reference runs automatically when a current build is unavailable.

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
| [December plan](plan/15-december-update.md) | Current evidence, January review checklist and proposed paper scope |
| [`HANDOFF.md`](HANDOFF.md) | Milestone history, prior investigations and verification steps |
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
