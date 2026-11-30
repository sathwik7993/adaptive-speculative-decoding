# Rust where the CPU loops are: prompt-lookup index and policy replay

* **Author:** sathwik7993
* **Date:** 2026-11-30

## Overview

The author wants Rust in this project for two reasons: speed and CV value. Earlier measurement showed that Rust cannot speed up the demo engine. The engine is GPU-bound: plain decoding takes about 7.1 ms per token wall-clock (about 141 tokens/s, `tier_l_results/fast_engine/unseen_bench.json`). The graph-timed GPU step takes 7.3 ms (`target_ar_ms` in `graph_ms_laptop.json`). The two numbers come from different runs and different context lengths. That explains why wall time is slightly lower than GPU time. Both say the same thing: Python adds almost nothing around the GPU work. The real speed limit on the laptop is c ≈ 0.50 (the draft's cost relative to the target, Tier L, int4). The T4 reaches c = 0.20 (Tier C).

So Rust goes only where Python runs CPU loops:

1. **Prompt-lookup drafting** (`specaudit/ngram.py`; also called "copy" or PLD in the code). It runs once per speculation step and rescans the whole sequence each time.
2. **Offline policy replay** (`specaudit/policy_sim.py`, driven by `scripts/policy_search.py`). It walks every token position of 380 prompts, for every policy setting, in every split.

Python stays the reference and the fallback. The demo must run from a fresh checkout with no Rust installed.

## Analysis

All seven Goldfish reviewers agreed on the direction: put Rust only where the CPU loops are, and leave the GPU engine alone. They also found one blocker and several wrong assumptions.

**Blocker: the simulator calls the real Python controllers.** `simulate` and `_window` call `controller.should_continue(DraftView)` at every drafted position, and call `observe()` after each step. Six policies are searched. FixedK and ConfidenceStop live in `controller.py`. SVIPStop, AdaEDLStop, CumulativeStop and CostAwareStop live in `scripts/policy_search.py`. A Rust simulator must either call back into Python at every position, which removes most of the speedup, or rewrite all six policies in Rust. A rewrite breaks the module's own rule: "the policy that is scored is the code that ships." It also risks last-bit float differences (numpy log, exp, dot; AdaEDL's running average). One flipped `>=` changes k, and every later step of that prompt is then different.

**The main cost is the algorithm, not the language.** `simulate_hybrid` builds a new list `context + tokens[:p]` at every step. `lookup` then copies that list and rescans it from the start. That is quadratic work per prompt. A plain-Python incremental index removes most of it. A stateless Rust `lookup(seq)` would not fix this either, because converting the whole Python list on each call is still O(n). Only a stateful index, fed just the 1–9 new tokens per step, gives flat cost.

**Most policy-search work repeats.** Seven of the policy families have no fitted parameters, so their result on a prompt is identical in every split. Caching by (policy label, prompt) removes about 90% of replays with 10 splits. The copy proposal at position p does not depend on the controller, so it can be computed once per prompt and reused across about 65 hybrid settings. Only CostAware depends on the split.

**Lookup is a small share of a demo step.** Demo answers are short (up to 128 new tokens, `max_len` 768). Estimated Python lookup cost is tens to a few hundred microseconds per step, about 1–7% of a 7.3 ms step (estimated, not measured yet). The GPU waits during lookup, because `.tolist()` in `fast_engine.py` synchronises, so the gain is real but small. It grows with prompt length.

**No baseline exists.** No file records how long `policy_search.py` takes or how many milliseconds lookup costs per step. "Faster" cannot be shown until that is measured.

**Inventive resolution (Ideal Final Result).** Python remains the only definition of every policy and of the lookup rule. Python precomputes the decisions: for every stateless controller, the window length at each start position depends only on that position, so the real Python controller computes it once. Rust receives only integer arrays and precomputed numbers. It walks the steps and runs the n-gram index. Result: policy search finishes in seconds to minutes, lookup cost stays flat as prompts grow, parity tests on all corpus positions prove Rust identical, and every output names which backend ran.

**Trade-offs**

| Choice | Gain | Cost |
| --- | --- | --- |
| Cache and precompute in plain Python | Likely most of the search speedup, no toolchain | A wrong cache key silently reuses stale results, so a cached-vs-uncached test is needed |
| Rust step-walk over precomputed inputs | Exact; controllers stay in one place | A second "data form" of each policy needs its own parity test; AdaEDL is excluded |
| Rust copies of all controllers | Largest raw speed | Two copies of every policy, float-tie risk, about 3x the scope |
| Rust index wired into the engine | Flat lookup cost on long prompts | Edits the demo engine; a missed `extend` only loses speed silently, because G1 cannot catch it |
| Python fallback | Demo works without Rust | Two backends to test; risk of a silent fallback or a stale `.pyd` |

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * Profile `policy_search.py` first and save the "before" numbers, broken down into simulate, Calibrator, lookup and cost summing.
  * Remove the quadratic work in `simulate_hybrid`, and make lookup cost per appended token constant.
  * Build one small Rust extension (PyO3 + maturin) that matches the Python reference exactly on the real corpus.
  * Add one backend switch, a backend label in every output, and a working Python fallback.
  * Produce a three-way timing table: old Python, improved Python, Rust. Save it with its inputs recorded.
  * Write tests first. Python index tests always run; Rust parity tests skip cleanly when the extension is not built.
* **Out-of-Scope Non-Goals:**
  * No change to GPU kernels, int4 kernels, CUDA graphs, `controller.py`, `sampling.py` or verify logic. The G1 gate must still pass.
  * No Rust copies of policy decision rules. AdaEDL and CostAware stay in Python in every case.
  * No claim of an end-to-end engine speedup from Rust.
  * No Rust build step inside `run_demo.bat`.
  * No "almost equal" tolerance. A mismatch fails the test, and the Python side is never changed to make it pass.
  * **Stated exception:** one edit to `fast_engine.py`. It creates the index once, calls `extend` after the two places that append tokens, and calls `propose` where `lookup` is called today. A switch controls the edit, and the switch defaults to today's stateless call.

## Alternatives Weighed

* **Do nothing.** Valid if no re-run of policy search is planned. The 22 Oct result is final and its 10 splits agree within about 1 token/s. Rejected by author: a re-run is owed (second seed for M7), and the author wants a Rust item for the CV.
* **multiprocessing over splits.** About 10 lines, same results, speedup about equal to the core count. Does not fix the quadratic work. Kept as an optional extra, not the main change.
* **numba or Cython.** numba cannot compile the Python controller classes. Cython needs the same MSVC compiler as Rust but gives no CV value. Rejected.
* **Rust port of all six controllers.** Largest scope (6–8 h plus 2–4 h of float debugging). Breaks the single-source rule. Rejected for the January timeline.
* **Stateless Rust `lookup(seq)` drop-in.** Converts the whole list on every call, so cost stays O(n). Rejected in favour of a stateful index.
* **Rust simulator with a Python callback at each position.** Keeps the slow part: building DraftView and the Python call. Rejected.

## Key Decisions & Staging for Next Steps

**Decisions**

* Record an ADR (ADR-0007): "Python is the reference; an optional Rust extension speeds up offline replay and prompt lookup."
* **Boundary:** Rust holds no controller logic. It receives token IDs (i64), match bits, precomputed window lengths and the cost table. Unsupported cases go to Python, with a visible message.
* **Exact means:** the full list of steps (start, k, accepted, emitted, source), in order, for every prompt and every grid setting. Per-prompt totals must be summed in the same order as Python. The `policy_search` summary JSON must be byte-identical under both backends, because winner selection breaks ties by insertion order.
* **Lookup rule, written once:**
  * n runs from `min(n_max, size-1)` down to `n_min`.
  * The most recent earlier occurrence wins.
  * The occurrence may overlap the suffix, but at least one token must follow it.
  * The copy is cut to k.
  * In the index, add an n-gram only once the token after it exists.
  * Appends can be several tokens at once.
* **Layout:**
  * The crate goes in `rust/specaudit_rs/` with its own `pyproject.toml` (maturin), using abi3 for Python 3.13.
  * One dispatch module, `specaudit/_native.py`, tries the import once. It exposes `HAVE_NATIVE` and `backend()`.
  * `SPECAUDIT_BACKEND=python|native|auto` picks the backend. `SPECAUDIT_REQUIRE_NATIVE=1` turns a missing build into an error.
  * A version stamp check catches a stale build.
* **Tests:** a new `tests/test_native_parity.py`, kept separate from the modules the dashboard runs live. It covers:
  * Random token streams over 2–5 symbols, to force overlaps and ties.
  * Edge cases: empty, 1–2 tokens, all-same tokens, k=0, n_max larger than the size, multi-token appends.
  * Every prefix of the corpus prompts.

  Before that, add the missing Python reference tests for SVIP, AdaEDL, CumulativeStop, Calibrator and CostAware.
* **Timing outputs:** `tier_l_results/native/`, produced by `scripts/bench_native.py`. Each run records the machine, Python version, backend, input hash and crate version. These are CPU-only timings, taken with the charger plugged in and no GPU job running.
* **Toolchain (verified 2026-11-30):** rustup stable, cargo/rustc 1.100.1, MSVC build tools (VS 2022 Community) and maturin 1.15.0 are installed. Still to check: which `python` `run_demo.bat` actually uses.

**Staging** (each stage can ship on its own)

| Stage | Work | Hours |
| --- | --- | --- |
| 0 | Interpreter check; a hello-world PyO3 module imported from the demo's Python. Go/no-go within about 2 h | 1–2 |
| 1 | Baseline: profile one split of policy search, full wall time, lookup cost at 256 / 1k / 4k / 8k tokens | 2 |
| 2 | Python fixes: incremental `NgramIndex` in Python, copy-table precompute, cache across splits, vectorised calibrator. Parity against `lookup` at every corpus position | 4–6 |
| 3 | Crate skeleton, `_native.py` dispatch, switches, version stamp; parity tests written first | 2–3 |
| 4 | **Rust `NgramIndex`** + parity. The core Rust CV item | 3–4 |
| 5 (optional) | Rust step-walk over precomputed inputs; reproduce `laptop_search.json` byte for byte | 6–8 |
| 6 (optional, last) | Engine wiring behind a default-off switch, with a debug check against `lookup` at every step | 2–3 |
| 7 | Timing write-up, ADR-0007, glossary entries, a build section in HANDOFF.md | 2–3 |

* The minimum useful path is stages 0–4 plus 7, about 15–22 h.
* **Freeze date: about 20 Dec.** Unfinished Rust work is dropped after that, and the engine switch stays off for the demo.
* **Cut order if time runs short:** engine wiring first, then the Rust step-walk, then Rust itself. The Python index stays in every case.
* **Never cut:** viva prep and the owed M7 evidence (T4 wall-clock and the second seed).
