# Stage 1 baseline: CPU cost of policy search and prompt lookup (2026-11-30)

All Python, before any change. CPU only, no GPU job running, charger plugged in.
Produced by `scripts/bench_native.py` (`freeze`, `search`, `lookup`); raw numbers in
`search_timing.json` and `lookup_timing.json`, each stamped with input hashes.

## Policy search (`scripts/policy_search.py`, 380 prompts, 10 splits + 30-prompt holdout)

* Full run: **633 s** wall time. Each old run also spent about **60 s** re-encoding prompts
  with the tokenizer first; the frozen corpora (`*_ids.npz`) remove that.
* The summary JSON from the frozen corpora is **identical** to the 22 Oct
  `tier_l_results/policy_search/laptop_search.json`. It is the golden file for parity.
* Profile of 1 split + holdout (247 s of self time under cProfile):

| Part | Self time | Share |
| --- | --- | --- |
| `ngram.lookup` (1.84M calls, ~43 µs each) | 78 s | 32% |
| CostAware calibrator: `features` + `prob` + the numpy calls inside them | ~91 s cumulative | ~37% |
| `simulate` + `simulate_hybrid` + `_window` bodies | 47 s | 19% |
| controller `should_continue` + DraftView construction | 14 s | 6% |
| cost summing | 3.5 s | 1% |

Reading: the two largest costs come from the algorithm (lookup rescans the whole context
every step; the calibrator makes several small numpy calls per position). Both are
fixable in plain Python (stage 2). Only the step-walk itself is a natural Rust target.

## Prompt lookup per call (stateless `ngram.lookup`, k = 8)

| Context tokens | Worst case (no match) | Real text (20 random cuts) | Share of a 7.3 ms engine step |
| --- | --- | --- | --- |
| 256 | 55 µs | 37 µs | 0.5–0.8% |
| 1,024 | 263 µs | 145 µs | 2–3.6% |
| 4,096 | 1,084 µs | 676 µs | 9–15% |
| 8,192 | 2,158 µs | 1,177 µs | 16–30% |

Cost grows linearly with context, about 0.26 µs per token in the worst case. At demo
lengths (under 768 tokens) it is small. On long prompts it becomes a large part of
each step, and the GPU waits for it. An incremental index makes it flat.

# Stage 2: plain-Python fixes (2026-11-30)

Changes: `NgramIndex` (incremental prompt lookup, `specaudit/ngram.py`), used by
`simulate_hybrid`; `score(..., cache=)` reuses per-prompt replays across splits for every
policy except the CostAware families; `Calibrator.prob` memoizes its answers.

| Run | Stage 1 (before) | Stage 2 (after) | Speedup |
| --- | --- | --- | --- |
| Full search, 10 splits + holdout | 633 s | **77 s** | 8.2x |
| One split under cProfile | 266 s | 108 s | 2.5x |
| `lookup` self time in that profile | 78 s | 0 s | gone |
| `Calibrator.prob` self time | 10.5 s (+ ~80 s in numpy) | 1.5 s | |

* Summary JSON still **identical** to the 22 Oct `laptop_search.json`.
* `simulate_hybrid` step lists identical to the pre-change golden (`hybrid_golden.npz`,
  16 configs x 410 prompts).
* Full test suite: 264 tests pass (9 new).
* What remains in the profile: the `simulate` step-walk itself (~31 s self), controller
  calls and DraftView construction (~12 s). That is the stage-5 Rust target, if pursued.
  Files: `search_timing_stage2.json`, `search_10splits_stage2.log`.

# Stage 4: Rust `NgramIndex` (2026-11-30)

`rust/specaudit_rs/src/ngram.rs`, built with `scripts/build_native.py`, selected through
`specaudit/_native.py`. Backend during timing: `native specaudit_rs 0.1.0 (1f313177359f)`,
run with `SPECAUDIT_REQUIRE_NATIVE=1`. Raw numbers: `index_timing.json`.

Per speculation step (k = 8). Index columns are one `propose` plus one single-token
append, the best of 5 runs over 256 steps after the context size shown. Real text:

| Context tokens | Old stateless `lookup` | Python `NgramIndex` | Rust `NgramIndex` |
| --- | --- | --- | --- |
| 256 | 59 µs | 1.6 µs | 0.63 µs |
| 1,024 | 203 µs | 1.8 µs | 0.67 µs |
| 4,096 | 382 µs | 1.8 µs | 0.62 µs |
| 8,192 | 791 µs | 2.4 µs | 0.66 µs |
| 32,768 | 9,574 µs | 2.0 µs | 0.72 µs |

Worst case (no match anywhere): old lookup reaches 8,818 µs at 32k tokens; both indexes
stay at 0.5-1.9 µs. Building the index once per prompt costs 9.8 ms (Rust) vs 33.6 ms
(Python) at 32k tokens.

Reading, honestly:
* The big win is the algorithm. Old lookup grows with context (9.6 ms per step at 32k,
  more than a whole 7.3 ms engine step). Both indexes are flat.
* Rust is about 3x faster than the Python index (0.6 vs 1.8 µs). Next to a 7.3 ms GPU
  step, both are under 0.03%, so the Rust gain does not show in end-to-end speed. Most
  of the remaining 0.6 µs is the Python-to-Rust call itself.
* Correctness: `tests/test_native_parity.py` checks the Rust index against `lookup` after
  every append (random 2-5 symbol streams, edge cases, token ids up to 2^40, 20 real
  corpus prompts). A deliberately broken build (keep the first occurrence) failed 4 tests.
  Full suite: 284 tests pass with the Rust backend active.
