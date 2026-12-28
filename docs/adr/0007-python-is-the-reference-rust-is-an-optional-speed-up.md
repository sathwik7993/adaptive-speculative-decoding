# Python is the reference; an optional Rust extension speeds up prompt lookup only

**17 December update.** The incremental index is now the default when lookup is
enabled. Set `copy_index=False` to check against the rescan. Offline search also
uses the index to precompute available and matching prefix lengths once per
position. Both use the Python fallback automatically. See the [evaluation log](../../EVALS.md).
The original decision follows.

`specaudit` stays a Python project. There is one optional Rust extension,
`rust/specaudit_rs` (PyO3). It holds a single component: `NgramIndex`, the incremental
form of prompt-lookup drafting. The Python functions remain the definition of every
rule. `specaudit.ngram.lookup` defines prompt lookup, and the controllers in
`specaudit/controller.py` and `scripts/policy_search.py` define every draft-length
policy. Rust must reproduce `lookup` exactly, and nothing requires Rust to be installed.

## Why

- **The engine is GPU-bound, so a language change cannot speed it up.**
  - Plain decoding runs at about 7.1 ms per token wall-clock.
  - The graphed GPU step alone takes 7.3 ms (`graph_ms_laptop.json`).
  - Speculative wall-clock matches GPU-only arithmetic.
  - The limit on the laptop is c = 0.50, not Python.
- **The CPU costs that did exist came from algorithms, and plain Python fixed them**
  (`tier_l_results/native/RESULT.md`):
  - `lookup` rescanned the whole context on every step. The new `NgramIndex` does
    constant work per token.
  - Policy search replayed identical policies in every split, and called the calibrator
    millions of times. Both are now cached.
  - Search went from 633 s to 77 s, with byte-identical output.
- **Rust is kept for the one component where it is exact by construction.**
  - Prompt lookup is integer-only, so Rust can match Python bit for bit.
  - A parity test proves it after every append.
  - It is about 3x faster than the Python index (0.6 vs 1.8 µs per step).
- **The simulator stays in Python.** Its step-walk calls the real Python controllers at
  each step start. A Rust walk would need either a callback per position, which keeps the
  cost, or Rust copies of the six policies. Copies would break "the policy scored is the
  code that ships", and would risk last-bit float differences that change which policy
  wins (`egm_lite_alternatives.md`).

## Consequences

- **One module chooses the backend: `specaudit/_native.py`.** No other module imports
  `specaudit_rs` directly.
  - The choice is made on first use: `SPECAUDIT_BACKEND=auto|python|native`.
  - `SPECAUDIT_REQUIRE_NATIVE=1` makes a fallback to Python an error. Use it for any
    timing credited to Rust.
  - `backend()` names what ran. Results that time a backend record it.
- **A build is used only if it is fresh.**
  - `build.rs` compiles a sha256 of `Cargo.toml`, `build.rs`, `Cargo.lock` and `src/**/*.rs`
    into the extension.
  - Python recomputes that hash from the files on disk.
  - An edited but un-rebuilt crate is reported as stale and is not used.
  - `.gitattributes` pins `rust/**` to LF, so Windows checkouts do not change the hash.
- **The demo never needs Rust.**
  - Without a build, every caller falls back to the Python `NgramIndex` or to `lookup`.
  - The engine uses the index only when `fast_generate(..., copy_index=True)` is passed.
    No caller passes it today, so the demo still uses `lookup`.
  - At the demo's 768-token limit, the index saves under 2% of a step. It matters only
    for long prompts: 9.6 ms per step for `lookup` at 32k tokens.
- **Parity is checked by tests, never by tolerance.**
  - `tests/test_native_parity.py` runs the same cases against every available backend.
  - `SPECAUDIT_CHECK_INDEX=1` makes the engine compare the index with `lookup` on every
    step.
  - A mismatch is fixed on the Rust side. The Python reference is never changed to make
    Rust pass.
- **CPU timings are not Tier L engine timings.**
  - The numbers in `tier_l_results/native/` time offline Python and Rust code on the
    laptop's CPU, with no GPU job running.
  - They support the claims above. They are not wall-clock decoding results.
- **To rebuild:** run `python scripts/build_native.py` with the demo's interpreter. Close
  Streamlit first, because Windows locks the loaded `.pyd`. `--remove` uninstalls the
  extension.
