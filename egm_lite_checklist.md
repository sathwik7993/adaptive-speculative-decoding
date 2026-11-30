# EGM-lite checklist: finish the Rust-extension work (stages 6 and 7)

Scope: [`concepts_brief.md`](concepts_brief.md) stages 6 and 7. Stage 5 is dropped; the
reasons are in [`egm_lite_alternatives.md`](egm_lite_alternatives.md).

**Review baseline:**

* Starting commit: `37b60af` (Initial commit).
* Changes already in the working tree before this task: stages 2–4 (uncommitted). They
  are reviewed separately by a standalone Goldfish diff review.
* Any fixes from that review are committed as their own commit **before** this task's
  first edit. That commit becomes this task's baseline, so the stage 6–7 diff stays
  separate.

## Stage 0 of this task: land the stage 2–4 work

- [x] Apply the agreed fixes from the standalone Goldfish review of stages 2–4. Fixed:
  lazy backend choice; hash covers build.rs + Cargo.lock; FITTED + `--no-cache` +
  byte-equality test; Rust `k` overflow; numpy input test; NaN-safe memo; test dedupe;
  golden overwrite guard. Contested: huge `n_max` allocation (callers pass 4), a `w`
  setter (only `fit` writes `w`), deleting `_native.ngram_index` (stage 6 uses it).
- [x] Run the full suite (288 pass; search JSON byte-identical), then commit on a new
  branch `rust-native-index`. **Task baseline: `7fec408`.**

## Stage 6: prompt-lookup index in the demo engine, off by default

- [x] [`specaudit/fast_engine.py`](specaudit/fast_engine.py) `fast_generate`: add one
  keyword, `copy_index=False`.
  * When it is True and `copy_k > 0`, the function builds one index with
    `specaudit._native.ngram_index(seq)`, after `first` is appended.
  * It feeds the index exactly the tokens `seq.extend(new[:emitted])` adds.
  * It takes proposals from `index.propose(copy_k)` instead of `lookup(seq, k=copy_k)`.
  * When it is False (the default), nothing changes.
- [x] Same file: debug check. With `SPECAUDIT_CHECK_INDEX=1`, every step compares
  `index.propose(copy_k)` with `lookup(seq, k=copy_k)` and raises on any difference. The
  flag is read once per call, not per step.
- [x] [`tests/test_fast_engine.py`](tests/test_fast_engine.py), GPU class: one test.
  `copy_index=True` with `copy_k=6` gives the same tokens AND the same `proposals` list as
  `copy_index=False`, on the existing prompt with rejections, with
  `SPECAUDIT_CHECK_INDEX=1` set. It runs on the laptop GPU and is skipped without CUDA.
- [x] Callers ([`app/demo_core.py`](app/demo_core.py),
  [`scripts/validate_sim.py`](scripts/validate_sim.py)) are **not** changed. The demo
  keeps `lookup` until the user decides otherwise.

## Stage 7: write-up

- [x] `docs/adr/0007-python-is-the-reference-rust-is-an-optional-speed-up.md`, in the
  house style: full-sentence title, `## Why`, `## Consequences`.
- [x] [`CONTEXT.md`](CONTEXT.md): glossary entries for **Prompt-lookup drafting** (avoid:
  copy drafting, PLD) and **Backend** (`python` / `native`, as printed by
  `_native.backend()`).
- [x] [`HANDOFF.md`](HANDOFF.md): a short "Optional Rust extension" section covering:
  * build and remove commands;
  * the environment switches;
  * the stale-build rule;
  * "close Streamlit before rebuilding".
- [x] [`docs/RESULTS-LOG.md`](docs/RESULTS-LOG.md): one dated entry pointing to
  `tier_l_results/native/RESULT.md`.
- [x] [`DEMO.md`](DEMO.md): one line saying the demo never needs Rust.
- [x] Run the full suite plus the GPU engine tests (289 pass).
- [x] Goldfish diff review: 1 P1 (DEMO.md wrongly credited Rust with the search
  speed-up), 1 P2 (engine test now runs each backend explicitly), 1 P3 (glossary count).
  All fixed; 289 tests pass.
- [x] Commit on `rust-native-index` (no co-author trailer), then push the branch to
  `origin`.

## Deferred tests, blind spots, exclusions

* Stage 5 (Rust simulator step-walk) is excluded. Rationale is in
  `egm_lite_alternatives.md`.
* `[⏳ ACK]` "About 1 in 2.5–3 positions is a step start" (the stage-5 rationale) is
  estimated, not measured. It does not gate this task, because stage 5 is excluded either
  way.
* Resolved in `7fec408`: `.gitattributes` pins `rust/**` to LF, so the source hash does
  not depend on `core.autocrlf`. Checked after the push: a fresh clone gives the same
  source hash (`35211b49f584`) once local files written with CRLF by an editor were
  normalized to LF. An editor that writes CRLF into `rust/` makes the build look stale
  (Python fallback), never wrong.
* No end-to-end demo speed claim is made for stage 6. At 768 tokens it is under 2% and
  within run-to-run noise.

---

### 🔍 Assumption Lifecycle Legend:

- `[⚠️ UNVERIFIED]`: Siloed external contract. Requires indisputable evidence to verify.
- `[⏳ ACK]`: Acknowledged assumption. Factual evidence unavailable; risk accepted and
  opaque-box empirical test strictly scheduled.
