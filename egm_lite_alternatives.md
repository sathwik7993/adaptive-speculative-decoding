# Remaining stages 5, 6 and 7: alternatives

> **BLUF:** Drop stage 5. With the controllers kept in Python, a Rust step-walk would
> need about 2.5 times more Python controller calls than today, so it would be slower,
> not faster. Do stage 7 (write-up) in full. Do stage 6 (engine wiring) only behind a
> switch that is off by default: at the demo's 768-token limit it saves at most about 2%
> of a step. That is within run-to-run noise, so its value is the CV line and future
> long-prompt use, not a visible demo speedup.

---

## Alternatives Considered

### Stage 5: Rust simulator step-walk

What is left in policy search (77 s total; stage 2 profile of one split, 108 s under
cProfile):

* `simulate` body: about 31 s.
* `_window`: about 5 s.
* Controller calls and DraftView construction: about 12 s.

Each policy-and-prompt pair is replayed only once now (the stage-2 cache).

| Option | What it does | Verdict |
| --- | --- | --- |
| A. Drop stage 5 | Keep the Python simulator. Search stays at about 77 s. | **Recommended.** |
| B. Python precomputes windows; Rust walks the steps | Python calls the real controller to get the window length at EVERY position. Rust then walks the steps. | Rejected. `simulate` asks the controller only at step starts, about 1 in every 2.5–3 positions (mean emitted per step). Option B asks at every position, so it adds Python controller work while removing only the bookkeeping. Net: likely slower. |
| C. Rust copies of the policies | All six policies rewritten in Rust; one call per batch. | Rejected (already in concepts_brief.md). Two copies of every policy, float last-bit risk, about 10 h. Breaks "the scored policy is the shipped code". |
| D. multiprocessing over splits | Same Python code, splits run in parallel. | Possible later, about 10 lines. Not needed: 77 s does not block any work. |

### Stage 6: prompt-lookup index in the demo engine

The call site is [`specaudit/fast_engine.py`](specaudit/fast_engine.py):

* `fast_generate` builds `seq` and appends `first`.
* Each step calls `lookup(seq, k=copy_k)`.
* Each step ends with `seq.extend(new[:emitted])`.

The demo engine caps context at `max_len = 768` ([`app/demo_core.py`](app/demo_core.py)).
Stage 1 measured `lookup` at about 145 µs per call at 1k tokens. Against a step of 7.3 ms
or more, that is under 2%.

| Option | What it does | Verdict |
| --- | --- | --- |
| A. Wire it, default off | `fast_generate` creates one index from `seq` and feeds it the same tokens `seq` gets. One switch selects the index or today's `lookup`. With a debug flag on, the index's proposal is checked against `lookup` at every step. | **Recommended**, if the CV line "used in the real engine" is wanted. Demo behaviour does not change unless the switch is on. |
| B. Wire it, default on | Same as A, but the index is used by default. | Rejected before the jury: it edits the demo path 4–6 weeks out, for under 2%. A missed `extend` would only lose speed, and G1 cannot catch that, because the target still verifies every token. |
| C. Skip stage 6 | The engine keeps `lookup`. | Acceptable. It loses only the "real engine" line. |

### Stage 7: write-up

No real alternatives. It covers:

* ADR-0007.
* Glossary entries in `CONTEXT.md` ("prompt-lookup drafting", "backend").
* A build section in `HANDOFF.md`.
* One line in `docs/RESULTS-LOG.md`.
* A short note in `DEMO.md` that the demo never needs Rust.
