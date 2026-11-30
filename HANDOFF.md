# Handoff - current state

**Read this, then [`plan/12-revised-plan-january.md`](plan/12-revised-plan-january.md).**
Everything is on disk; nothing important lives only in a chat transcript.

`[OURS]` This file holds **what is true now, what is blocked, and what this project's
author has already got wrong**. Finished results live one-per-file in
[`docs/audits/`](docs/audits/README.md) and the trap ledger lives in
[`plan/00-INDEX.md`](plan/00-INDEX.md); a number appearing here is a **pointer, not a
source**. The dated running record of how each result was reached - this file's former
sections 1 and 2, and the eleven stacked update banners that grew above them - is
archived verbatim in [`docs/RESULTS-LOG.md`](docs/RESULTS-LOG.md).

---

## 0. Where the project stands - 9 September 2026

### Milestones

| M | What | Gate | Status |
|---|---|---|---|
| M0 | Setup, E0 | E0 produced | **done**, 26 Aug |
| M1 | Engine | **G1: 100% exact-match at T = 0** | **PASSED** - tie-tolerant ([ADR-0005](docs/adr/0005-g1-is-tie-tolerant-exact-match.md)), mutants 4/4 |
| M2 | Baselines, measured `c` | **G2: >= 1.5x over AR** | **PASSED** - `c` = 0.201, IF **1.697** [1.612, 1.784] pooled. **Fails on MT-Bench** (1.458) |
| M3 | Oracle ceiling | **G3: oracle headroom** | **PASSED 9 Sep** - ceiling **+18.5% to +20.4%** at c = 0.20 |
| M4 | Trace corpus | **G4: >= 50k records, full provenance** | **PARTIAL** - provenance complete and gated; **13,802 records = 28% of NFR-6** |
| M5 | Signal audit (C1) - *the paper* | **G5: all 26 cells, incl. nulls** | **4 of 26 at reportable n.** One model pair of three. See below |
| M6 | Hidden-state probe (C2) | - | **CUT** by [ADR-0001](docs/adr/0001-scope-cut-to-audit-plus-controller.md) |
| M7 | Controller (C3) | Beats best-fixed-k | **MET on the laptop, 22 Oct.** Held-out (10 splits, 380 prompts): ConfidenceStop/CostAware **+7.0%** over best fixed k (k=2); with copy drafting **+13.9%**. 30 unseen questions: +7.0% sim, and **real wall-clock 1.14x vs 1.09x** (ours wins 24/30), 30/30 same answer. See `DEMO.md`. Owed for the paper: T4 wall-clock, second seed |
| M8 | Dashboard, C4, integration, viva | 100% exact-match; live baselines | **BUILT 22 Oct.** `app/dashboard.py` on the CUDA-graph int4 engine (ADR-0006): live words/s for normal / fixed k / ours, unseen-question tab, 255 tests green. Headless check: 2 questions, word-for-word identical, ours +9% / +15% vs fixed k |
| M9 | Writing | Submitted | Feb-Apr, per [ADR-0003](docs/adr/0003-degree-scope-by-january-paper-scope-after.md) |

`[OURS]` Degree scope by January is **M7 + M8**; the paper scope is **M5**, and M5 is the
milestone furthest from done.

### The E5 cell grid - the real critical path

`[FACT]` E5's core factorial is entropy side (2) x aggregation (2) x temperature (2) x
**model pair (3)** = **24 cells**, plus two one-factor extensions (compression, structure).
Side and aggregation are free post-hoc from one corpus; the GPU cost is
**2 temperatures x 3 pairs = 6 collection runs**.

`[FACT]` Every corpus on disk is the **`tier_l` pair** (Qwen). It is the only pair ever
loaded for trace collection.

| pair | T = 0 | T = 0.7 | cells |
|---|---|---|---|
| `tier_l` (Qwen) | collected, **n = 8** | collected, **n = 80** | 4 reportable, 4 pilot-scale |
| SpecKV's | not collected | not collected | **8 missing, nothing blocking** |
| Acceptance Dynamics' | not collected | not collected | 8 missing, **blocked** - item 4 |

`[OURS]` So **4 of 26 cells stand at the n >= 80 this project requires of itself**, and the
T = 0 cells sit at n = 8, below the bar the n80 audit set for the project's own claims.
Two thirds of the paper is two model pairs, **one of which nothing prevents loading
today**. This, not the Tier C headline run, is the largest open item in the paper scope.

### NFR-6 will not be met by collecting more of the same

`[FACT]` 13,802 step records across 15 corpora, against a target of 50,000.
`[FACT]` [`plan/04`](plan/04-compute-and-constraints.md) sized that target at ~300
generated tokens per prompt and k = 6, giving ~50 steps per prompt. **Collection actually
runs at `max_new_tokens = 48` and k = 4, giving 15.4 steps per prompt** - so the shortfall
is structural, not a matter of running the same command longer.

`[OURS]` Two ways to close it, and they differ in what else they buy: **3,250 prompts at
48 tokens**, or **~530 prompts at 300 tokens**. Trap #46 says more prompts is the better
purchase for variance; NFR-6 counts steps, which favours longer generations. **Decide this
before the next collection session, not during it** - the corpus is the one thing this
project cannot cheaply re-collect.

### What blocks what

| item | needs | status |
|---|---|---|
| Tier C headline run | one Kaggle session, T4 x2, internet on | built and guarded - [`KAGGLE_RUN_CHECKLIST.md`](KAGGLE_RUN_CHECKLIST.md). **Manual, author-only** |
| 8 SpecKV-pair cells | GPU time, and nothing else | **unblocked and uncosted** - the cheapest large win available |
| 8 AD-pair cells | a GPTQ load path | re-diagnosed 9 Sep: **version bump**, not the three options previously recorded. Item 4 |
| M7 controller | nothing | target and ceiling both measured 9 Sep |
| NFR-6 corpus scale | a decision, then GPU time | see above |

---

## 1. Standing conclusions - do not re-derive these

`[OURS]` Every one of these was paid for once. They are listed here because an agent that
re-derives them wastes a session, and an agent that ignores one produces a wrong number
that looks right. Findings are indexed in
[`docs/audits/README.md`](docs/audits/README.md); traps are numbered in
[`plan/00-INDEX.md`](plan/00-INDEX.md).

- **The alpha estimator is a ratio of sums**, `sum j / sum min(j+1, k)` - never a mean of
  per-prompt ratios.
- **Bootstrap clusters over prompts, never over steps, and pair the arms** so
  between-prompt variance cancels.
- **The leakage boundary is the SIDE, not a column.** Two target-side columns and one
  multiplication recover the accept vector; `controller_features()` refuses every
  target-side column.
- **n >= 80 prompts, or it is a pilot.** Three separate effects of this project's own
  evaporated between n = 20 and n = 80, with every interval computed correctly.
- **Collection wall-clock is never a benchmark** (traps #9, #12). One process on the GPU
  at a time, or the number means nothing.
- **At T > 0 the corpus is a sample twice over.** Prompt-bootstrap intervals are too
  narrow by a median factor of **1.39**; a single-draw alpha carries +/- 0.016. **More
  prompts beats more seeds at equal cost** (trap #46).
- **A correlation with a binary outcome carries `sqrt(p(1-p))`**, so comparing signal
  predictiveness across cells with different alpha is partly comparing base rates
  (trap #45). Normalise across cells, never across draws.
- **When the comparator is a re-chosen "best", it moves** (trap #47) - a difference
  against a per-condition optimum has a different shape from the quantity underneath.
- **A hindsight ceiling is not a forecast.** The oracle-k gap is 5x what any legal policy
  reached; quote what a controller gets, not what an oracle could.

## 3. Failures, wrong turns and reruns — the honest record

`[OURS]` Recorded because each cost real time and each is a repeatable trap.

| # | What happened | Resolution |
|---|---|---|
| 1 | **Kaggle GPU silently ran on CPU.** Kernel stored `machine_shape: "Gpu"`, ran `torch+cpu`, exited 0. | Account was not phone-verified. Verified, GPU works. |
| 2 | **Kaggle allocated a P100 twice out of two**, despite requesting T4. The `accelerator` field is not persisted by the API. | **Rule: all wall-clock runs go through the notebook UI**, never CLI-pushed kernels. **Now a guard, not a rule** (30 Aug): `environment()` returns whether this is a T4 and `main()` refuses to measure on anything else without `--allow-any-gpu`. `--env-only` runs 0a-0c and stops, which is the one mode a CLI push may use - a P100 answers "do the imports work" perfectly and answers "what is c" wrongly. `[OURS]` `c` is a **ratio**, so it looks plausible whatever silicon produced it; that is exactly why a printed warning was not enough. |
| 3 | **`torchvision` broke all text models.** `Qwen2ForCausalLM` failed to import; real cause four levels down was `torchvision::nms` missing after the torch upgrade. | Installed `torchvision 0.28.0+cu126`. **Run `pip check` after any torch change.** |
| 4 | **`generation_config` silently changed output.** Qwen ships `repetition_penalty=1.1`, applied even under `do_sample=False`. Diverged on 2 of 3 prompts. | ADR-0004. Neutralised at load **and asserted**. |
| 5 | **File-hash corpus integrity was version-coupled.** pyarrow 12 vs 23 write different bytes for identical data. A good corpus would have read as corrupted after any upgrade. | Manifest carries `content_sha256` **and** `sha256`. |
| 6 | **`Cache.crop(positive)` deprecated, removed in transformers 5.18**, replaced by `crop(negative)` with **inverted** meaning — in the project's most safety-critical line. | Conversion isolated in `_crop`, once. |
| 7 | **G1 failed at 87.5%, misdiagnosed twice.** First "it is a numerical tie" (asserted before measuring, wrong basis). Then "it is a KV rollback bug" (oracle matched, cache did not). | Both wrong. Isolating draft and target separately showed **both caches correct**. Real cause: argmax is discontinuous. ADR-0005. |
| 8 | **Hard-coded noise floor caused a false G1 failure.** 0.05 measured on Qwen fp16, applied to Llama NF4 whose median is 0.141. | Floor is now **measured per configuration**; `noise_floor_for()` refuses to guess. |
| 9 | **Timing measurements contaminated by GPU contention.** Two overlapping runs reported 119.5s and 126.4s; the clean number was **33.4s**. A 3-4x error, enough to invert a conclusion. | **One process on the GPU at a time.** Directly relevant to M2's `c`. |
| 10 | **Slice-3 tests had a coverage hole.** Self-speculation gives `n_accepted == k`; adversarial gives `0`. **Neither ever produced `0 < n_accepted < k`.** | `TestPartialAcceptance` added, and **now passing** — see section 5. |
| 11 | **My first mutation harness scored a correct engine as a broken test.** Cropping one token too many survived, and I recorded "the test is vacuous". | Wrong. The engine's recompute path (`input_ids[:, cached:]`) explains it: a short cache self-heals. **The mutant was badly chosen, not the test.** Harness rewritten with four mutants and explicit per-mutant expectations. |
| 12 | **Windows spills to host RAM instead of raising OOM.** Every context length up to 2048 "passed" with no exception — at 4.92 GB allocated on a 4.29 GB device, and a **~25× throughput collapse**. | **"It didn't crash" is not evidence that a configuration fits.** Judge by `max_memory_allocated`, never by absence of a crash. Second independent reason `c` must never be measured on Tier L. |
| 13 | **`mem_get_info` is the wrong instrument for headroom.** It reports the caching allocator's *reserved* pool, which saturates at the device total — it read "0.00 GB headroom" at every length from 128 to 2048 while nothing was near failure. | Use `torch.cuda.max_memory_allocated` with `reset_peak_memory_stats`. The 4.22 GB "peak VRAM" G1 prints comes from this instrument and **overstates** what the process needs. |
| 14 | **VRAM exhaustion has three faces, and the spill corrupts *ratios*, not just absolute timings.** Building `scripts/measure_c.py`, the same condition surfaced as `torch.OutOfMemoryError`, as `torch.AcceleratorError` ("CUDA error: out of memory"), and as a bare `RuntimeError` carrying `CUBLAS_STATUS_EXECUTION_FAILED` from a gemm that could not get scratch space. Catching the exact type misses two of three. | Catch `RuntimeError` and match the message. `[OURS]` **The worse half:** the harness self-check runs one model against *itself*, so `c` must be 1.0. Under spill at 128 it read **0.983**; at 512, deeper into spill, **0.703**. The instinct that "a ratio cancels the noise" is false — spill is not noise, it is a load-dependent bias, and it moved a known-1.0 ratio by 30%. |
| 15 | **The timing harness had no `torch.no_grad()`, and OOM-ed a 15.6 GB T4 with an 8.9 GB pair.** Every forward built an autograd graph; the warm KV caches held references into it, so the graph was never collected and the cache accumulated one iteration's activations per repeat. `engine.py` and `draft.py` both carry the decorator - the harness that times them did not. | Decorate `measure_context`, plus `assert not torch.is_grad_enabled()` as a regression gate. Self-pair allocator peak **4.98 GB → 2.04 GB** against 1.99 GB of resident weights. `[OURS]` The tell was visible locally a day earlier and was explained away - see §3a. |
| 16 | **A monotonicity check passed a set of physically impossible numbers.** Every SpecKV `b(k)` was **below 1.0** (0.951–0.973) — verifying nine tokens measured cheaper than verifying one — and the guard waved it through because the values *rise* smoothly. Cause: the baseline was timed once **before** the k sweep, so GPU clock ramp landed in every ratio. | Re-measure the baseline **after** the sweep and report the drift; flag any `b < 0.98`. Reproduced locally at once: +3.2% drift, b = 0.962. `[OURS]` **A shape check is not a plausibility check** — the guard asked whether the numbers were consistent with each other, never whether any of them could be true. Found only by reading the raw JSON; the console's rounding hid it. |
| 17 | **A model too big for one GPU was silently sharded across two, and the run SUCCEEDED.** The headline pair (Qwen2.5 0.5B + 7B **fp16** = 16.2 GB) does not fit one T4's 14.56 GB. On a 2xT4 box it was split across both cards, so every target forward crossed PCIe and `c = 0.619` described a configuration nobody chose. The tell was `weights resident: 7.16 GB`, about half of what fp16 requires — printed, and not read. | `load_pair` takes explicit per-model devices and **asserts every parameter is on one named card**. Headline pair set to **INT8**, which [`plan/04`](plan/04-compute-and-constraints.md) §3 had already required. `[OURS]` **Third** deviation from a configuration the plan had already pinned. The run did not fail — it succeeded wrongly, which is the FR-15 / ADR-0004 class: a library default that changes the measurement without changing the code. |
| 18 | **Four of six session steps died on missing quantisation backends, after the models had downloaded.** The Kaggle image ships neither `bitsandbytes` (int8/nf4) nor `optimum`. Worse, the session's own dependency check installed `gptqmodel`, reported **OK**, and step 6 still failed — because transformers routes GPTQ through **`optimum`** regardless of which kernel backend is present. | `ensure_backends()` installs and then **verifies by importing the module transformers will actually import**, and each step declares the backend it needs so a missing one SKIPS with a reason instead of failing. `[OURS]` **A dependency check that does not import what the code will import is not a check** — it confirmed the wrong package and was believed. | **LEARNED TWICE — see plan/00-INDEX 2026-08-28: importing the right module was still not enough; transformers gates on `is_bitsandbytes_available()`, which enforces a minimum version and is `@lru_cache`d. The probe now evaluates transformers' own predicate in a fresh subprocess.**
| 19 | **The harness self-check ran first, on a cold GPU, and came back INCONCLUSIVE.** A T4 idles at a low SM clock; the first measurement of a session got **15.6% and 28%** repeat spread on a harness already known good. Per-measurement warmup could not fix it — a handful of iterations is over before the clock responds. | `burn_in()`: sustained synthetic load per device before the first timing, `--burn-in` seconds. `[OURS]` Ordering by value put the *cheapest, most diagnostic* step first, which is also the one most exposed to cold clocks. **Value ordering and measurement ordering are different problems.** |
| 20 | **A whole Kaggle session was spent re-running fixes that had never been uploaded.** Four steps failed on `bitsandbytes` / `optimum` — dependencies the session script installs. It had simply never reached the machine. The output was **indistinguishable from the fixes not working**, and the only tell was one log line (`GPTQ backend: gptqmodel already present`) printed by a function that no longer exists in the source. | `build_stamp()` prints a SHA-256 per script at step 0a. `[OURS]` **When a fix appears not to work, verify the code CHANGED before debugging the fix.** Found by a differential loop — diffing strings unique to each version against the log — not by reading code. |
| 21 | **A 401 on a gated repo surfaced as a 200-line traceback blaming our own FR-15 assertion.** `meta-llama/*` is gated; with no `HF_TOKEN` the run died 11 s in, inside `_assert_same_tokenizer`. The top frame was a **correctness check being blamed for an auth problem**. | `hf_auth()` at step 0c: one `whoami` call before any model is touched, and gated steps SKIP with the fix instructions. `[OURS]` Earlier sessions worked because a token happened to be set — **an unstated dependency that only shows up when it is absent.** |
| 22 | **A verdict about one measurement discarded another.** `c` and `b(k)` share a process and a baseline but not their inputs. A run measuring a KNOWN 1.0 ratio as **1.010**, baseline steady to +0.2%, both inputs repeating inside 5%, was reported **INCONCLUSIVE** — because two *verification* timings were noisy and `b(k)` dipped. The `c` measurement was perfect and was thrown away. | New `specaudit/trust.py`: **a quantity is judged by the measurements it is computed from, and by nothing else.** Five tests in `tests/test_trust.py`, seeded with the real discarded numbers. `[OURS]` Guards can destroy data as well as protect it. |
| 23 | **A PARTIAL sync killed a whole session: one file, created that day, did not upload.** `specaudit/trust.py` was absent while the other four scripts synced correctly, and all seven steps died on the same `ModuleNotFoundError`. `[FACT]` The build stamp (trap #20) caught it on **line 5 of the output**, before a single model loaded — ten seconds lost instead of a session. | `scripts/make_kaggle_bundle.py` emits **one self-extracting cell** carrying every module, so there is no upload step to be partial. `[OURS]` Detecting a bad sync was second best: **a file that is not uploaded separately cannot be missing separately.** Third session lost to the gap between “the fix is on my disk” and “the fix is on the machine”. |
| 24 | **`ensure_backends()` verified each backend BEFORE a later install could break it.** It installed bitsandbytes, probed it → OK, then installed `optimum`+`gptqmodel` — which **both depend on transformers**, so pip re-resolved and moved the library whose predicate had just been used to verify bitsandbytes. bitsandbytes was never re-probed. Symptom: step 0b printing `bitsandbytes OK 0.50.2`, then **every** step failing on bitsandbytes. Corroborated by transformers reading **5.16.1 in one session and 5.0.0 in the next**. | One `pip install` for all backends so the resolver cannot satisfy one by undoing another; `transformers==<current>` pinned in the same transaction; **every** backend re-probed after **all** installs, with a `REGRESSED` marker if one was fine beforehand. `[OURS]` **A check that runs before a later install proves nothing about the state the steps run in.** |
| 25 | **A patch inserted a second copy of three functions, and Python kept the OLD one.** A slice-and-splice edit assumed `build_stamp` came after `ensure_backends`; it came before, so the rewrite was appended while the original survived below it. The file **parsed, imported, and ran the stale definition**. | Caught by running the function and reading its output, not by reading the diff. `[OURS]` **A successful edit and a working edit are different claims.** `grep -n '^def '` after any structural patch — a duplicate definition is silent in Python. |
| 26 | **Pinning `transformers` made the resolver move a package `transformers` imports.** Trap #24's fix pinned transformers, so pip satisfied `optimum`/`gptqmodel` by upgrading **`kernels`** instead — to a version whose `LayerRepository` requires a `version=` argument the installed transformers does not pass. `transformers/integrations/hub_kernels.py` builds its kernel mapping **at module import** on that version, so `import transformers.models.qwen2` raised `ValueError: Either a revision or a version must be specified.` **All backend probes printed OK**, then every step died 13 s in, four levels below our code, inside a library nothing of ours imports. | A real **import smoke test** (`_smoke`) in 0b: import the modelling modules the steps import, in a fresh interpreter, offline, in two seconds. On failure a repair ladder — `USE_HUB_KERNELS=NO`, then `pip uninstall kernels` (optional: every use sits behind a metadata check, and Tier L has never had it installed) — then **abort before step 1** rather than print seven copies of one traceback. `[OURS]` **`is_X_available()` answers "is X installed", not "does the import work".** Pin wider and the transaction becomes unsatisfiable; the durable guard is to run the real import. |
| 27 | **Pushing a new kernel version does NOT cancel the one already running.** `[FACT]` On 28 Aug versions 2 and 3 of `major-project-runs` were observed RUNNING **simultaneously** for hours, after a push made in the belief that it superseded the earlier run. Worse, `kaggle kernels status <slug>` reports only the **latest** version, so the first run's poller silently switched to describing the second and timed out at 7200 s reporting on a session it had never been waiting for. | `scripts/kaggle_push.py` takes `--version` and addresses `<slug>/<n>` for both status and output. `[OURS]` **A poller that does not name its version is watching whatever happens to be newest.** There is a `cancel_kernel_session` endpoint in `kagglesdk`, but it needs a `kernel_session_id` that no CLI or response object exposes — **cancelling is a notebook-UI action only**, which must be planned for rather than discovered mid-incident. |
| 28 | **"It is still consuming GPU quota, so it is not stalled" is not valid reasoning — and it was used.** `[OURS]` A tight loop, a stuck network retry and useful work all burn quota identically. Quota distinguishes **alive from dead**, never **progressing from stuck**, and it was offered to the author as evidence of progress across two separate updates. `[FACT]` There is also no API route to partial output: `kaggle kernels logs` returns empty for a running kernel, and the SDK's `GetKernelSessionLogsStream` endpoint **404s**. Both tested, not assumed. | The Kaggle **web UI is the only live view** of a running session, so any run whose duration is uncertain must either be short enough to terminate and hand back its log, or be watched in a browser by a human. `[OURS]` The design rule that follows: **a batch job that cannot report progress must be sized so that finishing IS the progress report.** A 5-step queue in one push violates this; so does any single step whose cost is unknown. |
| 29 | **On transformers 5.0.0, bitsandbytes on-the-fly INT8 does not apply AT ALL — and the pin was holding us there.** `[FACT]` Four runs, identical: `Qwen2.5-7B` requested `load_in_8bit=True`, materialised in **fp16**, and died at `Loading weights: 329/339` with **14.4 GiB** resident, 130 MiB short. Run 9 proved it is not a bitsandbytes fault — 0.49.2 installed and its kernel ran (`int8 kernel ran, weight dtype torch.int8`) — and the OOM was unchanged. The quantizer never hooks into 5.0.0's `core_model_loading.convert_and_load_state_dict_in_model`. | The `transformers==<current>` pin (trap #24's fix) was **freezing Tier C on the broken version**. Inverted: the session now UPGRADES to `TIER_L_TRANSFORMERS = 5.16.1`, where int8 provably works and the suite/G1/mutants are all verified. `[OURS]` The pin existed to guard trap #6; that guard is now **empirical** — G1 runs as step 0.5, ahead of everything, and fails the session if rollback is wrong on whatever version we land on. Aligning the tiers also retires the "Tier C correctness is assumed" caveat. **UNVERIFIED: version 10 was in flight when work stopped.** |
| 30 | **One pip transaction makes every backend hostage to the worst one.** `[FACT]` `gptqmodel>=7.0.0` has no wheel for Kaggle's platform; pip tried to build from source, failed with "Getting requirements to build wheel did not run successfully", and **the whole transaction failed** — so bitsandbytes, which was perfectly installable, was never installed either and BOTH steps skipped. The pin that caused it was trap #24's own fix. | Transaction FIRST, then per-backend on failure: the resolver still sees every constraint at once, but only the genuinely unavailable backend is lost. `[OURS]` Also: **choose the pin from the runtime, not from the failure.** `_pip_for()` reads `torch.__version__` and pins `bitsandbytes<0.50` when torch < 2.11, instead of discovering the incompatibility three OOMs later. |
| 31 | **Kaggle returns this kernel's notebook stdout as an EMPTY `.log` — on COMPLETED runs, not only cancelled ones.** `[FACT]` So section 0b's verdict (which backend was available, and why not) was invisible to the API through **eight** runs; every diagnostic added that day printed to a stream nothing could retrieve. Files written into `OUT_DIR` do come back — that is the only reason anything was learned. | `_Tee` in `kaggle_m2_session.py` mirrors the console into `m2_results/session_console.log`, flushed per write so a killed session keeps its diagnostics. `[OURS]` **A diagnostic that cannot be retrieved is not a diagnostic.** The very first run with it produced the pip-transaction failure that four earlier runs had been unable to show. |
| 32 | **The Kaggle CLI changed its status vocabulary underneath the poller.** `[FACT]` On 28 Aug `kernels status` printed `complete`; the next invocation of the same command printed `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` — the enum's *repr*, not its value. The poller matched it against a list of bare words, matched nothing, and reported a **finished** kernel as "still running" until its budget ran out. | `_normalise()` in `kaggle_push.py` lowercases, strips spaces and underscores, and takes the segment after the last `.`, so both spellings collapse to one word. `[OURS]` The dangerous part is not the wasted wait: a status parser that silently fails **inverts** the one distinction the whole script exists to make — finished versus hung — and it fails in the direction that looks like a hang. Parse an external tool's output defensively, or do not parse it at all. |
| 33 | **The run-time cap was on the steps; the hang was in the setup.** `[FACT]` Run 10 printed section 0b down to `gptq OK 2.3.0` and then nothing — no kernel verdict, no pin check, no G1, no summary. `run()` had `STEP_TIMEOUT`; `_probe`, `_functional`, `_install`, `_repair_backend` and `_smoke` had **no timeout at all**. And `gptq` exists for step 7 alone — the least important of the seven — so an irrelevant dependency was sitting on the critical path of the one number the session was pushed to get. | Two changes. `_bounded()` puts `SETUP_TIMEOUT` (300 s) on **every** subprocess in setup, and a timeout is reported in the words of what timed out rather than swallowed. And `ensure_backends(needed)` installs and probes **only the backends the selected steps use**. `[OURS]` A cap turns a hang into a report *only if the process reaches a report*. Guarding the expensive part and leaving the diagnostics unbounded is the same mistake as trap #31 in a different register: the instrument was fine and the thing measuring it could not speak. |
| 34 | **A stopping-rule mismatch was reported as a correctness failure, with a confident number attached.** `[FACT]` `specaudit.equivalence.compare` found no disagreement between a 48-token generation and a 32-token reference, fell back to `idx = min(len(a), len(b))`, recomputed the target's top-2 logit gap **at index 32**, and returned FAIL with gap **1.13281** — twenty times the noise floor. Every number was correct; the position was meaningless, because the reference had stopped there rather than diverged. The underlying cause was that `generate()` accepted one eos id where Qwen2.5 declares two. `[OURS]` It stood for a day as *"the most consequential open question in the project"* and produced a careful, competent, entirely fictional analysis of accumulated fp16 drift. | `classify_lengths()` separates `identical` / `diverges` / `prefix`, and a prefix carries **no gap** — there is no divergent position for a gap to describe. `_eos_set()` accepts an id, a list, or None, and `g1_exact_match.py` now reads the ids from `model.generation_config`, not the tokenizer, printing both. 9 regression tests in `tests/test_stopping_rule.py`. `[OURS]` **A fallback index is a guess wearing the costume of a measurement.** The gap function did exactly what it was asked; nobody checked that the position handed to it meant anything. |
| 35 | **A backend probe reported OK for a kernel that had never been compiled.** `[FACT]` Section 0b printed `gptq OK 2.3.0`; step 7 then died with **65 nvcc errors** compiling `gptqmodel`'s Marlin extension against torch 2.10.0+cu128 on sm_75 (`operand types are incompatible ("__nv_bool" and "__half2 *")`). The probe imports the module — which is exactly what traps #18 and #26 taught it to do — but Marlin is **JIT-compiled on first model load**, so the import proves nothing about it. `[OURS]` The third time this project has believed a dependency check that did not exercise what the code would exercise, each time one level deeper: wrong package (#18), right package/broken import (#26), right import/uncompilable kernel (#35). | **A dependency check must exercise the CODE PATH, not the import.** For a JIT-compiled backend the only honest probe is to load a tiny quantised model. `[OURS]` Also: Kaggle's 3000 s session cap outran the 1200 s step timeout, so neither a `STEP KILLED` line nor an exit line was written and the failure returned as silence where a named cause should have been — **a step that compiles CUDA on first use has unknown cost and belongs in its own push.** |
| 36 | **The corpus schema could not answer the design it exists to serve.** `[FACT]` `ARRAY_COLUMNS` carried `draft_entropy`, `draft_confidence`, `accept_vector` and `p_target_over_draft`. plan/06 section 7's core factorial makes ENTROPY SIDE a free post-hoc factor, which requires the TARGET side per token; the engine computed the target's argmax and threw the distribution away. `draft_margin` (one of seven signals evaluated in every cell) and `prompt_id` (required by every cluster bootstrap this project reports) were absent too. `[OURS]` The cost would not have been a wrong number — it would have been a **re-run of all 24 cells**, billed at analysis time. plan/12 section 3 had already named this the top risk. | Schema extended; `token_signals()` shared by both sides so they cannot drift; `speculate_step(trace=True)`; **`corpus.trace_record` refuses an untraced step**, converting a silent expensive failure into a loud free one. `[OURS]` The general rule: **walk backwards from each analysis you have promised to the column it needs, before collecting anything.** A risk register entry is not a control. |
| 37 | **A signal was stable on average and unstable exactly where it was informative.** `[FACT]` A new test — cached engine vs uncached oracle must agree on every traced signal — failed at rtol 1e-4 on steps whose TOKENS were identical. Measuring it: `margin` (top-1 minus top-2) drifts up to **101%** of its own value on **2.3%** of positions, where its median value is **0.0122** against **0.600** overall; every other signal stays under 4.1% and never exceeds 10%. Its absolute drift is unremarkable — p95 0.0060, mid-range. `[OURS]` Catastrophic cancellation: a difference of two nearly equal fp16 numbers keeps only the rounding. The concentration is the finding, not the magnitude. | Tolerance is now **absolute** and **measured**, not relative and chosen: `MEASURED_SIGNAL_DRIFT` / `signal_drift_for()` in `specaudit/equivalence.py`, refusing to guess for an unmeasured configuration exactly as `noise_floor_for` does (trap #8). `[OURS]` A relative tolerance fails precisely at the near-ties ADR-0005 says are coin flips — and 2.3% here against ADR-0005's ~3% is two instruments agreeing. **`margin` stays in the audit and is reported with its instability;** extremal (min/max) aggregation selects those unstable positions preferentially. |
| 38 | **A feature aggregated over a window whose LENGTH was the label produced a clean, significant, entirely artefactual result.** `[FACT]` Step-level signal features were averaged over the EVALUATED prefix — `min(n_accepted + 1, k)` positions — so a step that accepted 4 averaged 4 values and one that accepted 0 averaged 1. A paired cluster bootstrap over prompts then reported *mean beats extremal aggregation, 6 of 6, every interval clear of zero, P = 100.0%, effect 0.19–0.30 Spearman*. Aggregating over all k instead: **every interval includes zero**, P = 36%–95%, and two of three draft-side estimates flip sign. `[OURS]` The window length was doing the work. Every precaution this project has adopted — clustered, paired, bootstrapped, sign-and-statistic-and-aggregation labelled — was applied correctly to a quantity that should never have been computed. | The correct rule **differs by aggregation**, which is exactly why it was easy to get wrong: per-token observations MUST stop at the first rejection (acceptance is undefined past it); step-level features MUST NOT (a controller sees all k draft signals before any verification). One file, two rules, opposite directions — both now pinned in `tests/test_audit_signals.py`. `[OURS]` Trap #34's shape at a different scale: a correct computation at a meaningless position, then a meaningless feature window. **Rigour downstream of a bad feature definition reaches a confident wrong answer faster, not slower.** |
| 39 | **A flag that labelled the data without changing the run.** `[FACT]` `scripts/collect_traces.py --temperature 0.7` wrote 0.7 into every trace record's provenance and passed **nothing** to `generate()`, whose default is 0.0. A corpus collected that way is stamped T = 0.7, contains greedy data, loads cleanly, passes every constraint, and analyses without complaint — and the design's temperature factor would have compared greedy against greedy. `[OURS]` The quietest failure available to a measurement project: **the label is the only evidence of what was run**, so nothing downstream can ever detect it. | `collect_prompt` now takes `temperature` as an explicit argument, passes it to `generate`, and **raises** if it disagrees with the provenance it is handed; `tests/test_collect_traces.py` spies on the engine call and pins that the value reaching `generate` is the value written to the record. `[OURS]` General rule: **a flag that configures a measurement must be read by the measurement, and a test must watch it arrive there** — checking that the output carries the label proves nothing, because the label is what is in doubt. |
| 40 | **A provenance check that read the state it had just mutated.** `[FACT]` `scripts/check_env.py` reported which credentials came from `.env` and which from the shell by asking `load_env()` which keys it had set - but `main()` had already called `load_env()` once, so the second call set nothing and **every key was reported as coming from the environment**, including the three that had just been read out of the file. `[OURS]` The line exists precisely for the moment someone edits `.env` and sees no change, and in that moment it would have pointed at the wrong cause. | The ambient environment is now snapshotted at **import**, before anything can load the file, and provenance is `key in AMBIENT` rather than a question put to the loader. `[OURS]` General shape: **a check on where a value came from cannot be derived from the return value of the thing that put it there** - it needs a reading taken before the write. Same family as trap #39: the label was the only evidence, and the label was generated by the process under test. |
| 41 | **A pilot's headline effect was real, did not generalise, and pooling erased it.** `[FACT]` The 8-prompt GSM8K pilot found a step-level target-side advantage of +0.148. At n = 80 across four workloads it is **+0.0175 [-0.0034, +0.0402]** - and on GSM8K alone it is **+0.0830 [+0.0278, +0.1462]**, replicated on 18 prompts the pilot never saw. MATH and MT-Bench point the other way. `[OURS]` Three separate mistakes were available here and each would have been defensible: quoting the pilot's +0.148 (real, but 8 clusters and one workload); quoting the pooled +0.016 as 'no effect' (true only if workloads are interchangeable, which section 5 shows they are not); or discovering GSM8K after the fact and calling it a finding. | The subgroup was **named in the audit before the run** as the one the effect had to survive on, so reporting it is a pre-registered check rather than a search. `scripts/audit_signals.py --workload` and a per-workload alpha table make the breakdown the default view of any multi-workload corpus. `[OURS]` General rule: **a pooled estimate is only a summary if the thing pooled over is not a factor** - and whether it is a factor is a measurement, not an assumption. |
| 42 | **Three separate effects of our own, each significant, each gone at larger n - the design's small-n estimates are systematically inflated.** `[FACT]` (a) trap #38: mean vs extremal, 6/6 with every interval clear of zero, from a feature window whose length was the label. (b) trap #41: a pilot side effect that survived pooling only on the workload it was found on. (c) the GSM8K side effect: **+0.148 at n=8, +0.083 [+0.028, +0.146] at n=20 with all three intervals clear of zero, -0.012 [-0.039, +0.017] at n=80** on 77 fresh prompts. `[OURS]` Only (a) was a coding error. (b) and (c) were correct computations - clustered, paired, bootstrapped, pre-registered - that simply had too few clusters. **The statistics were never the problem; the number of clusters was.** | Measured threshold, not a guess: effects of the size this design looks for (~0.05-0.10 Spearman) need **more than 20 prompts** to be distinguishable, and 8 or 20 will manufacture them. `[OURS]` Rule: **nothing collected below ~80 prompts is reported as a result in this project - only as a pilot, and labelled as one in its own status line.** Corollary from section 4 of that audit, still open: two GSM8K samples disagree at NON-overlapping per-token intervals, which is either (c) happening again or evidence that the per-token intervals themselves are too narrow. |
| 43 | **A calibration study whose own simulator was miscalibrated.** `[FACT]` `probe_interval_coverage.py`'s null generator thresholds an acceptance latent `z + N(0, 0.9)` - variance 1.81, SD 1.345 - at a **standard normal** quantile, so asking for a 0.789 accept rate produced **0.717**. `[OURS]` The study exists to say whether this project's intervals are honest. A 7-point error in the accept rate changes the correlation structure it is calibrated to, so it would have answered that question about a world that is not ours - and the answer would have been quoted as settling the matter. **A measurement instrument built to check other measurements is not exempt from being checked.** | `tests/test_interval_coverage.py` measures what the generator PRODUCES - achieved signal correlation, achieved accept rate, and that neither side predicts better in a large sample - rather than echoing back what it was handed. `[FACT]` The first version of that test asserted `got['signal_corr_target'] == target`, which reads a dict key the generator never uses and passes whatever the generator does. `[OURS]` General rule: **a test for a generator must sample from it.** Asserting on its arguments tests the caller. |
| 44 | **At T > 0 a corpus is a SAMPLE, and every interval in the project was ignoring half of what makes it one.** `[FACT]` The same 20 GSM8K prompts, re-collected with only the sampling randomness changed, moved a step-mean side effect from **+0.0830 [+0.0275, +0.1428], P = 100%** to **-0.0091 [-0.0737, +0.0524], P = 39.5%**. The first interval does not contain the second estimate. `[OURS]` The cluster bootstrap resamples PROMPTS while holding the observed tokens fixed - so it answers 'what if I had drawn other prompts?' and never 'what if these prompts had decoded differently?' Both are real sources of variation at T > 0 and only one was being measured. `[FACT]` The intervals themselves are calibrated (6.4% false positives against a nominal 5%), so this was not a statistics bug - it is a question-scope bug, which is harder to see. | `--decode-seed` separates sampling randomness from prompt selection, since `--seed` drove both and could not pose the question. Priced at n = 80: signs and significance verdicts all hold, point estimates move +0.012 to +0.021. `[OURS]` Rules: **no single-decode result at n = 20**; **quote two decimals, not four**; **confirm anything publishable on a second decode seed**. `[FACT]` Applies to T > 0 only - at T = 0 the component is exactly zero, so the greedy corpora are unaffected. `[FACT]` **PRICED, 7 Sep, eight decode seeds at n = 80**: SD_decode(alpha) = **0.0084**, so a single-draw alpha carries +/- 0.016 at 95%; published intervals are too narrow by a median factor of **1.39** (range 1.17-1.61); and **18 of 18 quantities keep their sign across all eight draws**. `[OURS]` The scope bug was real and the correction is real, but it overturns nothing - the rules opposite were the right response and are now backed by a number instead of two points. [`decode-seed-variance-2026-09-07.md`](docs/audits/decode-seed-variance-2026-09-07.md) |
| 45 | **Comparing signal predictiveness across cells with different acceptance rates compares base rates.** `[FACT]` NF4 -> INT8 on identical prompts raised alpha 0.789 -> 0.849 and **every** per-token correlation fell by ~0.05, draft and target alike, all clear of zero at both decode seeds. Two predictions said otherwise; one of them was written as a CONTROL whose failure was supposed to mean the comparison was invalid. `[OURS]` The cause is arithmetic: a correlation with a binary outcome carries `sqrt(p(1-p))`, and a higher alpha is a less variable label. `[FACT]` The factor predicts all 12 observed correlations to within 0.013 - most within 0.006 - and A5's own move to within 0.0036, with nothing fitted. | Report an alpha beside every correlation, and normalise by `sqrt(p(1-p))` before comparing cells whose alpha differs; `scripts/compare_corpora.py` prints both arms' alpha above the correlation table for exactly this reason. `[OURS]` The general shape is worse than a statistics slip: **the quantity being compared moved for a reason that has nothing to do with the thing being studied**, and the table looked like a finding about quantisation degrading signals. It applies to every cross-cell claim here and to the literature this project audits, whose papers report correlations at unstated acceptance rates. |
| 46 | **At T > 0, adding another decode seed is the worse buy - add prompts.** `[FACT]` Decode noise is prompt-LOCAL: the decode SD measured on random halves of the prompt set exceeds the full-set SD by 1.27 to 1.60 across eight quantities, mean **1.37** against sqrt(2) = 1.414. So it scales as `1/sqrt(n_prompts)`, exactly as the prompt-sampling SE does. `[OURS]` Therefore **doubling the prompt count halves BOTH variance components, while doubling the seed count halves only the decode one - for the same GPU minutes.** The instinct when a T > 0 number looks unstable is to re-run it at another seed; that buys strictly less. | Spend new GPU time on prompts. Use extra seeds for what only they can do: **estimating** the decode component, and confirming a sign. `[FACT]` For data already collected, averaging is nearly free - the mean over m draws has `SE = sqrt(SE_p^2 + SD_d^2/m)`, which took A5 from 0.0158 to 0.0135 over eight draws. `[OURS]` The prompt component does NOT average down across seeds that share a prompt set, which is the part that makes this an asymmetry rather than a free lunch. |

---

## 3a. Seven things this document's own author got wrong

`[OURS]` Recorded separately because a handoff that quietly fixes its own errors teaches nothing.

**1. "The 1024-token context will not fit" (old §5 item 2) was never measured.** It was inferred
from 70 MB of apparent headroom — and that headroom came from the wrong instrument (trap #13).
Measured, 1024 fits at 3.87 GB. The cap survives; none of the reasoning behind it does.

**2. "2/2 rollback mutants killed" was written before the mutants had run.** The real result is
3 killed and 1 correctly surviving, and the survivor was the most informative of the four.

**3. An anomalous memory number was explained with a known trap instead of investigated.**
`measure_c.py`'s self-check peaked at **4.98 GB for two copies of a 0.5B model** — which should
cost about 2 GB. That was written up as trap #12 spill, and a spill *guard* was added on the
strength of it. The real cause was a missing `torch.no_grad()` in the harness itself (trap #15).
The wrong explanation was available, plausible, and already in the project's vocabulary; that is
exactly what made it attractive. It cost a wasted Tier C session, because the bug only became
undeniable when it OOM-ed a T4 with 75% headroom.

**4. A number that disproved the configuration was printed, and not read.** The headline run
printed `weights resident: 7.16 GB` for a pair that is **16.2 GB in fp16**. That single line was
proof the model had been sharded across two GPUs, and it sat in output that was read closely
enough to extract four other figures from. `c = 0.619` went into `plan/14`, `plan/04`, `plan/05`
and the NFR-3 analysis before the next session's OOM exposed it. **Instrumentation only works if
its output is checked against what it should be** — the print statement was added deliberately, in
this very session, *so that* a memory anomaly would be visible, and then it was skimmed.

**5. A false reassurance was written one message after the withdrawal.** Retracting the headline
`c` (item 4), the note added was *"nothing in §3 or §4 depends on these rows."* §3 does not. **§4
is computed entirely from `c = 0.619`** — it is the NFR-3 table, the arithmetic behind a proposal
gate. `[OURS]` The reassurance was written from memory of what §3 and §4 were *about* rather than
from reading what they *used*. **Withdrawing a number is not finished until every consumer of it
has been found**, and a retraction that under-states its own blast radius is worse than none.
Caught the same day; NFR-3 is now marked PROVISIONAL in `plan/05`, `plan/14` §4 and §1 above.

**6. The retraction announced in item 5 was itself incomplete — for a second time.** `[FACT]` A
traceability audit on 28 Aug found the withdrawn `c = 0.619` still standing **unlabelled, as a
settled measurement**, in `plan/03` (twice: the RQ3 sharpening and contribution C5), in `plan/04`
§3, and in `plan/00-INDEX`'s decision log. `[OURS]` The sharpest part is that item 5 **names
`plan/04` as a consumer in its own text** and then claims the correction was propagated to
`plan/05` and `plan/14` — it listed the file it did not fix. `plan/03` was never listed at all.
So the lesson item 5 drew ("withdrawing a number is not finished until every consumer has been
found") was written down and then not carried out. **Naming the consumers is not the same as
correcting them**, and prose that records a lesson can be mistaken for prose that applied it. All
four sites are now labelled. The same audit found a second contradiction, unrelated to the
withdrawal: `plan/00-INDEX` cited a self-pair reading of **0.983** as evidence the `c` instrument
works, while trap #14 in this document describes that same 0.983 as a **spill-corrupted** reading
from the harness that was later found to be missing `torch.no_grad()` (trap #15) — one part of the
record citing a bug's output as proof of correctness, while the two self-checks actually on file
(**1.099 INCONCLUSIVE**, **1.016 PASS**) went unquoted. Both corrected. Full audit:
[`docs/audits/number-traceability-2026-08-28.md`](docs/audits/number-traceability-2026-08-28.md).

**7. The tell was printed in the same table, on the same line, and was not read — one day after
item 4 recorded exactly that failure.** `[FACT]` G1's failing row read `TOKENS 48` while the
reference it was scored against had produced 32. The length column was in the output, beside the
verdict, in a table read closely enough to extract a tie-gap from. `[OURS]` Instead of reading it,
the audit reasoned — carefully, specifically, and about a phenomenon that was not occurring — that
fp16 drift was accumulating in the KV cache across 56 steps. **Item 4 of this list is the same
failure** (`weights resident: 7.16 GB` for a 16.2 GB pair, printed and skimmed), and it was
written down the previous day, in this file, with the countermeasure attached: *check each printed
figure against what it should be, not only against the other figures.* `[OURS]` Writing a lesson
down is not the same as applying it — which is itself item 6's lesson, now demonstrated a second
time. The generalisation worth keeping: **when a check fails, first ask what the check actually
compared**, before theorising about why the thing it compared might differ.

`[OURS]` All seven are the same failure as the first G1 misdiagnosis: **a measurement licenses a
claim about the thing measured, and nothing further.** They sharpen it in three directions:

- #3 — **a familiar explanation that fits is not evidence** (trap #12 was reached for; the cause
  was a missing `no_grad`)
- #4 — **an instrument you added is not an instrument you read**
- traps #16 and #17 together — **the numbers were all present and internally consistent.** A
  monotonic `b(k)` and a plausible `c` both passed inspection while being impossible. Consistency
  is not plausibility.
- #5 — **a retraction is only as good as the search for what depended on it**

The countermeasure has not changed and is still cheap: **when a number is off by 2×, find out why
before naming a culprit you already know** — and check each printed figure against what it *should*
be, not only against the other figures.

---

## 4. Corrections made to the frozen plan

| Document | Correction |
|---|---|
| `plan/02` V1 | Sign corrected to **−0.55**; rule added: verify numeric claims against the body, never the abstract |
| `plan/00-INDEX` | Comparison table re-signed; Pearson/Spearman row added; four decision-log entries |
| `plan/03` sections 2, 5, 6 | Problem statement rewritten; RQ1 recast as magnitude; **H1a struck through as REJECTED, retained not deleted**; H1b added |
| `plan/10` | Superseded banner — dates and contingency ordering no longer current |
| `plan/11` section 4 | **Corrected:** a G1 failure is *not* "almost certainly KV rollback". Check `generation_config` first (30 seconds), then the noise floor, then the cache |
| `plan/06` section 10 | G1 restated as tie-tolerant (ADR-0005) |
| `plan/03` section 7 | **C4 promoted to primary correctness evidence** and given three explicit parts; **C2 struck through as ADR-0001-dropped**, retained not deleted |
| `plan/11` section 4 | **Rollback risk High → Medium**, with the mutation evidence; suspicion order restated as `generation_config` → noise floor → cache |
| `plan/04` section 3 | **VRAM budget corrected against measurement**; the omitted term identified as logits; the WDDM spill and the `mem_get_info` trap documented; ≤ 512 recommended for long local runs |
| `plan/04` section 6 | Constraint 3 (context cap) annotated with the measured cliff |
| `plan/00-INDEX` section H | M0 actions 1–4 marked **DONE**; action 5 (measured `c`) named as the critical path |
| `plan/12` sections 12.1–12.4 | Slice 6 recorded in full, including both self-corrections |
| `plan/14` (NEW) | M2 write-up: `c` measured, `b(k)` confirmed sound, NFR-3 shown unreachable, the depth finding, and the withdrawal of the headline number |
| `plan/03` section 5 | **RQ3 sharpened**: at the measured `c` the honest comparator is best-fixed-k = **1–2**, not the k=4 both papers assume |
| `plan/03` section 7 | **C5 added — cost-model audit**, promoted from a measurement to a contribution |
| `plan/05` NFR-3 | **Recorded NOT MET with its threshold intact.** A gate edited to match the result it failed is not a gate; the failure is the evidence for C5 |
| `plan/04` section 3 | `c` column marked **estimated and two-thirds wrong**; measured values are layer-ratio-shaped, not parameter-ratio-shaped |
| `plan/13` section 4.6 | The "measure `c` at M2" caveat closed, and pointed at `plan/14` |

---

## 5. Still open

**Test suite state, verified 28 Aug after the `load_pair` device changes:**
`python -m unittest discover -s tests -t .` → **19 tests, 0 failures.**

```
tests/test_sampling.py   3 pass   rejection sampler (5/5 mutants killed)
tests/test_corpus.py     3 pass   schema + dual-hash integrity
tests/test_draft.py      1 pass   proposal matches generate()
tests/test_engine.py     7 pass   incl. TestPartialAcceptance (4/4 mutants as predicted)
tests/test_trust.py      5 pass   c and b(k) judged separately (trap #22); no GPU
```

`[OURS]` **Do not read the suite's wall-clock as a benchmark.** Observed 63.6s and 93.5s for the
same green suite; the slow run overlapped another GPU process. Trap #9 applies to the test suite
too — one process on the GPU at a time, or the number means nothing.

**Verification re-run after slice 6's engine change, all green:**

| Check | Result |
|---|---|
| full suite | 14 tests, 0 failures |
| G1 on the real Llama-3.2 NF4 pair | **PASSED** — 100% tie-adjusted, byte-identical to the pre-change run |
| `scripts/mutate_rollback.py` | 4/4 mutants as predicted |

**Closed since the last handoff** — full detail in [`plan/14`](plan/14-m2-cost-ratio.md):

1. ~~`TestPartialAcceptance` fails~~ · 2. ~~`plan/04` VRAM figures~~ · 3. ~~promote C4~~ —
   all **DONE 26 Aug**, see [`plan/12`](plan/12-revised-plan-january.md) §12.
4. ~~**Measure `c`**~~ — **DONE 27–28 Aug.** SpecKV pair **0.584**. `b(k) ≈ 1`.
5. ~~**Is `c` set by depth or parameter count?**~~ — **ANSWERED 28 Aug**, see §2.

**Open, in priority order:**

### Where 28 August stopped, and what to do first

**Nothing is in flight.** Kernel versions 11, 12 and 13 all ran to `complete`; every artifact is
archived under [`m2_results/tier_c/`](m2_results/tier_c/), each with a `provenance.json` naming the
library versions and file hashes it ran against.

| run | what it produced |
|---|---|
| v11 | `c` = 0.201 (headline, INT8) and `b(k)` = 1.20–1.44 |
| v12 | α and E[L], 16 prompts — **summaries only**, so no interval could be recomputed from it |
| v13 | α and E[L], 32 prompts, **with per-step raw data**; verdict recomputable offline |
| v14 | E[L] on the **plan/06 workloads** — the verdict of record |
| v15 | chat template vs raw, **paired in one session**; rejects the formatting explanation |

`[OURS]` v12 → v13 is a lesson worth keeping: v12 stored only summary statistics, so when the
statistics needed correcting, its numbers could not be revisited without paying for the whole run
again. **Store the raw observations, not the summary you happen to want today.**
`python scripts/measure_alpha.py --reanalyse <json>` now recomputes every verdict with no GPU.

**Start here, in this order:**
1. [`docs/audits/workloads-nfr3-2026-08-28.md`](docs/audits/workloads-nfr3-2026-08-28.md) — the
   verdict to quote: NFR-3 on the specified corpus, and the workload that fails inside it.
1b. [`docs/audits/chat-template-2026-08-28.md`](docs/audits/chat-template-2026-08-28.md) — why that
   failure is real, and why prompt format has to be reported alongside any speedup.
2. [`docs/audits/headline-int8-c-2026-08-28.md`](docs/audits/headline-int8-c-2026-08-28.md) — the
   `c` that verdict divides by, and the C5 complication.
3. [`docs/audits/alpha-and-nfr3-2026-08-28.md`](docs/audits/alpha-and-nfr3-2026-08-28.md) — α, the
   acceptance estimator, and the reporting bug in `g1_exact_match.py`. Superseded on the verdict.

`[OURS]` Read them in that order and the second explains the first. Read only the first and you
will quote a pooled speedup without knowing which workload it fails on.

**Then run one step:** MT-Bench roleplay at a proper sample size, item 1f below. NFR-3 is decided
and MT-Bench's failure has survived its leading alternative explanation; the one thread left is
whether **roleplay** is a genuine workload category where speculation does not pay. The command
shape that worked, and the only shape worth repeating:

```
python scripts/kaggle_push.py --steps <one step> --context 512 --k 2 4 8        --repeats 25 --warmup 5 --timeout 3000 --work .kaggle-push/v12
```

`[OURS]` Two steps, one context that survived the trust guard, half the default repeats. That is
what turned nine hours of nothing into seven minutes of result — **not** a better hypothesis.

#### What versions 10 and 11 established about the harness

`[FACT]` Version 10 was read on 28 Aug and had **stalled inside section 0b**: it printed
`gptq OK 2.3.0` and then nothing — no kernel verdict, no pin check, no G1, no summary. Reading it
at all required fixing the poller first, because the Kaggle CLI had started printing
`KernelWorkerStatus.CANCEL_ACKNOWLEDGED` where it used to print `complete`, so a **finished** run
polled as "still running" until the budget expired (trap #32).

`[OURS]` The cause was **trap #33: the run-time cap was on the steps and the hang was in the
setup.** `run()` carried `STEP_TIMEOUT`; every subprocess in section 0b carried none. And `gptq`
serves **step 7 alone** — the least important of the seven — yet it sat in front of step 2, the
number the session existed to get.

Both are fixed, and version 11 is the proof they were the whole obstacle:

- `_bounded()` puts `SETUP_TIMEOUT` (300 s, override with `M2_SETUP_TIMEOUT`) on **every**
  subprocess in setup, and reports a timeout in the words of what timed out.
- `ensure_backends(needed)` installs and probes **only the backends the selected steps use**.
  Version 11 printed `not needed by the selected steps, so not installed or probed: gptq` and
  reached G1 in under four minutes.
- `tests/test_kaggle_harness.py` (7 tests, suite 19 → 26) locks both down, including a check that
  no new unbounded `subprocess.run` reappears in the setup path.

`[OURS]` One honest note. A timed-out version check used to print `transformers held at ?` under
an OK banner — the pin reporting success on the strength of an answer nobody got. That is exactly
the fact this section tells the next reader to check first, so it now reads UNKNOWN. **A guard that
reports a missing answer as agreement is worse than no guard**, and this one had been written the
same day as the guard it undermined.

`[OURS]` **Quota discipline, learned expensively.** 27 h of a 30 h weekly budget went on 28 Aug,
and **21 h of that was two hung sessions producing nothing** (traps #27, #28). Every push now
carries `-t` and every step carries `STEP_TIMEOUT`; do not remove either. A failing run should
cost about four minutes and come back with a named cause — that is the standard now, and anything
that runs longer than its cap without explanation is a bug in the harness, not slow work.

| # | Item | Who |
|---|---|---|
| 1 | ~~**Re-measure the headline pair at INT8.**~~ — **DONE 28 Aug, version 11: `c` = 0.201**, trustworthy at context 512. [`docs/audits/headline-int8-c-2026-08-28.md`](docs/audits/headline-int8-c-2026-08-28.md) | done |
| 1b | ~~**Measure α on the headline pair.**~~ — **DONE 28 Aug, versions 12–13: α = 0.80, IF = 1.643 at k=4, NFR-3 MET marginally.** [`docs/audits/alpha-and-nfr3-2026-08-28.md`](docs/audits/alpha-and-nfr3-2026-08-28.md) | done |
| 1c | ~~**Re-run E[L] on the plan/06 workloads.**~~ — **DONE 28 Aug, version 14: IF = 1.697 pooled, 1.771 on the primaries, MT-Bench fails at 1.398.** [`docs/audits/workloads-nfr3-2026-08-28.md`](docs/audits/workloads-nfr3-2026-08-28.md) | done |
| 1e | ~~**Test the chat template on MT-Bench.**~~ — **DONE 28 Aug, version 15: REJECTED as the explanation.** MT-Bench 1.398 → 1.509, CI [−0.024, +0.266], P(IF>1.5) = 56% templated. The template does significantly help MATH/GSM8K and significantly hurt HumanEval. [`docs/audits/chat-template-2026-08-28.md`](docs/audits/chat-template-2026-08-28.md) | done |
| 1f | ~~**Sample MT-Bench roleplay properly.**~~ — **DONE 28 Aug, version 16: roleplay is NOT a net loss.** `[FACT]` All 80 MT-Bench prompts, 10 per category, each at its own best-fixed-k: **roleplay 1.162** (k=2), CI [1.027, 1.294], **P(IF>1.0) = 99.3%** — and **P(IF>1.5) = 0.0%**, so it fails NFR-3 absolutely. MT-Bench pooled **1.458**, still failing on 4× the sample. **2 of 8 categories clear the gate; all 8 clear parity.** `[OURS]` The larger result is the **oracle bound**: giving each category its own best k gains only **+2.2%** over the best fixed k, which caps category-level adaptive k and agrees with E0.1 and E0.2. Five of six pre-registered predictions held. [`docs/audits/mt-bench-by-category-2026-08-28.md`](docs/audits/mt-bench-by-category-2026-08-28.md) | done |
| 1g | ~~**Amend NFR-3 to name its corpus AND its prompt format.**~~ — **DONE 28 Aug.** [`plan/05`](plan/05-requirements.md) NFR-3 now reads *"on plan/06 §6's four workloads at equal weight, prompts fed raw (no chat template)"*; **the threshold is untouched**. `[OURS]` Both clauses were fixed after the numbers were known, so both were chosen **against** the project's interest — all four (1.697) over the primaries (1.771), raw (1.697) over templated (1.774). It passes under all four combinations, which is why it was safe to choose that way and would not have been safe to choose the other way. | done |
| 2 | ~~**Second pair for the depth finding.**~~ — **DONE 28 Aug, version 17. C5 RESTATED.** `[FACT]` The headline pair's batch sweep gives `c` = **0.200** against layer ratio 0.857 and parameter ratio 0.065 — **neither fits**. Draft step time grew **1.07×** for a **16×** batch increase (dispatch-bound); target grew 2.04× (bandwidth-bound). `[OURS]` The depth claim is **contradicted** on this pair and is withdrawn as a general claim; what replaces it is stronger — **there is no single ratio**, because the two models are under different bounds at batch 1. Across both pairs the parameter estimator understates `c` (1.5×, 3.1×) and so overstates the speedup. [`docs/audits/c5-two-pairs-2026-08-28.md`](docs/audits/c5-two-pairs-2026-08-28.md) | done |
| 3 | ~~**Split-GPU control**~~ — **DONE 28 Aug: co-residency is not a confound**, 0.5838 vs 0.5844. A same-session paired re-run is queued to remove the cross-session caveat. | done |
| 4 | **Acceptance-Dynamics pair — ATTEMPTED 28 Aug (v17) and BLOCKED, for a new reason.** `[FACT]` Not `optimum` this time: `gptqmodel` 2.3.0's **Marlin CUDA extension does not compile** against Kaggle's torch 2.10.0+cu128 on sm_75 (65 nvcc errors, `__nv_bool` vs `__half2*` at `marlin_template.h:1105`) — and section 0b had printed `gptq OK 2.3.0`, because the module imports and the kernel is built lazily on first model load. `[OURS]` Options, cheapest first: pin an older `gptqmodel`; force a non-Marlin GPTQ kernel; or drop GPTQ and load this pair in INT8, which changes the comparison and must be labelled if done. **Put it in its own push** — it compiles CUDA on first use, so its cost is unknown, and in v17 Kaggle's session cap outran the step timeout so the failure came back as silence. **RE-DIAGNOSED 9 Sep, off-GPU: the recorded diagnosis was wrong in two ways.** `[FACT]` There is **no `gptqmodel` 2.3.0 on PyPI** (2.2.0 jumps to 4.0.0), so the version in the line above is misattributed. `[FACT]` Current `gptqmodel` gates Marlin at compute capability **>= 7.5** and requires `dtype=torch.float16` at exactly 7.5, verified in `nn_modules/qlinear/marlin.py` - **sm_75 is supported today**, so the failure was a build that predated the Turing path, not a torch 2.10 incompatibility. `[OURS]` So the cheapest fix is **none of the three options recorded here**: bump the version and pass `dtype=torch.float16`, with `BACKEND.GPTQ_TORCH` as the zero-compile fallback. Options, evidence and the exact cell in [`docs/research/gptqmodel-marlin-sm75-2026-09-09.md`](docs/research/gptqmodel-marlin-sm75-2026-09-09.md). Still **unverified**: whether Kaggle's container can JIT-compile Marlin at all. | next session |
| 7 | **M4 trace corpus - ALL FOUR core factors measured on Tier L, and the uncertainty on them is now measured too.** `[FACT]` Side **inert**; aggregation **real and replicated**; temperature **+0.005, below the decode noise**; workload **0.083**; compression **+0.05 to +0.06** (3.6 sigma once decode variance is included). **A5 = +0.2135 [+0.1869, +0.2400]**, an eight-draw mean. `[FACT]` Trap #44 is priced (median interval inflation **1.39**, 18 of 18 signs stable) and trap #46 says where to spend next: **prompts, not seeds**. `[OURS]` What remains is **one manual step**: the Tier C headline run - built, guarded, bundle and prompt digest verified, checklist at [`KAGGLE_RUN_CHECKLIST.md`](KAGGLE_RUN_CHECKLIST.md). It needs a Kaggle session with T4 x2 and internet on; nothing else in the degree scope is blocked on it. **Everything that can be done off a Kaggle GPU is done.** | next |
| 8 | **M7 controller - BUILT 9 Sep. `specaudit/controller.py`, 21 tests, G1 re-run and byte-identical to its recorded numbers.** `[FACT]` `ConfidenceStop` stops drafting when the just-proposed token's own signal fails a threshold; it lives inside `draft.propose`, so the target has not run when it decides and **leakage is impossible by call graph, not by rule**. `k` is now an UPPER BOUND everywhere in the engine. `[FACT]` Pilot on the real `tier_l` pair, 12 prompts: **+5.3% IF at c = 0.20, +9.8% at 0.30, +14.2% at 0.40**, and **0 defects** against pure target decoding (every divergence tie-explained, at the comparator's own rate). `[OURS]` n = 12 and the threshold is tuned in-sample, so that is a **pilot, not a result** - the held-out figure is +2.7% to +4.0%. Owed: a cluster bootstrap over prompts, a second decode seed, and a threshold fitted on n >= 80. [`tier_l_results/controller_pilot/`](tier_l_results/controller_pilot/) | built |
| 8b | **M7 controller - G3 PASSED 9 Sep, and the milestone now has a number to beat.** `[FACT]` Per-step oracle-k ceiling **+18.48%** (four workloads) / **+20.42%** (GSM8K) over best-fixed-k at c = 0.20. `[FACT]` A legal draft-side early-stop rule - one threshold, no model - reaches **+4.03% / +2.67% held out**, one fifth of the ceiling, with **draft_confidence, margin and entropy interchangeable**. `[FACT]` The previous step's acceptance count correlates +0.15 to +0.19 and captures **nothing**. `[OURS]` So build the threshold rule first: it is the whole of what has been shown to work, and any learned controller must beat **+4.0%**, not zero. **Two things are owed before that number can be published**: a paired cluster bootstrap over prompts on the controller gain (it currently has NO interval), and a second decode seed, since this is one draw. `scripts/oracle_k.py`, 10 tests; [`docs/audits/oracle-k-gap-2026-09-09.md`](docs/audits/oracle-k-gap-2026-09-09.md). | next |
| 5 | ~~**Rotate the Kaggle token.**~~ — **DONE 28 Aug.** The token that was pasted into a chat transcript is revoked; a replacement is in `~/.kaggle/access_token` and authenticates (`kaggle kernels list --mine` returns the account's kernels). `[OURS]` The hygiene notes still apply to the REPLACEMENT and do not close with the rotation: that file is world-readable on Windows (`chmod 600` is a no-op there), `.env` holds `KAGGLE_KEY`, and both are gitignored — keep them that way, and never paste a token into chat. | done |
| 6 | ~~**Put a venue deadline on the roadmap.**~~ — **CLOSED 28 Aug at the author's direction: deferred until the college asks for it.** Not a code decision and not on the critical path; ADR-0003 already defers venue selection to February, once the audit result is known. Reopen when the department names a submission requirement. | closed |

All of 1–4 are one command: `python scripts/kaggle_m2_session.py`.

~~**G1 FAILS at 48 tokens on the self-pair**~~ — **RESOLVED 28 Aug. The engine was correct; the
harness was comparing against a reference that stopped earlier.**

`[FACT]` Qwen2.5-0.5B declares its stop tokens twice and differently — `tokenizer.eos_token_id` =
**151645**, `model.generation_config.eos_token_id` = **[151645, 151643]** — and emits **151643**
at position 31. `transformers.generate` stopped at 32 tokens, ours ran to 48, and `compare()`
scored the length difference as a divergence at index 32, measuring a genuine 1.13 logit gap at a
position where nothing had diverged.

`[FACT]` `scripts/g1_horizon_probe.py` runs four decoding paths differing in one variable each:

```
A vs C    IDENTICAL   (our KV cache; chunk size held at k+1)
C vs D    IDENTICAL   (chunk size k+1 vs 1; no cache in either)
B vs D    same prefix, different LENGTH 32 vs 48
A vs D    IDENTICAL   (our path against full recompute - the ground truth)
```

`[OURS]` **The GEMV-vs-GEMM hypothesis is refuted, not merely unproven**: `C vs D` holds chunk
size as the only difference and comes back identical. And `A vs D` is a **stronger** guarantee
than G1 itself asks for — our engine matches full-recompute greedy decoding, which shares no
cache, no multi-token window and no library generation loop with it. G1's usual reference,
`transformers.generate`, is itself an optimised path.

`[FACT]` **G1 passes at 48 tokens: 100% exact, 8/8.** Mutants **4/4 as predicted**. Suite **66
tests, 0 failures**. Fixes: `_eos_set()` in `specaudit/engine.py` (accepts an id, a list, or
None), `classify_lengths()` in `specaudit/equivalence.py` (a prefix relationship is its own
outcome and carries **no gap**), and `g1_exact_match.py` now reads stop ids from the model.
Recorded as **trap #34** and as §3a item 7. Full write-up, with the superseded audit kept verbatim
as an appendix:
[`docs/audits/g1-token-horizon-2026-08-28.md`](docs/audits/g1-token-horizon-2026-08-28.md).

`[OURS]` Two consequences to carry forward. **The caveat is lifted** — G1 may be quoted as passing
without a token horizon, and the phrase "equivalence holds to a horizon" must not be used, because
it was a hypothesis and it was wrong. **And the link to `b(k) < 1` is severed**: the two were filed
as one mechanism seen from two directions, and that was one *guess* applied twice.


**Open decisions never fully answered:**

- ~~**Venue**~~ — **closed 28 Aug**, deferred until the college asks. The shape was already
  settled by ADR-0003 (project first, paper after; venue chosen in February once the audit result
  is known), so what remained was only a calendar date. `[OURS]` The earlier note argued this was
  the one item a slipped date makes *unrecoverable*. That still holds as a risk — but it is the
  author's call to carry it, and carrying a known risk deliberately is not the same as missing it.
  Reopen the moment a department deadline is named.
- ~~The `specaudit-gpu-check` kernel and `specaudit-drill` dataset~~ — **deleted 28 Aug.** Both
  were superseded: `environment()` (step 0) reports far more than the gpu-check kernel ever did,
  and the drill corpus was a rehearsal artefact whose purpose was served. `[FACT]` Checked before
  deleting — no surviving kernel attached either (`dataset_sources` empty on both scratch
  notebooks), and the only repo references were this note and a historical row in plan/12.
  **Still on Kaggle: ten repo-sync datasets** (`major-project`, `sathwik-ch`, `sathwik-chappala`,
  `sathwik-major`, `sathwik1`..`sathwik6`, ~43 MB, all 27 Aug). `[OURS]` They are the abandoned
  upload-the-repo workflow that `make_kaggle_bundle.py` replaced — the same workflow that lost a
  session to a partial sync (trap #23). Nothing references them; they are safe to delete.
- **`logits_to_keep` is still on the table.** Slicing before `.float()` removed the fp32 copy, but
  `lm_head` still runs over every fed position — another ~0.26 GB at 1024 context. It changes the
  model-call contract in the most safety-critical function, so it needs its own slice with G1 and
  the mutation harness re-run, not a drive-by edit.
- **`b(k) < 1` is RE-FRAMED, and the useful half is settled.** `[FACT]` The literature's `+1`
  claims verification cost is **independent of k** — a claim about a *slope*, which needs no
  baseline. Tripling the verified tokens (k=2 → k=8) costs **+2.2% to +3.1% in fp16** on every
  stored measurement and **+18.7% at INT8**, on the same pair, device and contexts, differing only
  in quantisation. `[OURS]` **So the `+1` is essentially exact in fp16 and wrong by ~19% at INT8**,
  which is why NFR-3's arithmetic needs measured `b(k)` on the headline pair — it was already doing
  the right thing, and now there is a reason. What remains open is a residual `b < 1` of 3–5% that
  lives in the **baseline** `t_target_1`, not in `t_verify`: *why is a one-token forward measured a
  few percent slower than a three-token one?* `scripts/probe_verify_cost.py` has still never been
  run on Tier C, and that is the run that would close it.

---

## 6. The M2 toolchain, and how to read what it prints

M2 is no longer inherited work — it is running. This section is the operating manual for the three
tools, because every guard in them was paid for by a specific failure.

### `scripts/measure_c.py` — `c`, `b(k)`, `c_engine`

```
python scripts/measure_c.py --pair speckv --k 2 4 6 8 --context 128 512 --json c.json
```

`--pair`: the three Tier C configurations (`speckv`, `headline`, `acceptance`) plus two that label
their own output unusable — `tier-l` and `self`.

`[OURS]` **It measures three things, not one, because the formula hides an assumption.**
`IF(k) = E[L]/(k·c + 1)` charges the target's verification of k+1 tokens as `1`, the same as
decoding a single token. That is the memory-bandwidth argument — asserted by both disputed papers,
measured by neither. So it also reports `b(k) = t_verify(k)/t_target_1` and the honest form
`IF(k) = E[L]/(k·c + b(k))`. **Measured: `b(k) ≈ 1`. The literature is right**, and that is now
evidence rather than assumption.

It separates **`c_raw`** (forward only, comparable with the literature) from **`c_engine`**
(`propose` end to end, including one `(V,)` host copy per token — measured at +1 to +3 ms, 4–7%).

### `scripts/probe_step_cost.py` — depth or parameters?

Batch sweep. Overhead does not amortise with batch size; arithmetic does. **This produced §2's
finding** and is the load-bearing evidence for contribution C5.

### `scripts/kaggle_m2_session.py` — one paste, the whole queue

```
!cd /kaggle/working && PYTHONPATH=/kaggle/working python scripts/kaggle_m2_session.py
```

`[OURS]` **Steps run sequentially even when a second GPU is idle**, and that is deliberate. §2's
finding says batch-1 cost is bound by per-layer *host* dispatch; Kaggle gives 2 vCPU. Running two
measurements at once would contend for exactly the resource under measurement — trap #9 with a new
face. **The second card is used as a control (`--split-devices`), never to go faster.**

### `scripts/kaggle_push.py` — the agent-runnable loop

```
python scripts/kaggle_push.py --env-only    # diagnostics only, ~2 min, nothing measured
python scripts/kaggle_push.py               # the full M2 queue, waits, prints the log
```

Builds the bundled cell, wraps it in a one-cell notebook, pushes it to
`sathwikchappala/major-project-runs`, polls until the run reaches a terminal state, pulls the
kernel log and prints it.

`[OURS]` **This is the fix for the real bottleneck.** Four Tier C sessions were lost to
environment breakage that took ten seconds to diagnose and a whole human round trip to observe.
That loop was so slow that fixes were batched, which is how traps #24 and #26 arrived in the same
run and were read as one bug. Push-poll-pull turns evenings into minutes and makes failures arrive
one at a time.

Two things make CLI pushing safe now, where trap #2 said it never was:

1. `machine_shape` in the kernel metadata (`NvidiaTeslaT4`, which is Kaggle's only T4 option and is
   the two-card one). `[FACT]` The server round-trips it — pull the kernel back and it is still
   set. The rule in trap #2 predates this field.
2. The guarantee is downstream anyway: the session **refuses to measure on a non-T4**. A
   misallocation self-reports instead of producing a plausible ratio.

`--env-only` is the mode to use for anything that is not a measurement.

### Every guard, and the failure that bought it

| Guard | Trap | What it does |
|---|---|---|
| pre-load VRAM vs `--baseline-gb` | #9 | won't vouch for timings taken under contention |
| allocator peak vs device total | #12 | declares the run **SPILLED**, orders the timings discarded |
| relative IQR per measurement | #9 | an idle T4 repeats to ~1–2%; above 5% the run is untrustworthy |
| `b(k)` monotonicity | — | verifying more tokens cannot cost less |
| **`b(k) < 0.98`** | **#16** | a set of ratios can rise smoothly and still all be impossible |
| **baseline re-measured after the sweep** | **#16** | separates clock drift from a real effect |
| `assert not torch.is_grad_enabled()` | #15 | the missing `no_grad` that OOM-ed a T4 cannot return |
| **`_assert_placed`** | **#17** | every parameter on one named card — no silent sharding |
| **`ensure_backends()`** | **#18, #24** | one install transaction, transformers pinned, **all** backends re-probed **after all** installs |
| **`burn_in()`** | **#19** | drives clocks up before the first timing; a cold T4 gave 15–28% spread |
| **version drift report** | #3, #6 | prints Tier C's torch/transformers against the Tier L reference |
| **`build_stamp()`** | **#20** | SHA-256 per script, so a stale upload announces itself |
| **`make_kaggle_bundle.py`** | **#23** | one self-extracting cell — removes the sync step entirely |
| **`hf_auth()`** | **#21** | one `whoami` before any model; gated steps skip with instructions |
| **`specaudit/trust.py`** | **#22** | judges `c` and `b(k)` separately, so one cannot discard the other |
| broad `RuntimeError` + message match | #14 | OOM wears three exception types |
| `--pair self` | — | `c` must be 1.0 — **PASS / INCONCLUSIVE / FAIL** |

`[OURS]` The three instruments that must never be swapped: **CUDA events** for timing, one process
on the GPU (never bare wall-clock, trap #9); **`max_memory_allocated`** for memory (never
`mem_get_info`, trap #13); **allocator peak vs device total** for "does it fit" (never the absence
of an OOM, trap #12).

`[OURS]` And the habit ADR-0004, trap #6 and trap #17 all taught: **pin library behaviour
explicitly, never inherit it.** Three times now a library default — not our own logic — was the
live correctness hazard, and the third one did not even raise an error.

---

## 7. Map of the code

`docs/audits/` holds findings too long for this file and too load-bearing for a chat log — start at [`docs/audits/README.md`](docs/audits/README.md), which indexes them with a status per finding. `tier_l_results/<timestamp>/` holds machine-readable verdicts for the Tier L gates, written by `scripts/run_tier_l_gates.py`. `[OURS]` Both directories exist because of the same 28 Aug finding: a claim whose evidence is a scrolled-away terminal is a claim nobody can check.

```
CONTEXT.md                       glossary (25 terms, with _Avoid_ lists)
HANDOFF.md                       this file
docs/adr/0001..0007              scope / trace schema / delivery split /
                                 pure target decoding / G1 tolerance /
                                 int4 graph engine / optional Rust extension
plan/00-INDEX.md                 navigation + decision log
plan/12-revised-plan-january.md  CURRENT scope and schedule (supersedes plan/10)
plan/13-e0-results.md            E0.1 + E0.2 write-ups
plan/14-m2-cost-ratio.md         M2: c measured, NFR-3 not met, the depth FINDING
specaudit/sampling.py            modified rejection sampling (never altered)
specaudit/draft.py               draft proposal + per-token signals
specaudit/engine.py              speculate_step (cached) / speculate_step_uncached (ORACLE) /
                                 generate
specaudit/loading.py             pair loading + FR-15 + ADR-0004 + explicit device
                                 placement, asserted (trap #17); fp16/int8/nf4/gptq
specaudit/corpus.py              ADR-0002 trace schema, dual-hash integrity
specaudit/equivalence.py         tie-tolerant comparison, per-config noise floors
specaudit/trust.py               is a timing trustworthy? judged PER QUANTITY
analysis/e01_*, e02_*            the two CPU-only results
scripts/g1_exact_match.py        the G1 gate
scripts/measure_noise_floor.py   per-configuration tolerance measurement
scripts/measure_vram_ceiling.py  Tier L context ceiling, by allocator stats not mem_get_info
scripts/measure_c.py             measures c, b(k), c_engine; 10 guards (Tier C only)
scripts/probe_step_cost.py       batch sweep; PRODUCED the depth finding (C5's evidence)
scripts/kaggle_m2_session.py     the whole remaining M2 queue, one paste, sequential
scripts/make_kaggle_bundle.py    packs it all into ONE Kaggle cell; no file sync
scripts/mutate_rollback.py       injects 4 defects; proves the G1-style test is a real gate
scripts/g1_horizon_probe.py      four decoding paths, one variable apart; ground-truth check
scripts/check_hf_access.py       gated-repo verification
scripts/kaggle-drill.sh          7-stage export/pull wizard
external/SpecKV                  upstream archive, pinned at 9207e38
```

`[OURS]` **`speculate_step_uncached` is load-bearing and must never be deleted.** It is the oracle
the cached path is validated against, and it is the Q10 recompute-assertion harness — those turned
out to be the same object.

`[OURS]` **`scripts/probe_step_cost.py` is load-bearing for the PAPER, not for the code.** Its
batch sweep is the entire evidence for contribution C5 — that `c` tracks depth at batch 1 and
parameter count at batch 16. Delete it and C5 becomes an assertion again.

`[OURS]` **`scripts/mutate_rollback.py` is the second load-bearing test artifact.** Its four
expectations encode a real property of the engine — including that one mutant *must* survive. If a
future change makes mutant C start failing, the recompute path has changed and the self-healing
guarantee in §2 no longer holds. Re-run it after any edit to `_crop`, `speculate_step`, or the
verification-window indices.

### Optional Rust extension (30 Nov 2026, ADR-0007)

`[OURS]` Not needed by anything; everything falls back to Python. It holds one component,
the Rust twin of `specaudit.ngram.NgramIndex` (prompt lookup).

```
python scripts/build_native.py            # build (release) + install into THIS python
python scripts/build_native.py --remove   # uninstall
python -c "from specaudit import _native; print(_native.backend())"
SPECAUDIT_BACKEND=auto|python|native      # default auto: Rust if built AND fresh
SPECAUDIT_REQUIRE_NATIVE=1                # fallback becomes an error (use when timing)
SPECAUDIT_CHECK_INDEX=1                   # engine compares index vs lookup every step
python scripts/bench_native.py index      # old lookup vs Python index vs Rust index
```

- Needs rustup (stable, MSVC) and maturin. Close Streamlit before rebuilding: Windows
  locks the loaded `.pyd`.
- A build is **stale** when its compiled-in source hash differs from the crate on disk;
  stale builds are never used (`auto` falls back, `native` raises).
- `fast_generate(..., copy_index=True)` uses the index in the engine; no caller sets it.
- Results and the CPU-only timing rules: `tier_l_results/native/RESULT.md`. Design and
  rejected options: `concepts_brief.md`, `egm_lite_alternatives.md`.

### How to re-verify everything, in order

```
python -m unittest discover -s tests -t .    # 66 tests, expect 0 failures
python scripts/g1_exact_match.py             # expect TIE-ADJUSTED 100.0%, G1 PASSED
python scripts/mutate_rollback.py            # expect 4/4 as predicted, incl. C surviving
python scripts/g1_horizon_probe.py           # expect A vs C, C vs D and A vs D all IDENTICAL
python scripts/measure_vram_ceiling.py       # optional; expect 1024 at ~3.87 GB
python scripts/measure_c.py --pair self --context 128   # harness check; expect c ~ 1.0
```

On Tier C, generate the cell and paste it — no upload, no sync:

```
python scripts/make_kaggle_bundle.py      # writes kaggle_cell.py
```

`[OURS]` Regenerate it after **any** code change. The cell carries the same hashes
`build_stamp()` prints, so a stale cell is the only remaining way to run stale code, and it
says so on unpack.

`[OURS]` Run them **one at a time** (trap #9). Set `PYTHONPATH` to the repo root.
