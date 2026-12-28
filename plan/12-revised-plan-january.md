# 12 — Revised Plan: Degree Scope by January

**17 December 2026.** The controller and dashboard are running. Use the
[December plan](15-december-update.md) for the remaining schedule and review criteria.

**Written 26 August 2026.** Supersedes the M0–M9 schedule in [`10-roadmap.md`](10-roadmap.md).
**Supersedes because:** the original roadmap was written without a stated time budget. The actual
budget is **solo, ~12 h/week**, and the college requires the working project first with the
publication afterwards.

Decisions recorded in [`../docs/adr/`](../docs/adr/) 0001–0003.

---

## 1. The budget

26 Aug 2026 → 31 Jan 2027 is **~22 weeks ≈ 264–308 hours**. The full option-(b) scope costs ~350 h.
The gap is closed by moving paper-grade work to Feb–April, where the paper itself lives.

| | January scope (degree) | Feb–April scope (paper) |
|---|---|---|
| Engine, KV rollback, G1 correctness | ✔ | |
| Baselines, measured `c`, oracle-k | ✔ | |
| Trace corpus, per-token arrays | ✔ | |
| **Minimal signal selection** (best within-cell signal, ~1 day) | ✔ | |
| Controller + A1 + A5 ablations | ✔ | |
| Demo dashboard | ✔ | |
| Exact-match correctness at T=0 | ✔ | |
| **Full audit grid** (side × aggregation, CIs, BH–FDR) | | ✔ |
| TV / KS distributional equivalence at T>0 | | ✔ |
| Replication on the second pair | | ✔ |
| Paper write-up, venue choice | | ✔ |

`[OURS]` The split works because **the controller needs only minimal signal selection**, not the full
grid. The grid exists to support the paper, which is not due in January.

---

## 2. Schedule

| Window | Weeks | Hours | Work | Gate |
|---|---|---|---|---|
| **Now – 6 Sep** | 2 | 24 | E0.2 (re-run their Phase 3 notebook for k̄); fork SpecKV; HF access requests; Kaggle T4 drill with dummy data; E0.1/E0.2 results note; **write the rejection-sampler reference test first** | — |
| **7 Sep – 25 Oct** | 7 | 84 | **M1 engine.** Chain speculation, modified rejection sampling, KV rollback, recompute-assertion harness | **G1: 100% exact-match at T=0** ← hard halt |
| **26 Oct – 22 Nov** | 4 | 48 | **M2** baselines, fixed-k sweep, CUDA-event timing, **measured `c`**; **M3** oracle-k | **G2: ≥1.5× over AR**; **G3: oracle gap** ← kill signal |
| **23 Nov – 20 Dec** | 4 | 48 | **M4** pilot corpus (~2k records) through the *entire* pipeline, then full collection with per-token arrays | **G4: full provenance, pilot clean** |
| **21 Dec – 10 Jan** | 3 | 36 | Minimal signal selection; **M7** controller + A1 (features) + A5 (leakage bound) | beats best-fixed-k, or ties with the framing in §4 |
| **11 – 31 Jan** | 3 | 36 | **M8** demo dashboard (**20 h hard cap**), C4 exact-match, integration, viva prep | project submitted |
| | **22** | **276** | | |

**Feb–April:** full audit grid, TV/KS equivalence, replication pair, remaining ablations, write-up,
venue selection.

---

## 3. Contingency

> ⚠ **7 Sep 2026 — the contingency's top risk was real, and it nearly landed.** `[FACT]` Section 3
> below says *"Never cut the pilot corpus. Collecting the corpus once, wrong, is still the top
> risk."* On 7 September the corpus SCHEMA was checked against plan/06 section 7 for the first time
> and could not answer it: no target-side per-token signals, no top-2 margin, no `prompt_id`. Two of
> the design's four core factors are declared **free**, and they were not free — they were a re-run
> of all 24 cells, payable at analysis time.
>
> `[OURS]` The lesson is narrower and more useful than "be careful with the corpus": **a risk
> register entry is not a control.** This risk was written down in this document, in this section,
> and it did not prevent anything, because nothing in the workflow ever walked backwards from a
> promised analysis to the column it needs. That walk is now done, and the schema refuses to write a
> record that cannot support it.
> [`../docs/audits/corpus-schema-gap-2026-09-07.md`](../docs/audits/corpus-schema-gap-2026-09-07.md).



`[OURS]` **M1 is the binding risk.** If the engine slips past 25 October:

1. **Narrow the audit breadth first** — fewer cells, one temperature. The audit is paper-mandatory,
   and the paper is a February deliverable.
2. **Never cut the controller or the demo.** Both are degree-mandatory.
3. **Never cut the pilot corpus.** Collecting the corpus once, wrong, is still the top risk.

The order matters: the original roadmap's contingency was "only C1 completes", which is now exactly
backwards. C1 can slip; the system cannot.

---

## 4. Decisions taken 26 Aug 2026

| # | Decision |
|---|---|
| Q2 | **H1a stays in the record, marked pre-registered and rejected**, with E0.1 as the test. A measurement-rigour paper that deletes its own failed prediction forfeits what it is selling. |
| Q3 | **Extremal signals** (`min_draft_confidence`, `max_draft_entropy`) are **first-class audited signals**. SpecKV's own feature importances rank them 1st and 2nd. |
| Q4 | **Project first, paper after** (college requirement). Venue chosen in February; default a **Scopus-indexed IEEE conference**, with an ML workshop as an upgrade path, not the primary plan. |
| Q6 | GPU budget ≈ 60–80 T4-hours across Nov–Jan, inside the 30 h/week Kaggle quota. Log usage weekly. |
| Q7 | **E0.2 runs by re-running SpecKV's released Phase 3 notebook** over `phase2_step_results.csv`. `phase3_policy_comparison.csv` has no γ column. |
| Q10 | **Recompute-assertion harness**: every N steps, re-forward the accepted prefix and assert logit equality against the cached path. Written before the engine, alongside the reference test. |
| Q11 | **No paper drafting before February.** E0.1/E0.2 captured as a ~2 h results note instead of a ~30 h draft. |
| Q12 | **Drop the TinyLlama → Llama-2-7B-GPTQ pair and tree speculation.** Two pairs remain. |
| Q13 | **Demo = live mechanism on Tier L + replayed Tier C speed.** The live demo shows adaptive k and byte-identical output, never a speed number. No live Kaggle session during the viva. |
| Q14 | **Controller framing, fixed now:** the contribution is *provably identical output with automatic k selection* — no per-workload tuning, byte-identical results. This survives a tie with best-fixed-k. |
| Q15 | **Per-token arrays only; every aggregate derived offline.** See ADR-0002. |
| Q16 | **E0.2 this week or next**, before the engine starts. |

---

## 5. What is no longer true in earlier documents

| Document | Stale claim |
|---|---|
| [`10`](10-roadmap.md) | Entire M0–M9 Apr–May schedule — superseded by §2 |
| [`03`](03-project-definition.md) §2, §6 | "Opposite signs"; H1's <0.3 threshold; H1a as an open hypothesis |
| [`00-INDEX`](00-INDEX.md) §A, §C | "Much of ρ = 0.56 may be between-cell variance" — falsified (89.7% within-cell) |
| [`06`](06-experimental-design.md) §7 | 24-cell core factorial and the compression OFAT arm |
| [`04`](04-compute-and-constraints.md) §3 | Third model pair (Acceptance Dynamics reproduction) |
| PRC-1 deck | Contradiction slide and speaker notes |

`[OURS]` These are listed, not yet edited. The corrections in [`02`](02-verification-log.md) V1 and
[`00-INDEX`](00-INDEX.md)'s comparison table are done; the rest follow when each document is next
touched.

---

## 6. M0 verification results — 26 August 2026

### 6.1 Model access — one real schedule risk

| Repo | Gated? | Action |
|---|---|---|
| `meta-llama/Llama-3.2-1B-Instruct` | **`gated=manual`** | **Request today** |
| `meta-llama/Llama-3.2-3B-Instruct` | **`gated=manual`** | **Request today** |
| `Qwen/Qwen2.5-0.5B-Instruct` | no | none |
| `Qwen/Qwen2.5-7B-Instruct` | no | none |

`[FACT]` **`gated=manual` means a human at Meta reviews each request** — not auto-approval on
licence acceptance. Lead time is not knowable in advance.

`[FACT]` **26 Aug, approx. 2 h after request: access granted to `meta-llama/Llama-3.2-1B`.**
`[OURS]` **That is the base model, not an Instruct variant, and the project does not use it.**
SpecKV's released `paper_numbers.json` names its pair explicitly:

```
"draft_model":  "meta-llama/Llama-3.2-1B-Instruct"
"target_model": "meta-llama/Llama-3.2-3B-Instruct"
```

`Llama-3.2-1B`, `Llama-3.2-1B-Instruct` and `Llama-3.2-3B-Instruct` are **three separate repos, each
`gated=manual`**. Reproducing SpecKV's anchor cell requires the two **-Instruct** repos; the granted
base model reproduces nothing.

`[FACT]` **26 Aug: access VERIFIED for both `-Instruct` repos** (§6.6 finding 6). Resolved.
Original note retained for the record: `[OURS]` Worth one
check before M1 relies on it — the pair that must load is specifically
`meta-llama/Llama-3.2-1B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`, verifiable in one line
once an HF token is configured:
`python -c "from huggingface_hub import snapshot_download; snapshot_download('meta-llama/Llama-3.2-1B-Instruct', allow_patterns='config.json')"` Meta's gate form often propagates across the
Llama-3.2 collection, so they may already be granted — but that must be checked, not assumed. Lead
time here was ~2 hours, so this is unlikely to threaten the 7 September M1 start provided the
requests are in.

`[OURS]` **M1 starts 7 September and its development pair is the gated one.** Mitigation: bring the
engine up on **Qwen2.5-0.5B → Qwen2.5-1.5B/3B**, which are ungated and download immediately. The
sampler seam and the KV-rollback assertion harness are model-agnostic, so nothing is lost. Switch to
the Llama pair for the SpecKV calibration run once access lands. **Access is on the critical path only
for calibration, not for engine bring-up** — provided the request goes in now.

`[FACT]` Ungated mirrors exist (`unsloth/Llama-3.2-1B-Instruct`, 529k downloads;
`unsloth/Llama-3.2-3B-Instruct`, 176k). `[OURS]` Treat these as a last resort, not the plan: the Llama
3.2 Community License governs the weights however they are obtained, and for a paper the official repo
is the citable source. Qwen is the cleaner unblock because no licence question arises at all.

### 6.2 VRAM budgets confirmed

`[FACT]` Parameter counts from safetensors metadata match [`04`](04-compute-and-constraints.md) §3
exactly: Llama-3.2-1B **1.236 B**, Llama-3.2-3B **3.213 B**, Qwen2.5-0.5B **0.494 B**,
Qwen2.5-7B **7.616 B**.

`[FACT]` Measured with `hf-mem` (HTTP range requests, no download):

| Model | Weights FP16 | KV @ 2048 ctx |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.988 GB | 24 MiB |
| Qwen2.5-7B-Instruct | **15.23 GB** | 112 MiB |

`[OURS]` **The Qwen pair at FP16 is 16.2 GB — it does not fit a 16 GB T4.** INT8 for the target is
confirmed mandatory, not a preference, which is why target quantisation is a logged control variable
and not an implementation detail.

### 6.3 Rejection sampler — reference tests written before the engine

`[FACT]` Seam: `specaudit.sampling.speculative_step(p, q, proposed, rng)`, a pure function over arrays
— no model, no KV cache, no torch. Three tests in `tests/test_sampling.py`:

1. **Output distribution equals the target's** (200k trials, draft deliberately near-opposite to target)
2. **Greedy exact-match at T=0** — G1's property at the seam, where failure is diagnosable in
   milliseconds rather than hours
3. **Position indexing** — each position verified against its own `p[i]`

`[FACT]` **Mutation-tested: 5 of 5 injected bugs killed** — accept on `q/p`, unnormalised residual,
off-by-one into `p[i+1]`, always-accept, and residual drawn from `p[0]`. `[OURS]` The suite has
demonstrated bug-catching power rather than assumed it, against exactly the error classes
[`11`](11-risks.md) §1 names.

### 6.4 SpecKV archive and the Kaggle export drill

`[FACT]` **SpecKV archived locally** at `external/SpecKV` — full history, 12 commits,
HEAD `9207e38` (2026-05-06), 4.3 MB. `phase2_step_results.csv` is 275,582 bytes,
sha256 `720a0039aa4c6822…`. E0.1 and E0.2 are now reproducible against a pinned revision
even if the upstream repo disappears.

`[OURS]` **The GitHub fork is still outstanding** and needs the user's account — one click at
`github.com/Amorfati123/SpecKV`. The local clone already discharges the archival risk; the fork
additionally gives a citable, public snapshot for the paper's artifact statement.

`[FACT]` **Corpus round trip verified locally.** `specaudit/corpus.py` writes the ADR-0002 schema
(per-token arrays, full provenance, no aggregates) to Parquet with a sha256 manifest, and
`verify_corpus` re-reads and re-checks after transit. A 2,000-step pilot corpus is **239 KB**, so
**50k steps ≈ 6 MB** — storage is a non-issue, and it stays that way because C2's hidden states
are out of scope.

Three write-time guards were confirmed to fire, not assumed to:

| Guard | Catches |
|---|---|
| Forbidden-aggregate | any `mean_/max_/min_` column reaching disk (ADR-0002) |
| Array-length | `len(array) != k` — misaligned per-token data |
| Accept-prefix | an `accept_vector` that is not 1s-then-0s, i.e. an off-by-one |

### 6.5 Kaggle drill — EXECUTED 26 August 2026

`[FACT]` **The export → Kaggle Dataset → local pull loop works end to end.** Account
`sathwikchappala`, auth via `ACCESS_TOKEN` (`~/.kaggle/access_token`), kaggle CLI 2.2.4.

| Step | Result |
|---|---|
| Build 2,000-step pilot corpus | 239,391 bytes, sha256 `eb8fe234…` |
| Push as private Kaggle Dataset | `sathwikchappala/specaudit-drill` |
| Pull back and verify | **sha256 identical; dataframe byte-identical; arrays intact** |

`[OURS]` A dead Kaggle session no longer costs a week. The loop that protects the corpus has been
run, not assumed.

### 6.6 Three environment findings that change how we build

**1. GPU access needed phone verification; CLI-pushed kernels then allocated a P100.**
`[FACT]` Before phone verification, kernels with `enable_gpu: true` ran on `torch 2.10.0+cpu`,
`cuda available: False` — while Kaggle **stored `"machine_shape": "Gpu"`**. The request was accepted
and a CPU worker was scheduled anyway. After verification the same kernel returned
`torch 2.10.0+cu128`, `cuda available: True`.

`[FACT]` **It allocated a `Tesla P100-PCIE-16GB` (sm_60) on 2 of 2 attempts, not a T4** — the GPU
[`04`](04-compute-and-constraints.md) §2 says to refuse. The `"accelerator": "nvidiaTeslaT4"` field
is **not persisted** by the API (a metadata pull shows only `enable_gpu` and `machine_shape`), so a
CLI-pushed kernel cannot request a specific GPU.

`[OURS]` **Operational rule: every wall-clock run goes through the interactive notebook UI**, where
the accelerator menu offers "GPU T4 x2" explicitly. CLI-pushed kernels are fine for CPU analysis jobs
and unattended non-timing work, never for timings.

`[OURS]` **`torch.cuda.is_bf16_supported()` returned `True` on the P100.** sm_60 has no bf16 tensor
cores; the API is not a hardware-capability check. **Tier detection must key on
`torch.cuda.get_device_name(0)` and compute capability, never on capability-query APIs.**

`[OURS]` **The whole episode is the project's failure mode in miniature** — two runs that exited 0,
emitted plausible output, and were silently invalid for different reasons. The startup assertion is
therefore a hard requirement, not a nicety: **every timing run reads
`torch.cuda.get_device_name(0)` and aborts unless it contains "T4"**, and the device name is written
into every trace record as a control column.

**2. kaggle CLI 2.2.4 mangles nested relative `-p` paths.**
`[FACT]` `kaggle datasets create -p .kaggle-drill/corpus` fails with
`No such file or directory: Temp/.kaggle/uploads/.kaggle-drill/corpus_manifest.json.json` — it
joins the relative path into a temp location whose parents it never creates. **Use a flat absolute
path.** Encoded in `scripts/kaggle-drill.sh`.

**3. Migrated to Python 3.13 — every prior result re-verified.**
`[FACT]` Python 3.7 was removed on 26 Aug; the system interpreter is now **3.13.0** with
numpy **2.1.2**, pandas **2.3.2**, scipy **1.16.2**, scikit-learn **1.7.2**, pyarrow **23.0.1**.
Every result produced under 3.7 was re-run:

| Result | Under 3.13 |
|---|---|
| E0.1 calibration vs SpecKV Table 2 | **PASS, max Δ = 0.0005** — unchanged |
| E0.1 between/within decomposition | **10.3% / 89.7%** — unchanged |
| E0.2 k̄ and wall-clock translation | **identical to the digit**, across a 7-minor-version scikit-learn jump |
| Sampler reference tests | 3/3 green |

`[OURS]` That E0.2's Ridge and MLP results are bit-stable across scikit-learn 1.0 → 1.7 is a
stronger reproducibility claim than the project could previously make, and it is worth one line in
the paper.

**4. The file-hash integrity check was version-coupled. Found and fixed.**
`[FACT]` The same corpus written by pyarrow 12 and pyarrow 23 produces **different file bytes**
(239,391 vs 238,035) while the data is **bit-identical** — numpy's `default_rng(0)` stream is stable
across 1.19 → 2.1, so only the Parquet encoding moved.

`[OURS]` `verify_corpus` hashed the file, so after any library upgrade a perfectly good corpus would
have read as **corrupted** — in a project whose entire risk story is collecting the corpus once,
wrongly, and not noticing. The manifest now carries **two** hashes with different jobs:

| Hash | Answers | On mismatch |
|---|---|---|
| `sha256` (file bytes) | did these bytes survive transit? | fatal under `strict_bytes` (the Kaggle round trip) |
| `content_sha256` (data) | is this still the data I collected? | **always fatal** |

`[FACT]` Verified against the artifact the old environment left behind: file hashes differ
(`eb8fe234…` vs `2b623888…`), content hashes match (`ef5f5aab…`). Covered by
`tests/test_corpus.py`; suite is 6/6 green.

**5. CUDA stack installed; Tier L headroom measured for the first time.**
`[FACT]` Installed 26 Aug: **torch 2.13.0+cu126** (CUDA 12.6), **transformers 5.16.1**,
accelerate 1.14.0, bitsandbytes 0.50.1, huggingface_hub 1.28.0, safetensors 0.8.0.

`[FACT]` Measured on the RTX 3050 Laptop GPU: **sm_86**, **4.29 GB total**, **3.47 GB free** with a
normal desktop running. The Windows compositor takes **0.82 GB**, at the top of the 0.4–0.8 GB
range [`04`](04-compute-and-constraints.md) §1 predicted.

`[OURS]` [`04`](04-compute-and-constraints.md) §3 budgets the Tier L pair at **3.0–3.2 GB**, so the
real margin is **0.27–0.47 GB**. The pair fits, but the guidance to close the browser before local
runs is not advice — it is the difference between fitting and not. First measurement rather than
estimate; the load itself is still unverified and is M1's first task.

`[OURS]` **Latent dependency conflict:** `torchvision 0.23.0` pins `torch==2.8.0` and is now
mismatched. Nothing in this project imports it and every needed module imports cleanly, but it will
surface as a confusing error if anything reaches for it. Either remove it or reinstall it from the
cu126 index before M1.

**6. Model access verified — all four required repos accessible.**
`[FACT]` 26 Aug, authenticated as `sathwik7993` via `hf auth login` (OAuth device flow).
`scripts/check_hf_access.py` reports **PASS on all four**:

| Repo | Role | Status |
|---|---|---|
| `meta-llama/Llama-3.2-1B-Instruct` | Tier L draft + SpecKV anchor | **PASS** |
| `meta-llama/Llama-3.2-3B-Instruct` | Tier L target + SpecKV anchor | **PASS** |
| `Qwen/Qwen2.5-0.5B-Instruct` | Tier C headline draft | **PASS** |
| `Qwen/Qwen2.5-7B-Instruct` | Tier C headline target | **PASS** |

`[FACT]` Meta's grant **did** propagate across the Llama-3.2 collection: the acceptance email named
only the base `Llama-3.2-1B`, but both `-Instruct` repos are readable. `[OURS]` Worth having checked
rather than assumed — the base model reproduces nothing, and the failure would have surfaced on the
first M1 load rather than here.

`[OURS]` The wizard `scripts/kaggle-drill.sh` is retained as the repeatable path for re-auth or a new
machine, updated for `ACCESS_TOKEN` auth and the path-bug workaround. `~/.kaggle/access_token` stays
world-readable on Windows (`chmod` is a no-op) — it must never be committed; `.gitignore` covers
`.env` and the drill directories.

---

## 7. M1 slice 1 — draft proposal (26 August 2026)

**Seam:** `specaudit.draft.propose(model, input_ids, k, temperature, past_key_values)` →
`DraftProposal(tokens, probs, entropy, confidence, past_key_values)`.

**Tracer bullet:** at T=0 the proposal must equal HuggingFace's own greedy `generate()` — an
independent implementation, not a recomputation. It pins the **incremental KV-cache path**, the
project's highest-severity code ([`11`](11-risks.md) §4), at the draft level where a divergence is
cheap to diagnose. `tests/test_draft.py`, green on `Qwen2.5-0.5B-Instruct`.

### 7.1 Two definitions fixed, both of which `11` §4 warned would be easy to miss

**Entropy is computed from the raw softmax (T=1), not a temperature-scaled distribution.**
`[OURS]` It is the model's intrinsic uncertainty, well defined at every temperature including
greedy, and it is what the audit measures. When temperature-scaled sampling lands, the scaled
distribution becomes a **separate** field used only by the rejection sampler, which needs the
distribution actually sampled from. Stated in the module docstring so it cannot drift.

**`generation_config` is a correctness hazard — see [ADR-0004](../docs/adr/0004-pure-target-decoding-excludes-logit-processors.md).**
`[FACT]` `Qwen2.5-0.5B-Instruct` ships `repetition_penalty: 1.1`, and `generate()` applies it **even
under `do_sample=False`**. Our raw greedy decode diverged from `generate()` on **2 of 3 prompts**
purely because of it; at `repetition_penalty=1.0` they match exactly on all three.

`[OURS]` **This corrects [`11`](11-risks.md) §4.** That row says a G1 failure is "almost certainly
KV rollback". A shipped `generation_config` produces an identical symptom and is a **30-second
check** versus hours of cache archaeology. **Check the generation config first.** Model loading must
neutralise it explicitly and assert it, per-pair — different repos ship different defaults.

### 7.2 Environment repair found along the way

`[FACT]` `Qwen2ForCausalLM` failed to import with a masked
`ModuleNotFoundError: Could not import module 'Qwen2ForCausalLM'`. Real cause, four levels down:
`transformers.loss` → `loss_d_fine` → `loss_for_object_detection` → `image_utils` →
`torchvision.io` → `RuntimeError: operator torchvision::nms does not exist`, because
torchvision 0.23.0 was compiled against torch 2.8.0.

`[OURS]` **A text model could not load because a vision dependency was broken**, and transformers
masked the cause entirely. Fixed by installing `torchvision 0.28.0+cu126`, which matches
torch 2.13.0+cu126 and leaves torch untouched. `pip check` is clean; the user's unrelated
`ultralytics` install works again. **`pip check` after any torch change is now a standing step.**

---

## 8. M1 slice 2 — the speculation step (26 August 2026)

**Seam:** `specaudit.engine.speculate_step(propose, target, input_ids, k, rng)` →
`StepOutcome(tokens, n_accepted, accept_vector, entropy, confidence)`.

### 8.1 Three design decisions, in the codebase-design vocabulary

**`propose` is a callable, not a model.** Two real adapters exist — the live draft
(`partial(draft.propose, model)`) and test doubles — so this is a genuine seam rather than a
hypothetical one. It is what makes the adversarial test below possible.

**Verification is not its own module.** A function that does one forward pass and a softmax fails
the deletion test: remove it and the complexity moves to a single caller, so it is a pass-through.
Verification stays implementation *inside* the step, which keeps the step deep — a lot of behaviour
(proposal, one-pass verification, rejection sampling, window alignment) behind five arguments.

**The KV cache is deliberately deferred.** `[OURS]` This version recomputes from the full prefix
every step: slower, and *obviously* correct. Slice 3 adds cache reuse and rollback, and must prove it
produces **identical output**, with this implementation as its oracle. That converts the project's
highest-severity code ([`11`](11-risks.md) §4) from "write it carefully and hope" into "an
optimisation with a reference implementation behind it" — which is a materially better position than
the plan originally assumed.

### 8.2 The tracer bullet: an adversarial draft cannot change the output

`[FACT]` A draft proposing **uniformly random tokens** — almost always wrong — emits output
identical to pure target decoding, token for token, on every prompt tested.

`[OURS]` This is [`03`](03-project-definition.md) §8's safety property made executable: *because the
acceptance rule is never altered, a bad controller can only make the system slower, never wrong.*
The claim now has a test behind it rather than an argument, and it is the single most reassuring
thing to be able to say in a viva.

### 8.3 Second test: self-speculation accepts everything

`[FACT]` With draft and target the same model, all **k of k** proposals are accepted and the k+1
emitted tokens equal pure target decoding. `[OURS]` Greedy decoding makes the two agree at every
position by construction, so **any rejection here would mean the verification window is misaligned**
— precisely the off-by-one [`11`](11-risks.md) §1 warns produces a corpus that loads cleanly and is
confidently wrong. It exercises the live draft adapter through the same seam the adversarial test
uses.

`[OURS]` The two tests are complementary: one pins correctness when the draft is worthless, the
other pins alignment when the draft is perfect. Suite: **9 tests green.**

---

## 9. M1 slice 3 — KV cache and rollback (26 August 2026)

**Seam:** `specaudit.engine.speculate_step(propose, target, input_ids, k, rng, state=None)`, with
`StepOutcome.state` an opaque `EngineState`. Callers pass it back; they never index into it.

`specaudit.engine.speculate_step_uncached` is retained permanently as the **oracle**. `[OURS]` It is
also the Q10 recompute-assertion harness — those turned out to be the same object, so the harness
costs nothing extra and is stronger than the periodic logit-equality check originally proposed.

### 9.1 The rollback invariant, stated once

> After every step both caches hold **exactly** the tokens on the committed path — never a rejected
> proposal. The emitted token is deliberately **not** cached, because neither model has attended to
> it yet.

`[OURS]` Everything from the first rejection onward must leave both caches, or the next step attends
to tokens that were never emitted. Both crops go through one `_crop` helper, so the project's most
dangerous operation exists in exactly one place.

### 9.2 Result

`[FACT]` **The cached implementation reproduces the uncached oracle token for token**, over 4
consecutive steps on multiple prompts, and the emitted sequence still equals pure target decoding.

`[OURS]` The **adversarial draft is the right stress test here and a good draft is not.** It is
rejected at position 0 every time, so every step rolls back the full k. A well-matched draft accepts
everything and never exercises the rollback at all — which is precisely how this bug class survives
into a corpus.

### 9.3 A deprecation caught in the most dangerous line in the project

`[FACT]` transformers deprecated `Cache.crop(positive)` — crop **to** a length — in favour of
`crop(negative)` — remove **that many** tokens — and **removes the positive form in 5.18**. The two
have **inverted meanings**.

`[OURS]` A silent semantic inversion in the rollback would corrupt every trace without raising
anything. The conversion now lives in `_crop`, once, with the reasoning written above it. `[OURS]`
This is the second time in two slices that a **library default** — not our own logic — was the live
correctness hazard, after `generation_config` in [ADR-0004](../docs/adr/0004-pure-target-decoding-excludes-logit-processors.md).
Carry it into M4 as a habit: **pin library behaviour explicitly; never inherit it.**

### 9.4 Test-suite runtime is now a problem

`[FACT]` The suite exceeds 2 minutes because three test classes each load the model in `setUpClass`.
`[OURS]` At 12 h/week a slow suite stops being run. Fix before slice 4: share one module-level model
fixture across the GPU test classes.

---

## 10. M1 slice 4 — the generation loop (26 August 2026)

**Seam:** `specaudit.engine.generate(propose, target, input_ids, max_new_tokens, k, rng, eos_token_id, step_fn)`
→ `GenerationResult(tokens, steps)`.

### 10.1 Two design points

**`step_fn` is injectable.** The uncached oracle drives the identical loop, so cached-vs-oracle
equivalence extends from one step to a whole generation for free. `[OURS]` The cache stays an
optimisation with a reference behind it all the way up the stack, not just at the step.

**Truncation is explicit and owned here.** A step emits `n_accepted + 1` tokens, so the final step
normally overshoots `max_new_tokens` or runs past EOS. `[OURS]` **A step is atomic — there is no way
to un-emit part of one** — so the loop truncates and stops rather than pretending the boundary is
free. Stated in the docstring because it is a real semantic, not an implementation detail.

### 10.2 G1 holds on the development pair, at both extremes of draft quality

| Draft | Behaviour | Stresses |
|---|---|---|
| Adversarial (uniform random) | rejected every step → 1 token/step | maximum rollback, ~16 steps |
| Self-speculation (draft = target) | accepted every step → k+1 tokens/step | window alignment, zero rollback |

`[FACT]` Both emit **exactly** what the target alone emits. The adversarial run additionally
confirms `sum(n_accepted) == 0`; self-speculation confirms every non-final step accepts all k.

`[OURS]` **This is G1 in substance, on Qwen2.5-0.5B.** The formal gate still needs the real
Llama-3.2 1B→3B pair (slice 5), but the correctness machinery is now proven end to end rather than
argued for.

### 10.3 Test fixture

`[FACT]` Three GPU classes each loaded the model in `setUpClass`. A module-level `lru_cache`d
fixture (`tests/fixture.py`) loads it once per process:

| | Tests | Wall time |
|---|---|---|
| Before | 11 | 93.5s |
| After | **13** | **33.4s** |

`[OURS]` At 12 h/week an unrun test protects nothing, so suite runtime is a correctness concern
rather than tidiness.

`[OURS]` **Measurement note, worth carrying into M2.** Two intermediate runs reported 119.5s and
126.4s and appeared to show no improvement. Both had **overlapped another GPU job**, and the
contention alone accounted for a 3-4x error. A wrong conclusion was briefly drawn from them. The
lesson is exactly [`06`](06-experimental-design.md) §6's rule, arriving early and cheaply: **one
process on the GPU at a time, or the number measures contention rather than the code.** For results
runs this is already policy; it evidently applies to development measurements too.

---

## 11. M1 slice 5 — G1 on the real pair, and what it uncovered (26 August 2026)

`specaudit/loading.py` loads a pair with the two load-time assertions the plan requires: **FR-15
tokenizer identity** (full vocabularies compared, not just sizes — same size, different mapping is
the silent failure) and **ADR-0004 `generation_config` neutralisation**, asserted rather than
assumed. `scripts/g1_exact_match.py` is the gate.

### 11.1 The first run failed, and the diagnosis went wrong twice

`[FACT]` First run: **7/8 prompts exact-match**. Under `plan/06` §10 that is a hard halt.

`[OURS]` The diagnosis took two wrong turns worth recording, because both are instructive:

1. **"It's a numerical tie"** — asserted before measuring, using fp16 *resolution* as the
   comparison basis. Wrong basis: the right one is the observed difference *between computation
   paths*, which is far larger.
2. **"It's a KV rollback bug"** — the uncached oracle matched the reference exactly while the cached
   path diverged, which looks damning. Isolating the draft and the target separately showed both
   caches were correct.

`[OURS]` The lesson is the project's own thesis turned inward: **do not accept a diagnosis you have
not measured.** Two plausible stories, both wrong, both would have cost days.

### 11.2 The real cause: argmax is discontinuous

`[FACT]` The divergent position had a target top-2 logit gap of **0.00000** — an exact tie.
Speculative decoding computes target logits over a k+1 token **window**; the reference decodes one
token at a time. Different reduction orders, same mathematics, and where the target has no
preference the two disagree by coin flip.

| | Qwen2.5-0.5B fp16 | Llama-3.2 NF4 |
|---|---|---|
| Median inter-path \|Δlogit\| | 0.027 | **0.141** |
| p99 | ~0.05 | **0.281** |
| Tie-breakable positions | 3.3% | **5.4%** |
| P(48-token generation hits one) | ~80% | higher |

`[OURS]` **`plan/06` §10's "100% exact-match, hard halt" fails ~80% of the time on correct code.**
Restated in [ADR-0005](../docs/adr/0005-g1-is-tie-tolerant-exact-match.md) as **tie-tolerant
exact-match**: a divergence is a defect only where the target had a clear preference.

### 11.3 Three consequences that reach past M1

**The tolerance is measured per configuration, never assumed.** NF4 is ~5x noisier than fp16, max
1.25 logits. Hard-coding the fp16 figure produced a *false failure* on the NF4 pair — the gap was
0.0625, below even the NF4 median. `noise_floor_for()` now refuses to guess.

**C4 is promoted to primary correctness evidence.** [`03`](03-project-definition.md) §7 treats
distributional equivalence as a secondary check. It should lead: TV and KS at T>0 are robust to
this, argmax at T=0 is not.

**A new mechanism for confound #6.** `[OURS]` Compression changes the numerical noise floor, hence
the apparent exact-match rate. A paper reporting T=0 exact-match across compression levels would
observe compression-dependent losslessness and could attribute it to the algorithm rather than to
argmax instability. **The audit did not anticipate this, and it is a genuine finding.**

### 11.4 Tier L VRAM: the estimate was low

`[FACT]` Llama-3.2 1B→3B NF4: **4.17 GB after load, 4.22 GB peak, of 4.29 GB** — about **70 MB**
spare. [`04`](04-compute-and-constraints.md) §3 budgeted **3.0–3.2 GB**; the gap is the CUDA context
and activations the estimate omitted. `[OURS]` The pair runs at 48 tokens with a quiet desktop, but
**the 1024-token context `04` §3 assumes will not fit.** Correct §3 before M4 plans around it.

`[FACT]` Acceptance on the real pair: **67.5%**, mean **4.05 tokens/step** over 82 steps — the first
genuine draft/target mismatch the project has measured. Cached load: 21.8s.

---

## 12. M1 slice 6 — closing the known failure, and proving the gate is real (26 August 2026)

Slice 5 left one failing test, `TestPartialAcceptance` at `n_accepted=4`. Slice 6 closes it, and
then does the thing that actually matters: checks that closing it did not hollow out the test.

### 12.1 The failure was diagnosed by measurement, not by assertion

`[FACT]` Across all seven acceptance counts, **only `n_accepted=4` diverges.** The first differing
emitted token is index **13**, where the target's own top-2 logit gap is **0.03125** — below the
measured Qwen fp16 floor of 0.05.

`[FACT]` The cached run's step vector reads `[4, 4, 3, 4, 4]` where the oracle's reads `[4, 4, 4, 4]`.
`[OURS]` The `3` is a *consequence*, not a cause: the near-tie flips the **draft's** argmax, which
moves the deliberately corrupted position in `partial_draft`, so the acceptance count follows the
tie. Reading that `3` as a rollback bug is precisely the mistake ADR-0005 was written to prevent —
and it would have been the third time in two slices.

The fix is the one [ADR-0005](../docs/adr/0005-g1-is-tie-tolerant-exact-match.md) implies:
`assertEqual` replaced by `specaudit.equivalence.compare`, with the floor looked up from
`tests.fixture.FAMILY` / `QUANTISATION` rather than hard-coded (trap #8).

### 12.2 Mutation testing: the survivor was the finding

`[OURS]` Widening what a test accepts is only legitimate if it still fails on a real defect.
`scripts/mutate_rollback.py` injects four defects into the engine and requires the test to behave
as predicted on each.

| Mutant | Expected | Result |
|---|---|---|
| `_crop` no rollback at all | killed | **KILLED** |
| `_crop` crops one token too few — one stale entry retained | killed | **KILLED** |
| `_crop` crops one token **too many** — cache left shorter than the committed path | survives | **survived** |
| one emitted token corrupted outright (a tolerance probe, not a cache bug) | killed | **KILLED** |

`[FACT]` **The KV rollback is dangerous in one direction only.** `speculate_step` feeds
`input_ids[:, cached:]`, so a cache that is too *short* is simply recomputed. Cache length is
**self-healing downward**: an under-crop costs time, never correctness. Only **over-retention**
corrupts, and it fails loudly — a zero-length reshape — rather than silently.

`[OURS]` This narrows [`11`](11-risks.md) §4's "highest-risk code in the project", and the row is
corrected there: **High → Medium**. Two of the three plausible `_crop` bugs cannot produce a wrong
token at all, and the third crashes. That is a far better failure mode than the plan assumed.

`[OURS]` **A methodological note worth carrying.** My first mutation harness used only the two
offset mutants and scored the survivor as "the test is vacuous". The test was fine; the *engine's*
recompute path explained it. The habit that keeps paying: when a result is surprising, measure the
mechanism before naming a culprit. That is now four for four this milestone.

### 12.3 State at the end of M1

`[FACT]` `python -m unittest discover -s tests -t .` → **14 tests, 0 failures, 63.6s.** No known
failing test remains. G1 passes at 100% tie-adjusted on the real Llama-3.2 1B→3B NF4 pair.

`[OURS]` M1's gate is green with **two months of schedule buffer**. [ADR-0001's](../docs/adr/0001-scope-cut-to-audit-plus-controller.md)
cuts still hold: the buffer belongs to M4's corpus, not to re-widening scope.

### 12.4 Tier L VRAM: the correction was itself wrong

`[FACT]` §11.4 concluded that "the 1024-token context `04` §3 assumes will not fit". That was an
**inference from 70 MB of headroom, not a measurement**. `scripts/measure_vram_ceiling.py` shows
**1024 does fit**, at a 3.87 GB allocator peak. Three things came out of measuring it properly.

**1. The omitted term was logits, not the KV cache.** `04` §3's KV arithmetic was right. What it
never counted: the target verifies a k+1 window in one pass, and `transformers` returns logits for
**every position in the fed window**, shape `[L, 128256]`. Upcasting all of it to fp32 costs
`L × |V| × 4` = **0.53 GB at 1024 context**, for rows nothing reads. `specaudit/engine.py` now
slices the k+1 verification rows **before** `.float()`, at both the cached and the oracle site.
`[FACT]` Measured saving **0.475 GB** against **0.525 GB predicted** — the arithmetic and the
instrument agree. fp16 → fp32 is lossless, so this is memory-only: 14 tests, still green.

**2. `[FACT]` Windows does not OOM — it spills, silently.** At 2048 the allocator reports
**4.92 GB on a 4.29 GB device**, which is impossible in VRAM. WDDM falls back to host RAM rather
than raising `OutOfMemoryError`.

| Context | Alloc peak | s/token |
|---|---|---|
| 128 | 3.37 GB | 0.065 |
| 512 | 3.54 GB | 0.188 |
| 1024 | 3.87 GB | 0.266 |
| 1536 | 4.33 GB | **1.656** |
| 2048 | 4.92 GB | **2.569** |

`[OURS]` **"It didn't crash" is not evidence that a configuration fits.** The penalty for
overcommitting on this laptop is a **~25× throughput collapse with no exception**. That is a worse
failure mode than an OOM, because an OOM stops you and this does not. It joins trap #9 (GPU
contention) as a way to produce timing numbers that are quietly meaningless — and unlike trap #9 it
would survive into M2 if `c` were ever measured on Tier L. It must not be. `04` §5's rule that Tier
L timings never appear in results now has a second, independent justification.

**3. `mem_get_info` is the wrong instrument.** It reports the caching allocator's **reserved** pool,
which saturates at the device total and never returns — it read "0.00 GB headroom" at every context
length from 128 to 2048 while nothing was near failure. Use `torch.cuda.max_memory_allocated` with
`reset_peak_memory_stats`. `[OURS]` The 4.22 GB "peak" in §11.4 came from this instrument and
overstates what the process actually needed.

`[OURS]` **The 1024 cap stands, but nothing about the original reasoning does** — and the practical
guidance changes: prefer **≤ 512** for long-running local work.

`[OURS]` **Third measurement lesson of the milestone, and the same shape as the other two.** §11.4
asserted a consequence ("1024 will not fit") from a number that did not license it, exactly as the
first G1 diagnosis asserted a numerical tie before measuring one. The rule that keeps holding:
**a measurement licenses a claim about the thing measured, and nothing further.**
