# 04 — Compute Reality and Constraints

> **This document exists because a load-bearing assumption in the proposal and the PRC-1 deck is wrong.** Per operating rule 12, it is flagged and resolved here rather than built upon.

---

## 1. The finding

`docs/background/REVISED_PROPOSAL_Project1.md` §5.1 and the PRC-1 deck (Scope slide, speaker notes) both state **"single 24 GB GPU"** running **Qwen2.5-0.5B → Qwen2.5-7B**.

Measured hardware (`nvidia-smi`, 21 Aug 2026):

```
NVIDIA GeForce RTX 3050 Laptop GPU
memory.total   4096 MiB
compute_cap    8.6  (Ampere)
driver         610.88
system RAM     16.0 GB
```

**Usable VRAM ≈ 3.2–3.4 GB** after the Windows desktop compositor, which on a laptop dGPU reserves roughly 0.4–0.8 GB.

Qwen2.5-7B is **15.2 GB in FP16** and **≈ 4.2 GB in NF4** — the weights alone exceed the card before any KV cache. **The stated configuration cannot run locally.** Every wall-clock number in the proposal depends on it.

### What survives, and why

`[OURS]` The damage is narrower than it looks, because the contributions have different hardware sensitivities:

| Contribution | What it measures | Needs a speedup? | Runs on 4 GB? |
|---|---|---|---|
| **C1** signal audit | Spearman ρ between signals and acceptance | **No** | **Yes** |
| **C2** hidden-state probe | ROC-AUC + µs-scale latency | **No** | **Yes** |
| **C4** equivalence audit | exact-match, TV distance, KS | **No** | **Yes** |
| **C3** controller | wall-clock tokens/sec vs best-fixed-k | **Yes** | **No** |

Correlation and distributional equivalence are properties of the **model pair and workload**, not of the draft/target cost ratio. **C1 — the headline — is hardware-light.** Only C3 needs a well-sized pair.

---

## 2. Two-tier compute plan

| | **Tier L — local** | **Tier C — cloud** |
|---|---|---|
| Hardware | RTX 3050 Laptop, 4 GB, sm_86 | Kaggle **T4** 16 GB (sm_75) — 30 h/week; Colab free T4 as fallback |
| Cost | ₹0 | ₹0 |
| Role | Engine development, correctness tests, C1/C2/C4 analysis, probe + controller training, dashboard, figures | **Definitive trace corpus and every wall-clock number** |
| bf16 | yes | **no** (Turing) — use fp16 |
| FlashAttention-2 | yes (sm_80+) | **no** — use PyTorch SDPA |

`[OURS]` **Kernel availability differs between tiers, so timings are not comparable across them.** Every wall-clock comparison must be within one tier, ideally one session. Tier L timings are for development sanity only and must never appear in results. This is recorded as a hard rule, not a caveat.

`[OURS]` **Prefer Kaggle T4 over P100.** P100 (Pascal, sm_60) has no tensor cores and poor fp16 throughput; INT8 paths are unusable. If a session allocates P100, restart it.

---

## 3. VRAM budgets

Bytes per parameter: FP16 = 2 · INT8 = 1 · NF4 ≈ 0.55 (incl. quant constants).
KV cache per token = `2 × layers × kv_heads × head_dim × 2 bytes`.

### Tier L — local development pair

**Llama-3.2-1B-Instruct (draft, NF4) → Llama-3.2-3B-Instruct (target, NF4)**

| Item | Size |
|---|---|
| Draft weights (1.24 B × 0.55) | 0.68 GB |
| Target weights (3.21 B × 0.55) | 1.77 GB |
| KV @ 1024 ctx (target 28L×8kv×128hd = 0.109 MiB/tok; draft 16L×8kv×64hd = 0.031 MiB/tok) | 0.14 GB |
| Activations + CUDA context + workspace | 0.45–0.65 GB |
| **Total** | ~~**≈ 3.0–3.2 GB — fits, tight, at 1024 context**~~ **— see the correction below** |

> ### ⚠ Correction — measured 26 Aug 2026, `scripts/measure_vram_ceiling.py`
>
> The estimate above was **low by ~0.7–0.9 GB**, and it was low for a reason the table does not
> contain. `[FACT]` Measured: **0.83 GB** used by the Windows compositor before loading anything,
> **4.17 GB** after loading both models, of **4.29 GB** total.
>
> **The KV estimate was fine. The estimate omitted the dominant term.** The target verifies a
> k+1 window in one forward pass, and `transformers` returns logits for **every position in the
> fed window**, shape `[L, 128256]`. Upcasting that whole tensor to fp32 costs `L × |V| × 4` bytes
> — **0.53 GB at 1024 context** — for rows nothing ever reads. `specaudit/engine.py` now slices
> the k+1 verification rows **before** `.float()`, at both the cached and the oracle site.
> `[FACT]` Measured saving at 1024 context: **0.475 GB**, against 0.525 GB predicted. fp16 → fp32
> is lossless, so the change is memory-only: the full suite stays green (14 tests) and G1 is
> unaffected.
>
> Allocator peak after the fix (`torch.cuda.max_memory_allocated`, k=6, 16 new tokens):
>
> | Context | Alloc peak | s/token | Verdict |
> |---|---|---|---|
> | 128 | 3.37 GB | 0.065 | clean |
> | 256 | 3.41 GB | 0.095 | clean |
> | 512 | 3.54 GB | 0.188 | usable |
> | 1024 | 3.87 GB | 0.266 | usable, some spill |
> | 1536 | 4.33 GB | **1.656** | **cliff** |
> | 2048 | 4.92 GB | **2.569** | **cliff** |
>
> `[FACT]` **At 2048 the allocator reports 4.92 GB on a 4.29 GB device.** That is arithmetically
> impossible in VRAM: Windows WDDM spills to host RAM rather than raising `OutOfMemoryError`.
> `[OURS]` **So "it did not OOM" is not evidence that a configuration fits on this machine** — the
> penalty is a silent 25× throughput collapse, not an exception. Judge fit by allocator peak
> against roughly `4.29 − 0.83 = 3.46 GB`, never by absence of a crash. This also means
> `torch.cuda.mem_get_info` is useless here: it reports the caching allocator's reserved pool,
> which saturates at 4.29 GB and reads "0.00 headroom" at every length while nothing is near OOM.
>
> **The 1024-token cap stands** — but for a different reason than this section gave, and with no
> meaningful headroom. Prefer **≤ 512** for anything long-running. Tier L wall-clock never appears
> in results anyway (§5), so the cliff threatens patience, not correctness.

`[OURS]` **This is not a compromise pair — it is SpecKV's exact model pair, and NF4 is one of the three compression levels SpecKV itself profiled.** The 4 GB laptop can therefore reproduce a legitimate cell of SpecKV's own grid locally. That is a significant and unexpected de-risking result from verification.

Constraints: context capped at **1024 tokens**; batch size 1 only; expect to set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; close the browser and other GPU consumers before runs.

`[OURS]` **Do not use this pair for speedup claims.** c ≈ 0.33 caps IF(k) near **1.2×** — below the proposal's own 1.5× stop-gate. It is a *correctness and analysis* pair, not a *results* pair. Confusing the two would be the most damaging mistake available here.

### Tier C — the three configurations that matter

| Purpose | Draft | Target | VRAM | c |
|---|---|---|---|---|
| **Headline (C3)** | Qwen2.5-0.5B-Instruct FP16 (0.98 GB) | Qwen2.5-7B-Instruct **INT8** (7.6 GB) | ≈ 8.9 GB | **≈ 0.07** |
| **SpecKV reproduction** | Llama-3.2-1B FP16 (2.5 GB) | Llama-3.2-3B FP16 (6.4 GB) | ≈ 9.1 GB | ≈ 0.33 |
| **Acceptance Dynamics reproduction** | TinyLlama-1.1B FP16 (2.2 GB) | Llama-2-7B-Chat-GPTQ 4-bit (≈ 3.9 GB) | ≈ 6.3 GB | ≈ 0.56 |

> ⚠ **The `c` column is ESTIMATED from parameter counts and at least one of the three is now
> known wrong.** Measured on a T4, 27 Aug 2026 ([`14`](14-m2-cost-ratio.md)): SpecKV reproduction
> **0.584** (not 0.33). The headline row read ~~**0.619**~~, **WITHDRAWN 28 Aug** (trap #17: measured on a model silently sharded across two T4s). **Re-measured 28 Aug at INT8: `c` = 0.201** ([`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md)). Treat the number as absent, not as approximate. The Acceptance Dynamics row is
> unmeasured.
> `[OURS]` The measured values track the **layer-count** ratio, not the parameter ratio.

All three fit a single 16 GB T4. `[OURS]` **Being able to reproduce both disputed papers' exact configurations on free hardware is what makes C1 executable at student scale** — the reconciliation stops being a thought experiment.

`[OURS]` Qwen2.5-7B must be INT8 on a T4: FP16 is 15.2 GB and leaves no room for the draft or KV cache. Since compression is confound #6, **the target's quantisation must be logged as a control variable in every trace record**, never treated as an implementation detail.

---

## 4. Feasibility of the trace corpus

The proposal targets **≥ 50,000 step records**. Acceptance Dynamics collected 99,768 nodes from 200 prompts; SpecKV collected 5,112 step records.

`[OURS]` At ~300 generated tokens per prompt and k = 6, one prompt yields ~50 speculation steps. **≈ 1,000 prompts across four workloads gives ~50,000 step records** — comfortably inside a single 12-hour Kaggle session for the headline pair, and repeatable within the 30 h/week quota. The corpus is not the bottleneck.

**Storage:** hidden states dominate. Qwen2.5-0.5B hidden size 896 × fp16 = 1.75 KB per step; 50,000 steps ≈ 88 MB. Trivial. Store as Parquet with hidden states in a separate array file.

`[OURS]` **Kaggle sessions are ephemeral.** Traces must be written to `/kaggle/working` and saved as a versioned Kaggle Dataset at the end of every session, then pulled locally. A lost trace corpus costs a week. This becomes a first-class requirement in Batch 2, not an afterthought.

---

## 5. Deltas against existing documents

| Document | Claim | Status | Action |
|---|---|---|---|
| Proposal §5.1 | "single 24 GB GPU" | **Wrong** | Supersede with this two-tier plan |
| Proposal §5.1 | Qwen2.5-0.5B / 7B pair | **Survives** — on Tier C at INT8 | Record INT8 as a logged control |
| Proposal §5.1 | DeepSeek-R1-Distill-Qwen-7B option | **Drop** | No headroom on a T4 alongside a draft; revisit only if better hardware appears |
| Proposal §8 | M1–M2 gate "≥1.5× or stop" | **Refine** | Gate applies to the **Tier C headline pair only**; Tier L cannot reach 1.5× by construction |
| PRC-1 deck, Scope slide | "one 24 GB GPU" | **Wrong** | See below |
| PRC-1 deck | everything else (citations, ρ values, E[L] table, 2×2×2) | **Verified correct** | No change |

### Recommendation on the deck

`[OURS]` PRC-1 has already been presented, so nothing is retroactively broken. But the **24 GB claim should be corrected before PRC-2**, and the correction is a *strength*, not an apology: the honest version is that the audit runs on free cloud T4s with both disputed papers reproduced exactly, and that the headline contribution does not depend on large hardware at all. That is a better answer to "how will you actually run this?" than the original.

**Not performed in this session** — the deck is unmodified. Say the word and I will update the Scope slide and its speaker note.

---

## 6. Constraints this imposes downstream

Carried into [`05-requirements.md`](05-requirements.md), [`06-experimental-design.md`](06-experimental-design.md) and [`11-risks.md`](11-risks.md):

1. **Every trace record logs the full configuration**: model pair, quantisation, structure (chain/tree), temperature, k, context length, tier. Six confounds means six control columns.
2. **Wall-clock results come only from Tier C**, single tier, three seeds, CUDA-event timed, warm-up discarded.
3. **Context is capped at 1024 on Tier L** (verified by measurement, §3 correction — **prefer ≤ 512**; at 1536+ the machine spills to host RAM silently and throughput collapses ~25×), 2048–4096 on Tier C. Context length affects acceptance and must be held fixed within a comparison.
4. **Session-ephemeral storage** forces checkpoint-and-export as a functional requirement.
5. **The dashboard runs on Tier L** against the small pair — it is a demonstration surface, not a measurement instrument.
6. **Batch size 1 throughout.** This is where SD helps and is consistent with the proposal's scope.
