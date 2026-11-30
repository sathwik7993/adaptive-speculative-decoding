# G1 fails at 48 tokens — RESOLVED. It was never an equivalence failure.

**Status: CLOSED 28 August 2026. The engine was correct the whole time.** The failure was a
**stopping-rule mismatch** in the harness, compounded by a comparison function that reported it
as a token divergence and attached a logit gap to it. **G1 now passes at 48 tokens, 100% exact,
8 of 8 prompts.** The mutation harness still reports 4/4 as predicted, so the fix did not hollow
out the gate.

Reproduce:

```
python scripts/g1_horizon_probe.py --max-new-tokens 48
python scripts/g1_exact_match.py --pair small --max-new-tokens 48
```

---

## 1. What was actually wrong

`[FACT]` Qwen2.5-0.5B-Instruct declares its stop tokens in two places, and they disagree:

| source | value |
|---|---|
| `tokenizer.eos_token_id` | **151645** (`<|im_end|>`) |
| `model.generation_config.eos_token_id` | **[151645, 151643]** |

`[FACT]` On the failing prompt the model emits **151643** (`<|endoftext|>`) at position 31.
`transformers.generate` stops on either id and returned **32** tokens. `specaudit.engine.generate`
was given the tokenizer's single id by `scripts/g1_exact_match.py`, did not recognise 151643, and
ran on to **48**.

`[FACT]` `specaudit.equivalence.compare` then did this:

```python
idx = next((i for i, (a, b) in enumerate(zip(ours, reference)) if a != b), None)
if idx is None:
    idx = min(len(ours), len(reference))      # <- 32
```

Finding no disagreement, it took `min(len)` = 32, recomputed the target's top-2 logit gap **at
position 32**, and reported **FAIL, gap 1.13281**.

`[OURS]` **Every number in that report was correct and the conclusion was wrong.** The gap of
1.13 is genuinely the target's top-2 margin at token 32 — it is simply the margin at a position
where nothing diverged, because the reference had already stopped. The two sequences agreed on
all 32 tokens they both produced. **A confident-looking number, internally consistent, answering
a question nobody asked.** That is trap #16's shape exactly, and it cost the project a standing
"most consequential open question" and a caveat on its own correctness gate.

`[FACT]` It is horizon-dependent for a simple reason: the EOS sits at position 31. At
`--max-new-tokens` 16, 24 and 32 the divergence in *length* cannot appear, because both paths are
truncated at or before it. At 48 it appears. **"Passes at 32, fails at 48" was never about
accumulated drift.**

---

## 2. How it was found: decompose, do not theorise

`[OURS]` The audit's §3 had narrowed the cause to "the two paths compute the same logits through
different kernels" — one forward over `k+1` tokens (a GEMM) versus `k+1` single-token forwards
(GEMVs) — and stopped there, correctly refusing to guess between two readings. But that phrase
names **two** differences at once, chunk size and caching, and they are separable.

`scripts/g1_horizon_probe.py` runs four decoding paths over the failing prompt, each differing
from its neighbour in exactly one variable:

| | chunk size | KV cache | |
|---|---|---|---|
| **A** | k+1 | yes | speculative, cached — what G1 tests |
| **C** | k+1 | no | speculative, uncached — `specaudit`'s own oracle |
| **B** | 1 | yes | `transformers.generate` — what G1 compares against |
| **D** | 1 | no | full recompute every token — **the ground truth** |

`[FACT]` The result, at 48 tokens on the failing prompt:

```
A vs C    IDENTICAL   (our KV cache; chunk size held at k+1)
C vs D    IDENTICAL   (chunk size k+1 vs 1; no cache in either)
B vs D    same prefix, different LENGTH 32 vs 48
A vs B    same prefix, different LENGTH 48 vs 32
A vs D    IDENTICAL   (our path against the ground truth)
```

`[OURS]` **All four paths emit the same tokens.** There is no numerical divergence anywhere —
not from the cache, not from the chunk size, not at 48 tokens. The GEMM/GEMV hypothesis is not
merely unproven, it is **refuted** for this configuration: `C vs D` holds chunk size as the only
difference and comes back identical.

`[OURS]` The decomposition is the method worth keeping. "It is a numerical difference between
kernels" is a **category, not a cause**, and it is unfalsifiable as stated. Splitting it into two
one-variable contrasts made each half refutable in a single run — and both halves were refuted,
which is how a plausible story that had stood for a day was disposed of in about three minutes of
GPU time.

`[FACT]` The audit's own §5 ranked "find the first divergent position, not the reported one" as
experiment 1. `[OURS]` That experiment could not have worked: `compare` **already** reports the
first divergence. The premise was a misreading of code the audit's author had not re-read. Noted
because the ranked list was otherwise sound and experiment 4 (fp32) would have been misleading —
it would have passed, and "fp32 fixes it" would have confirmed the precision story that is false.

---

## 3. What A vs D actually establishes, and it is more than the gate asked for

`[FACT]` **A vs D is identical over 48 tokens**: cached speculative decoding emits exactly what
full-recompute greedy decoding emits, with no cache anywhere in the reference path.

`[OURS]` This is a **stronger** statement than G1 has ever made. G1 compares our engine against
`transformers.generate`, which is itself an optimised, cached path — so the gate has always been
holding our engine to a reference that could in principle share its bugs. `D` shares nothing with
`A`: no cache, no multi-token window, no library generation loop. Agreement there is agreement
with the definition of greedy decoding rather than with another implementation of it.

---

## 4. The fixes, and the one that matters

**1. `specaudit/engine.py` — `_eos_set()`.** `generate` now accepts an id, a list of ids, or
`None`, and stops on any of them. `scripts/g1_exact_match.py` now takes the ids from
`model.generation_config`, not from the tokenizer, and prints both so the difference is visible.
`[OURS]` The tokenizer knows what a sentence ends with; the model knows what **it** stops on.
Those are different questions and this project had been asking the wrong one.

**2. `specaudit/equivalence.py` — `classify_lengths()`.** `compare` now separates three outcomes:
`identical`, `diverges` (a real disagreement at a shared position), and `prefix` (agreement
everywhere both existed, different lengths). A `prefix` result carries **no logit gap**, because
there is no divergent position for a gap to describe. `MatchReport` gained a `length_mismatch`
field, and `ok` is still `False` for it — a stopping difference is a real discrepancy and the
gate should still say so, just as itself.

`[OURS]` **Fix 2 is the load-bearing one.** Fix 1 removes today's mismatch; fix 2 removes the
class of error where a stopping difference is *misdiagnosed* as a correctness failure. Without
it, the next model whose stop tokens are declared in two places produces the same scary,
confident, wrong number.

`[FACT]` Regression tests: `tests/test_stopping_rule.py`, 9 tests, covering both seams — including
that a prefix relationship is **not** scored as a pass, so the fix cannot swing the other way.

---

## 5. Verification after the change

`[FACT]` The engine was modified, so both gates were re-run:

| check | result |
|---|---|
| `g1_exact_match.py --pair small --max-new-tokens 48` | **100% exact, 8/8, G1 PASSED** |
| `mutate_rollback.py` | **4/4 as predicted**, including mutant C correctly surviving |

`[FACT]` The failing prompt now reports **32 tokens, EXACT** — it stops where the model says to
stop, and matches there.

---

## 6. What this changes elsewhere

- **The caveat on G1 is lifted.** "G1 must not be quoted as passing without its token horizon
  attached" was correct while the cause was unknown; the cause is now known and is not a horizon.
  **G1 passes at 48 on the self-pair.** `[OURS]` The phrase "equivalence holds to a horizon" must
  not be used — it was a hypothesis, and it was wrong.
- **The Kaggle G1 step's `--max-new-tokens 32` cap can be lifted**, though it is harmless: it was
  scoped to isolate trap #6 on transformers 5.0.0 and never depended on this.
- **The link to `b(k) < 1` is severed.** Both were attributed to a shared GEMV-vs-GEMM mechanism
  and treated as "the same suspect, twice" in `docs/audits/README.md`. `[FACT]` The G1 half is now
  resolved and has **nothing to do with kernels**. `[OURS]` The two were never one finding; they
  were one *guess*, applied twice. The `b(k)` question stands on its own evidence and must be
  re-argued without this as support.

---

## 7. The uncomfortable part

`[OURS]` This project's own audit called the failure "the most consequential open question in the
project" and reasoned carefully about accumulated fp16 drift in the KV cache across 56 steps. That
reasoning was competent, specific, and about a phenomenon that was not occurring. **The tell was
in the harness output the whole time**: the failing prompt's row read `TOKENS 48` while every
comparison it was scored against had produced 32, and the column was printed, in the same table,
on the same line.

`[FACT]` This is HANDOFF §3a item 4 repeating exactly — *"a number that disproved the
configuration was printed, and not read"* — where `weights resident: 7.16 GB` sat in read output
for a pair that needed 16.2 GB. `[OURS]` Same failure, one day apart, in a project that had
already written the lesson down. The countermeasure is unchanged and was not applied: **check each
printed figure against what it should be, not only against the other figures.** A length column is
not decoration.

---

## Appendix: the audit as it stood while OPEN

`[OURS]` Kept verbatim rather than deleted. It is the record of what was believed and why, and §7 above is only checkable against it. The reasoning below about accumulated fp16 drift is **wrong**; the eliminations in its §2 (that the rollback path never runs under 100% acceptance) are **right** and still hold.

> # G1 fails at 48 tokens — and it is not a rollback bug
>
> **Status: OPEN.** Found 28 August 2026, reproduced twice, cause not established.
> Owner: whoever next touches `specaudit/engine.py`.
>
> This is the most consequential open question in the project, because G1 is the guarantee the
> whole audit rests on: speculative decoding emits **exactly** the token sequence plain target
> sampling would. When it fails, nothing raises — the output is merely, silently, different.
>
> ---
>
> ## 1. The observation
>
> `[FACT]` On Tier L — the RTX 3050 laptop, `torch 2.13.0+cu126`, `transformers 5.16.1`, the
> configuration where G1 is otherwise verified:
>
> ```
> python scripts/g1_exact_match.py --pair small --max-new-tokens 48
>
> PROMPT                                       TOKENS    MATCH   TIE-GAP  ACCEPT
> The capital of France is                         48    EXACT            100.0%
> def fibonacci(n):                                48    EXACT            100.0%
> Q: What is 17 times 24? A: Let's think ste       48    EXACT            100.0%
> Explain why the sky appears blue:                48    EXACT            100.0%
> Write a haiku about winter:                      48    EXACT            100.0%
> The three laws of thermodynamics are             48    EXACT            100.0%
> import numpy as np def softmax(x):               48    EXACT            100.0%
> Q: If a train travels 60 km in 45 minutes,       48     FAIL   1.13281  100.0%
>
> EXACT-MATCH      : 87.5% (7/8 prompts)
> TIE-ADJUSTED     : 87.5% (7/8)   <- the gate (ADR-0005)
>   divergences at tie-breakable positions: 0 (not defects)
> ACCEPTANCE RATE  : 100.0% (336 of 336 proposed)
> MEAN ACCEPTED    : 6.00 tokens/step over 56 steps
> PEAK VRAM        : 2.98 GB of 4.29 GB
>
> G1 FAILED - HARD HALT.
> ```
>
> `[FACT]` It **passes at 16, 24 and 32** tokens on the same pair. The failure is deterministic,
> not flaky: reproduced twice, the second time independently of the run that found it.
>
> `[FACT]` The pair is `PAIRS["small"]` — Qwen2.5-0.5B-Instruct against **itself**, fp16, ungated.
>
> ---
>
> ## 2. What this rules out, and it is a lot
>
> `[FACT]` **Acceptance is 100% — 336 of 336 proposals accepted.** Read `speculate_step` in
> `specaudit/engine.py` with that in mind:
>
> ```python
> committed = prefix_len + result.n_accepted
> _crop(out.past_key_values, committed)
> _crop(proposal.past_key_values, committed)
> ```
>
> When every proposal is accepted, `result.n_accepted == k`, so `committed == prefix_len + k` —
> which is exactly the length both caches already have after the forward over
> `window[:, cached:]`. `_crop` guards on `if current > length`, so **both calls are no-ops**.
>
> `[OURS]` The rollback path is therefore never executed in this failing run. That eliminates:
>
> - every KV-cache rollback bug, including all four mutants the mutation harness tests;
> - **trap #6 entirely** — the `Cache.crop` argument-convention hazard cannot be involved, on any
>   transformers version, because `crop` is never called with a truncating argument here;
> - any interaction between rejection handling and cache state.
>
> `[OURS]` This matters for how the finding is filed. The natural instinct on seeing G1 fail is
> "the rollback is wrong" — that is the failure this project has spent the most effort guarding.
> Here it is arithmetically excluded before any debugging starts.
>
> ---
>
> ## 3. What is left
>
> The two paths compute the same logits **through different kernels**:
>
> | path | how the target's logits for `k+1` positions are produced |
> |---|---|
> | speculative | **one** forward over `k+1` tokens — a small **GEMM** |
> | reference | **`k+1`** separate 1-token forwards — a **GEMV** each |
>
> `[OURS]` fp16 GEMM and fp16 GEMV do not have to agree bit-for-bit; accumulation order differs.
> Each step writes its results into the KV cache, so any difference is **carried forward** and
> compounds across the 56 steps of a 48-token generation. That is consistent with the horizon
> behaviour — pass at 32, fail at 48 — in a way a logic error is not.
>
> `[OURS]` **This is the same mechanism the `b(k) < 1` anomaly points at.** See
> [`verify-cost-probe-2026-08-28.md`](verify-cost-probe-2026-08-28.md): there, a 1-token forward
> appears anomalously *slow* relative to a `k+1`-token forward, which is what a GEMV/GEMM path
> switch would look like in the time domain. Same suspected cause, two instruments, two symptoms —
> one in nanoseconds, one in tokens. If a single experiment explained both, that would be a
> genuine result rather than two loose ends.
>
> ---
>
> ## 4. Why "it's just numerics" is NOT yet the answer
>
> `[FACT]` ADR-0005 makes G1 tie-tolerant precisely because fp16 argmax has a discontinuity at
> near-ties, and the noise floor for this configuration is **measured**, not assumed:
> Qwen2.5 fp16 = **0.05**.
>
> `[FACT]` The reported tie-gap at the divergence is **1.13281** — more than twenty times the
> noise floor — and the harness explicitly reports `divergences at tie-breakable positions: 0`.
> The tie tolerance did not rescue this and was not close to rescuing it.
>
> `[OURS]` So drift-then-diverge is a **hypothesis with a gap in it**: accumulated fp16 drift
> explains a divergence at a near-tie, and this divergence is not near a tie. Two readings survive,
> and they are not equally comfortable:
>
> 1. Drift accumulates in the cache until the two paths' *hidden states* differ enough that a
>    clearly-won argmax flips. The 1.13 gap is then measured at a position whose logits have
>    already moved substantially — plausible, but currently asserted rather than shown.
> 2. There is a real defect in the `k+1`-token forward path that only manifests under sustained
>    100% acceptance, which the existing GPU unit tests never reach (they run self-speculation
>    for ≤16 tokens, roughly 3 steps).
>
> Neither has been tested. **Do not write either one down as the cause.**
>
> ---
>
> ## 5. What would settle it
>
> In rough order of cost:
>
> 1. **Find the first divergent position, not the reported one.** Log both paths' full token
>    sequences and diff them. If the first difference sits at a small gap and the 1.13 is
>    downstream, reading 1 is supported and the tie-tolerance window is simply calibrated for
>    shorter horizons.
> 2. **Measure cache divergence directly.** At each step, compare the speculative path's KV tensors
>    against the reference's, and plot max absolute difference against step index. Monotone growth
>    is drift; a step change is a defect.
> 3. **Vary the horizon finely** — 32, 36, 40, 44, 48 — over more than 8 prompts. One failing prompt
>    out of eight is a weak estimate of where the horizon actually is.
> 4. **Run it in fp32.** If exact match survives to 48 tokens in fp32 and fails in fp16, the cause is
>    precision, and the honest claim becomes *equivalence holds to a horizon in fp16*.
> 5. **Repeat on Tier C**, where the GPU and kernels differ.
>
> ---
>
> ## 6. Two things that must not happen meanwhile
>
> `[OURS]`
>
> - **G1 must not be quoted as passing without its token horizon attached.** "G1 PASSED" is now an
>   incomplete claim. The Tier L gate artifacts
>   (`tier_l_results/20260827T200348Z/g1_exact_match.json`) record a pass on the `tier-l` pair — that
>   result stands, and it is a statement about that pair at that length, nothing more.
> - **The horizon must not be lowered until the gate passes.** The Kaggle session's G1 step is capped
>   at `--max-new-tokens 32`, and that cap is legitimate *only* because that step exists to isolate
>   trap #6 on transformers 5.0.0 — a different question, which needs a run that completes. It is a
>   scoping decision for one step. It is **not** evidence about this failure, and it must not be
>   cited as though the 48-token result had been resolved.
>
> ---
>
> ## 7. Provenance
>
> `[FACT]` Surfaced by the agent wiring G1 into the Kaggle session queue, as a side effect of
> choosing a token budget for that step. Reproduced independently before being recorded.
>
> The Tier L gate run of the same session
> ([`tier_l_results/20260827T200348Z/`](../../tier_l_results/20260827T200348Z/)) passed G1 on the
> `tier-l` pair (Llama-3.2 1B→3B NF4) at 87.5% exact / **100% tie-adjusted**. `[OURS]` The
> difference between that pass and this failure — different pair, different quantisation, different
> acceptance rate (67.5% vs 100%) — is itself a clue nobody has followed yet: **the run that fails
> is the one where nothing is ever rejected.**
>
