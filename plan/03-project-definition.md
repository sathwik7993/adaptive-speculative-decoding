# 03 — Frozen Project Definition (Phase 2)

**Status:** FROZEN 21 August 2026; **§2, §5 and §6 amended 26 August 2026** after E0.1 and the V1 sign correction — see [`13`](13-e0-results.md) and [`12`](12-revised-plan-january.md). The condition it was frozen under (EDSD) was discharged the same day — see §12.
**Basis:** `01-research-foundation.md` + `02-verification-log.md`. Changes to anything below require a dated entry in `00-INDEX.md`'s decision log.

---

## 1. Title

> **Adaptive Speculative Decoding for Efficient LLM Inference: Auditing Draft-Side Acceptance Signals**

Unchanged from PRC-1 — the deck has been presented and the title survives verification intact.

*Working title for the paper, which should lead with the finding:*
> *What Actually Predicts Acceptance? A Controlled Audit of Draft-Side Signals for Adaptive Speculative Decoding*

---

## 2. Problem statement

Speculative decoding accelerates LLM inference losslessly, but its benefit depends on the speculation length **k**, whose optimum varies within a single generation. Systems that adapt k per step — SpecKV, AdaEDL, AdaEAGLE, GammaTune, DSpark and others — all read essentially one input: **draft-model entropy and confidence**.

That signal has never been independently validated. The two studies that measured it **agree in sign and differ by roughly 3× in magnitude**: **−0.55** (SpecKV, *draft* entropy, step-aggregated, Pearson) versus **−0.20 to −0.15** (Acceptance Dynamics, *target* entropy, per-node, Spearman, 99,768 observations). They differ simultaneously in **seven** uncontrolled dimensions — side, aggregation, statistic, temperature, structure, model pair, compression — so neither constrains the other.

`[FACT]` **Two of those dimensions are already closed** against SpecKV's released data (E0.1, [`13`](13-e0-results.md)). *Compression* is not a confound: −0.549 / −0.559 / −0.567, flat across FP16/INT8/NF4. Nor is *aggregation across the profiling grid*: 89.7% of acceptance variance is within-cell, and within-cell ρ retains 95% of the pooled value.

`[OURS]` **The extremal signals behave differently, and that is the live problem.** For `min_draft_confidence` and `max_draft_entropy` — the two features SpecKV's own controller weights most heavily (30.0% and 24.1%) — between-cell ρ reaches ±0.96 against within-cell ±0.57. A run-time controller can exploit **only** within-cell signal. The published evidence therefore overstates, by an unmeasured amount, the usable strength of precisely the signals deployed controllers depend on.

What remains open is how the 3× magnitude gap divides between **aggregation** (step-aggregated vs per-token) and **side** (draft vs target). Both are answerable post-hoc from a single trace corpus that stores per-token arrays.

---

## 3. Motivation

- `[FACT]` SD is deployed in vLLM, TensorRT-LLM and SGLang — this is production infrastructure, not a curiosity.
- `[LIT]` It works **worst exactly where it is needed most.** Acceptance Dynamics measures E[accepted length] of **0.914 for maths** and **0.956 for reasoning**, against **1.065 for chat** — only chat clears the 1.0 threshold for net benefit. Long-form reasoning is where generation is longest and latency hurts most.
- `[OURS]` If the signal is weak, a line of published controllers rests on a foundation that does not hold — worth knowing regardless of whether our own controller wins.
- `[OURS]` The dominant predictor identified by Acceptance Dynamics, `p_target/p_draft`, is **unavailable at draft time by construction**: computing it needs the target forward pass that speculation exists to avoid. Any workable controller must therefore succeed with strictly weaker information, which is precisely why the question of *which* draft-time signal to use is unavoidable.

---

## 4. Main objective

> Determine, under a single controlled protocol, **which draft-time-available signals actually predict token acceptance**, reconcile the published contradiction, and use the vindicated signal to build and honestly benchmark a per-step draft-length controller on reasoning workloads.

---

## 5. Research questions

**RQ1 (headline).** Under one controlled protocol, how much of the ≈3× magnitude gap between the two published correlations is attributable to **aggregation** (step-aggregated vs per-token) and how much to **side** (draft vs target entropy), with statistic, temperature and model pair held fixed?

**RQ1a.** For each draft-time signal, what fraction of its apparent predictive strength is **between-cell** rather than **within-cell** — the only component a run-time controller can exploit? `[FACT]` Answered for SpecKV's released, step-aggregated data in [`13`](13-e0-results.md); RQ1a asks it of our own corpus **at per-token granularity**.

**RQ2.** Does a linear probe on the **draft** model's last hidden state predict acceptance materially better than scalar draft entropy/confidence, at negligible latency?

**RQ3.** Does a controller reading the best draft-time signal beat **best-fixed-k** (not default k=4) in wall-clock tokens/sec, and is the margin larger on maths/reasoning than on chat?

> ⚠ **Sharpened 27 Aug 2026 by the measured `c` — and the number it was sharpened on is
> ~~`c = 0.619`~~, **WITHDRAWN 28 Aug** (trap #17: measured on a model silently sharded across two T4s). **Re-measured 28 Aug at INT8: `c` = 0.201** ([`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md)). Treat the number as absent, not as approximate.** At that withdrawn value best-fixed-k was **k = 1–2**,
> not the k = 4–8 the literature operates at ([`14`](14-m2-cost-ratio.md) §4). `[OURS]` The
> *direction* survives the withdrawal — measured `c` on the SpecKV pair (0.584, which stands)
> pushes best-fixed-k down on that pair too — but **the specific k = 1–2 does not**, because it
> was computed from the withdrawn number alone. `[OURS]` RQ3 gets
> *more* answerable, not less: the honest comparator is now a small fixed k, and a controller that
> cannot beat k = 1 has nothing left to hide behind. Report best-fixed-k **as measured**, never as
> the k = 4 default both papers assume.

> ✅ **RQ3 now has a measured CEILING for the coarse case, 28 Aug 2026 — and it is small.**
> `[FACT]` On all 80 MT-Bench prompts, each category's best-fixed-k differs (**2, 3, 3, 3, 3, 4,
> 4, 6**) inside a single benchmark. An **oracle** giving each category its own best k reaches
> **1.490** against **1.458** for the best fixed k — **+2.2%**.
> [`../docs/audits/mt-bench-by-category-2026-08-28.md`](../docs/audits/mt-bench-by-category-2026-08-28.md) §3.3.
>
> `[OURS]` **This does not answer RQ3; it fences off half of it.** The oracle chooses post hoc, on
> the same data, knowing each prompt's category — none of which a real controller gets — so **2.2%
> is a generous upper bound on any policy that picks k per workload category.** A controller that
> only distinguishes domains is therefore competing for about two percent, which is inside the
> noise band E0.2 already measured for SpecKV's own controller (**−2.6% to +1.4%**).
>
> `[OURS]` **The half that survives is the half RQ3 was really about**, and it is now the sharper
> question: **per-step** adaptivity. E0.1 put **89.7%** of acceptance-signal variance *within*
> cells rather than between them, and this bound covers only the between-cell 10.3%. So the honest
> restatement of RQ3 is: *does a per-step controller beat best-fixed-k, given that the per-domain
> shortcut is worth ~2%?* **A controller that merely learns "this is chat, use k=2" is now known to
> be nearly worthless; one that reads the draft's signal step by step is not yet.**
>
> `[FACT]` A second constraint on any such controller, from the same run: **best-k is not a
> function of the speedup.** Writing has the second-*lowest* IF and peaks at k=4; extraction has
> the second-*highest* and peaks at k=3. `[OURS]` Optimal k follows the *shape* of the acceptance
> distribution, not its mean, so a controller cannot infer k from E[L] — it has to read something
> that E[L] does not summarise. That is an argument *for* RQ2's probe over a scalar statistic, and
> it was arrived at by a written prediction turning out wrong.
>
> `[FACT]` RQ3's second clause — *"is the margin larger on maths/reasoning than on chat?"* — now
> has a partial answer at the fixed-k level: MT-Bench's **math** category reaches **2.254** and
> **roleplay 1.162**, a spread wider than between whole benchmarks. `[OURS]` Whether a *controller's
> margin* follows that spread is still open; only the headroom does.

**RQ4.** Are adaptive-k outputs statistically indistinguishable from pure target sampling?

---

## 6. Hypotheses

| | Hypothesis | Falsified if |
|---|---|---|
| **H1** | The draft-entropy ↔ acceptance association **weakens substantially under per-token measurement** relative to step-aggregated measurement on the same corpus, and this accounts for most of the gap to Acceptance Dynamics' −0.18. | Per-token \|ρ\| stays within 0.1 of the step-aggregated value on the same corpus. |
| ~~**H1a**~~ | ~~A large share of ρ is between-cell variance across SpecKV's grid.~~ **REJECTED 26 Aug 2026** by E0.1 — 89.7% within-cell, within-cell ρ = −0.556 vs pooled −0.586, negative in 48/48 cells. `[OURS]` **Retained in the record as a pre-registered prediction that failed**, not deleted. | *(closed)* |
| **H1b** | For the **extremal** signals (`min_draft_confidence`, `max_draft_entropy`), between-cell variation dominates within-cell, so their apparent strength overstates what a controller can use. | Within-cell ρ lands within 0.1 of between-cell ρ for both signals. |
| **H2** | A linear probe on the draft last hidden state beats scalar entropy/confidence in ROC-AUC, at < 0.1 ms/step. | Probe AUC within noise of scalar AUC, or latency exceeds budget. |
| **H3** | A controller on the best draft-time signal beats best-fixed-k in wall-clock tokens/sec, by a **larger margin on maths/reasoning than on chat**, because acceptance there is lower and more variable. | No significant gain over best-fixed-k across 3 seeds, or the gain is not larger on reasoning. |
| **H4** | Adaptive-k output is distributionally indistinguishable from pure target sampling. | Any exact-match failure at T=0 — which would indicate an **implementation bug**, most likely KV-cache rollback. |

`[OURS]` H4 is a **correctness check, not a research finding.** The maths guarantees it; a failure means our code is wrong. It is stated as a hypothesis only because the field asserts losslessness far more often than it tests it.

---

## 7. Contributions

**C1 — Controlled signal audit (headline).** Reconcile the contradiction under one protocol across all six dimensions, plus a between/within-cell variance decomposition of SpecKV's released profiling data. Deliverable: a single table stating which cell each paper measured and how much of the gap that explains.

~~**C2 — Draft-side hidden-state probe.** Motivated by C1 rather than chosen arbitrarily. Explicitly credited as distinct from AdaEAGLE only in that it reads **draft**-side representations, which are available without a target pass.~~ **DROPPED by [ADR-0001](../docs/adr/0001-scope-cut-to-audit-plus-controller.md)** — retained here, not deleted, so the cut is visible. Out of scope for January; reconsider only for the paper scope (ADR-0003).

**C3 — Controller on the vindicated signal**, benchmarked in wall-clock against **best-fixed-k**. AdaEAGLE's cost-asymmetric loss retained as an **ablation with attribution**, never claimed.

**C4 — Distributional-equivalence audit (PROMOTED: primary correctness evidence).** Originally a supporting contribution behind a bare exact-match gate. [ADR-0005](../docs/adr/0005-g1-is-tie-tolerant-exact-match.md) makes it the primary evidence instead, because exact-match at T=0 turned out **not** to be a sound gate on its own: argmax is discontinuous, so two computation paths that differ only in floating-point reduction order disagree wherever the target's top-2 logits are closer than the measured inter-path noise. Roughly 80% of 48-token generations contain such a position, so a bare 100%-exact-match gate fails on correct code most of the time.

What C4 asserts instead, in three parts:

1. **T=0, tie-tolerant exact match.** Divergences are permitted only where the target's own top-2 logit gap falls under a floor **measured for that configuration** (`scripts/measure_noise_floor.py`), never a constant. Reported as EXACT-MATCH and TIE-ADJUSTED **separately**, so the tolerance is auditable rather than hidden.
2. **T=0, oracle equivalence.** The cached engine must reproduce `speculate_step_uncached` at every acceptance count from 0 to k (`tests/test_engine.py::TestPartialAcceptance`), which is where KV rollback is actually exercised.
3. **T>0.** TV distance and KS tests over matched prompts and seeds.
4. **T=0, GROUND-TRUTH equivalence — added 28 Aug 2026, and it is stronger than part 1.** `[FACT]`
   `scripts/g1_horizon_probe.py` compares the cached engine against **full recompute**: no KV
   cache anywhere, one token per forward, argmax — the definition of greedy decoding rather than
   another implementation of it. At 48 tokens on the self-pair the two are **identical**, as are
   the uncached oracle and `transformers.generate` on their shared prefix.
   `[OURS]` Part 1 holds the engine to `transformers.generate`, which is **itself an optimised,
   cached path** and could in principle share a bug with ours. Part 4 shares no cache, no
   multi-token window and no library generation loop, so agreement there is agreement with the
   definition. It was built to diagnose a failure that turned out not to exist
   ([`../docs/audits/g1-token-horizon-2026-08-28.md`](../docs/audits/g1-token-horizon-2026-08-28.md))
   and is kept because the comparison is worth more than the bug was.

`[OURS]` This is what the losslessness claim rests on, so it is evidence, not a checkbox. Measured floors so far: Qwen2.5 fp16 **0.05**, Llama-3.2 NF4 **0.29** — NF4 is ~5x noisier, and applying the fp16 figure to it manufactured a false G1 failure on 26 Aug 2026.

> ⚠ **RESTATED 28 Aug 2026 — the depth claim did NOT reproduce on the second pair, and C5 is
> stronger for it.** `[FACT]` The headline pair's batch sweep (version 17) gives `c` = **0.200** at
> batch 1 against a layer ratio of **0.857** — nowhere near it — and against a parameter ratio of
> **0.065**, which is **3.08× low**. **Neither published estimator fits.**
>
> `[OURS]` The restatement that fits both pairs: each model is bound by whichever is larger,
> **per-layer dispatch** (flat in batch, set by depth) or **weight bandwidth** (set by parameters
> and precision) — and a single ratio predicts `c` only when **both models are under the same
> bound**. SpecKV's 1B→3B NF4 pair has both dispatch-bound at batch 1, so `c` = the layer ratio.
> The headline pair has a **dispatch-bound draft** (step time flat: 1.07× over a 16× batch
> increase) and a **bandwidth-bound target** (160 ms at batch 1, streaming ~7.6 GB), so **neither
> ratio applies**. `[OURS]` That is a sharper criticism than the original: not *"the literature
> uses the wrong ratio"* but **"there is no single ratio — at batch 1 with a small draft and a
> large target, the two models are under different bounds, and every published estimator assumes
> they are under the same one."** And batch 1 with a small draft is not an edge case; it is the
> configuration speculative decoding exists for.
>
> `[FACT]` **Consistent across both pairs:** the parameter-ratio estimator **understates `c`**
> (1.5× and 3.1×) and therefore **overstates the improvement factor**, both times in the direction
> that flatters the technique.
>
> `[OURS]` **What this costs:** *"`c` tracks depth at batch 1"* is withdrawn as a general claim —
> it is true of one pair. *"A draft is made cheap by being shallow, not small"* survives, narrowed:
> the headline draft is the clearest dispatch-bound object measured here, but `c` also depends on
> what the **target** is bound by. And the regime model above was built after seeing both pairs; it
> makes a falsifiable prediction nobody has tested (a dispatch-bound target with a bandwidth-bound
> draft should put `c` **above** the layer ratio). **It accommodates the data; it is not yet
> validated against it.**
> [`../docs/audits/c5-two-pairs-2026-08-28.md`](../docs/audits/c5-two-pairs-2026-08-28.md).

**C5 — Cost-model audit (ADDED 27 Aug 2026, promoted from a measurement to a contribution).**
`[FACT]` The draft/target cost ratio `c` — the term every speculative-decoding improvement-factor
formula turns on — is conventionally estimated from parameter counts. Measured on a T4
([`14`](14-m2-cost-ratio.md)) it is **0.584** where parameter counts predict 0.386 — wrong by
**1.5x** on the SpecKV pair. `[OURS]` This paragraph previously also cited ~~**0.619** where they
predict 0.07 (8.8x)~~ on the headline pair; that figure is **WITHDRAWN 28 Aug** (trap #17: measured on a model silently sharded across two T4s). **Re-measured 28 Aug at INT8: `c` = 0.201** ([`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md)). Treat the number as absent, not as approximate. **C5's claim does not rest on it**:
the SpecKV pair alone establishes that parameter counts mispredict `c`, and §5.1's batch sweep
establishes *why*. The headline pair is a second instance, not the evidence.

What C5 asserts, in three parts:

1. **`c` is measured, per pair and per context**, with CUDA events and published stability
   evidence (relative IQR, `b(k)` monotonicity), not estimated from parameter counts.
2. **`b(k)` — the `+1` verification term — is measured and CONFIRMED sound** (`b(8) <= 1.02`).
   `[OURS]` A negative result for our own hypothesis, reported as one. C5 is not a list of things
   the literature got wrong; it is a list of things it never checked, one of which it got right.
3. **The correction is carried through to a conclusion.** On measured `c`, SpecKV's controller is
   **-7.7%** against fixed gamma=4. ~~and NFR-3's 1.5x speedup gate becomes unreachable at any
   acceptance rate (ceiling 1.29x at alpha=0.95)~~ — **that half is WITHDRAWN, see below.**
   See §8 and [`05`](05-requirements.md) NFR-3.

> ⛔ **C5 MUST BE RESTATED — 28 August 2026. Both of its legs moved, and neither moved its way.**
>
> `[FACT]` **The cost-ratio leg.** NFR-3's "unreachable at any acceptance rate" was computed on
> `c = 0.619`, measured on a model silently sharded across two GPUs and withdrawn. The headline
> pair re-measures at **`c` = 0.201**, where the 1.5x gate clears for **alpha >= 0.743** and the
> optimal k runs 2 to 8 — not 1 to 2.
>
> `[FACT]` **The depth leg.** The headline pair's layer ratio is **0.857** against a measured `c`
> of **0.201**. Depth predicts the SpecKV pair to 2% and **over-predicts this one by more than 4x**.
> The second pair did not reproduce the rule.
>
> `[OURS]` Written here in full because the paragraph struck through below is the most quotable
> thing in this document and was wrong in a way that flattered the project: it converted a
> shortfall into a finding, and the shortfall has since evaporated. **The honest position is that
> C5 is now smaller and less certain than it was, and that is the version to defend.** What
> survives is the SpecKV pair's depth result, confirmed by its own batch sweep, and the general
> claim that the literature's parameter-count estimator is not what governs batch-1 cost — the
> headline pair supports that much, since parameter ratio 0.065 predicts `c` = 0.201 no better
> than depth does. What does not survive is "no pair on this hardware reaches the gate".
>
> A refinement that fits both pairs is written up, **as a hypothesis with the experiments that
> would test it**, in [`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md) §4.

~~`[OURS]` **This is why NFR-3 was not met, and why that is a result rather than a shortfall.** The
gate assumed `c = 0.07`. The project's own instrument shows no pair on this hardware reaches it,
because at batch 1 the cost ratio tracks **depth**, not parameter count — so the optimal draft
length collapses to 1-2 and the adaptive-gamma question the field argues about barely arises.~~ A
project that had hit 1.5x by assuming `c` would have reported a speedup it could not justify —
`[OURS]` and that sentence is worth more now, not less: the assumed 0.07 and the measured 0.201
differ by 3x, so a project that had assumed its way to a number would have been wrong in **this**
direction too.

**Negative-result fallback.** If no draft-time signal beats best-fixed-k, that finding *is* the paper: it invalidates the premise of several published controllers. `[OURS]` **This project cannot produce a null outcome** — its most valuable structural property.

---

## 8. Scope

**In scope**
- Batch size 1, single GPU, chain (linear) speculation.
- One vocabulary-matched draft/target pair per experiment; tokenizer identity **verified, not assumed**.
- Draft-time-available signals only: draft entropy, draft top-1 confidence, margin, draft last hidden state, recent acceptance history, position.
- A controller of a few hundred parameters, with measured per-step overhead.
- Public benchmarks only: GSM8K, MATH (primary); MT-Bench, HumanEval (controls).
- Reproduction of both disputed configurations (see `04` §3).
- A thin results dashboard for demonstration.
- **The modified rejection-sampling rule is never altered.**

**Out of scope**
- Multi-GPU, large-batch or SLO-aware serving.
- Tree-structured speculation *as a system* — it appears only as an audit dimension, reproducing Acceptance Dynamics.
- Training or distilling a new draft model; EAGLE-style draft heads.
- Cross-tokenizer speculation.
- Changing the acceptance rule, including "relaxed" or lossy acceptance.
- Serving infrastructure, authentication, multi-user state.

`[OURS]` The last in-scope line is the project's safety property: **because the acceptance rule is untouched, a bad controller can only make the system slower, never wrong.** This is worth stating in every review.

---

## 9. Target users and use cases

| User | Use case |
|---|---|
| **Inference-systems researchers** (primary) | Which draft-time signal to condition an adaptive-k controller on, and how much to trust published correlations |
| **Serving-framework engineers** (vLLM / SGLang / TensorRT-LLM) | Whether per-step adaptive k is worth its complexity over a tuned static k |
| **Practitioners running local reasoning models** | Faster maths/reasoning generation at batch 1 on a single GPU with byte-identical output |

`[OURS]` This is a **research-backed engineering system**, not an application. Its users are people who build inference stacks. The dashboard exists to demonstrate the system, not to serve end users.

---

## 10. Input / Processing / Output

**Input**
- A prompt from a public benchmark, or free text in the dashboard.
- A run configuration: draft + target model, quantisation, k policy (`fixed_k` / `oracle` / `adaptive`), temperature, context limit, seed, tier.

**Processing**
1. Draft model autoregressively proposes k tokens, caching per-step signals.
2. Target model verifies all k in one forward pass.
3. Modified rejection sampling accepts a prefix; on rejection, resample from `(p − q)₊`.
4. **KV caches of both models roll back to the accepted length.** `[OURS]` This is the single hardest correctness bug in the system and the most likely cause of any H4 failure.
5. In adaptive mode, the controller reads draft-time signals and emits k for the next round.
6. The trace logger records every signal, the accept/reject vector, `p_target/p_draft` for proposed tokens (for **offline analysis only** — never fed to the controller), and CUDA-event timings.

**Output**
- Generated text, distributionally identical to pure target sampling.
- A per-step trace record (Parquet + hidden-state array).
- A benchmark report: wall-clock tokens/sec, accepted length, acceptance rate, controller overhead, mean ± std over 3 seeds.

`[OURS]` The `p_target/p_draft` field is a **leakage hazard**: it is the strongest predictor and is unavailable at draft time. It must be logged for analysis and structurally excluded from every controller feature set. This deserves an explicit test in Batch 2.

---

## 11. Core functionality

1. Speculative decoding engine (chain), from scratch, with correct KV rollback.
2. Pluggable k-policy interface: `fixed_k`, `oracle_k`, `adaptive`, `speckv_repro`, `adaedl`.
3. Instrumented trace logger with full configuration provenance.
4. Offline analysis: Spearman ρ with CIs across the factorial protocol; between/within-cell variance decomposition.
5. Linear probe training and AUC comparison against scalar baselines.
6. Controller: small MLP, symmetric and asymmetric loss variants.
7. Equivalence auditor: exact-match, TV distance, KS.
8. Benchmark harness: CUDA-event timing, warm-up discard, multi-seed, mean ± std.
9. Checkpoint/export for ephemeral cloud sessions.
10. Thin dashboard: live baseline-vs-adaptive decode, tokens/sec, accepted length, k-over-time.

---

## 12. Freeze conditions

The definition was frozen subject to three open items. Two are now closed:

| Item | Status |
|---|---|
| ~~**EDSD** (ACL 2026) — could it narrow C1's novelty?~~ | **CLOSED 21 Aug 2026.** Uses entropy for draft-model *training* and architecture, not draft-length selection; does not validate the correlation. C1 stands. |
| ~~SpecKV's 56% — wall-clock or expected-tokens?~~ | **CLOSED 21 Aug 2026.** Expected tokens per speculation step (5.82 vs 3.73), per their README. `[OURS]` Promotes the wall-clock translation to a real experiment — **E0.2** in [`06`](06-experimental-design.md) §2.3. |
| `[ASSUM]` LTD's evaluation models | **Open.** Cosmetic; affects related-work wording only. Read the experimental section before writing. |

`[OURS]` None of these could invalidate the gap — verification (V5) confirmed no paper reconciles the two correlations. They affect how sharply the claim is worded, not whether it stands. **The definition is now unconditionally frozen**; changes require a dated entry in the [`00-INDEX.md`](00-INDEX.md) decision log.
