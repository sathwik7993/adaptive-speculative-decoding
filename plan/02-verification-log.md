# 02 — Verification Log (Phase 1 §6)

**Verification date:** 21 August 2026
**Method:** live retrieval of arXiv abstract/HTML pages and ACL Anthology. Raw `curl` is blocked in this environment; all retrieval was via the fetch tool.
**Scope rule:** only claims that the project's *direction* depends on were re-checked. The 12 deck references were verified in August 2026 (three corrections already applied) and were not re-verified.

---

## Summary

| # | Claim under test | Verdict |
|---|---|---|
| V1 | SpecKV exists; ρ ≈ +0.56; 5,112 records; +56% over fixed-γ=4 | **CONFIRMED — with a sign correction (26 Aug 2026).** The paper's §5.3 Table 2 reports draft entropy ↔ acceptance as **negative**: −0.549 / −0.559 / −0.567. The `+` was never in the paper. See V1 below. |
| V2 | Acceptance Dynamics exists; ρ ∈ [−0.20, −0.15]; 99,768 nodes; E[L] table | **CONFIRMED** |
| V3 | AdaEAGLE already uses an asymmetric loss + hidden states | **CONFIRMED** (with an important correction) |
| V4 | LTD exists and is the closest reasoning-model prior art | **PARTIALLY CONFIRMED** |
| V5 | The reconciliation gap is still open as of Aug 2026 | **CONFIRMED OPEN** |
| V6 | The three confound dimensions in the proposal are real | **CONFIRMED — and incomplete (six, not three)** |

**Net effect on project direction: the gap survives and is stronger than described.** No change to the frozen definition is forced. Three new related-work items and three new confound dimensions must be incorporated.

---

## V1 — SpecKV

`[LIT]` **CONFIRMED.** *SpecKV: Adaptive Speculative Decoding with Compression-Aware Gamma Selection*, Shikhar Shukla (single author), [arXiv:2605.02888](https://arxiv.org/abs/2605.02888), submitted 4 May 2026, revised 5 May 2026 (v2).

Verbatim from the abstract:

> "We profile speculative decoding across 4 task categories, 4 speculation lengths, and 3 compression levels (FP16, INT8, NF4), collecting 5,112 step-level records with per-step acceptance rates, draft entropy, and draft confidence. We demonstrate that … draft model confidence and entropy are strong predictors of acceptance rate (correlation ≈ 0.56) … achieving a 56.0% improvement over the fixed-γ=4 baseline with only 0.34 ms overhead per decision (<0.5% of step time)."

Details recovered from the full text that the proposal did not record:

| Property | Value |
|---|---|
| Model pair | **Llama-3.2-1B-Instruct (draft) → Llama-3.2-3B-Instruct (target)** |
| Entropy side | **Draft**, as mean over the drafted window: `H̄ = (1/γ) Σᵢ H(pᵢ)` (§4.2) |
| Aggregation | **Step-level aggregate**, not per-token |
| Structure | **Linear / chain** speculation |
| Temperature | **Not specified in the paper** |
| Tasks | code, mathematical reasoning, open-ended chat, **summarization** |
| Artifacts | Public — `https://github.com/Amorfati123/SpecKV` |

---

### ⚠ Correction — 26 August 2026: the sign

`[FACT]` **The `+` in "ρ ≈ +0.56" was never in the paper.** The abstract sentence quoted above reports an **unsigned magnitude spanning two signals of opposite sign**. The body states the signs explicitly.

**Verbatim — SpecKV §5.3, Table 2** ("Correlation between draft model signals and acceptance rate by compression level"):

| Compression | Entropy ↔ Acceptance | Confidence ↔ Acceptance |
|---|---|---|
| FP16 | **−0.549** | +0.563 |
| INT8 | **−0.559** | +0.566 |
| NF4 | **−0.567** | +0.582 |

`[FACT]` **Reproduced exactly** from their released `phase2_step_results.csv` (n = 5,112) on 26 Aug 2026: all six values match to three decimals (d = 0.000). The reproduction also establishes that **SpecKV reports Pearson**, not Spearman — Spearman on the same data gives −0.585 / −0.582 / −0.592.

`[OURS]` **Consequence: there is no sign contradiction.** SpecKV finds *draft* entropy at −0.55; Acceptance Dynamics finds *target* entropy at −0.20 to −0.15. Both negative. What survives is a **same-direction magnitude gap of roughly 3×** — still unexplained, still worth auditing. But the "the two papers disagree by sign" framing does **not** survive, and must be rewritten in [`03`](03-project-definition.md) §2, the hypotheses in §6, and the PRC-1 deck.

`[OURS]` **A seventh uncontrolled dimension.** SpecKV reports **Pearson**; Acceptance Dynamics reports **Spearman** (V2). The six confounds catalogued in V6 do not include the choice of statistic. On this data it is worth ≈ 0.04 — small, but another axis on which the two numbers were never directly comparable, and free to control since both come from one corpus.

`[OURS]` **Method failure to carry forward.** V1 was marked CONFIRMED against the **abstract alone**; the signed table sits one section into the body. **Verify numeric claims against the body, never the abstract.** This is the same error class the project accuses the literature of, and precisely what [`11`](11-risks.md) §1 names as the top risk — a number that loads cleanly, analyses cleanly, and is confidently wrong.

---

`[OURS]` Two consequences. First, the deck's characterisation of SpecKV's baseline as "default k=4 rather than best-fixed-k" is **confirmed by the abstract's own wording**. Second, the abstract phrases the objective as maximising *"expected tokens per speculation step"* — now confirmed below to mean the 56.0% is **not a wall-clock speedup**. That distinction is central to this project's primary metric.

`[LIT]` **RESOLVED 21 Aug 2026 from the released README.** The 56.0% is **expected tokens per speculation step, not wall-clock speedup**:

> "SpecKV achieves **56.0% more tokens per speculation step** than the standard fixed gamma=4"

Their core table reports **Expected Tokens/Step: SpecKV-fast 5.82 vs Fixed-4 3.73** (= +56%), with overhead reported separately as 0.34 ms per decision. **Never cite this figure as a speedup.**

`[OURS]` Combined with their pair's poor cost ratio (`c ≈ 0.33–0.39`), this makes the wall-clock translation a live question rather than a rhetorical one — see [`06-experimental-design.md`](06-experimental-design.md) §2.3, experiment **E0.2**.

Released artifacts, re-checked against the repo tree 26 Aug 2026:

- **`phase2_step_results.csv`** — the 5,112 step-level records. Columns: `compression, gamma, task, step, accepted, acceptance_rate, tokens_produced, mean_draft_entropy, mean_draft_confidence, max_draft_entropy, min_draft_confidence`. `[FACT]` **Corrected:** this log previously named `phase2_experiment_results.csv` as the 5,112-record file. It is not — that file holds 240 per-prompt experiment rows. The step-level file is **absent from the README** and must be taken from the repo tree.
- `phase1_profiling_results.csv` (100 rows: task, prompt, gamma, timing only — no entropy, no acceptance)
- `phase3_policy_comparison.csv` (48 rows: `policy, compression, task, mean_expected_tokens` — `[FACT]` **contains no γ column**, bearing on the E0.2 method in [`06`](06-experimental-design.md) §2.3)
- `phase2_optimal_gamma.csv`, `phase3_predictor_comparison.csv`, `paper_confidence_intervals.csv`, `paper_numbers.json`
- Phase 1–4 notebooks (the realised γ distribution is recoverable by re-running Phase 3; it exists otherwise only as `fig3d`/`fig4e` PNGs)

---

## V2 — Acceptance Dynamics

`[LIT]` **CONFIRMED.** *Acceptance Dynamics Across Cognitive Domains in Speculative Decoding*, Saif Mahmoud (single author), [arXiv:2604.14682](https://arxiv.org/abs/2604.14682), submitted 16 April 2026.

Every figure the proposal and the PRC-1 deck rely on is confirmed against the paper's HTML:

| Claim | Status | Evidence |
|---|---|---|
| 99,768 speculative nodes, 200 prompts, 4 domains | CONFIRMED | abstract |
| ρ consistently negative and weak, ρ ∈ [−0.20, −0.15] | CONFIRMED | abstract |
| Entropy is **target-side** | CONFIRMED | `Hₙ = −Σ_v p_target(v) log p_target(v)` |
| Correlation is **per-node** | CONFIRMED | "Spearman correlation ρ between Hₙ and αₙ for each domain" over 99,768 observations |
| **Temperature 0** (greedy), stated as a limitation | CONFIRMED | "conducted with greedy sampling (temperature 0) … Stochastic sampling would uniformly reduce E[L]" |
| `p_target/p_draft` is the dominant predictor | CONFIRMED | "The dominant predictor in this case is the hard probability ratio p_target/p_draft under the specific token proposed." |
| E[L]: chat 1.065 · code 0.975 · reasoning 0.956 · math 0.914 | CONFIRMED | exact match to the deck |

Details the proposal did not record:

| Property | Value |
|---|---|
| Model pair | **TinyLlama-1.1B (draft) → Llama-2-7B-Chat-GPTQ (target)** |
| Structure | **Tree-based** speculation (nodes, depth profiles) |
| Compression | Target is GPTQ-quantised |

`[OURS]` The deck's `ρ = −0.149 to −0.202` is a tighter reading than the abstract's published interval `[−0.20, −0.15]`. Both describe the same result; prefer the published interval in the written report and keep the precise per-domain values for the appendix once extracted from the results table.

---

## V3 — AdaEAGLE (the claim that killed the original framing)

`[LIT]` **CONFIRMED, with a correction that works in our favour.** *AdaEAGLE: Optimizing Speculative Decoding via Explicit Modeling of Adaptive Draft Structures*, [arXiv:2412.18910](https://arxiv.org/abs/2412.18910).

The asymmetric loss is real and explicit:

> ℒ = { λ·|k̄ − k°| if k̄ < k° ; |k̄ − k°| otherwise }

justified in the paper by: *"the required time for a single forward pass of the target model is approximately 20 times that of the draft model. Therefore, we hope that k̄ is not less than k° as much as possible."*

**This settles the open question flagged in the PRC-1 speaker notes.** The original compass report's claim — that no prior adaptive-k paper trains against a cost-asymmetric loss — is **definitively false**, and the decision to abandon that framing was correct.

`[OURS]` **The correction that matters:** AdaEAGLE's LDLP reads hidden states from the **target** model, not the draft model —

> "LDLP simply takes as input the embedding e and its last hidden state f after the final layer normalization in ℳ_T"

Our C2 probe operates on the **draft** model's last hidden state, which is a genuinely different feature source and is the one available without a target forward pass. This is a real and defensible distinction, but it is narrow: state it precisely, and never claim hidden-state features as novel in general.

Reported headline: 1.62× over vanilla AR decoding.

---

## V4 — LTD (Learning to Draft)

`[LIT]` **PARTIALLY CONFIRMED.** *Learning to Draft: Adaptive Speculative Decoding with Reinforcement Learning*, [arXiv:2603.01639](https://arxiv.org/abs/2603.01639), submitted 2 March 2026. Formulates draft-length selection as RL with "two co-adaptive policies", optimising "throughput of each draft-and-verify cycle", evaluated on "five diverse LLMs and four distinct tasks".

`[ASSUM]` The proposal's claim that LTD **evaluates DeepSeek-R1-Distill** could **not** be confirmed — the abstract names no models. Do not repeat this claim in the report until the experimental section is read. It does not affect our positioning either way, because LTD builds a controller and does not audit the signal.

---

## V5 — Is the gap still open?

`[LIT]` **YES — CONFIRMED OPEN.** No paper reconciling the two correlations was found. Three relevant papers postdate the proposal's August literature check and must be added to related work:

| Paper | Date | Threat to C1? |
|---|---|---|
| [*When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding*](https://arxiv.org/abs/2606.30265) (arXiv:2606.30265) | 29 Jun 2026 | **No — it helps.** Purely theoretical: KL-divergence certificates and margin-based bounds for greedy, relaxed, top-m and entropy-thresholded acceptance. It does **not** empirically measure entropy-acceptance correlation and does **not** address the contradiction. It gives our empirical audit a theoretical frame to test against. |
| [*Adversarial Prompts for Acceptance Collapse in Speculative Decoding*](https://arxiv.org/abs/2607.21804) (arXiv:2607.21804) | Jul 2026 | No — adversarial/robustness angle, orthogonal. |
| [*EDSD: Entropy-Driven Design for Faster Speculative Decoding*](https://aclanthology.org/2026.acl-long.2145/), ACL 2026 | Jul 2026 | **No — RESOLVED, does not overlap.** See below. |

### EDSD — resolved 21 Aug 2026

`[LIT]` Longkai Cheng, Ximing Wang, Jiangcai Zhu, Kailai Shao, Chao Chen, Haixiang Hu. Full abstract obtained from the ACL Anthology landing page after PDF extraction failed twice.

> "we propose EDSD, an Entropy-Driven Speculative Decoding framework that uses entropy as a unified, interpretable signal for both **draft model training and architectural design**. EDSD drives the draft model to progressively align with the target model in an **easy-to-hard manner** while establishing token-level alignment as a dominant design principle. Extensive experiments on seven LLMs demonstrate that EDSD improves training efficiency by 24.8%, increases the average acceptance length by 4.0%, and achieves a 4.1% speedup…"

`[OURS]` **EDSD does not threaten C1.** It applies entropy to *train* a draft model and to guide its architecture — a curriculum-alignment method. It does **not** select draft length adaptively at inference, and it does **not** audit whether entropy predicts acceptance; it assumes entropy is informative and builds on that assumption. It belongs in related work as further evidence of how widely the unvalidated premise is relied upon — which strengthens the motivation for the audit rather than weakening it.

**The Batch-1 condition on proceeding is therefore discharged.**

`[OURS]` A caveat to record honestly rather than hide: SpecKV and Acceptance Dynamics are both **single-author arXiv preprints** of modest scale, not peer-reviewed lab papers. This cuts both ways. It is *why* the contradiction is still unresolved and why we can plausibly be first — and it is *also* the reason a hostile reviewer may ask why the disagreement matters. The defence is that the signal in dispute underpins a much wider body of deployed work (AdaEDL, SVIP, GammaTune, DSpark), so the question outlives the two papers that raised it. The theory paper V5 confirms the community treats acceptance prediction as an open problem.

---

## V6 — The confound dimensions: three become six

`[OURS]` The proposal listed three uncontrolled dimensions. Direct comparison of the two verified papers shows **six**. This is the single most valuable output of this verification pass, because the audit protocol must be designed against the real list.

| # | Dimension | SpecKV | Acceptance Dynamics | In proposal? |
|---|---|---|---|---|
| 1 | Entropy side | **Draft** | **Target** | yes |
| 2 | Aggregation | **Step-mean over γ** | **Per-node** | yes |
| 3 | Temperature | unspecified | **0 (greedy)** | yes |
| 4 | Speculation structure | **Linear chain** | **Tree** | **NEW** |
| 5 | Model pair | Llama-3.2-1B → 3B | TinyLlama-1.1B → Llama-2-7B-GPTQ | **NEW** |
| 6 | Target compression | FP16 / INT8 / NF4 (varied) | GPTQ (fixed) | **NEW** |

`[OURS]` **A sharper H1 falls directly out of dimension 2.** SpecKV correlates a *window mean* `H̄` against a *window acceptance rate* — both sides of the correlation are aggregates over the same γ tokens. Averaging suppresses variance on both axes, which inflates ρ. Worse, the 5,112 records span a structured grid of 4 tasks × 4 speculation lengths × 3 compression levels, so a substantial share of ρ = 0.56 may be **between-cell variation** (task and compression effects) rather than within-cell predictive power — which is what a controller actually needs at run time. Acceptance Dynamics measures per-node within a fixed configuration and finds almost nothing.

This makes H1 concrete and falsifiable: **decompose SpecKV's ρ into between-cell and within-cell components.** If within-cell ρ collapses toward the Acceptance Dynamics range, the contradiction is explained and the result is publishable. Note that SpecKV itself claims the relationship "holds consistently across compression levels", which is a specific, testable sub-claim we can check directly against its released data.

`[OURS]` Dimension 6 also intersects our own hardware plan: we intend to run a quantised target, so compression must be a **logged control variable**, never an unrecorded convenience.

---

## Corrections to carry into the other plan documents

1. **Confound count: three → six.** Update the abstract framing, the audit protocol, and any slide that says "three uncontrolled dimensions."
2. **Model pairs are now known**, so both papers can be reproduced exactly — see `04-compute-and-constraints.md`. This is a major de-risking finding.
3. **SpecKV releases code and data.** Reproduce, do not reimplement from scratch.
4. **AdaEAGLE uses target-side hidden states**, so the C2 draft-side probe stays defensible if stated precisely.
5. **Do not claim LTD evaluates DeepSeek-R1-Distill** until verified.
6. **Do not cite SpecKV's 56% as a speedup** until §5 is read.
7. **Read EDSD in full** before finalising related work.

## V7 — What Acceptance Dynamics' `[LIT]` E[L] actually is (closes the plan/06 §6 / workloads-nfr3 §5 open question)

### Provenance of this entry — read this before quoting it

`[FACT]` The paper's body was fetched and read from the arXiv HTML on 28 August 2026 **by a
subagent**, not by the session that is writing this line. What this session verified **itself**,
independently, is the arithmetic: Table IV's per-depth acceptance rates reproduce all four of
Table II's E[L] values to within three-decimal rounding (max deviation 0.0007, on `code`).

`[OURS]` That is a **cross-table consistency check, not a second read of the source.** It is
strong — four separate sums reconciling from a different table is not something a paraphrase
survives by accident — but it is not the same as two people having read the paper. Treat the
*quantity's definition* as confirmed and the *page-level details* (author, arXiv id, section
numbers) as single-sourced until someone opens the PDF again. `[OURS]` This distinction is
recorded because V1's correction in this very file exists for the opposite failure: a claim
marked CONFIRMED against an abstract nobody had read past.


`[LIT]` **CONFIRMED, from the body text (not just the abstract) of *Acceptance Dynamics Across
Cognitive Domains in Speculative Decoding*, Saif Mahmoud, arXiv:2604.14682.** This supersedes the
thin evidence in [V2](#v2--acceptance-dynamics) above, whose E[L] row cited only "exact match to
the deck" — an internal-consistency check, not a source quote, and exactly the abstract-only trap
flagged in V1's correction. The claim is now checked against the paper's own equation and tables.

**The quantity, verbatim (Section V-B):**

> "The expected accepted length E[L] is the key operational metric for assessing inference
> speedup. As defined by the cumulative chain probability [2]:
>
> E[L] = Σ_{d=1}^{D} Π_{k=1}^{d} ᾱ_k
>
> Where ᾱ_k represents mean acceptance probability at depth k and D is maximum tree depth."

**Table II** (the four numbers plan/06 §6 and workloads-nfr3 §5 cite):

| Domain | E[L] | Speedup regime |
|---|---|---|
| Chat | 1.065 | Positive |
| Code | 0.975 | Marginal |
| Reasoning | 0.956 | Marginal |
| Math | 0.914 | Negative |

> Table II caption: "Expected accepted length per domain. Values >1.0 indicate the speculation
> yields on average more than one accepted token per target call."

**Section III-E, tree hyperparameters:** max tree depth D_max = 3, max branches per node b_max =
2, top-k (root) = 3, max nodes per tree N_max = 8.

**Table IV**, mean acceptance rate ᾱ at each tree depth, per domain:

| Depth | Chat | Code | Math | Reasoning |
|---|---|---|---|---|
| 1 | 0.567 | 0.533 | 0.510 | 0.526 |
| 2 | 0.553 | 0.538 | 0.519 | 0.532 |
| 3 | 0.588 | 0.544 | 0.525 | 0.538 |

`[FACT]` **Independent arithmetic check, done here, not taken on trust:** plugging Table IV's
per-depth ᾱ into the Section V-B formula reproduces Table II to three decimals for every domain:

- Chat: 0.567 + 0.567·0.553 + 0.567·0.553·0.588 = 0.567 + 0.3136 + 0.1844 = **1.065** ✓
- Code: 0.533 + 0.533·0.538 + 0.533·0.538·0.544 = **0.9757** ≈ **0.975** ✓
- Reasoning: 0.526 + 0.526·0.532 + 0.526·0.532·0.538 = **0.9564** ≈ **0.956** ✓
- Math: 0.510 + 0.510·0.519 + 0.510·0.519·0.525 = **0.9137** ≈ **0.914** ✓

All four reconcile independently from a *different* table than the one being checked, which rules
out a fabricated/paraphrased extraction — a hallucination could not coincidentally satisfy four
separate exact sums.

### Verdict

`[OURS]` **E[L] in Acceptance Dynamics is the same conceptual quantity as our own E[accepted
length]** — mean tokens accepted per target-verification step, via the standard cumulative-product
formula for speculative decoding (same family as Leviathan et al.'s expected length, cited as
their ref [2]). It is **not** a normalised speedup ratio, **not** a net-benefit ratio like our IF,
and **not** some other renamed statistic. The "1.0 net-benefit threshold" language in plan/06 §6
and plan/03 §2 is the paper's own framing (Table II caption), not this project's invention — though
it is a naive threshold: it implicitly assumes draft cost is negligible (IF ≈ E[L]/(0·c+1) = E[L]),
which is exactly the simplification plan/06 §2.3's `IF = E[L]/(k̄·c+1)` was built to correct.

`[OURS]` **The magnitude gap is fully explained by architecture, not by a different definition.**
Their E[L] is a sum over a *tree capped at depth 3, branching factor 2, 8 nodes*, with per-node
acceptance ᾱ ≈ 0.51–0.59 (TinyLlama-1.1B → Llama-2-7B-Chat-GPTQ, a weak, older, heavily-quantised
pair). A geometric-ish sum with ratio ~0.55 over only 3 terms mechanically lands near 1.0–1.1 no
matter the domain. Our own measurement (`docs/audits/workloads-nfr3-2026-08-28.md` §1–2) uses a
**linear chain to k=4** (not a depth-3/8-node tree) on **Qwen2.5-0.5B → Qwen2.5-7B INT8**, with
α ≈ 0.81–0.82 — a longer chain and a much higher per-token acceptance rate, both of which push
E[L] up mechanically. Both papers are computing the textbook quantity; they are computing it over
structurally different search spaces with structurally different acceptance rates. **Comparing the
magnitudes was never meaningful, exactly as workloads-nfr3 §5 guessed — but for a different reason
than "these are probably different quantities": they are the same quantity, evaluated on
incomparable tree geometries and model pairs.**

`[OURS]` **What this does and doesn't settle for §5's ordering-inversion.** The inversion (their
MT-Bench best / our MT-Bench worst; their GSM8K worst / our GSM8K/MATH near the top) is real and
now rests on a same-quantity comparison, which makes it slightly more meaningful than "probably
apples to oranges" — but the confound list is still large enough (chain vs. tree structure, D=3
depth cap vs. our k=4–8, TinyLlama/Llama-2-GPTQ vs. Qwen2.5/INT8, "chat"/"reasoning"/"math"/"code"
task buckets built from different underlying prompt sets in each paper) that **ordering agreement
or disagreement across these two studies is not attributable to workload difficulty alone**, and
should not be reported as a refutation of either paper. This closes the "what is their number"
question; it does not license a stronger claim about whose ordering is "right."

### What was searched and what was not found there

`[FACT]` `external/SpecKV/` (the pinned upstream archive, commit 9207e38) was searched for the four
values and for any Acceptance-Dynamics data: `find`/`grep` over `results/*.csv`, `notebooks/*.ipynb`
and `figures/*.png` for `1.065`, `0.914`, `0.956`, `0.975`, `"expected accepted length"`, and
`"Acceptance Dynamics"`. **No match beyond coincidental single-value hits inside SpecKV's own
`phase2_step_results.csv`/`phase2_experiment_results.csv` columns** (e.g. an unrelated per-step
`acceptance_rate` of 0.914 in a math row) — the archive contains only SpecKV's own artifacts and
never mentions Acceptance Dynamics, which is expected: V2 already recorded that Acceptance Dynamics
has no public code/data release, only the paper itself. The source of the four numbers is therefore
**the paper's body text (Table II / Table IV / Eq. 3), fetched from `arxiv.org/html/2604.14682`**,
not anything in this repo's `external/` archive.

**Evidence paths:**
- `plan/06-experimental-design.md` §6 (the citing text, "the only domain that already clears the
  threshold")
- `plan/03-project-definition.md:36` (same figures, attributed to Acceptance Dynamics directly)
- `plan/02-verification-log.md` V2 (existing, weaker confirmation — this entry supersedes its E[L]
  row's evidence)
- `docs/audits/workloads-nfr3-2026-08-28.md` §5 (the open question this closes)
- `external/SpecKV/results/*.csv`, `external/SpecKV/notebooks/*.ipynb` (searched, confirmed
  irrelevant to Acceptance Dynamics)
- `arxiv.org/abs/2604.14682` and `arxiv.org/html/2604.14682` (Section V-B, Eq. 3; Table II; Section
  III-E; Table IV) — external source, fetched live 28 Aug 2026

## Not re-verified (carried over on prior checking)

Leviathan et al. ICML 2023 · Chen et al. · Stern et al. · EAGLE-1/2/3 · Medusa · SpecInfer · Lookahead · AdaEDL · DISCO · PEARL · OPT-Tree · GammaTune · PACER · OmniDraft · BanditSpec · AdaSpec · Cohere DSD · DSpark · the three context papers. These were checked in August 2026 and are not load-bearing for the direction decision.
