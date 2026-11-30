# Results log - the dated running record

`[OURS]` This is the archive of how each result was reached, moved out of `HANDOFF.md` on
9 September 2026 when the stack of update banners had grown to 546 lines - 39% of a file
whose job is to say what is true *now*. Nothing here was edited on the way across.

**Where to look instead.** Current state and what is blocked:
[`../HANDOFF.md`](../HANDOFF.md). One finished result per file:
[`audits/README.md`](audits/README.md). The numbered trap ledger:
[`../plan/00-INDEX.md`](../plan/00-INDEX.md). This file is the narrative, and it is the
**least** authoritative of the four - where it disagrees with an audit, the audit wins.

`[FACT]` Sections 1 and 2 below were `HANDOFF.md` section 1 ("Where the project actually
stands") and section 2 ("Results obtained"). External references to *HANDOFF s1* and
*HANDOFF s2* - notably in
[`audits/number-traceability-2026-08-28.md`](audits/number-traceability-2026-08-28.md) -
resolve here. Sections 3 onward stayed in `HANDOFF.md` under their original numbers.

---

> **30 Nov 2026 - CPU SPEED-UPS AND AN OPTIONAL RUST EXTENSION; NO ENGINE CLAIM.**
> `[FACT]` Policy search: **633 s -> 77 s** (10 splits + holdout), summary JSON
> byte-identical to `tier_l_results/policy_search/laptop_search.json`. Prompt lookup per
> step: old `lookup` 59 us at 256 tokens to **9.6 ms at 32k**; Python `NgramIndex` ~1.8 us;
> Rust `NgramIndex` ~0.6 us, flat at every length. CPU-only timings, no GPU job running.
> `[OURS]` The gains came from algorithms (an incremental index, caching), not from the
> language; Rust adds ~3x on top for lookup only. The engine is GPU-bound and unchanged by
> default. Details: [`../tier_l_results/native/RESULT.md`](../tier_l_results/native/RESULT.md),
> decision: [`adr/0007-python-is-the-reference-rust-is-an-optional-speed-up.md`](adr/0007-python-is-the-reference-rust-is-an-optional-speed-up.md).

> **Last updated: 9 Sep 2026 (oracle-k) - G3 PASSES, AND THE CONTROLLER'S CEILING IS
> FIVE TIMES WHAT ANY LEGAL POLICY REACHED.**
> `[FACT]` The per-step **oracle-k gap over best-fixed-k is +18.48%** [+16.87, +20.13] on
> the four-workload corpus and **+20.42%** [+18.88, +21.85] on GSM8K, at c = 0.20 - so the
> M7 controller is not dead on arrival. `scripts/oracle_k.py` replays each collected k = 4
> step at every candidate kp; truncation within a step is EXACT (the accept decision at
> position j never depends on k), while across steps it is not, so this is a **within-step
> replay, not a simulation**.
>
> `[FACT]` **A legal draft-side early-stop rule reaches +4.03% held out at c = 0.20** on
> GSM8K, **+2.67%** on four workloads - about **one fifth of the ceiling**. `[FACT]` The
> obvious signal, the previous step's acceptance count, correlates **+0.15 to +0.19** and
> captures **approximately zero**; used naively as `k = n_previous` it LOSES 5-12% to the
> constant it replaces. `[OURS]` **Correlation is not a controller.**
>
> `[FACT]` **draft_confidence, draft_margin and draft_entropy are interchangeable** for
> this decision - 20% / 20% / 19% of the ceiling. `[OURS]` The signal RANKING several
> audits have chased has no consequence for the only choice the controller makes.
> `[FACT]` **The gain rises steeply with c**: roughly nothing at 0.10, a third of the
> ceiling at 0.30 - so how much adaptive k is worth is mostly a property of the PAIR.
>
> `[FACT]` **The gap is NOT monotonic in c** - it peaks near c = 0.40 and falls - because
> `best_fixed_k` itself drops 4 -> 3 -> 2 and a smaller fixed k already avoids much of the
> waste. `[OURS]` **The comparator moves.** Registered prediction P2 said monotone; the
> same geometric model that produced P1's point value already refuted it, and its author
> did not check. Trap #47.
>
> `[OURS]` **No interval exists on the +4.0%** - it is a mean over 200 half-splits, not a
> cluster bootstrap over prompts, and must not be quoted as though it were.
> [`docs/audits/oracle-k-gap-2026-09-09.md`](audits/oracle-k-gap-2026-09-09.md).
>

> **Last updated: 7 Sep 2026 (decode variance) - TRAP #44 NOW HAS A NUMBER, AND IT
> IS BIGGER THAN THE TEMPERATURE EFFECT THIS PROJECT MEASURED.**
> `[FACT]` **Eight decode seeds, the same 80 GSM8K prompts** (digest `55a1363cbf829750`),
> T = 0.7, k = 4, `tier_l` pair - seeds 0-1 already collected, seeds 2-7 new. Holding the
> prompt set FIXED makes every statistic a deterministic function of the decode draw, so
> the spread across seeds IS the decoding variance and nothing else.
> `scripts/decode_variance.py`, which refuses T = 0 corpora, differing prompt sets, a
> differing factor, repeated seeds, and fewer than four seeds - **every one of those
> makes the SD come out too SMALL**, the direction that flatters the project.
>
> `[FACT]` **SD_decode(alpha) = 0.0084** [0.0055, 0.0170]; alpha ran 0.7839 to 0.8101, a
> range of **0.0262**. `[OURS]` **A single-draw alpha carries +/- 0.016 of decode-only
> uncertainty**, so the project has been quoting to four decimals a number good to two.
> The two seeds known before this run differed by 0.0007 and happened to be the two
> **closest** of the eight - which is exactly why two points were not a measurement.
>
> `[FACT]` **Every prompt-bootstrap interval reported at T > 0 is too narrow: inflation
> `sqrt(1 + (SD_d/SE_p)^2)` is 1.17 to 1.61 across 17 quantities, median 1.39.**
> `[FACT]` **But nothing flips: 18 of 18 quantities keep their sign across all eight
> draws** - A5, both leakage ratios, six per-token rho, six aggregation contrasts, three
> side contrasts.
>
> `[FACT]` **A5 = +0.2135 [+0.1869, +0.2400]** as an eight-draw mean (SE 0.0135; the
> prompt component does NOT average down, since all eight share the 80 prompts). The
> published seed-0 figure was +0.2060 [+0.1808, +0.2307] - `[OURS]` **the point estimate
> itself was one draw**, and nothing in its output said so. **Quote the multi-draw mean.**
>
> `[FACT]` **The compression finding pays: 5.2 sigma -> 3.6 sigma**, [+0.0368, +0.0817]
> -> **[+0.0274, +0.0918]**, both arms carrying independent decode noise. Still a
> finding, still replicated at a second seed; the audit should say the smaller number.
> `[FACT]` Workload (0.083) is 9.9x the decode SD and untouched; temperature (+0.005) is
> **0.6x** it - already reported as indistinguishable, so it survives on the strength of
> having been stated cautiously the first time.
>
> `[FACT]` **Trap #45 is scoped, not extended**: normalising A5 by `sqrt(p(1-p))` across
> draws makes the spread **9% WORSE** and corr(alpha, A5) is **+0.007** where the
> mechanism needs it negative. `[OURS]` The trap is about a **population** base rate
> differing between cells; a decode draw changes the **realised** rate without changing
> the distribution behind it. **Normalise across cells, never across draws.**
>
> `[FACT]` **The noise is prompt-local and averages down** - half-set decode SD exceeds
> full-set by 1.27 to 1.60, mean 1.37, against sqrt(2) = 1.414. `[OURS]` So **doubling
> the prompts halves both variance components where doubling the seeds halves only one,
> at the same GPU cost**. The reflex to add another seed is the worse buy. Trap #46.
> [`docs/audits/decode-seed-variance-2026-09-07.md`](audits/decode-seed-variance-2026-09-07.md).
>

> **7 Sep 2026 (compression) - THE LAST CORE FACTOR IS MEASURED, AND IT
> EXPOSED A CONFOUND LARGER THAN ANY EFFECT THIS PROJECT HAS REPORTED.**
> `[FACT]` `corpora/gsm8k-n80-int8-d0` / `-d1` against the existing NF4 pair, same 80 GSM8K
> prompts (digest `55a1363cbf829750`), same T = 0.7, same k, both decode seeds. **Only the
> target's quantisation differs**, checked by `scripts/compare_corpora.py`, which refuses a
> comparison where more than one recorded factor moves.
>
> `[FACT]` **INT8 raises alpha: +0.0596 [+0.0368, +0.0817]** at decode 0, **+0.0510 [+0.0326,
> +0.0692]** at decode 1, P = 100% both (0.7891 -> 0.8486, 0.7884 -> 0.8393). `[OURS]` Predicted
> from theory and it held: acceptance is `min(1, p_target/p_draft)`, `min(1, .)` is **concave**,
> so noise in `p_target` lowers its expectation whatever its sign - and NF4 is the noisier arm.
> **Compression dwarfs temperature (+0.005) and rivals workload (0.083) as a speed factor.**
>
> `[FACT]` **Then every per-token correlation weakened by ~0.05 - draft AND target - refuting
> two predictions, including one written as a CONTROL that was supposed to mean the comparison
> was broken.** `[OURS]` It was not broken. A correlation with a **binary** outcome carries
> `sqrt(p(1-p))`; raising alpha makes acceptance more skewed and less variable, so every
> correlation with it must shrink no matter how good the signal is. `[FACT]` **That one-line
> factor, with nothing fitted, predicts all 12 observed correlations to within 0.013 and most
> within 0.006** - and predicts A5's own move to within 0.0036.
>
> `[OURS]` **So quantisation does not degrade acceptance signals. It moves the base rate and the
> correlations follow arithmetically.** A reader given only the correlation table would conclude
> the opposite. **Any comparison of signal predictiveness across cells with different alpha -
> pairs, temperatures, workloads, quantisations, PAPERS - is partly a comparison of base rates**,
> and here it accounted for essentially all of a 0.05 shift, larger than every side and
> aggregation effect this project has measured. Trap #45.
>
> `[FACT]` **A5 survives and is better understood: +0.1774 [+0.1551, +0.1997]** and **+0.1897
> [+0.1633, +0.2174]**, P = 100%. `[OURS]` Its apparent monotone growth across cells was
> substantially base rate: across three n = 80 cells spanning a workload change AND a
> quantisation change, raw A5 varies by **15.0%** of its mean and base-rate-normalised A5 by
> **4.7%**. **Read correctly this makes A5 stronger** - not a number drifting for unknown
> reasons, but one stable under changes of workload and compression.
> **Quote raw A5 with its alpha beside it, always.**
> [`docs/audits/compression-nf4-int8-2026-09-07.md`](audits/compression-nf4-int8-2026-09-07.md).
>

> **7 Sep 2026 (handover) - THE TIER C HEADLINE RUN IS BUILT AND WAITING FOR
> A KAGGLE SESSION. Everything checkable off-GPU has been checked.**
> `[FACT]` `python scripts/make_kaggle_bundle.py --session collect` emits a self-contained
> 128.5 KB cell (18 files). Paste it into ONE Kaggle cell on **T4 x2** and run.
>
> `[FACT]` **What it will do.** Qwen2.5-0.5B fp16 -> **Qwen2.5-7B INT8**, the **same 80 GSM8K
> prompts** as Tier L (digest `55a1363cbf829750`), T = 0.7, k = 4, 48 tokens, **both decode
> seeds from ONE model load**, then the full E5 grid and A5 in-session on the CPU, then a
> summary block of hashes to copy back.
>
> `[OURS]` **Four things it refuses to do, each costing seconds instead of a session.**
> (1) It **refuses to start** unless a card has 11 GB free - the 7B INT8 target measures
> 9.71 GB resident, 9.91 GB allocator peak, so an OOM twenty minutes into a download would
> otherwise look like a code fault. Verified: on Tier L's 4 GB card it exits 1 with that
> message. (2) It **refuses to proceed** unless the prompt digest equals the Tier L run's,
> which is what makes this a ONE-VARIABLE comparison rather than two runs that merely sound
> comparable. (3) It **analyses in-session**, because plan/04 section 4 says a corpus that is
> not analysed before an ephemeral session dies can cost a week - so the session yields an
> ANSWER even if the download later fails. (4) The two decode-seed corpora **cannot be
> merged**: `merge_corpora.py` rejects the overlapping prompts, checked live.
>
> `[FACT]` **Feasibility is measured, not hoped.** From
> [`headline-int8-c-2026-08-28.md`](audits/headline-int8-c-2026-08-28.md): draft
> 32.5 ms/token, target 161.4 ms/token on a T4. One k=4 step is therefore ~291 ms, and
> 80 prompts x 48 tokens is ~1040 steps ~ **5 minutes of compute per decode seed**. The 7B
> download and quantisation dominate. `[OURS]` That is also why both seeds share one load
> rather than running one per card: on Kaggle two concurrent 7B loads put two ~15 GB fp16
> staging copies through host RAM at once, and the compute saved is five minutes.
>
> `[FACT]` **Trap #23 is guarded now, not remembered.** `tests/test_kaggle_bundle.py` unpacks
> the real cell into an empty directory and **imports every script the session runs** - the
> only check that catches a file which was never listed, since the build stamp only catches a
> stale one. It also pins the session's prompt digest and its VRAM floor against the measured
> INT8 footprint.
>

> **7 Sep 2026 (final) - THE INTERVALS ARE HONEST. THE DECODING DRAW IS NOT.**
> `[FACT]` The open worry from trap #42 is settled, and settled against my own hypothesis.
> The paired cluster bootstrap is **calibrated**: under a synthetic null with the corpus's
> measured structure it excludes zero **6.4%** of the time at n = 80 (nominal 5%, SE 1.4%),
> and subsampling the real corpus gives **95-99%** coverage. Test A independently says a
> 20-prompt interval should be ~0.073 wide; the real one was 0.071. **A5's interval stands as
> published, and so does every other n = 80 number in the repo.** Three of four predictions
> refuted. [`docs/audits/interval-coverage-2026-09-07.md`](audits/interval-coverage-2026-09-07.md).
>
> `[FACT]` **What it actually was: the DECODING DRAW.** The 20-prompt cell was re-collected on
> **exactly the same 20 prompts** with only the sampling randomness changed. The step-mean
> effect went from **+0.0830 [+0.0275, +0.1428], P = 100%** to **-0.0091 [-0.0737, +0.0524],
> P = 39.5%** - a full reversal of the verdict - and the re-decode matches the 80-prompt
> answer to **three decimal places** (-0.0091 vs -0.0092). `[FACT]` **The original 95%
> interval does not contain the re-decode's estimate.** `[OURS]` So the effect was never a
> property of that prompt set. At T > 0 each trace is a SAMPLE: the cluster bootstrap asks
> "what if I had drawn other prompts?" and never "what if these prompts had decoded
> differently?"
>
> `[FACT]` **Priced at n = 80** (`gsm8k-n80-t07` vs `gsm8k-n80-decode1`, same digest
> `55a1363cbf829750`, alpha 0.7891 vs 0.7884): **every sign and every significance verdict is
> unchanged**, while point estimates move **+0.012 to +0.021**, in the same direction in all
> six cells - about one interval half-width. `[FACT]` **Aggregation survives both decodes**,
> 6/6 clear of zero, so it now holds across two prompt sets AND two decoding draws.
>
> `[OURS]` **Rules this buys.** (1) At T > 0 a single-decode result at n = 20 is not a result -
> not because the interval is wrong, it is right, but because it answers a narrower question.
> (2) n = 80 is adequate for sign and significance; **quote point estimates to two decimals,
> not four**. (3) Anything to be published should be confirmed on a second `--decode-seed`,
> which now exists because `--seed` drove prompt selection and decoding together and so could
> never ask this. (4) `[FACT]` **This applies only to T > 0 cells** - at T = 0 the decode
> component is exactly zero by construction, so the greedy corpora are untouched.
>

> **7 Sep 2026 (last) - 80 GSM8K PROMPTS AT T = 0.7. THE SIDE EFFECT IS NOT
> THERE, AND HOW IT DISAPPEARED MATTERS MORE THAN THAT IT DID.**
> `[FACT]` `corpora/gsm8k-n80-t07`, sha `e439687f01da1ecc`, 1235 records, 80 prompts, digest
> `55a1363cbf829750`, **alpha = 0.7891**, 566.8 s, the first corpus carrying
> `rng_scheme: per-prompt-blake2b`. **77 of its 80 prompts are new** - 3 shared with the
> 20-prompt cell, 0 with the pilot. Five predictions saved before collection; three refuted.
>
> `[FACT]` **P1 REFUTED. Step-mean side effect by sample size: +0.148 (n=8) -> +0.083 (n=20)
> -> -0.012 (n=80).** It did not fail to reach significance - it went to zero and crossed it.
> `[OURS]` And the n = 20 cell was not marginal: all three of its intervals were CLEAR OF
> ZERO, on a pre-registered subgroup, near-independently replicated. **It was as convincing
> as this project knows how to make a result, and it was not real.**
>
> `[OURS]` **THIS IS THE THIRD TIME, so the pattern is now the finding.** Trap #38 (a feature
> window that encoded the label, 6/6 clear of zero), trap #41 (a pilot effect that survived
> only on its own workload), and now this. **At 8 and 20 clusters this design produces +0.10
> to +0.15 Spearman effects that are not there** - with every interval computed, clustered
> and paired correctly. `[OURS]` The operational rule that follows is measured, not assumed:
> **nothing below ~80 prompts gets reported as a result in this project, only as a pilot.**
> Trap #42.
>
> `[FACT]` **What DID replicate: aggregation.** Mean beats extremal 6/6, every interval clear
> of zero, +0.038 to +0.090 - agreeing with the four-workload corpus (+0.036 to +0.093) to
> within 0.005 on five of six cells, across two near-independent 80-cluster samples. `[OURS]`
> **It is the only one of plan/06's post-hoc factors measured twice at adequate n with the
> same answer.** Entropy SIDE is inert and should stop costing a core factor.
>
> `[FACT]` **A5 = +0.2060 [+0.1808, +0.2307], P = 100%** - fourth measurement (+0.1262,
> +0.1726, +0.1893, +0.2060), monotone, never near zero. **It is the project's result.**
>
> `[OURS]` **One open worry, recorded as a caution and NOT as a finding.** Per-token side here
> favours the DRAFT, 6/6 excluding zero (-0.046 to -0.065) - but the 20-prompt GSM8K cell gave
> +0.0235 [-0.0122, +0.0591] and the two intervals **do not overlap**. Either n = 20 was
> unlucky again, or **the per-token cluster-bootstrap intervals are too narrow throughout this
> project**, since 3456 observations from 80 prompts carry less information than the width
> suggests. A5 survives either way on effect size (+0.21 against a 0.05 discrepancy), but the
> question is open and should be tested directly rather than argued.
> [`docs/audits/gsm8k-n80-2026-09-07.md`](audits/gsm8k-n80-2026-09-07.md).
>

> **7 Sep 2026 (later still) - n = 80 ACROSS FOUR WORKLOADS AT T = 0.7. The
> pilot's two "inert" factors came apart, and not the way either of us predicted.**
> `[FACT]` `corpora/n80-t07`, sha `0326d33bafffea0e`, 1172 records, 80 prompts (20 each from
> GSM8K, MATH, MT-Bench, HumanEval), prompt digest `715e7ee5b7cd84d5`, **alpha = 0.8091**,
> 436 s. Five predictions were written and saved BEFORE collection.
>
> `[FACT]` **P1 REFUTED AS STATED - and refuted for the reason section 1 named in advance.**
> Pooled over four workloads the step-level target-side advantage is **+0.0175 [-0.0034,
> +0.0402]**, against the pilot's +0.148. `[FACT]` But **on GSM8K alone all three step-mean
> intervals are clear of zero** (+0.0634, +0.0830, +0.0936; P = 99.5-100%), while MATH,
> MT-Bench and HumanEval show nothing and two of them point the other way. `[FACT]` The
> pilot's 8 GSM8K prompts and this run's 20 share only **2**, so that is a replication on 18
> new prompts, not a re-reading. `[OURS]` **Entropy side is a WORKLOAD effect. Any experiment
> that pools workloads will report it as inert** - which is what the pilot's successor did.
>
> `[FACT]` **The reversal nobody predicted: AGGREGATION separates, 6 of 6, every interval
> clear of zero, P = 100%** - mean beats extremal by +0.036 to +0.093. `[OURS]` That sentence
> is word for word trap #38's artefact, so it was CHECKED before it was believed: step
> features aggregate over all k, the ten window-rule tests pass, and every value sits inside
> the *corrected* pilot's intervals. The effect did not appear - the intervals shrank around
> it. **plan/06's two free post-hoc factors are no longer one result.**
>
> `[FACT]` **Workload moves alpha by 0.0826** (MATH 0.8437 > HumanEval 0.8172 > GSM8K 0.8154 >
> MT-Bench 0.7611) where the entire T = 0 -> 0.7 move was +0.005. `[OURS]` The predicted
> ordering was INVERTED and the prediction had a citation behind it: plan/06 records `[LIT]`
> E[L] = 1.065 for MT-Bench, the only domain clearing the threshold, and MT-Bench accepts
> LEAST here. **Workload is worth GPU time and temperature is not** - the opposite of how the
> two were ranked entering this session.
>
> `[FACT]` **A5 = +0.1893 [+0.1649, +0.2148], P = 100%** - third measurement, narrowest yet,
> never near zero. [`docs/audits/n80-four-workloads-2026-09-07.md`](audits/n80-four-workloads-2026-09-07.md).
>
> `[FACT]` **Tier C now uses both T4s where doing so is honest, and refuses to where it is
> not.** `collect_traces.py --device/--shard` plus `scripts/merge_corpora.py`: trace
> collection is not a timing measurement, so it may be split across the two cards. The
> `kaggle_m2_session.py` TIMING steps stay strictly sequential (trap #9) - the second card is
> a labelled control there, never a speedup. Sharding is only correct because randomness is
> now derived PER PROMPT (`prompt_rng`, blake2b); the old single-stream design made prompt i
> depend on how many steps prompts 0..i-1 took, so no shard could reproduce it. `[FACT]`
> **Verified rather than argued**: 4 GSM8K prompts at T = 0.7 collected whole, then as two
> shards and merged, agree in **every column except `run_id`** - same sampled tokens, same
> probabilities, same accept vectors, alpha 0.8421 both ways. `[OURS]` Two cards will NOT
> halve the wall clock (the same 2-vCPU host bound), and that number is unmeasured, so it
> is not promised anywhere.
>

> **7 Sep 2026 (later) — THE T = 0.7 CELL IS COLLECTED, and three of the five
> predictions registered before the run were REFUTED.**
> `[FACT]` Two cells, `corpora/cell-t00` and `corpora/cell-t07`, carrying the **same prompt digest
> `058d05aa7db563aa`** — same 8 GSM8K prompts, same seed, same k, same budget. Temperature is the
> only variable and a hash proves it. The greedy cell **reproduced exactly**: α = 0.8145, 117
> records, identical step counts per prompt, so the temperature work left the T = 0 path untouched.
>
> `[FACT]` **P1 REFUTED — α does not fall with temperature.** 0.8145 -> **0.8198**, paired over
> prompts **[-0.0551, +0.0648]**, P(rise) = 58%. I predicted 0.60–0.78. `[OURS]` The error is
> instructive: I priced the loss against a PERFECT draft, where greedy gives α = 1. This pair is
> mismatched, so greedy α is already 0.81 — and raising the temperature SOFTENS the test, since a
> non-modal token the target also likes is now accepted with probability min(1, p/q). The two
> effects cancel. **Speculation's speed is unchanged by temperature here.**
>
> `[FACT]` **The finding nobody predicted: all NINE draft-side correlations weakened** (-0.044 to
> -0.169, worst at extremal aggregation) while **three of nine target-side cells strengthened**.
> `[OURS]` **Temperature is neutral for acceptance and not neutral for the controller.** The signals
> a controller may legally use lose power at temperature; the ones it may not use hold theirs — and
> sampling is what real deployments do.
>
> `[FACT]` **P4 REFUTED with the direction inverted, and this is the number A5 exists to produce:**
> the leakage gap **grew** from +0.1262 to **+0.1726 [+0.1064, +0.2352], P = 100%** — because the
> leakage reference barely moved (0.6439 -> 0.6419) while the best draft-time signal fell 0.049.
> `[FACT]` T = 0.7 is the cell entitled to report it: at T = 0 the *sampling* ratio scores Spearman
> **exactly +1.0000** against acceptance, being one-hot over one-hot — the degeneracy is now printed
> by the analysis rather than left to be rediscovered. **P3 also refuted**: raw and sampling ratios
> are interchangeable at T = 0.7 (+0.6419 vs +0.6435).
>
> `[OURS]` **P5 partially held, and it is the sharpest follow-up the project has.** Per-token side
> effects stay at zero at both temperatures. But at T = 0.7 **all six step-level side effects turn
> positive** (+0.082 to +0.148, favouring the target), a pattern absent at T = 0; the largest has a
> CI of [-0.0057, +0.2532], which includes zero **by a hair**. So the pilot's "entropy side is
> inert" now has a boundary on it: **inert at greedy, possibly not at temperature, step-level
> only.** Eight prompts cannot settle it and the question is now precise enough to be settled.
> [`docs/audits/temperature-cell-2026-09-07.md`](audits/temperature-cell-2026-09-07.md).
>
> `[FACT]` **Trap #39** was found on the way in: `--temperature` was wired into the provenance dict
> and never into `generate()`.
>

> **7 Sep 2026 — M4's SCHEMA COULD NOT ANSWER THE DESIGN. Caught before the corpus
> was collected, which is the only time it is cheap.**
> `[FACT]` plan/06 section 7 buys the whole 24-cell audit with one claim: *"if every trace logs BOTH
> draft and target entropy at per-token granularity, then entropy side and aggregation are computed
> offline from a single corpus — no extra GPU runs."* The engine took the target's **argmax** over
> its verification rows and discarded the distribution, and `specaudit/corpus.py` had **no column**
> for it. So the design's two free factors would have cost a **re-run of every cell**, and the bill
> would have arrived at analysis time. `draft_margin` — one of the seven signals section 7 evaluates
> in every cell — and `prompt_id` — without which no cluster bootstrap over prompts is possible at
> all — were missing for the same reason: nobody had walked from an analysis back to the schema.
>
> `[OURS]` plan/12 section 3 already named this exact shape as the project's top risk (*"collecting
> the corpus once, wrong"*). **The risk was written down; the schema that would realise it was never
> checked against the design that depends on it.** Writing a risk down is not a control.
> [`docs/audits/corpus-schema-gap-2026-09-07.md`](audits/corpus-schema-gap-2026-09-07.md).
>
> `[FACT]` Fixed and pinned: `token_signals()` computes entropy, confidence and top-2 margin once
> and **both sides call it**, so "entropy side" is one quantity computed twice rather than two
> similarly named ones; `speculate_step(trace=True)` (off by default, because A6 needs an "off");
> `corpus.trace_record` **refuses** an untraced step; `scripts/collect_traces.py` is the M4 path,
> piloted end to end on Tier L — 15 records, α = 1.0000 on the self-pair, written, hashed and read
> back in the same process.
>
> `[FACT]` **The first E5 grid then ran on the CPU, from that one corpus** — both entropy sides x
> three aggregations x three signals with cluster-bootstrap intervals, no GPU. Real pair
> (Qwen2.5-0.5B fp16 -> 1.5B NF4), 8 GSM8K prompts, 117 records, **α = 0.8145**.
>
> `[OURS]` **Read section 1 of that audit before anything else in it.** Its first version reported
> *"mean aggregation beats extremal, 6 of 6, every bootstrap interval clear of zero, P = 100.0%"* —
> and **that was an artefact of my own feature definition.** Step-level features were aggregated
> over the EVALUATED PREFIX, whose length is `min(n_accepted + 1, k)`, so the feature encoded the
> label through its own sample size. `[FACT]` Corrected — step features over all k, per-token
> observations still stopping at the first rejection — **every interval now includes zero** and
> P(mean stronger) runs 36% to 95%, with two of three draft-side estimates favouring EXTREMAL.
> `[OURS]` A paired cluster bootstrap over prompts, applied impeccably, to a quantity that should
> never have been computed: trap #34's shape moved from a logit index to a feature window. **Rigour
> downstream of a bad feature definition reaches a confident wrong answer faster, not slower.**
>
> `[FACT]` **What the corrected grid says: nothing in it separates.** Side 0.003–0.054, every
> aggregation interval spanning zero, signal spread 0.004–0.037 — all against intervals 0.12–0.26
> wide, so every effect is 4x to 40x smaller than the interval it must clear. `[OURS]` That is one
> result, not three, and it is uncomfortable: plan/06 spends two of four core factors on side and
> aggregation **because they are free**, and free is not the same as informative. The useful
> direction — if side and aggregation do not move the correlation, then **the two leading candidate
> explanations for the literature's opposite signs are both eliminated**, leaving pair, compression,
> temperature and workload, all of which cost GPU time. A more expensive project than the design
> assumed, and better known in September than in February. `[FACT]` The one thing that DOES separate
> is the leakage reference: +0.6439 [+0.6032, +0.6790] against the best draft-time signal's +0.5178
> [+0.4600, +0.5853], non-overlapping.
> [`docs/audits/e5-pilot-grid-2026-09-07.md`](audits/e5-pilot-grid-2026-09-07.md).
>
> `[OURS]` **Two ordering constraints fell out, both new and both invisible before:**
> **(1) The leakage boundary is at the SIDE, not at a column — and A5 must be read from a T > 0
> cell.** `[FACT]` `p_target_over_draft x draft_confidence == target_confidence` reconstructs the
> accept vector on **342 of 345** evaluated positions of the pilot (**99.13%**). All three columns
> are logged. `[OURS]` CONTEXT.md's "canonical hazard" framing — exclude `p_target/p_draft` — is
> **too narrow**: a controller needs any two target-side columns and one multiplication. At greedy
> this is not a statistical leak but a deterministic identity, so a target side is disqualified by
> construction. Now a control, not a rule: `corpus.controller_features()` refuses, and
> `tests/test_leakage.py` pins the measured combination. `[FACT]` The honest A5 number from this
> cell: the leakage reference reaches Spearman **+0.6439** per token against the best draft-time
> signal's **+0.5178** — a gap of **+0.126** — but T=0 is the greedy extreme and A5's headline
> belongs to the T=0.7 cell.
> **(2) `margin` must be reported with its instability.** `[FACT]` Under a cache-only change with
> tokens held identical, it is the **only** signal that moves by more than 10% of its own value —
> on **2.3%** of positions, where its median value is **0.0122** against **0.600** overall, 49×
> smaller. Its ABSOLUTE drift (p95 0.0060) matches every other signal; the denominator collapses at
> near-ties. `[OURS]` 2.3% independently echoes ADR-0005's ~3% near-tie rate, from a different
> instrument. **Compare signals on an absolute scale; a relative tolerance fails exactly where
> argmax is a coin flip.**
> [`docs/audits/signal-stability-2026-09-07.md`](audits/signal-stability-2026-09-07.md).

> **28 Aug 2026 — C5 IS RESTATED. Neither published estimator for `c` fits both pairs.**
> `[FACT]` Version 17's batch sweep on the headline pair: `c` = **0.200** at batch 1, falling to
> **0.105** at batch 16, against a layer ratio of **0.857** and a parameter ratio of **0.065**.
> **C5's depth claim does not reproduce — it is contradicted, not merely unsupported.** And the
> literature is not vindicated either: 0.200 against 0.065 is **3.08× wrong**.
>
> `[OURS]` The restatement that fits both pairs: each model is bound by whichever is larger,
> **per-layer dispatch** (flat in batch, set by depth) or **weight bandwidth** — and a single ratio
> predicts `c` only when **both models are under the same bound**. SpecKV's 1B→3B NF4 pair has both
> dispatch-bound, so `c` = the layer ratio to 1%. The headline pair has a **dispatch-bound draft**
> (step time grew **1.07×** while batch grew **16×**) and a **bandwidth-bound target** (160 ms at
> batch 1), so neither ratio applies. **Not "the literature uses the wrong ratio" but "there is no
> single ratio"** — and batch 1 with a small draft is the configuration speculative decoding exists
> for. `[FACT]` Consistent across both pairs: the parameter estimator **understates `c`** (1.5×,
> 3.1×) and so **overstates the speedup**.
>
> `[OURS]` Two things this costs. *"`c` tracks depth at batch 1"* is **withdrawn** as a general
> claim. And the regime model was built after seeing both pairs — it makes an untested falsifiable
> prediction (a dispatch-bound target with a bandwidth-bound draft should put `c` **above** the
> layer ratio). It accommodates the data; it is not validated against it.
> [`docs/audits/c5-two-pairs-2026-08-28.md`](audits/c5-two-pairs-2026-08-28.md).
>
> `[FACT]` **Step 7 (the acceptance pair) did not run.** `gptqmodel` 2.3.0's Marlin CUDA extension
> fails to compile against Kaggle's torch 2.10.0+cu128 on sm_75 — 65 nvcc errors — **after** the
> session's own probe had printed `gptq OK 2.3.0`. `[OURS]` Trap #18/#26 a third time: the module
> imports; the kernel is compiled **lazily on first model load**, so importing proves nothing.
> Sharpened rule: **a dependency check must exercise the code path, not merely the import.**
>
> **28 Aug 2026 — G1's 48-TOKEN FAILURE IS RESOLVED. The engine was correct.**
> `[FACT]` It was never an equivalence failure. Qwen2.5-0.5B declares its stop tokens **twice and
> differently** — `tokenizer.eos_token_id` = **151645**, `generation_config.eos_token_id` =
> **[151645, 151643]** — and emits **151643** at position 31. `transformers.generate` stopped at
> **32** tokens; our `generate`, handed the tokenizer's single id, ran on to **48**. `compare()`
> then found no disagreement, fell back to `idx = min(len(a), len(b))`, and measured the target's
> top-2 gap **at a position where nothing had diverged** — reporting a real, confident **1.13** as
> proof of a defect.
>
> `[FACT]` A four-path probe (`scripts/g1_horizon_probe.py`) settled it in three minutes of GPU
> time: cached speculative, **uncached** speculative, HF `generate` and **full recompute every
> token** all emit the **same tokens**. `[OURS]` So the GEMV-vs-GEMM story is not unproven, it is
> **refuted** — the contrast that holds chunk size as the only variable comes back identical. And
> **A vs D is a stronger claim than G1 has ever made**: our engine matches full-recompute greedy
> decoding, which shares no cache, no window and no library loop with it.
>
> `[FACT]` **G1 PASSES at 48 tokens: 100% exact, 8/8.** Mutation harness still **4/4 as
> predicted**. Suite **66 tests, 0 failures**. `[OURS]` The caveat "G1 must not be quoted as
> passing without its token horizon" is **lifted**, and "equivalence holds to a horizon" must not
> be used — it was a hypothesis and it was wrong.
> [`docs/audits/g1-token-horizon-2026-08-28.md`](audits/g1-token-horizon-2026-08-28.md).
>
> **28 Aug 2026 — `b(k)`: ask for the SLOPE, not the ratio.** `[FACT]` Tripling the verified tokens
> (k=2 → k=8) costs **+2.2% to +3.1% in fp16** on every stored measurement, and **+18.7% at INT8**
> — the same pair, device and contexts, differing only in quantisation. `[OURS]` So **the
> literature's `+1` is essentially exact in fp16 and wrong by ~19% at INT8**, which is why NFR-3's
> arithmetic needs measured `b(k)` on the headline pair. A slope needs no baseline, so it is immune
> to the contamination that makes `b` ambiguous; the residual `b < 1` of 3-5% lives in
> **`t_target_1`**, not in `t_verify`.
> [`docs/audits/verify-cost-probe-2026-08-28.md`](audits/verify-cost-probe-2026-08-28.md).
>
> **28 Aug 2026 — the literature's E[L] IS our E[L].** `[LIT]` Acceptance Dynamics' 1.065 / 0.975 /
> 0.956 / 0.914 are mean accepted tokens per target call, by the standard cumulative-product
> formula — not a normalised figure. `[FACT]` The magnitude gap is architectural: a tree capped at
> **depth 3** with per-node acceptance **0.51-0.59**, against our linear chain to k=4 at α ≈ 0.81.
> `[OURS]` So the earlier guess was right that the columns are incomparable and **wrong about
> why**. [`plan/02`](../plan/02-verification-log.md) V7.
>
> **28 Aug 2026 — ROLEPLAY IS NOT A NET LOSS, and an ORACLE BOUND on adaptive k.**
> `[FACT]` Version 16 ran **all 80** MT-Bench prompts (the whole benchmark, 10 per category),
> grouped by category, each judged at **its own** best-fixed-k. **Roleplay = 1.162** at k=2,
> 95% CI **[1.027, 1.294]**, **P(IF > 1.0) = 99.3%** — the whole interval above parity. `[OURS]`
> **The "speculation may be actively harmful on roleplay" lead is dead, killed by this project's
> own data.** What replaces it is sharper: **roleplay fails NFR-3 absolutely**, P(IF > 1.5) =
> **0.0%**. At k=6 it *is* below parity (0.88) — so the k is part of the claim.
>
> `[FACT]` **MT-Bench pooled over 80 prompts: 1.458**, CI [1.378, 1.546], P(IF>1.5) = 16.8% —
> **still fails on four times the sample**, with the interval halved. **Only 2 of 8 categories
> clear the gate** (math 2.254, extraction 1.646); **all 8 clear parity.** α = 0.733.
>
> `[FACT]` **THE BIGGER RESULT — a ceiling on adaptive k.** Each category's best k differs (2, 3,
> 3, 3, 3, 4, 4, 6) inside one benchmark. An **oracle** giving each category its own best k
> reaches **1.490** against **1.458** for the best fixed k: **+2.2%**. `[OURS]` That is a generous
> upper bound — the oracle chooses post hoc, on the same data, knowing each prompt's category —
> so **no category-level adaptive-k policy can do better than ~2% here.** It agrees with **E0.1**
> (10.3% between-cell / 89.7% within-cell variance: a category-level policy can only exploit the
> between-cell part) and with **E0.2** (SpecKV's controller measured at −2.6% to +1.4%). Three
> independent routes to one conclusion. **It does NOT bound per-step adaptivity** — E0.1's 89.7%
> within-cell variance is exactly the headroom it leaves open, and that is H1a / C1's territory.
>
> `[FACT]` **Six predictions were pre-registered before the run returned; five held.** P4b —
> that lower-IF categories peak at lower k — is **wrong** in the middle of the range.
> `[OURS]` Best-k is set by the *shape* of the acceptance distribution, not its mean, so
> **best-k cannot be inferred from a workload's speedup**. Arrived at by being wrong.
> [`docs/audits/mt-bench-by-category-2026-08-28.md`](audits/mt-bench-by-category-2026-08-28.md).
>
> **28 Aug 2026 — NFR-3 now names its CORPUS and its PROMPT FORMAT.** `[FACT]` *"plan/06 §6's
> four workloads at equal weight, prompts fed raw (no chat template)"*; **the threshold is
> untouched**. `[OURS]` Both clauses were fixed after the numbers were known, so both were chosen
> **against** the project's interest — all four (1.697) over primaries-only (1.771), raw (1.697)
> over templated (1.774). It passes under all four combinations, which is why choosing the
> conservative reading was safe and choosing the flattering one would not have been.
> [`plan/05`](../plan/05-requirements.md) §2.1.
>
> **28 Aug 2026 — MT-Bench's failure is REAL: the chat template does not explain it.**
> `[FACT]` Paired, same session, same 96 prompts: templating moves MT-Bench **1.398 → 1.509** —
> onto the gate, not over it — with 95% CI **[−0.024, +0.266]** spanning zero and P(IF > 1.5) still
> only **56%**. `[OURS]` So the NFR-3 failure on the chat control stands **without a formatting
> caveat**. The by-product is bigger than the answer: the template significantly **helps** MATH
> (+0.244) and GSM8K (+0.190) and significantly **hurts** HumanEval (−0.236), so the pooled delta
> washes out (+0.077). **Prompt format moderates IF by up to ±0.24 — comparable to NFR-3's whole
> margin — with no single best value.**
> [`docs/audits/chat-template-2026-08-28.md`](audits/chat-template-2026-08-28.md).
>
> **28 Aug 2026 — NFR-3 is MET on the SPECIFIED corpus, decisively; MT-Bench fails.**
> `[FACT]` On plan/06's four workloads (GSM8K, MATH, MT-Bench, HumanEval; 24 prompts each),
> **IF = 1.697** at best-fixed-k = 4, two-sided 95% CI **[1.612, 1.784]** — the *whole* interval
> clears the gate, so the earlier marginality is resolved. Primaries alone: **1.771**.
> **MT-Bench fails: 1.398, P(IF>1.5) = 13.5%.** `[OURS]` And a prediction this document made — that
> the real corpus would *lower* the figure — was **wrong**; §3 of the audit says why.
> [`docs/audits/workloads-nfr3-2026-08-28.md`](audits/workloads-nfr3-2026-08-28.md).
>
> **28 Aug 2026 — NFR-3 first settled on a pilot corpus: MET, marginally, and it fails on chat.**
> `[FACT]` α on the headline pair is **0.80**; at best-fixed-k = 4, **IF = 1.643**, one-sided 95%
> lower bound **1.517**, P(IF > 1.5) = **97%**. `[OURS]` Three clauses travel with that and none
> is optional: the **two-sided** interval [1.494, 1.794] still contains the gate; the peak is
> narrow (k=2 and k=6 sit *on* 1.5); and it is **failed on chat (1.28) and cleared on code
> (2.03)**, so the pooled verdict is a function of a prompt mix this project chose. NFR-3 names a
> pair and a threshold but **no workload**, and on this evidence the workload decides it.
> [`docs/audits/alpha-and-nfr3-2026-08-28.md`](audits/alpha-and-nfr3-2026-08-28.md).
>
> **28 Aug 2026 — the headline INT8 `c` is MEASURED at 0.201, and NFR-3 reopens.**
> The number that NFR-3's "unreachable" verdict rested on (`c = 0.619`) was measured on a sharded
> model and is withdrawn; on the real one the 1.5× gate clears at **α ≥ 0.743**, so NFR-3 goes back
> to **UNRESOLVED** — and α was measured hours later, settling it (see the entry above). `b(k)` is
> **1.20–1.44** here — above 1, the opposite of the standing anomaly — and C5's depth claim does
> **not** reproduce on this pair. [`docs/audits/headline-int8-c-2026-08-28.md`](audits/headline-int8-c-2026-08-28.md).
>
> **28 Aug 2026 — depth CONFIRMED, co-residency RULED OUT.** On the SpecKV pair `c` falls
> **0.565 → 0.385** across batch 1→16, landing exactly on the parameter ratio: the literature's
> estimator is right at large batch and wrong at batch 1, **and speculative decoding is a batch-1
> technique.** The headline pair's `c` is **WITHDRAWN** — it was measured on a model silently
> sharded across two GPUs (trap #17). Splitting the pair across both cards changes `c` by
> **0.1%** — a second GPU buys nothing here (§5.2). See [`plan/14`](../plan/14-m2-cost-ratio.md).
>
> **27 Aug 2026 — `c` IS MEASURED.** On a T4: **0.584** (SpecKV pair) against an estimate of
> 0.33–0.39. E0.2 strengthens to a measured **−7.7%**. The headline figure from this day has since
> been withdrawn. Full write-up: [`plan/14-m2-cost-ratio.md`](../plan/14-m2-cost-ratio.md).
>
> **26 Aug 2026, after slice 6.** M1 is complete with **no known failing test**.
> Slice 6 closed the last failure, mutation-tested the gate that closed it, and corrected two
> things this very document had got wrong. See §3a and §5.

Project: *Adaptive Speculative Decoding — Auditing Draft-Side Acceptance Signals*.
Solo, ~12 h/week. **Degree scope by January, paper scope Feb–April** (ADR-0003).

---

## 1. Where the project actually stands

| Milestone | Planned | Actual |
|---|---|---|
| **M0** setup + E0 | Aug–Sep, 15 h | **DONE 26 Aug** |
| **M1** engine + G1 | 7 Sep – 25 Oct, 84 h | **DONE 26 Aug — G1 PASSED, suite fully green** |
| M2 baselines + measured `c` | 26 Oct – 22 Nov | **`c` measured on 2 of 3 pairs — see [`plan/14`](../plan/14-m2-cost-ratio.md)** |

`[OURS]` M1's gate is green **two months early**, with **14 tests, 0 failures** and G1 at 100%
tie-adjusted on the real pair. Treat the freed time as buffer for M4's corpus, not as licence to
widen scope — ADR-0001's cuts still hold.

~~**The next action is `c`**~~ — **DONE 27 Aug.** `c` is measured for the SpecKV and headline
pairs; see [`plan/14`](../plan/14-m2-cost-ratio.md). Three consequences, in order of severity:

1. ~~**NFR-3's ≥1.5× gate is unreachable — PROVISIONALLY.**~~ **SUPERSEDED 28 Aug — see the
   headline INT8 block below.** The ceiling of 1.29× at α=0.95 was computed on `c = 0.619`, which
   was withdrawn (trap #17). On the measured `c = 0.201` the gate clears at **α ≥ 0.743**.
   `[OURS]` **Do not quote the 1.29× ceiling again.** It is left visible, struck through, because
   it was cited in four places and a deleted number is one that gets re-derived.
2. **E0.2 strengthens.** SpecKV-fast is a measured **−7.7%** against fixed γ=4, where E0.2
   estimated −2.6% to +1.4%. The project's strongest result is now measurement, not inference.
3. **`b(k)` ≈ 1: the literature's `+1` term is SOUND** — a negative result for one of our own
   hypotheses, reported as one.

**DECIDED 27 Aug: NFR-3 is recorded NOT MET with its threshold intact, and the reason is promoted
to contribution C5** ([`plan/03`](../plan/03-project-definition.md) §7). The gate assumed `c = 0.07`;
no pair on this hardware reaches it. `[OURS]` Keeping the failed gate visible is deliberate — the
failure *is* the evidence for C5, so relaxing the threshold would delete the finding.

> **REOPENED 28 Aug.** `[FACT]` The headline pair measures `c = 0.201`, not 0.619, and on that
> number the 1.5× gate is reachable. **The threshold stays intact — that part of the decision was
> right and is untouched — but the verdict cannot stay NOT MET on arithmetic that has been
> withdrawn.** It reverts to **UNRESOLVED** pending α on this pair. `[OURS]` The half of the
> decision worth keeping is the reasoning: a gate is relaxed for a reason or not at all. The half
> that has to go is the conclusion it was applied to. Recording both, rather than editing the
> decision to look prescient, is the point of a decision log.

~~**The next action is still the headline INT8 `c`**~~ — **MEASURED 28 Aug, Kaggle version 11.**
`[FACT]` **`c` = 0.201** on the headline pair with the target in INT8 (T4, batch 1, context 512,
baseline steady to +0.8%, IQR 2–4%). It replaces the withdrawn 0.619. Full write-up, with the raw
data and everything it unsettles: [`docs/audits/headline-int8-c-2026-08-28.md`](audits/headline-int8-c-2026-08-28.md);
artifacts in [`m2_results/tier_c/20260828T115900Z-v11/`](../m2_results/tier_c/20260828T115900Z-v11/).

**Three consequences, and the first one is the big one.**

1. ~~**NFR-3 is UNRESOLVED, not NOT MET.**~~ **RESOLVED the same day — see the α block below.** `[FACT]` The "ceiling 1.29× at α=0.95, and at α=0.60
   speculation is slower than not speculating" arithmetic used `c = 0.619` — the number measured on
   a model silently sharded across two GPUs. Redone on `c = 0.201` with `b(k)` **measured** rather
   than assumed: **1.68× at α=0.80, 2.07× at α=0.90, 2.43× at α=0.95**, and the 1.5× gate is
   cleared for **α ≥ 0.743**. `[OURS]` NFR-3 is not *met* — that depends on α on this pair, which
   has **never been measured**, and the 98.8% acceptance in the same session is a **self**-pair,
   which accepts by construction. But it is no longer *unreachable*, and it must stop being written
   down as failed. **Measuring α on the headline pair is now the most valuable single run left.**
2. **C5 is affected and must be revisited, not left standing.** Its framing rests on the gate being
   unreachable *because of the cost ratio*; on this pair it is not. And its depth claim does **not**
   reproduce here: layer ratio **0.857** against a measured `c` of **0.201**. `[OURS]` The pairs
   differ in width (896 vs 3584, vs the SpecKV pair's 2048 vs 3072) and in quantisation, so this is
   a **complication, not a refutation** — but "one pair is evidence, two is a result" cuts both
   ways, and the second pair did not agree. See §4 of the audit for a refinement that fits both,
   labelled as the hypothesis it is.
3. **`b(k) < 1` is not universal.** `[FACT]` Here `b(k)` = **1.20 → 1.44** for k = 2 → 8,
   trustworthy — above 1, as physics requires, against 0.90–0.98 on three other pairs. The open
   question narrows usefully: not "why is verification cheap" but "what distinguishes the
   configurations where it looks cheap". At k=8 the literature's `+1` **understates** verification
   by 44% on this pair.

`[OURS]` Note that 1 and 3 pull in opposite directions — a much lower `c` raises the improvement
factor, a `b(k)` above 1 lowers it — and the improvement factors quoted above already carry both.
Quoting either alone would be choosing the flattering half.

### α is measured, and NFR-3 is decided

`[FACT]` **α = 0.80** on the headline pair (versions 12 and 13; 32 prompts, 4 domains, greedy,
INT8 target on a T4), stable across k to within 0.7%. Measured **E[L]** = 2.43 / 3.29 / 3.77 at
k = 2 / 4 / 6, and with the `c` and `b(k)` above:

| k | E[L] | IF | 95% CI (2-sided) | P(IF > 1.5) |
|---|---|---|---|---|
| 2 | 2.429 | 1.505 | 1.433 – 1.578 | 58.0% |
| **4** | **3.294** | **1.643** | **1.494 – 1.794** | **97.0%** |
| 6 | 3.768 | 1.492 | 1.337 – 1.665 | 46.9% |

**NFR-3 is MET at best-fixed-k = 4**, one-sided 95% lower bound **1.517** — on a **pilot** corpus.
**Superseded the same day by the plan/06 run below**, which is the number to quote.

- **The two-sided interval still contains the gate.** A reader applying a stricter standard would
  call it undecided and would not be wrong.
- **The peak is narrow.** k=2 and k=6 sit essentially *on* 1.5 (P = 58% and 47%).
- **Per domain it ranges 1.28 (chat) to 2.03 (code) at k=4.** The pooled number is an average over
  a mix this project chose, with nothing principled about the equal proportions.
  [`plan/06`](../plan/06-experimental-design.md) §6 names MT-Bench — chat — among the workloads.
  **NFR-3 is under-specified: it names a pair and a threshold but no corpus, and the corpus
  decides it.** Amending it to name one is now a live item.

`[OURS]` **Two disclosures, because both cut against the project.** First, version 13's console
printed **NOT DECIDED**: the script tested a one-sided gate against a two-sided interval. The
correction is right — a threshold requirement is one-sided by construction and was so before any
data existed — but it was made *after* seeing that it flipped the verdict our way, and that
sequence is recorded rather than tidied. Second, the geometric model `E[L] = (1−α^(k+1))/(1−α)`
holds to **3.4%**, which is a point *against* the strong form of this project's own
non-i.i.d. thesis. Agreement on a mean says little about conditional predictability, so H1a is
untouched — but the negative result is reported as one.

`[FACT]` One bug found in our own reporting: `g1_exact_match.py`'s acceptance line divides by
`k × steps`, charging for tokens never evaluated. It **understates α by up to 42% at k=6**.
Nothing downstream used it; the correct estimator is in `scripts/measure_alpha.py`.

`[FACT]` **First cross-session reproduction on Tier C.** Version 13's first sixteen prompts are
version 12's, unchanged; restricting to them reproduces v12's E[L] **exactly** at every k
(2.4007 / 3.1215 / 3.6467), in a different session on a different container.

### The specified corpus — plan/06's workloads, and the number to quote

`[FACT]` Version 14 ran **GSM8K, MATH, MT-Bench and HumanEval**, 24 prompts each (seeded sample,
indices recorded, digest `5350891e88557e59`), 40 tokens, k ∈ {2,4,6}. **α = 0.81.** At k = 4:

| prompt set | IF | two-sided 95% CI | P(IF > 1.5) |
|---|---|---|---|
| **All four** | **1.697** | **1.612 – 1.784** | 100.0% |
| Primary only (GSM8K + MATH) | 1.771 | 1.690 – 1.855 | 100.0% |
| HumanEval | 1.947 | 1.827 – 2.063 | 100.0% |
| MATH | 1.835 | 1.707 – 1.968 | 100.0% |
| GSM8K | 1.712 | 1.616 – 1.812 | 100.0% |
| **MT-Bench** | **1.398** | **1.242 – 1.575** | **13.5%** |

**NFR-3 is MET, decisively** — the *two-sided* interval clears the gate, so the one-sided question
that qualified the pilot verdict no longer arises. **And it fails on MT-Bench.** Both clauses.

`[OURS]` **A prediction in this document was wrong.** It said the specified corpus would *lower*
the pooled figure because MT-Bench is chat. It raised it, 1.643 → 1.697, and turned a marginal pass
into a decisive one. The pilot's own hand-written "chat" prompts scored **1.28** against real
MT-Bench's **1.40** — the stand-in was pessimistic, and no amount of reasoning would have revealed
that. Most of the remaining movement is sample size: ±0.15 at 32 prompts, ±0.086 at 96.

`[FACT]` **MT-Bench is eight categories, not chat.** At k=4 its cells run **0.92 (roleplay) to 2.13
(math)** — a wider spread than between whole benchmarks. `[OURS]` One to six prompts per cell, so
these are leads, not measurements; but roleplay's *whole* interval sits below the gate, and a
category where speculation may be a net loss is worth a proper sample.

`[FACT]` **The literature's ordering is inverted at both ends.** plan/06 §6 calls MT-Bench *"the
only domain that already clears the threshold"*; we measure it **last** of four. `[OURS]` Their
figures cluster near 1.0 and ours near 3.4, so they are probably not the same quantity — this is a
**question for [`plan/02`](../plan/02-verification-log.md)**, not a refutation.

### The chat template — tested, and it does not explain MT-Bench

`[FACT]` Version 15, paired in one session over the same 96 prompts, k = 4:

| workload | raw | templated | delta | 95% CI | |
|---|---|---|---|---|---|
| MATH | 1.835 | 2.079 | **+0.244** | [+0.091, +0.399] | better |
| GSM8K | 1.712 | 1.901 | **+0.190** | [+0.044, +0.342] | better |
| MT-Bench | 1.398 | 1.509 | +0.111 | [−0.024, +0.266] | not established |
| **HumanEval** | 1.947 | 1.711 | **−0.236** | [−0.390, −0.081] | **worse** |
| Pooled | 1.697 | 1.774 | +0.077 | [−0.006, +0.162] | washes out |

**The formatting explanation is rejected.** `[FACT]` Templated, MT-Bench still has
P(IF > 1.5) = **56%** and an interval of [1.334, 1.714]. `[OURS]` So its NFR-3 failure is a
property of the **workload**, and the caveat previously attached to it can be dropped.

`[OURS]` **The more useful finding is the pooled null.** Reported as one number the template "makes
no significant difference"; read per workload it significantly helps two and significantly hurts a
third. HumanEval's prompts are **function stubs**, and wrapping a code stub in a chat turn asks the
model to talk about the function rather than continue it. **Prompt format is a moderator of E[L]
worth ±0.24 in IF — comparable to the entire margin by which NFR-3 passes — and there is no single
best format across workloads.** A speedup reported without its prompt format is under-specified.
NFR-3 passes in **both** conditions (1.697 raw, 1.774 templated), so no verdict turns on it.

`[FACT]` **A control worth noting.** Version 15 re-ran the raw condition in the same session; its
per-prompt step sequences are **identical to version 14's** for all 96 prompts — the same integer
sequence per prompt, not merely the same aggregate. That is the third exact cross-session
reproduction on Tier C, and it proves the templating edit did not disturb the baseline path.

**What 28 August cost to get there.** Ten runs bought the instrument and no measurement; run 11
bought the measurement in **438 seconds**. The difference was not a better guess — it was two
harness bugs found and fixed first (traps #32, #33), and a run scoped to **two steps** instead of
seven. `[OURS]` The lesson is the one already written below and now paid for twice: **run one thing,
bounded, and read the console file.**


---

## 2. Results obtained

### E0.1 — H1a falsified (CPU only, no GPU)

`analysis/e01_between_within.py` · write-up [`plan/13-e0-results.md`](../plan/13-e0-results.md)

- Reproduces SpecKV's published Table 2 **exactly**: max |ours − paper| = **0.0005**, all six cells.
- Establishes SpecKV reports **Pearson**, not Spearman.
- **Variance decomposition: 10.3% between-cell / 89.7% within-cell.** H1a predicted the opposite.
  Within-cell rho = −0.556 retains 95% of pooled −0.586, negative in **48/48** cells.
- **H1a is REJECTED for the mean signals.** It survives only for the extremal signals
  (`min_draft_confidence`, `max_draft_entropy`: between ±0.96 vs within ±0.57) — the two features
  SpecKV's own controller weights most heavily. That is a finding, and it was free.

### E0.2 — the +56% is about zero in wall-clock (CPU only)

`analysis/e02_wallclock_translation.py`

- **k-bar recovered = 7.79–7.95**; SpecKV picks gamma=8 in **90–98%** of steps.
- Wall-clock translation: **−2.6% to +1.4%**.
- **Why:** their objective `pred_ar * gamma + 1` is monotone increasing in gamma, so argmax
  degenerates to gamma_max. Even a perfect predictor would pick 8 every time.
- **Fixed gamma=8 alone gives +39.1%** of the reported +56% on measured tokens, no controller.
- **Their own `phase2_optimal_gamma.csv` puts the wall-clock optimum at gamma=2–4 in 7 of 12
  configurations.** They optimise a metric their own Phase 2 shows is misaligned with throughput.

### The sign contradiction does not exist

`[FACT]` SpecKV section 5.3 Table 2 reports draft entropy vs acceptance as **negative**
(−0.549 / −0.559 / −0.567). Acceptance Dynamics reports target entropy at −0.20 to −0.15. **Both
negative.** The original "they disagree by sign" framing came from an **unsigned** figure in
SpecKV's abstract; V1 had been marked CONFIRMED against the abstract without reading the body.
Corrected in [`plan/02`](../plan/02-verification-log.md) V1 and [`plan/00-INDEX`](../plan/00-INDEX.md).

`[OURS]` What survives is a **same-direction 3x magnitude gap**, with two live suspects:
**aggregation** (step-mean vs per-token) and **side** (draft vs target). Both answerable post-hoc
from a single corpus. A **seventh** confound was added: **Pearson vs Spearman**.

### G1 — PASSED on Llama-3.2 1B to 3B, NF4

`scripts/g1_exact_match.py`

```
EXACT-MATCH  : 87.5% (7/8)
TIE-ADJUSTED : 100.0% (8/8)   <- the gate (ADR-0005)
ACCEPTANCE   : 67.5%, mean 4.05 tokens/step over 82 steps
PEAK VRAM    : 4.22 GB of 4.29 GB
```

**Re-run after slice 6's engine change: byte-identical.** Same 87.5% / 100.0%, same 332 of 492
accepted, same single tie at gap 0.06250. `[OURS]` That identity is the evidence that slicing the
logits before upcasting is behaviour-preserving — an fp16 → fp32 conversion is lossless, so the
argmax cannot move, and the gate confirms it did not.

### M2 — `c` measured on a T4, and the estimator was wrong

`scripts/measure_c.py` · write-up [`plan/14`](../plan/14-m2-cost-ratio.md)

| pair | measured `c` | estimate | ratio |
|---|---|---|---|
| SpecKV (Llama-3.2 1B → 3B) | **0.584** | 0.33–0.39 | 1.6× |
| ~~Headline (Qwen2.5 0.5B → 7B)~~ | ~~0.619~~ | 0.07 | **WITHDRAWN — trap #17** |

`[FACT]` `b(8) ≤ 1.02` on both clean runs — **the literature's `+1` verification term is sound**,
and that was our hypothesis to disprove. `[OURS]` Quote it as **1.0 ± 0.05**, not to 3 decimals:
trap #16 found a ~3% clock-drift bias in the same measurements. `[FACT]` Recomputed on measured `c`, SpecKV-fast is
**−7.7%** against fixed γ=4.

`[FACT]` **Co-residency is NOT a confound.** SpecKV `c` at 512: **0.5838** with both models on one
card, **0.5844** split across two — **0.1% apart**. `[OURS]` A second GPU buys nothing for this
measurement; the single-device numbers were already clean, and that is now measured. The second
negative result in this project, after `b(k)`.

`[FACT]` **CONFIRMED 28 Aug by batch sweep** (`scripts/probe_step_cost.py`, SpecKV pair): `c` reads
**0.565 at batch 1** (layer ratio 0.571) and falls monotonically to **0.385 at batch 16** — the
parameter ratio to three decimals. Draft step time grew 2.2× while batch grew 16×.

`[OURS]` **The literature's estimator is right at large batch and wrong at batch 1 — and
speculative decoding is a batch-1 technique.** It is applied exactly where the cost model used to
justify it stops holding. A draft is made cheap by being **shallow**, not **small**, so selecting a
draft by parameter count optimises the wrong axis. The headline pair's probe is re-queued at INT8;
one pair confirming is evidence, two is a result.

### Slice 6 — the last failing test closed, and the gate proved real

`scripts/mutate_rollback.py` · write-up [`plan/12`](../plan/12-revised-plan-january.md) §12

`[FACT]` Suite: **14 tests, 0 failures.** `TestPartialAcceptance` diverged only at
`n_accepted=4`, at emitted token 13, where the target's own top-2 logit gap is **0.03125** —
under the measured fp16 floor of 0.05. `assertEqual` → `specaudit.equivalence.compare`.

Because that widens what the test accepts, four defects were injected to prove it did not hollow
the test out. All four behaved exactly as predicted, **before and after** the engine change:

| Mutant | Expected | Result |
|---|---|---|
| `_crop` no rollback at all | killed | **KILLED** |
| `_crop` crops one token too few (stale entry retained) | killed | **KILLED** |
| `_crop` crops one token **too many** (cache left short) | survives | **survived** |
| one emitted token corrupted outright | killed | **KILLED** |

`[FACT]` **The rollback is dangerous in one direction only.** `speculate_step` feeds
`input_ids[:, cached:]`, so a cache that is too *short* is simply recomputed: length is
self-healing downward, an under-crop costs time and never correctness, and only over-retention
corrupts — loudly, with a zero-length reshape. [`11`](../plan/11-risks.md) §4 risk dropped
**High → Medium**.

### Tier L VRAM — measured properly, and the earlier conclusion overturned

`scripts/measure_vram_ceiling.py`

`[FACT]` **1024 context does fit**, at a 3.87 GB allocator peak. `[FACT]` The term the budget
omitted was **logits, not KV**: `transformers` returns logits for every fed position, and `.float()`
on the whole `[L, 128256]` tensor costs 0.53 GB at 1024 for rows nothing reads. The engine now
slices the k+1 verification rows before upcasting — **0.475 GB saved, against 0.525 GB predicted.**

`[FACT]` At 2048 the allocator reports **4.92 GB on a 4.29 GB device**: Windows WDDM spills to host
RAM instead of raising `OutOfMemoryError`. Throughput collapses **0.065 → 2.569 s/token** with no
exception raised.

---

