# M2 — `c` measured, and what it costs the project

**27 August 2026 · Tesla T4 (Kaggle, notebook UI) · `scripts/measure_c.py` · raw JSON in the
session's results folder**

Every improvement-factor number in this project rested on `c ≈ 0.33–0.39` (SpecKV pair) and
`c ≈ 0.07` (headline pair), both taken from parameter counts. [`13`](13-e0-results.md) §4.6 named
that the first caveat on E0.2's verdict. It has now been measured.

---

## 1. The measurements

| pair | context | `c_raw` | plan estimate | ratio |
|---|---|---|---|---|
| SpecKV (Llama-3.2 1B → 3B, fp16) | 512 | **0.584** | 0.33–0.39 | **1.6×** |
| SpecKV | 128 | 0.592 | 0.33–0.39 | 1.6× |
| ~~Headline (Qwen2.5 0.5B → 7B, fp16)~~ | 512 | ~~0.619~~ | 0.07 | **WITHDRAWN** |
| ~~Headline~~ | 128 | ~~0.684~~ | 0.07 | **WITHDRAWN** |
| **Headline (Qwen2.5 0.5B → 7B, target INT8)** | **512** | **0.201** | 0.07 | **2.9×** |
| Headline (INT8) | 128 | *0.200* | 0.07 | *rejected: baseline drifted −6.8%* |

`[FACT]` The SpecKV pair's `c` is **1.6× the midpoint of the estimated range** (0.584 against 0.33–0.39, so 1.5–1.8× depending on which end you take). `[OURS]` Stated against the **parameter ratio** of 0.386 — the comparison `plan/03` C5 makes — the same measurement is **1.5×**. Both are correct; they have different denominators, and neither should be quoted without saying which.

> ✅ **REPLACED, 28 Aug 2026 — the headline pair is re-measured at INT8: `c` = 0.201.** Target
> quantised to INT8 so it fits one card (weights resident **9.71 GB**, allocator peak 9.91 GB of
> 15.64 GB, `load_pair` asserting single-device placement and the quantisation actually applied).
> Baseline steady to **+0.8%**, IQR 2–4%, 25 repeats. `[OURS]` The withdrawn rows are kept struck
> through rather than deleted: they were quoted in four places, and a deleted number is one that
> gets re-derived. The context-128 row of the NEW measurement is shown *rejected* for the same
> reason — so that nobody finds 0.200 in the JSON and reads the agreement as replication.
> Full write-up: [`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md).

> ⚠ **THE HEADLINE ROWS ARE WITHDRAWN, 28 Aug 2026.** The run reported `weights resident:
> 7.16 GB` for Qwen2.5-0.5B + 7B. In fp16 that pair is **16.2 GB** — impossible on one T4's
> 14.56 GB. `[FACT]` The target had been **silently sharded across both T4s**, so every forward
> crossed PCIe and the measured ratio belongs to a configuration nobody chose. The next session's
> identical step **OOM-ed instead of sharding**, which is what exposed it.
>
> `[FACT]` [`04`](04-compute-and-constraints.md) §3 had already specified the answer: *"Qwen2.5-7B
> must be INT8 on a T4: FP16 is 15.2 GB and leaves no room for the draft or KV cache."* The pair
> was configured fp16 anyway — the **third** time a measurement deviated from a configuration this
> plan had already pinned (after the GPTQ target and the noise floor).
>
> `[OURS]` Two defences added, because the run did not fail, it *succeeded wrongly*:
> `load_pair` now takes explicit per-model devices and **asserts every parameter landed on one
> named card** (`_assert_placed`), and the headline pair is INT8 as specified. Same class as FR-15
> and ADR-0004: **a library default that changes the measurement without changing the code.**
>
> **§3 does not depend on these rows** — it is driven entirely by the SpecKV pair, whose 8.90 GB
> sat comfortably on one card. **§4 does.** Its whole table is computed at `c = 0.619`, so
> **NFR-3's verdict is PROVISIONAL** until the INT8 re-measure lands. `[OURS]` The direction is
> genuinely unknown: bitsandbytes INT8 is slower per token than fp16, which would *lower* `c` and
> could put 1.5× back in reach — but §5.1 says batch-1 cost is dispatch-bound, and INT8 changes
> arithmetic, not layer count. **Measure it; do not reason about it.**
>
> **The re-measure landed on 28 Aug and the first branch was right: `c` = 0.201, and 1.5× is back
> in reach.** `[OURS]` Recorded because the prediction was written down *before* the measurement
> and the outcome was called a coin-flip — which makes it worth exactly as much as a coin-flip
> that came up heads, and no more. The reasoning offered for the other branch ("INT8 changes
> arithmetic, not layer count") is the part that failed, and §5's revised table says why: on this
> pair `c` does not track layer count at all.
>
> **One caveat that follows, and it is not small.** `c` = 0.201 is a measurement of a pair whose
> **target is quantised and whose draft is not**. That is the specified Tier C configuration
> ([`04`](04-compute-and-constraints.md) §3 requires INT8 for this target), so it is the right
> number for NFR-3 — but it is **not** a general statement about Qwen2.5 0.5B → 7B. In fp16 on a
> card that fits the pair, `c` would be higher and the gate correspondingly harder.

`[OURS]` The headline pair was selected *because* `c ≈ 0.07` implied a large speedup
([`04`](04-compute-and-constraints.md) §3, [`01`](01-research-foundation.md) §2). That premise is
false, and §4 works through what it costs.

**Data quality.** The headline run is clean at both contexts (relative IQR 0.6–1.9%). The SpecKV
run at **128 was flagged untrustworthy** by the harness — target spread 13.7% — and at 512 is clean
(2.3%). The 512 rows are the ones to quote. `[OURS]` The stability guard earned its place on its
first real outing: without it the 128 row looks exactly as authoritative as the 512 row.

---

## 2. `b(k)` — the literature's `+1` is SOUND, and that was the hypothesis being tested

`IF(k) = E[L] / (k·c + 1)` charges the target's verification of k+1 tokens as equal to decoding
one. Both disputed papers assert it; neither measures it. `measure_c.py` measures
`b(k) = t_verify(k)/t_target_1`:

| pair | context | b(2) | b(4) | b(6) | b(8) |
|---|---|---|---|---|---|
| SpecKV | 512 | 0.951 | 0.959 | 0.973 | **0.973** |
| Headline | 512 | 0.993 | 0.994 | 1.018 | **1.020** |
| Headline | 128 | 1.043 | 1.039 | 1.060 | **1.066** |

`[FACT]` **`b(8) ≤ 1.07` everywhere, and ≤ 1.02 on the clean 512 runs.** Verifying nine tokens
costs about what verifying one costs.

`[OURS]` **This is a negative result for a hypothesis this project raised, and it is reported as
one.** The instrument was built partly on the suspicion that `b(k)` might grow with k and quietly
inflate every published IF. It does not. **The `+1` term is sound**, and is now measured rather
than assumed — a confirmation of the literature, not a correction of it.

> ⚠ **CORRECTION, 27 Aug 2026, found by reading the JSON rather than the console.** Every SpecKV
> `b(k)` is **below 1.0** — 0.951 to 0.973 — which says verifying nine tokens is *cheaper* than
> verifying one. That cannot be true of the work done. The monotonicity guard missed it completely:
> those values rise smoothly and are individually impossible, so **a set of ratios can pass a
> shape check and still be unphysical.**
>
> `[FACT]` Cause identified: `measure_c.py` timed the baseline **once, before** the k sweep, and
> divided every `b(k)` by it. GPU clocks ramp under sustained load, so the drift landed in every
> ratio. The harness now re-measures the baseline **after** the sweep and reports the drift.
> Reproduced locally on first run: **+3.2% drift, b(k) = 0.962** — same sign and magnitude as the
> T4's deficit.
>
> `[OURS]` One alternative is not yet excluded, and it would be a finding rather than a bug: a
> 1-token forward takes a **GEMV** path while k+1 tokens takes a small **GEMM**, which can be
> better occupied. If that is real, `b(k) < 1` is genuine and the literature's `+1` is
> **conservative**. The new drift check discriminates — stable baseline plus `b < 1` means the
> effect is real. **Unresolved until the re-run.**
>
> **What survives either way:** `b(k) ≈ 1`, so §3's and §4's conclusions are unaffected — both are
> driven by `c`, which is wrong by 60% and 780%, not by a 3% term. **What does not survive is the
> precision:** quote `b ≈ 1.0 ± 0.05`, never `0.973`.

---

## 3. E0.2 gets stronger, not weaker

E0.2 concluded SpecKV's +56% expected-tokens translates to **−2.6% to +1.4%** wall-clock, across
the *estimated* `c` range. Recomputed on the measured `c` (SpecKV pair, 512, `b`≈0.97):

| | IF |
|---|---|
| fixed γ=4 (E[L]=3.73) | **1.132** |
| SpecKV-fast (E[L]=5.82, k̄=7.87) | **1.045** |
| **SpecKV-fast vs fixed γ=4** | **−7.7%** |

`[FACT]` On measured hardware with a measured cost ratio, **SpecKV's controller is 7.7% slower than
simply fixing γ=4.** E0.2's "about zero" becomes a definite loss, and the reason is structural: a
higher `c` punishes large γ, and their objective drives γ to 8.

`[OURS]` This is the project's strongest result so far, and it is now measurement rather than
inference from published tables.

---

## 4. NFR-3's 1.5× gate does not survive — **PROVISIONAL**

> ⛔ **SUPERSEDED, 28 Aug 2026. This section's conclusion is WRONG and is kept only as a record.**
> `[FACT]` It is computed at `c = 0.619`, which §1 withdrew, and the pair has since been measured
> at **`c` = 0.201**. Redone on the real number, with `b(k)` measured rather than assumed to be 1,
> the gate is **cleared for α ≥ 0.743** — see the replacement table below. `[OURS]` The heading
> "does not survive" was itself the error worth recording: a verdict written in the language of a
> settled finding, on a number the same document had flagged as provisional. The provisional label
> was correct and did not stop the conclusion being quoted in four other files.

[`05`](05-requirements.md) NFR-3: **≥ 1.5× end-to-end speedup at best-fixed-k on the Tier C
headline pair.** With `IF(k) = E[L](k)/(k·c + b)` and `E[L](k) = (1−α^(k+1))/(1−α)`:

| α | best IF at assumed c=0.07 | at **measured c=0.619** |
|---|---|---|
| 0.60 | 1.80 (k=4) | **0.98 (k=1)** |
| 0.70 | 2.18 (k=5) | **1.04 (k=1)** |
| 0.80 | 2.79 (k=7) | **1.10 (k=1)** |
| 0.90 | 4.05 (k=11) | **1.20 (k=2)** |
| 0.95 | 5.49 (k=16) | **1.29 (k=4)** |

~~`[FACT]` **The gate is unreachable at any acceptance rate.**~~ **Withdrawn with the table above.**
The pair needed `c ≤ 0.323` at α=0.80 to clear 1.5×; it measures **0.201**.

### 4a. Redone at the measured `c` = 0.201 — 28 August 2026

`[FACT]` Same formula, with `b(k)` **measured** on this pair (1.212 / 1.200 / 1.439 at k = 2 / 4 / 8)
instead of assumed equal to 1:

| α | best k | **IF at c = 0.201, b measured** | for contrast: withdrawn c = 0.619, b = 1 |
|---|---|---|---|
| 0.60 | 2 | 1.214 | 0.98 |
| 0.70 | 3 | 1.400 | 1.04 |
| 0.80 | 4 | **1.676** | 1.10 |
| 0.90 | 5 | **2.068** | 1.20 |
| 0.95 | 8 | **2.426** | 1.29 |

`[FACT]` **The 1.5× gate clears for α ≥ 0.743.**

`[OURS]` Three things follow, and the third is the one that changes the project.

1. **The optimal `k` is no longer 1.** It runs 2 → 8 across the range. `[OURS]` The previous
   section's sharpest argument — *"the question the literature argues about barely arises on this
   hardware"* — was an artefact of the withdrawn number. At `c` = 0.201 adaptive draft-length
   selection is squarely in its interesting regime, and the audit this project exists to perform
   is **more** worth performing, not less.
2. **`b(k)` matters, and in the expensive direction.** At α=0.95, k=8, ignoring it would read
   2.77× instead of 2.43× — the literature's `+1` flatters the result by 14%.
3. **NFR-3 is UNRESOLVED, not failed.** ~~Every row above is a function of α on this pair, which
   has never been measured.~~ **α WAS measured later the same day: 0.80, giving IF = 1.643 at
   best-fixed-k = 4 — NFR-3 MET, marginally, and failed on chat. See
   [`../docs/audits/alpha-and-nfr3-2026-08-28.md`](../docs/audits/alpha-and-nfr3-2026-08-28.md).**
   `[OURS]` The rows above remain the right way to read the gate's *sensitivity* to α; they are
   no longer the last word on its verdict. `[OURS]` This section may not be read as "the gate is met". It says
   something narrower and more useful: the gate's fate now rests on one number that one bounded run
   would produce, where before it rested on a number that turned out to be wrong.

---

## 5. Why — a hypothesis, and the test that settles it

| pair | parameter ratio | layer ratio | **measured c** |
|---|---|---|---|
| SpecKV | 0.386 | 0.571 | **0.584** |
| ~~Headline (fp16)~~ | 0.064 | 0.857 | ~~0.619~~ **WITHDRAWN (§1, trap #17)** |
| **Headline (INT8 target)** | 0.065 | 0.857 | **0.201** — matches **neither** |

`[FACT]` Depth predicts the SpecKV pair to within **2%**; parameter count is off by 51%.

> ⚠ **The row returned on 28 Aug, and it does not confirm the hypothesis.** `[FACT]` The headline
> pair measures `c` = **0.201** against a layer ratio of **0.857** and a parameter ratio of
> **0.065**. Depth predicts the SpecKV pair to 2% and **over-predicts this one by more than 4×**.
>
> `[OURS]` So "depth predicts `c`" is a claim on **one** pair, and the second pair declined to
> confirm it. That must be said plainly before any rescue is attempted, because the rescue is
> available and it is the kind that is easy to reach for after the fact: the two pairs differ in
> **width** (896 vs 3584 here; 2048 vs 3072 for SpecKV) and in **quantisation** (INT8 target vs
> fp16 draft here; fp16 throughout there), so the per-layer costs cancel in one case and not the
> other. That refinement fits both points and is written up in §4 of
> [`../docs/audits/headline-int8-c-2026-08-28.md`](../docs/audits/headline-int8-c-2026-08-28.md) —
> **as a hypothesis, with the two experiments that would test it.** It is not evidence yet, and
> §5.1's batch sweep is evidence about a mechanism on the SpecKV pair, not a second data point for
> the rule. **C5 must be restated to say which pairs it covers.**

> ⚠ **Do not lean on the “within 2%”.** §2's correction found a **~3% systematic** clock-drift bias
> in the same measurements, which is *larger than the agreement being claimed*. `[OURS]` The
> comparison that survives is the **order of magnitude** — on the SpecKV pair, parameter count is
> off by **51%** where depth is off by **2%** — and that gap is far outside any 3% bias.
> `[OURS]` This sentence used to cite "51% and 880%, depth by 2% and 28%", pairing the SpecKV
> figures with headline ones. Two things were wrong with the second pair, not one: it rests on the
> withdrawn `c = 0.619`, **and the arithmetic never checked out even on its own terms** — 0.619
> against a parameter ratio of 0.064 is 867%, not 880%. A number that was never recomputed is a
> number nobody verified. The precise closeness of 0.584 to
> 0.571 is **coincidence within the error bar** and must not be reported as a fit.

`[OURS]` **HYPOTHESIS, NOT YET A FINDING:** a batch-1 decode step is dominated by a fixed per-step,
per-layer cost — kernel launches, Python dispatch, cache bookkeeping — not by the memory traffic of
reading the weights. If so, a draft is made cheap by being **shallow**, not by being **small**, and
`c`-from-parameter-counts is unsound at batch 1 throughout the literature.

Supporting signals, none decisive alone: `b(k)≈1` (nine tokens cost what one costs); 4× the context
did not slow the step; the 0.5B draft costs 62% of a 7B target.

`[OURS]` **Two ratios fitting is not a mechanism**, so it was tested rather than argued.

### 5.1 CONFIRMED, 28 Aug 2026 — `scripts/probe_step_cost.py`, SpecKV pair, T4

| batch | draft ms | target ms | **c** | draft tok/s |
|---|---|---|---|---|
| 1 | 24.37 | 43.12 | **0.565** | 41 |
| 2 | 26.17 | 46.16 | 0.567 | 76 |
| 4 | 24.75 | 59.44 | 0.416 | 162 |
| 8 | 33.43 | 86.19 | 0.388 | 239 |
| 16 | 53.66 | 139.27 | **0.385** | 298 |

`[FACT]` `c` starts at **0.565** — the layer ratio is 0.571 — and falls monotonically to **0.385**,
which is the parameter ratio **to three decimal places**. The draft's step time grew 2.2× while its
batch grew 16×.

`[OURS]` **This is the finding, and it is sharper than the hypothesis was.** The literature's
parameter-count estimator for `c` is not wrong — it is *right at large batch* and wrong at batch 1,
and it converges on the correct answer exactly as the arithmetic starts to dominate the fixed
per-step cost. **Speculative decoding is a batch-1 technique.** It is applied precisely in the
regime where the cost model used to justify it does not hold.

`[OURS]` So a draft is made cheap by being **shallow**, not **small** — and the industry practice
of picking a draft by parameter count is selecting on the wrong axis for its own use case.

**Still open:** the headline pair's probe (step 2 of the 28 Aug session) died on the fp16 OOM above
and is re-queued at INT8. One pair confirming is evidence; two is a result.

---

## 5.2 Co-residency is not a confound — a clean negative control

`scripts/measure_c.py --split-devices` · SpecKV pair, T4 x2, 512 context

| condition | `c_raw` |
|---|---|
| both models on **one** card (27 Aug) | **0.583788** |
| draft on `cuda:1`, target on `cuda:0` (28 Aug) | **0.584366** |

`[FACT]` **0.1% apart.** Sharing one card between draft and target does **not** inflate `c`
through contention for HBM bandwidth or L2.

`[OURS]` Worth having for three reasons. It **validates every single-device number** in §1 — the
obvious objection to co-resident timing is answered with data rather than argument. It **rules out
one explanation for §1's gap**: `c` is not high because the models were crowded. And it is a
**negative result reported as one** — the second in this document, after `b(k)`.

`[OURS]` It also settles a practical question: a second GPU buys nothing for this measurement.
The steps stay sequential, because §5.1 says batch-1 cost is bound by per-layer *host* dispatch and
Kaggle allocates 2 vCPU — parallel steps would contend for exactly the resource under study.

`[OURS]` **Caveat:** the two runs are from different sessions, so they share no clock state. A
same-session paired run is queued (steps 5 and 6 of `kaggle_m2_session.py`) to close that gap.

---

## 6. What this forces a decision about

`[OURS]` NFR-3 is a **proposal gate**, so this is not a private engineering call.

1. **Reframe NFR-3 as the finding.** The project is an *audit*; "the field's cost model is wrong by
   up to 10×, and correcting it removes the speedup that motivates adaptive γ" is a stronger
   result than hitting 1.5×. Costs nothing, changes what is claimed.
2. **Chase the gate by optimising the draft** — CUDA graphs or `torch.compile` to remove the
   per-step overhead. If §5 is right this could cut `c` several-fold. New engineering scope in a
   solo project, and it changes the engine under a passed G1.
3. **Change the pair** to a shallow draft. Note a *smaller* draft does not help if §5 holds — only
   a shallower one does.

**DECIDED 27 Aug 2026: option 1.** NFR-3 is recorded as **NOT MET** with its original threshold
intact, and the reason is promoted to a contribution — [`03`](03-project-definition.md) §7 **C5**,
cost-model audit. `[OURS]` The reasoning: this project is an audit, and it already had the
structural property that it *cannot produce a null outcome* (§7 negative-result fallback). A failed
speedup gate whose cause is a measurable error in the field's cost model is exactly that property
paying out. Chasing the gate (option 2) would have meant new engineering scope in a solo project,
under an already-passed G1, to reach a number that would then rest on an implementation detail
rather than on a finding.

`[OURS]` Options 2 and 3 are **not closed** — they become future work under the corrected cost
model. If a shallow draft later clears 1.5×, that is a new result, not a retroactive pass.

`[OURS]` Whichever was chosen, **§3 stands on its own**: E0.2's result is measured, and it does
not depend on this decision.

---

## 7. Scope limits, stated plainly

- `c` is a property of **(pair, device, implementation)**. These numbers are eager HF
  `transformers` at batch 1 on a T4, with no CUDA graphs and no `torch.compile`. A served stack
  would likely measure lower, and §5 predicts *how much* lower — which is a testable claim, not a
  hedge.
- Kaggle's host CPU is weak (2 vCPU). If §5 holds, per-step overhead is partly CPU-side, so `c`
  here may be **pessimistic** relative to a strong host. **This is the most important untested
  confound in §4's conclusion** and must be checked before NFR-3 is formally rewritten.
- The third pair (Acceptance Dynamics) is **not yet measured**: `measure_c.py` named
  `meta-llama/Llama-2-7b-chat-hf`, which is gated and also **wrong** — [`04`](04-compute-and-constraints.md)
  §3 specifies **Llama-2-7B-Chat-GPTQ 4-bit**, because compression is confound #6. Corrected to
  `TheBloke/Llama-2-7B-Chat-GPTQ` (public), and `load_pair` gained a `gptq` path for what is a
  **mixed** pair — fp16 draft, 4-bit target.
- `c_engine` (our `propose`, including the per-token `(V,)` host copy) runs **1–3 ms above** the
  raw forward: +0.9 ms (SpecKV, 3.9%) and +1.5 to +2.9 ms (headline, 3.5–6.7%) per token.
  `[OURS]` The copy was flagged as a suspected cost when the instrument was designed; measured, it
  is small but **not** negligible on the headline pair. Recorded so it is not re-litigated.
- **The numbers in this document were verified against the raw JSON** (`my results/c_speckv.json`,
  `my results/c_headline.json`), not against the console output. `[OURS]` That check is what
  surfaced §2's correction — the console's 3-decimal rounding showed `b = 0.973` as unremarkable,
  and it is the sub-unity that mattered, not the digits.
