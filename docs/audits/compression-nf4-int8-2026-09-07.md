# Compression: NF4 against INT8, the last untouched core factor

**Status: RUN MADE. INT8 raises alpha by +0.05. Two of five predictions refuted - and the reason they were refuted is the result: quantisation does not change the SIGNALS, it changes the BASE RATE, and the correlations follow with no free parameters.** 7 September 2026.
Section 1 was written and saved **before** collection started. Everything from
section 2 on is added afterwards and is not edited back into agreement.

Design: `Qwen2.5-0.5B-Instruct` fp16 draft against `Qwen2.5-1.5B-Instruct` target,
**identical in every respect except the target's quantisation**. Same 80 GSM8K
prompts (digest `55a1363cbf829750`), T = 0.7, k = 4, 48 new tokens, **both decode
seeds**. A 2 x 2: quantisation x decode draw.

`[FACT]` The NF4 arm already exists - `corpora/gsm8k-n80-t07` (decode 0) and
`corpora/gsm8k-n80-decode1` (decode 1) - so only the INT8 arm is new. `[OURS]` That
is not thrift: it means the comparison is against data collected **before this
question was asked**, which removes any chance of the baseline being shaped by it.

---

## 0. Why this is a real factor and not a checkbox

`[OURS]` plan/06 lists compression among its core factors and it is the only one
never measured. It also happens to be the factor with the clearest mechanism, which
makes it worth predicting rather than merely observing.

`[FACT]` This project has already measured that **NF4 is about 5x noisier than fp16
in the logits**: the G1 noise floor is 0.05 for `(qwen2.5, fp16)` and 0.29 for
`(llama-3.2, nf4)` (`specaudit/equivalence.py`, measured with
`scripts/measure_noise_floor.py`). INT8 should sit between them.

`[OURS]` Two consequences follow from that one number, and they point in
**different directions**, which is what makes the cell informative:

1. **Acceptance should fall with noise.** The rule accepts with probability
   `min(1, p_target/p_draft)`. `min(1, .)` is **concave**, so perturbing `p_target`
   lowers its expectation - by Jensen, regardless of the noise's sign. Coarser
   quantisation should therefore mean a lower alpha, purely as arithmetic.
2. **The target's own signals should degrade with noise.** Target entropy,
   confidence and margin are read off the *quantised* logits, so NF4 should
   attenuate their correlation with acceptance. The DRAFT's signals are computed
   from an fp16 model that is byte-identical in both arms, so they should not move -
   only the label they are correlated against does.

`[OURS]` If both hold, compression is a factor that changes the answer *and* changes
the instrument, and every deployed system quantises. That is the practical reading;
whether it survives 80 prompts is what this run is for.

---

## 1. What is predicted, before the run

| # | Prediction | Why |
|---|---|---|
| **P1** | **alpha is HIGHER under INT8**, by **+0.01 to +0.06** (NF4 is 0.7891 / 0.7884, so INT8 lands ~0.80 - 0.85) | Jensen, as above: `min(1, .)` is concave, so the noisier target loses acceptance. NF4 is the noisier arm. `[FACT]` A 2-prompt smoke test gave 0.889 against NF4's 0.759 - far too small to mean anything, and recorded here only so it is not later mistaken for a confirmation. |
| **P2** | **Target-side correlations STRENGTHEN under INT8**, by +0.01 to +0.05 in \|rho\| | The target's signals are read from the quantised logits; less quantisation noise means a cleaner signal correlated against a cleaner label. |
| **P3** | **Draft-side correlations barely move**, \|delta\| < 0.02 | The draft is the same fp16 model in both arms, bit for bit. Only the label changes, so any movement is second-order - and a LARGE draft-side move would mean something is wrong with the comparison rather than interesting about compression. |
| **P4** | **A5 survives compression**: stays within +/-0.03 of the NF4 value, so **0.18 - 0.24**, interval clear of zero, P = 100% | The leakage reference and the draft-time signals should move in the same direction, so the GAP should be fairly insensitive. `[OURS]` This is the prediction with something at stake: A5 is the project's result, and a factor that moved it by 0.05 would mean it is a property of one quantisation rather than of speculative decoding. |
| **P5** | **Every conclusion is stable across the two decode seeds** within each arm - the sign of the alpha difference and of the target-side change is the same at decode 0 and decode 1 | Trap #44's rule, applied prospectively for the first time instead of retrospectively. `[OURS]` This is the first cell in the project designed with the decode check built in rather than bolted on after a result looked odd. |

`[OURS]` **What would make this run a failure rather than a result.** If P3 fails -
if the draft side moves materially - then the two arms differ in something other
than quantisation and nothing else on the page can be read. P3 is therefore a
**control**, not a finding, and it is checked first in section 2.

---

## 2. Scoreboard

`[FACT]` INT8 arm: `corpora/gsm8k-n80-int8-d0` and `-d1`, 80 GSM8K prompts, digest
`55a1363cbf829750`, T = 0.7, k = 4. NF4 arm: `corpora/gsm8k-n80-t07` and
`gsm8k-n80-decode1`, collected earlier and unchanged. Instrument:
`scripts/compare_corpora.py`. Raw:
[`tier_l_results/compress_d0.json`](../../tier_l_results/compress_d0.json),
[`compress_d1.json`](../../tier_l_results/compress_d1.json).

| # | Prediction | Outcome |
|---|---|---|
| **P1** | alpha higher under INT8, +0.01 to +0.06 | **CONFIRMED.** **+0.0596 [+0.0368, +0.0817]** at decode 0 and **+0.0510 [+0.0326, +0.0692]** at decode 1, P = 100% both. 0.7891 -> 0.8486 and 0.7884 -> 0.8393. |
| **P2** | Target-side correlations STRENGTHEN under INT8 | **REFUTED. They weaken** - every target-side per-token cell falls by ~0.04 to ~0.05, all six clear of zero across both decodes. |
| **P3** | Draft-side barely moves, \|delta\| < 0.02 | **REFUTED. It moves as much as the target side** (~0.05), which by section 1's own statement should mean the comparison is broken. Section 4 shows it does not - but only because the cause turned out to be something neither prediction anticipated. |
| **P4** | A5 within +/-0.03 of NF4, clear of zero | **CONFIRMED.** **+0.1774 [+0.1551, +0.1997]** at decode 0 and **+0.1897 [+0.1633, +0.2174]** at decode 1, P = 100% both, against NF4's +0.2060 - falls of 0.0286 and 0.0163, both inside +/-0.03. The stated band 0.18-0.24 holds at decode 1 and is missed by 0.003 at decode 0. |
| **P5** | Conclusions stable across decode seeds | **CONFIRMED.** Every sign above is the same at both decode seeds, and the two alpha estimates agree within 0.009. |

---

## 3. Compression raises acceptance

`[FACT]` alpha, same 80 prompts, paired over prompts:

| decode seed | NF4 | INT8 | difference | 95% CI | P(> 0) |
|---|---|---|---|---|---|
| 0 | 0.7891 | 0.8486 | **+0.0596** | [+0.0368, +0.0817] | 100% |
| 1 | 0.7884 | 0.8393 | **+0.0510** | [+0.0326, +0.0692] | 100% |

`[OURS]` This is the prediction that came from theory and held: acceptance is
`min(1, p_target/p_draft)`, `min(1, .)` is **concave**, so perturbing `p_target`
lowers its expectation whatever the perturbation's sign. NF4 is the noisier
quantisation, so NF4 accepts less. **Compression is a real factor for speed**, and
by a margin that dwarfs temperature (+0.005) and rivals workload (0.083).

---

## 4. The finding: quantisation does not degrade the signals, it moves the BASE RATE

`[FACT]` Every per-token correlation weakened under INT8 - draft and target alike,
by 0.04 to 0.06, at both decode seeds, every interval clear of zero. P2 and P3 both
predicted otherwise, and P3 said a draft-side move would mean the comparison was
broken.

`[OURS]` It is not broken. A correlation with a **binary** outcome carries a factor
of `sqrt(p(1-p))` - the outcome's own standard deviation. Raising alpha from 0.789
to 0.849 makes acceptance **more skewed and therefore less variable**, so every
correlation with it must shrink, whatever the signal is and however good it is.
That predicts not just the direction but the **size**:

`[FACT]` Predicted `rho_INT8 = rho_NF4 x sqrt(p_I(1-p_I)) / sqrt(p_N(1-p_N))`, with
no free parameters:

| decode | signal | NF4 | predicted | observed | error |
|---|---|---|---|---|---|
| 0 | draft entropy | -0.4647 | -0.4083 | -0.4128 | -0.0045 |
| 0 | draft confidence | +0.4719 | +0.4146 | +0.4193 | +0.0047 |
| 0 | draft margin | +0.4641 | +0.4078 | +0.4134 | +0.0057 |
| 0 | target entropy | -0.4186 | -0.3677 | -0.3777 | -0.0100 |
| 0 | target confidence | +0.4222 | +0.3709 | +0.3800 | +0.0091 |
| 0 | target margin | +0.4181 | +0.3673 | +0.3766 | +0.0093 |
| 1 | draft entropy | -0.4663 | -0.4192 | -0.4063 | +0.0130 |
| 1 | draft confidence | +0.4738 | +0.4260 | +0.4202 | -0.0058 |
| 1 | draft margin | +0.4673 | +0.4202 | +0.4183 | -0.0018 |
| 1 | target entropy | -0.4387 | -0.3944 | -0.3887 | +0.0057 |
| 1 | target confidence | +0.4436 | +0.3988 | +0.3933 | -0.0056 |
| 1 | target margin | +0.4394 | +0.3950 | +0.3890 | -0.0060 |

**Twelve of twelve within 0.013, most within 0.006, from a one-line formula with
nothing fitted.**

`[OURS]` So the honest statement is the opposite of P2 and P3: **quantisation does
not make the signals better or worse. It changes how often proposals are accepted,
and the correlations follow arithmetically.** A reader given only the correlation
table would conclude that INT8 degrades acceptance signals. It does not.

`[OURS]` **This is a confound for the whole question the project asks.** Any
comparison of "how predictive is signal X" across cells with different alpha -
different pairs, temperatures, workloads, quantisations, papers - is partly a
comparison of base rates. It is not a small effect: it accounts for essentially all
of a 0.05 shift here, which is larger than every side and aggregation effect this
project has measured.

`[FACT]` **Weak independent support, reported with its weakness.** On the
four-workload corpus - collected before this question was asked - the correlation
between alpha and mean draft-side `|rho|` across the four workloads is **-0.53**.
Four points, and MATH breaks the ordering, so this is a direction and not evidence.
The within-workload paired comparison above is the strong test.

---

## 5. What it does to A5, and how A5 should be reported from now on

`[FACT]` A5 under INT8: **+0.1774 [+0.1551, +0.1997]** at decode 0 and
**+0.1897 [+0.1633, +0.2174]** at decode 1, P = 100% both, against NF4's +0.2060. `[FACT]` Base-rate scaling predicts **+0.1810**; the error is **-0.0036**.
A5 obeys the same arithmetic as its components.

`[OURS]` That has a consequence the project should adopt. A5 has been reported four
times and has appeared to **grow monotonically** - and part of that growth was the
acceptance rate drifting, not the leakage advantage changing:

| cell | alpha | A5 | A5 / sqrt(p(1-p)) |
|---|---|---|---|
| T = 0.7, n = 80, four workloads, NF4 | 0.8091 | 0.1893 | 0.4817 |
| T = 0.7, n = 80, GSM8K, NF4 | 0.7891 | 0.2060 | 0.5050 |
| T = 0.7, n = 80, GSM8K, **INT8** | 0.8486 | 0.1774 | 0.4949 |

`[FACT]` Across those three cells - which span a **workload change and a
quantisation change** - the raw A5 varies by **15.0%** of its mean and the
normalised figure by **4.7%**.

`[OURS]` **Read the right way round, this makes A5 stronger, not weaker.** The
project's central result is not "leakage buys +0.19, drifting between 0.18 and 0.21
for reasons unknown"; it is **a stable quantity that survives changes of workload
and quantisation once the base rate is accounted for**. `[OURS]` The recommendation
is to quote the raw A5 with its alpha beside it, always, and to use the normalised
figure only when comparing cells whose alpha differs.

---

## 6. What this run cannot support

`[OURS]`

- **Two quantisations, one pair, one workload, one temperature, one k.** NF4 and
  INT8 on a 1.5B target; nothing here speaks to GPTQ, to fp16, or to a 7B target.
  `[FACT]` The Tier C headline run is INT8, so it will supply the second point on a
  different pair.
- **The `sqrt(p(1-p))` law is validated, not derived here.** It is the standard
  point-biserial factor and it fits 13 of 13 measurements to within 0.013, which is
  strong - but it assumes the separation between accepted and rejected populations
  is unchanged, and a compression severe enough to change that separation would
  break it. NF4 -> INT8 evidently does not.
- **No timing.** 467 s and 566 s of collection are not a benchmark (traps #9, #12),
  and in particular this run says **nothing** about whether INT8 or NF4 is faster -
  only that INT8 accepts more per step.
- **Safe to quote:** **INT8 raises alpha by +0.05 to +0.06** over NF4 on this pair,
  replicated at two decode seeds; **quantisation does not degrade acceptance signals
  - it moves the base rate, and the correlations follow with no free parameters**;
  **A5 = +0.1774 [+0.1551, +0.1997] and +0.1897 [+0.1633, +0.2174] under INT8**, and A5 normalised by the base rate
  is stable to 4.7% across workload and quantisation changes.
