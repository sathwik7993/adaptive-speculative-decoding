# The headline pair's `c` at INT8 — measured, and what it overturns

**Status: CLOSED as a measurement. NFR-3 was reopened here and SETTLED the same day in
[`alpha-and-nfr3-2026-08-28.md`](alpha-and-nfr3-2026-08-28.md). Still complicates C5.**
Measured 28 August 2026, Kaggle kernel `major-project-runs` **version 11**.
Raw data: [`m2_results/tier_c/20260828T115900Z-v11/`](../../m2_results/tier_c/20260828T115900Z-v11/).

This is the number the previous two sessions were pushed to get. It replaces a figure that was
**withdrawn** on 28 August (trap #17: the 7B target had silently sharded across two GPUs, so every
forward crossed PCIe), and the withdrawn figure is the one the project's NFR-3 verdict was
computed on.

---

## 1. The measurement

`[FACT]` Tesla T4, torch 2.10.0+cu128, **transformers 5.16.1** (upgraded from the image's 5.0.0;
the pin was verified to have held), bitsandbytes 0.49.2. Draft `Qwen2.5-0.5B-Instruct` in fp16,
target `Qwen2.5-7B-Instruct` in **INT8**, both resident on `cuda:0`. Weights resident **9.71 GB**,
allocator peak 9.91 GB on a 15.64 GB card — no spill, and the fp16 OOM that blocked four earlier
runs is gone because the quantisation actually applied this time.

| context | `c_raw` | baseline drift | verdict |
|---|---|---|---|
| 128 | 0.1996 | **−6.8%** | **NOT TRUSTWORTHY** — `trust.py` rejected it, correctly |
| **512** | **0.2012** | +0.8% | **TRUSTWORTHY** — inputs stable, baseline steady |

`[OURS]` The two contexts agree to 0.3%, which is reassuring, but **only the 512 row may be
quoted.** The 128 row is reported here precisely so that nobody later finds it in the JSON and
treats the agreement as corroboration; a rejected measurement that happens to land near a good one
is a coincidence, not a replication.

`[FACT]` At context 512, with 25 timed repeats and inter-quartile ranges of 2–4% of the median:

```
draft, 1 token         32.485 ms   (IQR 2.1%)
target, 1 token       161.433 ms   (IQR 3.6%)   [AR baseline]
target, re-measured   160.137 ms   (IQR 2.7%)   drift +0.8%, clocks steady
c_raw = 0.2012        c_engine = 0.212 - 0.215 across k
```

---

## 2. `b(k) > 1` — the anomaly does not reproduce here

`[FACT]` `b(k) = t_verify(k) / t_target_1` measured **1.212 (k=2), 1.200 (k=4), 1.439 (k=8)**,
marked TRUSTWORTHY by the same guard that rejected the context-128 row.

`[OURS]` This matters twice over.

1. **It is the opposite sign of the standing anomaly.** [`verify-cost-probe-2026-08-28.md`](verify-cost-probe-2026-08-28.md)
   records `b(k)` at **0.90–0.98** across three pairs — verification appearing to cost *less* than
   one decode, which is physically impossible. Here, on a fourth pair, `b(k)` is comfortably above
   1 and rises with `k`, which is what the physics predicts. The anomaly is therefore **not
   universal**, and whatever produces it is a property of some configurations and not others. That
   is a much sharper target than "b(k) is sometimes weird".
2. **The literature's `+1` is wrong in the expensive direction on this pair.** At k=8 verification
   costs **44% more** than the `+1` term assumes, so every improvement factor computed with
   `IF(k) = E[L]/(k·c + 1)` — SpecKV's and this project's own `plan/13` §4.2 table — is optimistic
   by at least that much at k=8.

`[OURS]` Note the two findings pull in **opposite** directions and both must be carried: `c` is far
lower than the withdrawn figure (which raises IF), and `b(k)` is above 1 (which lowers it). Quoting
either alone would be picking the flattering half.

---

## 3. What this does to NFR-3 — the consequential part

`[FACT]` NFR-3 requires **≥1.5×** end-to-end. It was recorded **NOT MET** on 27 August with the
reason promoted to contribution **C5**, on the arithmetic *"ceiling 1.29× at α=0.95, and at α=0.60
speculation is slower than not speculating"*. `[FACT]` That arithmetic used **`c = 0.619`**, which
was withdrawn the next day. `HANDOFF.md` §1 already flagged it: *"The decision below stands on
other grounds; the numbers behind it do not yet."*

Redone on the measured `c = 0.2012`, with `b(k)` **measured** rather than assumed to be 1, and
`E[L](k,α) = (1 − α^(k+1))/(1 − α)`:

| α | best k | **IF at c = 0.201, b measured** | best k | IF at the withdrawn c = 0.619, b = 1 |
|---|---|---|---|---|
| 0.60 | 2 | 1.214 | 1 | 0.988 |
| 0.70 | 3 | 1.400 | 1 | 1.050 |
| 0.80 | 4 | **1.676** | 1 | 1.112 |
| 0.90 | 5 | **2.068** | 2 | 1.211 |
| 0.95 | 8 | **2.426** | 4 | 1.302 |

`[OURS]` **The 1.5× gate is cleared for α ≥ 0.743.** The claim that it was *unreachable* rested on
a number measured on a model split across two GPUs, and it does not survive the correction.

**This does NOT mean NFR-3 is met, and it must not be written down that way.** The table's `E[L]`
is a function of **α, the acceptance rate on this pair, which has never been measured.** The 98.8%
acceptance in the same session's G1 step is Qwen2.5-0.5B speculating against **itself** — a
self-pair accepts almost everything by construction and says nothing about 0.5B → 7B.

So the honest position is a **change of status, not of verdict**:

- **Before:** NFR-3 fails, and the failure is itself the evidence for C5.
- **Now:** NFR-3 is **UNRESOLVED**, and it turns on a single unmeasured quantity — α on the
  headline pair. Above 0.743 it passes; below, it fails.
- **Later the same day:** α was measured at **0.80**, and NFR-3 is **MET — marginally, on a pilot
  corpus, and failed on chat**. [`alpha-and-nfr3-2026-08-28.md`](alpha-and-nfr3-2026-08-28.md).
  `[OURS]` The 0.743 threshold predicted here held up: 0.80 clears it, and the measured IF of
  1.643 at k=4 is close to what this section's table gives between α = 0.80 and 0.90. That is a
  small independent check that the arithmetic above was right, not merely differently wrong.

`[OURS]` **C5 is affected and should not be quietly left standing.** C5's framing depends on the
gate being unreachable *because of the cost ratio*. On this pair it is not. C5's other leg — the
depth finding — is untouched and is discussed below. Whoever revisits `plan/03` §7 must decide
whether C5 is narrowed to the SpecKV pair or restated in terms of the α it requires; **the one
thing that must not happen is the old ceiling number being re-quoted.**

~~**What settles it:** measure α on the headline pair.~~ **DONE the same day** — see above. What is
left is the *corpus*: the pooled verdict is an average over a prompt mix this project chose, and
per-domain IF runs 1.28 (chat) to 2.03 (code).

---

## 4. C5's depth claim: a second pair, and it does not simply confirm

`[FACT]` Layer and width, from the two `config.json` files:

| | layers | hidden | params |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct (draft, fp16) | 24 | 896 | 0.49 B |
| Qwen2.5-7B-Instruct (target, **INT8**) | 28 | 3584 | 7.62 B |

`[FACT]` **Layer ratio 0.857. Parameter ratio 0.065. Measured `c` = 0.201.** It matches neither.

`[FACT]` For contrast, the SpecKV pair — where the depth finding was established — has layer ratio
**0.571** against a measured batch-1 `c` of **0.565**, and those do match.

`[OURS]` So the second pair does **not** reproduce "c ≈ layer ratio", and C5's core claim was
recorded on one pair. Before treating this as a refutation, note the two pairs differ in a way that
is not incidental: the SpecKV pair's models are similar in width (2048 vs 3072, both fp16), and
this pair's are not (896 vs 3584, and the target is quantised while the draft is not).

A refinement that fits both, stated as a **hypothesis, not a finding**:

> At batch 1 the draft is small enough to be **per-layer dispatch bound**, so its cost scales with
> **depth**; the target is large enough to be **memory-bandwidth bound**, so its cost scales with
> **weight bytes read**. `c` is the ratio of the two. When the pair's per-layer footprints are
> comparable, the per-layer terms cancel and `c` reduces to the layer ratio — which is the SpecKV
> pair, and is why the depth finding looked like a law there.

`[FACT]` The arithmetic is at least consistent with it: 32.485 ms / 24 layers = **1.35 ms per draft
layer**, against 161.433 / 28 = **5.77 ms per target layer**, and (24 × 1.35) / 161.4 = 0.201,
which is the measured value. `[OURS]` That is a restatement of the same three numbers, **not
independent evidence** — it shows the model is not contradicted, nothing more. Two things would
test it: a pair matched in width but differing in depth, and re-running this pair with the target
in fp16 on a card that fits it, to separate "wide" from "quantised".

---

## 5. Provenance and what is safe to quote

`[FACT]` Kernel version 11, session args `--steps 0.5 2 --context 128 512 --k 2 4 8 --repeats 25
--warmup 5`, completed in **438 s** with both steps exit 0. G1 ran **first**, deliberately: the
same `_crop` the engine uses is called between every timing repeat, so a rollback fault would
corrupt the measurement rather than announce itself. It passed 100% (8/8, exact and tie-adjusted).

`[FACT]` `--repeats 25` is **half** `measure_c.py`'s default of 50, chosen to fit the run inside
its cap. `[OURS]` The trust guard was applied unchanged and the IQRs came in at 2–4%, so the
reduction did not buy the result — but the number is quoted with 25 repeats and should be recorded
that way.

Safe to quote, with the qualifier attached:

- **`c` = 0.201** — headline pair, INT8 target, fp16 draft, T4, batch 1, context 512, 25 repeats.
- **`b(k)` = 1.20 → 1.44 for k = 2 → 8** — same conditions.
- **G1 PASSED on Tier C at transformers 5.16.1**, 32 tokens, self-pair.

Not safe to quote: anything from context 128; any improvement factor without the α it assumes;
and — from THIS document — the words "NFR-3 is met". `[OURS]` NFR-3 *is* met, on the measurement in
[`alpha-and-nfr3-2026-08-28.md`](alpha-and-nfr3-2026-08-28.md), and only with the four clauses that
document attaches. Nothing in the table above establishes it: those rows are a sensitivity analysis
over an α that had not yet been measured.
