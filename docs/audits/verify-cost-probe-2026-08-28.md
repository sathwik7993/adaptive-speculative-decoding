# `b(k) < 1` discriminating probe — 28 August 2026

Scope: build `scripts/probe_verify_cost.py`, an instrument that distinguishes the GEMV/GEMM
kernel-path hypothesis for `b(k) < 1` (HANDOFF §5 "still open"; `measure_c.py` ~line 382) from
four rivals, run it, and report what the evidence actually supports. This is Phase 1 of the
diagnosing-bugs skill (build the feedback loop) plus Phase 3 (ranked, falsifiable hypotheses) —
there is no bug to fix here, only a measurement that needs to become discriminating. No other
file was modified; three prior probe runs (below) drove one design fix to the script itself
before a run was trusted enough to report.

> **Update, 28 August 2026 — the anomaly is not universal.** `[FACT]` The headline pair measured at
> INT8 on a T4 gives `b(k)` = **1.212 / 1.200 / 1.439** at k = 2 / 4 / 8, marked TRUSTWORTHY
> (baseline drift +0.8%). See [`headline-int8-c-2026-08-28.md`](headline-int8-c-2026-08-28.md).
> `[OURS]` A fourth pair therefore behaves exactly as the physics demands, which **narrows this
> audit's question rather than answering it**: the useful form is no longer "why does verification
> look cheaper than one decode" but "what distinguishes the three configurations where it does from
> the one where it does not". Quantisation, width ratio and device are all confounded between them,
> so the next probe should vary one at a time. The GEMV-vs-GEMM suspicion is untouched — it predicts
> a size-dependent effect, and this is evidence that the effect is size-dependent.

## 1. The anomaly, restated

`scripts/measure_c.py` reports `b(k) = t_verify(k) / t_target_1`, testing whether the literature's
`IF(k) = E[L]/(k·c + 1)` correctly charges verification of k+1 tokens the same as decoding one.
Every clean SpecKV run to date measures `b(k)` **below** 1 (0.951–0.973 at k = 2..8) with baseline
drift under 1% — trap #16 (clock ramp) is excluded as the cause. `measure_c.py`'s own comment
(~line 382) names the leading suspect: a 1-token forward takes a memory-bound **GEMV** path
through each Linear layer, while a (k+1)-token forward takes a small **GEMM** that occupies the
SMs better — so the anomaly would sit in matrix multiplication itself, not in this project's
engine, and the literature's `+1` would be *conservative* rather than merely sound.

## 2. Ranked hypotheses (Phase 3)

1. **GEMV→GEMM kernel-path switch**, in the model's own Linear layers (QKV/O projections, MLP
   up/down). A `(1, hidden) x (hidden, out)` multiply is a matrix-vector product; cuBLAS may pick
   a different, less-occupied kernel for it than for the `(n>1, hidden)` matrix-matrix product,
   making n=1 anomalously *slow* rather than n>1 anomalously fast.
   **Predicts:** a bare `torch.matmul` at the model's own weight shapes — no transformer code, no
   attention, no cache — shows the same disproportionate n=1 cost, in GPU time alone.
2. **A sequence-length==1-specific code path inside attention** (SDPA backend selection,
   causal-mask construction, an incremental-decode fast path) costs more than the n>1 path,
   independent of any GEMV/GEMM arithmetic difference.
   **Predicts:** the anomaly appears in the full forward but not (or much smaller) in the bare
   matmul control, which never touches attention code.
3. **Per-call CUDA launch/dispatch overhead is roughly constant** regardless of tokens fed (same
   op graph, larger tensors), so it dominates at low n and flattens the curve until arithmetic
   catches up. Ranked as a *contributing*, not sufficient, cause: alone it predicts `b(n)`
   plateauing near 1, not reliably falling below it.
   **Predicts:** GPU time is roughly flat across small n, then rises once per-token compute
   exceeds the fixed per-call cost — visible only because this probe sweeps to n=32, not just
   k+1 = 3..9.
4. **`measure_c.py`'s own k+1-token construction is subtly wrong** (an off-by-one, a stale crop
   leaving the cache short, so larger k does less real work than intended).
   **Predicts:** an independently-written construction (this probe) either reproduces the same
   qualitative anomaly, or it does not — and if it does not, the probe should say exactly which
   shape assertion failed rather than guess. (`_shape_check` asserts fed-token count and cache
   length at every n; it never failed in any run below.)
5. **Pure host-side Python/dispatch overhead** is larger on the n=1 path than n>1.
   **Predicts:** the anomaly shows in `time_wall` (synchronized, host+GPU) but not in `time_cuda`
   (CUDA events, GPU-stream time — largely blind to host work that doesn't stall the queue).
   Ranked lowest because `measure_c.py` computes `b(k)` from `time_cuda` exclusively.

## 3. What the probe measures, and why it discriminates

| column | instrument | discriminates |
|---|---|---|
| `xf_gpu[n]` | transformer forward, n new tokens vs a warm cache, CUDA events | 1, 2 |
| `xf_wall[n]` | the same call, synchronized wall clock | 5 |
| `mm_proj[n]` | bare `torch.matmul`, `(n, hidden) x (hidden, hidden)` | 1 vs 2/4 |
| `mm_mlp[n]` | bare `torch.matmul`, `(n, hidden) x (hidden, intermediate)` | 1 vs 2/4 |

`n` sweeps **1, 2, 3, 4, 8, 16, 32** — `measure_c.py`'s k=2..8 window is k+1 = 3..9 tokens, sitting
inside this range, so the two instruments are comparable. If `xf_gpu` and **both** matmul controls
dip together, no transformer code is needed (hypothesis 1). If only `xf_gpu` dips, the cause is
transformer-specific (2, or 4 if the shape check had failed — it didn't). If the dip is in
`xf_wall` but not `xf_gpu`, it's host-side (5).

Guards matched to `measure_c.py` and reused, not reimplemented: `@torch.no_grad()` (trap #15),
`time_cuda`/`time_wall`/`warm_cache`/`burn_in`/`contention_check` imported directly from
`scripts/measure_c.py`, `_crop` from `specaudit/engine.py`, `_assert_placed` from
`specaudit/loading.py`, baseline re-measured **after** the sweep with drift reported (trap #16),
`max_memory_allocated` for the spill check (trap #13/#12), relative IQR on every timing, and the
same `RuntimeError` + message-match OOM catch (trap #14). `MIN_PLAUSIBLE_B`, `MAX_DRIFT`, and
`UNSTABLE_REL_IQR` are imported from `specaudit/trust.py` rather than re-declared, so the
"physically dubious" and "too noisy to trust" lines are the same lines the rest of the project
uses.

**One design fix mid-flight, kept in the script.** The first run's bare-matmul control measured
5–25%+ relative IQR because a single matmul at these shapes runs in tens of *microseconds* — near
the CUDA-event/launch-overhead noise floor, the same instability class `specaudit/trust.py` exists
to catch. `mm_step` now batches `--matmul-iters` (default 50) back-to-back calls into one timed
window; the caller divides by the count afterward. The verdict logic was also tightened: an early
version computed "dips" straight off the raw ratios and would have called a hypothesis-1 win on
data already flagged unstable two lines above it. `stable_dips()` now excludes any comparison
where either endpoint's rel-IQR exceeds `UNSTABLE_REL_IQR`, applying `specaudit/trust.py`'s own
rule ("a quantity is judged by the measurements it is computed from") to this probe's own output.

## 4. Runs, in order, and what each one changed

Machine: this repo's Tier L (RTX 3050 Laptop, 4.29 GB, sm_86). Model: `Qwen/Qwen2.5-0.5B-Instruct`
(fp16, cached locally, 1.0 GB resident). Context 128.

**Run 1** (`--repeats 30 --warmup 8 --burn-in 3`, pre-`matmul-iters` fix): drift −1.6% (steady),
but `mm_proj` rel-IQR ranged 5–25% and the un-gated verdict logic declared "REPRODUCES IN BARE
MATMUL" on top of data the same printout had just flagged unstable. This run is what exposed the
gating bug described in §3, not evidence for or against any hypothesis.

**Run 2** (`--repeats 60 --warmup 15 --burn-in 6 --matmul-iters 100`): drift **+34.5%**, rel-IQR up
to 82% on individual cells. The script's own drift guard (`>= MAX_DRIFT`) correctly refused to
produce a verdict: *"Baseline moved +34.5%... this run cannot discriminate the hypotheses."*
Investigating why turned up the actual cause: `nvidia-smi` showed a concurrently-running
**LM Studio** process holding the GPU at 30–44% utilization, clocks pinned near 950–1000 MHz
against a 2100 MHz maximum, sampled repeatedly over several seconds — sustained contention, not a
blip. This is trap #9 (`HANDOFF` §3, "one process on the GPU at a time, or the number means
nothing") reoccurring on a shared laptop rather than a shared Kaggle box. `contention_check`
(memory-based, via `mem_get_info`) did not catch it: LM Studio was not holding persistent VRAM at
the moment the probe loaded, only bursting compute utilization later — a real gap in a
memory-only contention check, noted here rather than patched, since the fix belongs to
`measure_c.py`'s shared instrument and that file is out of scope for this task.

**Run 3** (`--repeats 50 --warmup 12 --burn-in 15 --baseline-gb 0.83 --matmul-iters 80`, run after
confirming GPU utilization had returned to 0%): drift **−2.9%** (steady, passes). Most cells were
still 10–40% rel-IQR (LM Studio resumed mid-run) and `stable_dips()` excluded nearly everything.
Verdict: **NO STABLE ANOMALY** — no n>1 transformer forward, measured stably, fell below 0.98× the
n=1 baseline. `xf_gpu` was flat across the sweep (0.94× at n=32 for 32× the tokens fed).

**Run 4** (same settings, launched immediately after Run 3 in a fresh idle window): drift **+2.9%**
(steady, passes). One cell narrowly cleared the stability gate: `mm_proj` at n=4, ratio 0.838,
rel-IQR 4.7% (just under the 5% limit) against a 3.6%-IQR baseline. `xf_wall` at n=16 hit **122.5%**
rel-IQR in the same run — LM Studio again. The verdict logic correctly reported "REPRODUCES IN
BARE MATMUL" **given the data it was handed**, but this is a single marginal point sitting inside
a run with heavy contamination elsewhere, not a pattern — see §5.

**Run 5** (identical settings, `--matmul-iters 150`, launched in another confirmed-idle window):
drift **−1.5%** (steady, passes). Verdict: **NO STABLE ANOMALY** again — flat forward (0.93× at
n=32), no column producing a stable sub-threshold ratio at any n.

Raw JSON for the two clean-verdict-eligible runs with the final gating logic (3 and 5) and the
one intermediate run (4) is in `my results/probe_verify_cost_local.json` (overwritten per run;
the console transcripts above are the record of each).

## 5. Current read

**Three of five runs passed the drift gate** (3, 4, 5); two of those three (3 and 5) found no
stable dip anywhere, at any n, in either the transformer forward or either matmul control — the
forward cost was flat to within ~5–7% from n=1 to n=32, which leaves no room for a reliable
sub-unity signal to separate from measurement noise on this hardware. The third (run 4) produced
exactly one marginal, barely-stable data point (`mm_proj`@n=4) that is not corroborated by the
other two runs, by `mm_mlp` in the same run, or by `xf_gpu` in the same run. One point out of
three independent attempts, sitting a hair inside a 5% stability threshold in a session otherwise
riddled with 122% spikes, is not a replication — it is exactly what a noisy instrument produces by
chance one time in three.

**This machine cannot currently settle the question.** `nvidia-smi` confirms a second process
(LM Studio) intermittently claims 30–44% of this GPU throughout the session, which is trap #9 by
the letter of the project's own rule, and it explains both the 122% wall-clock spike in run 4 and
the generally elevated rel-IQR across every run compared to the idle-T4 baseline (~1–2%) `HANDOFF`
reports. Per `CONTEXT.md`, Tier L timings never count as a project result regardless of contention
— this exercise was scoped from the start as "does the mechanism exist at all," not "what is
`b(k)` here," and the honest answer to that narrower question is: **no reliable evidence for it
was found on this GPU and model, and the instrument correctly declined to overclaim from the noise
it did produce** (drift-gated verdicts, per-comparison stability gating, and an explicit "the
forward is flat, a dip has nowhere to hide" branch when appropriate).

**What this does *not* do:** it does not confirm hypothesis 1 (GEMV/GEMM), and it does not refute
it either. A flat, overhead-dominated forward at this small a model and this short a context is
itself consistent with hypothesis 3 (fixed per-call cost dominating arithmetic) independently
of whatever is or isn't true about GEMV vs GEMM — the two are not mutually exclusive, and this
probe's local run cannot separate a "no effect exists" world from a "the effect exists but this
GPU's ~35 ms of overhead per step is too large, and too noisy under contention, for a few-percent
arithmetic effect to surface" world. Distinguishing those needs either a quieter local session
(LM Studio closed, not attempted here — outside this task's file-access scope) or, better, the run
the project's own convention calls for: **the same probe, unmodified in its logic, against the
SpecKV or headline pair on Tier C**, where the sub-unity effect is actually observed in `b(k)` and
the GPU is not shared. `scripts/probe_verify_cost.py --model <target-name> --quantisation
<int8|fp16> --context 512` is that run, ready to go.

**Confidence, stated at the size the evidence supports:** low-to-none on hypothesis 1 from this
session specifically (one unreplicated marginal point against two clean nulls); unchanged from
before this probe on the underlying HANDOFF question (`b(k) < 1` on the T4 is still real,
unexplained, and this run neither strengthens nor weakens the GEMV/GEMM explanation for it). The
probe itself is the deliverable that carries forward — it is built, it runs, its guards fired
correctly on real contention this same session, and it is one flag away from the Tier C run that
would actually answer the question.

---

## Update, 28 August 2026 (later) — ask for the SLOPE, not the ratio

**`b(k)` is the wrong statistic to argue about, and the right one is already in the stored data.**
The literature's `+1` asserts that verification cost is **independent of k**. That is a claim
about a *slope*, and a slope needs no baseline — so it is immune to the one contamination that
makes `b` ambiguous.

### The problem with `b`

`[FACT]` `b(k) = t_verify(k) / t_target_1`. The denominator is a separate measurement, and on the
SpecKV pair at context 128 it reads **median 44.32 ms against its own minimum of 37.27 ms** — a
19% spread, `rel_iqr` 13.7%, and the run's own guard marked it `trustworthy: false`. Dividing by a
baseline inflated by 19% produces `b` deflated by 19%, which is most of the anomaly.

`[FACT]` Even on the clean run (context 512, `trustworthy: true`, `rel_iqr` 2.3%) the baseline's
median sits 1.8% above its own minimum, and `b(2)` = 0.951 — so **`b < 1` does survive there**,
by about 3–5% after any plausible baseline correction. `[OURS]` So the honest position on `b < 1`
itself is unchanged: leaning real, small, and resting on essentially one usable single-device run.

### The statistic that does not need the baseline

`[FACT]` `t_verify(k=8) / t_verify(k=2)` — verifying **9** tokens against **3**, a 3× increase in
work, measured by the same instrument in the same run:

| run | pair / quant | context | trustworthy | t_verify ratio for 3× the tokens |
|---|---|---|---|---|
| `c_headline.json` | headline / **fp16** | 128 | yes | **1.022×** |
| `c_headline.json` | headline / **fp16** | 512 | yes | **1.027×** |
| `c_speckv.json` | speckv / fp16 | 128 | no | 1.031× |
| `c_speckv.json` | speckv / fp16 | 512 | **yes** | **1.024×** |
| `c_speckv_split.json` | speckv / fp16 | 128 | no | 1.029× |
| `c_speckv_split.json` | speckv / fp16 | 512 | no | 1.205× |
| `c_headline_int8.json` | headline / **int8** | 128 | no | **1.189×** |
| `c_headline_int8.json` | headline / **int8** | 512 | **yes** | **1.187×** |

`[FACT]` **Every fp16 measurement: 3× the tokens costs +2.2% to +3.1%.** The one anomalous fp16
row (1.205×) is the split-device run at 512, which its own guard marked untrustworthy.
**Both INT8 measurements: +18.7% to +18.9%**, at two different contexts, both stable.

### What that settles, and what it does not

`[FACT]` **The literature's `+1` is essentially exact in fp16.** Tripling the verified token count
moves verification cost by under 3%. `[OURS]` This is the memory-bandwidth argument confirmed on
our own hardware: at batch 1 the forward is bound by streaming the weights, and the token count
barely enters. Both disputed papers assert it and neither measured it; it holds.

`[FACT]` **It is wrong by ~19% at INT8** — and the comparison that isolates the cause is
`c_headline.json` against `c_headline_int8.json`: **the same model pair, the same device, the same
contexts, differing only in quantisation**, giving **1.027×** and **1.187×**. `[OURS]` Nothing
else varies, so this is a property of the INT8 kernel, not of the pair, the width ratio or the
device — which is precisely the one-variable-at-a-time comparison this audit's earlier update
asked for, and it was already sitting in the stored data. The mechanism is not mysterious:
bitsandbytes dequantises per call, and dequantisation scales with the number of tokens while the
weight load does not.

`[OURS]` **This is why NFR-3's arithmetic uses measured `b(k)` and not `+1`.** On the headline
INT8 pair — the pair every headline number in this project is measured on — assuming `b = 1` would
overstate the improvement factor. That was already being done correctly; what is new is knowing
**why** the pair needs it and that fp16 pairs would not.

### Consequence for the `b(k) < 1` question

`[OURS]` The GEMV-vs-GEMM story predicted a **size-dependent** effect on the verification side.
The slope data says verification is **flat in k in fp16** — which is what the literature assumes
and the opposite of a chunk-size effect large enough to matter. So the remaining `b < 1` gap of
3–5% lives in the **baseline** (`t_target_1`), not in `t_verify`, and the question narrows again:
*why is a single-token forward measured a few percent slower than a three-token one?*

`[FACT]` **The link to the G1 48-token failure is severed.**
[`g1-token-horizon-2026-08-28.md`](g1-token-horizon-2026-08-28.md) is resolved and the cause is a
stopping-rule mismatch with no kernel involvement at all; its probe further showed a `k+1`-token
forward and a 1-token forward produce **identical tokens** with no cache in either. `[OURS]` The
two open items were filed as "the same suspect, twice". They were one **guess**, applied twice.
This one must now stand on its own evidence.

`[OURS]` **What would settle it:** `scripts/probe_verify_cost.py` on Tier C, which has still never
been run there — the existing run is Tier L under contention and is disqualified by trap #9. The
measurement to demand of it is now sharper than before: not `b`, but `t_target_1` against
`t_verify(k=2)` in the same sweep, with the baseline re-measured either side.
