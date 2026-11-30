"""Discriminating probe for `b(k) < 1` (HANDOFF section 5, "still open").

THE ANOMALY

`measure_c.py` reports `b(k) = t_verify(k) / t_target_1`, testing the literature's assumption
that verifying k+1 tokens costs the same as decoding one (`IF(k) = E[L]/(k*c + 1)`). Measured
`b(k)` comes back BELOW 1 on every clean SpecKV run to date (0.951-0.973 at k=2..8), with the
baseline held to <1% drift - so trap #16 (clock ramp) is excluded. `b(k) < 1` says verifying
MORE tokens costs LESS than decoding one, which cannot be true of the work done, unless the
1-token baseline is itself anomalously slow rather than the multi-token pass being anomalously
fast. `measure_c.py` (~line 382) names the leading suspect: a 1-token forward takes a memory-
bound GEMV path through each Linear layer, while a (k+1)-token forward takes a small GEMM that
occupies the SMs better - so the anomaly would be a property of matrix multiplication itself,
not of this project's engine.

This script does not re-measure `b(k)`. It builds an instrument that can tell the GEMV/GEMM
explanation apart from four rivals, by separating GPU time from wall time, sweeping far past
the k=2..8 window `measure_c.py` uses so the shape of the curve near n=1 is visible, and running
a bare `torch.matmul` control that contains no transformer code at all.

RANKED HYPOTHESES (Phase 3 of the diagnosing-bugs skill; see docs/ for the full writeup)

  1. GEMV->GEMM kernel-path switch in the model's own Linear layers (attention projections,
     MLP up/down). A (1, hidden) x (hidden, out) multiply is a matrix-VECTOR product; cuBLAS
     may select a different, less-occupied kernel/algorithm for it than for the (n>1, hidden)
     matrix-MATRIX product, making n=1 anomalously slow rather than n>1 anomalously fast.
     PREDICTS: a bare `torch.matmul` at the model's own weight shapes - no transformer code,
     no attention, no cache - shows the same disproportionate n=1 cost, in GPU time alone.

  2. A sequence-length==1-specific code path inside the attention implementation (SDPA backend
     selection, causal-mask construction, an incremental-decode fast path) costs MORE than the
     n>1 path, independent of any GEMV/GEMM arithmetic difference.
     PREDICTS: the anomaly appears in the full transformer forward but NOT (or much smaller) in
     the bare-matmul control, since the control never touches attention code.

  3. Per-call CUDA kernel-launch / dispatch overhead is roughly CONSTANT regardless of how many
     tokens are fed (same op graph, same number of kernel launches, just larger tensors), so it
     dominates at low n and flattens the curve as n grows past the point where arithmetic starts
     to matter. This is a real, well-known effect, but alone it predicts b(n) PLATEAUING near 1,
     not reliably falling BELOW 1 - so it is ranked as a contributing, not sufficient, cause.
     PREDICTS: GPU time is roughly flat across small n, then rises once n is large enough that
     per-token compute exceeds the fixed per-call cost; the transition point is visible in the
     1..32 sweep in a way two-point measurements (k=2 vs k=8) cannot show.

  4. `measure_c.py`'s own construction of the k+1-token forward is subtly wrong - e.g. an
     off-by-one that feeds fewer tokens than intended at larger k, or a stale `_crop` leaving
     the cache shorter than `context` so later calls do less real work.
     PREDICTS: this probe - written independently, feeding `n` new tokens against a cache
     pinned at `context` via the same `_crop` - reproduces the SAME qualitative anomaly using
     its own, differently-shaped sweep. If it does not reproduce here, the bug is specific to
     `measure_c.py`'s construction and this script should say exactly which shape assertion
     failed rather than guess.

  5. Pure HOST-side Python/dispatch overhead (list/tensor construction, `.repeat`, argument
     marshalling) is larger on the n=1 call path than the n>1 path.
     PREDICTS: the anomaly shows up in `time_wall` (host+GPU, synchronized) but NOT in
     `time_cuda` (CUDA events, GPU-stream time only - blind to host work that does not stall
     the queue). Ranked lowest because `measure_c.py` computes `b(k)` from `time_cuda`
     exclusively, and CUDA-event timing is largely insensitive to pure host overhead unless the
     GPU is actually starved waiting on the host - which hypothesis 3 already covers.

WHAT THIS SCRIPT MEASURES, AND WHY IT DISCRIMINATES

    xf_gpu[n]     transformer forward, n new tokens vs a warm cache, CUDA events   (1, 2)
    xf_wall[n]    the same call, synchronized wall clock                          (5)
    mm_proj[n]    bare torch.matmul at (n, hidden) x (hidden, hidden), CUDA events (1 vs 2/4)
    mm_mlp[n]     bare torch.matmul at (n, hidden) x (hidden, intermediate)        (1 vs 2/4)

n sweeps 1, 2, 3, 4, 8, 16, 32 - the k=2..8 window `measure_c.py` uses is k+1 = 3..9 tokens,
sitting inside this range, so the two instruments are directly comparable. If xf_gpu and BOTH
matmul controls dip the same way at the same n, the anomaly needs no transformer code at all
(hypothesis 1). If only xf_gpu dips, the cause is transformer-specific (hypothesis 2, or 4 if
this probe's own shapes turn out wrong - checked explicitly, see `_shape_check`). If the dip is
in xf_wall but not xf_gpu, it is host-side (hypothesis 5).

GUARDS (matched to scripts/measure_c.py, HANDOFF section 6 - reused, not reimplemented)

    @torch.no_grad()            load-bearing; see measure_c.py line ~226 and trap #15
    CUDA events                 time_cuda, imported from measure_c.py
    synchronize per device      inside time_cuda/time_wall's `with torch.cuda.device(...)`
    burn_in                     drives clocks up before the first timing (trap #19)
    baseline re-measured AFTER  the sweep, drift reported (trap #16 - this is the exact trap
                                 this whole investigation is downstream of)
    max_memory_allocated        never mem_get_info (trap #13); SPILL check vs device total
    relative IQR                every timing, reused from measure_c.py's `_stats`
    contention_check            refuses to vouch for timings taken under GPU contention (#9)
    RuntimeError + message      OOM wears three exception types (#14)

WHERE THIS RUNS

    Tier L (this machine, RTX 3050, 4.29 GB, sm_86) by default, with a small model, so it is
    actually run rather than shipped untested - see the run log in docs/. Per CONTEXT.md, Tier
    L timings never appear as a PROJECT RESULT (sm_86 vs sm_75 kernel incomparability): this
    run answers "does the mechanism exist at all", not "what is b(k) on the T4". `--model`,
    `--quantisation` and `--device` make the same probe runnable on Tier C against a pair from
    `measure_c.PAIRS`, which is the run that would actually confirm or refute the T4 numbers.

Run: python scripts/probe_verify_cost.py
     python scripts/probe_verify_cost.py --model meta-llama/Llama-3.2-3B-Instruct --context 512
"""
import argparse
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, ".")
from specaudit.engine import _crop
from specaudit.loading import _assert_placed, int8_config, nf4_config

sys.path.insert(0, "scripts")
from measure_c import burn_in, contention_check, time_cuda, time_wall, warm_cache
from specaudit.trust import MAX_DRIFT, MIN_PLAUSIBLE_B, UNSTABLE_REL_IQR

N_TOKENS = [1, 2, 3, 4, 8, 16, 32]


def load_model(name, device, quantisation):
    """One model, directly - not `load_pair`, which loads TWO copies and exists for the
    tokenizer-matching case. This probe studies one model's forward cost, not a pair's ratio,
    so a single copy is both correct and kinder to a 4.29 GB card.

    Reuses `specaudit.loading`'s device-placement guard (trap #17: a model too big for one
    card can be silently sharded, and the run succeeds wrongly) even though only one card is
    in play here - the assertion is cheap and the failure mode it catches is not.
    """
    tok = AutoTokenizer.from_pretrained(name)
    index = torch.device(device).index or 0
    if quantisation == "nf4":
        kwargs = {"quantization_config": nf4_config(), "device_map": {"": index}}
    elif quantisation == "int8":
        kwargs = {"quantization_config": int8_config(), "device_map": {"": index}}
    else:
        kwargs = {"dtype": torch.float16}
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if "device_map" not in kwargs:
        model = model.to(device)
    model = model.eval()
    _assert_placed(model, name, device)
    return tok, model


def xf_step(model, past, n, one, context):
    """One transformer forward of n new tokens against a cache pinned at `context`, cropped
    back afterwards so every repeat and every n sees byte-identical starting state. This is
    the exact shape `measure_c.py`'s `step()` builds for `t_target_1` (n=1) and `t_verify(k)`
    (n=k+1) - written fresh here (hypothesis 4's discriminator: an independent construction
    either reproduces the anomaly or it does not)."""
    def run():
        model(input_ids=one.repeat(1, n), past_key_values=past, use_cache=True)
        _crop(past, context)
    return run


def mm_step(a, w, iters):
    """Bare matmul, no transformer code, no attention, no cache. The hypothesis-1 control.

    A single (n<=32, ~1000) x (~1000, ~5000) fp16 matmul on this GPU runs in tens of
    MICROSECONDS - close enough to the CUDA-event/launch overhead floor that a lone call is
    noise, not signal (first attempt at this probe measured 5-25% relative IQR on exactly
    this control, the same instability trust.py exists to catch). `iters` back-to-back calls
    inside one timed window amortise that floor the way `measure_c.py`'s real forwards never
    need to - the caller divides by `iters` afterward to get back a per-call estimate.
    """
    def run():
        for _ in range(iters):
            torch.matmul(a, w)
    return run


def _scale_stats(stats, iters):
    """Per-call time after `mm_step` batched `iters` calls into one timed window. `rel_iqr`
    is a ratio and is unaffected by the division; `n` (repeat count) is also unaffected."""
    return dict(stats, median_ms=stats["median_ms"] / iters, iqr_ms=stats["iqr_ms"] / iters,
               min_ms=stats["min_ms"] / iters)


def _shape_check(one, n, context, past):
    """Hypothesis 4's discriminator, made concrete: assert the call this probe times is the
    call it claims to time, rather than trusting the closure that built it."""
    fed = one.repeat(1, n)
    assert fed.shape == (1, n), "fed %s new tokens, expected %d" % (tuple(fed.shape), n)
    assert past.get_seq_length() == context, (
        "cache holds %d tokens before this step, expected exactly %d - a stale crop would "
        "make later n cheaper than they should be" % (past.get_seq_length(), context))


@torch.no_grad()
def sweep(model, tok, device, context, n_tokens, warmup, repeats, burn_in_seconds,
          matmul_iters):
    """All timings at one context length. Mirrors `measure_c.py.measure_context`'s guard
    order: empty the allocator, reset peak stats, assert grad is off, THEN build the warm
    cache and burn in, THEN time - so a memory anomaly is visible before any OOM would hide it.
    """
    base = tok("The capital of France is", return_tensors="pt").input_ids.to(device)
    ids = base.repeat(1, context // base.shape[1] + 1)[:, :context]
    one = ids[:, -1:].contiguous()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    # The regression gate for the no_grad decorator above (trap #15): a dropped decorator
    # surfaces three functions away as a confusing OOM, not as a failure here.
    assert not torch.is_grad_enabled(), \
        "grad is enabled inside sweep(): the warm KV cache will retain the autograd graph"

    weights_gb = torch.cuda.memory_allocated(device) / 1e9
    past = warm_cache(model, ids)
    burn_in(device, burn_in_seconds)
    print()
    print("weights resident  : %.2f GB" % weights_gb)
    print("after warm cache  : %.2f GB   (context %d)"
          % (torch.cuda.memory_allocated(device) / 1e9, context))

    hidden = model.config.hidden_size
    intermediate = getattr(model.config, "intermediate_size", hidden * 4)
    # Constant "weight" matrices, built once - the control's analogue of the model's own
    # weights, which do not change size across n either.
    w_proj = torch.randn(hidden, hidden, device=device, dtype=torch.float16)
    w_mlp = torch.randn(hidden, intermediate, device=device, dtype=torch.float16)
    print("matmul control    : proj (n, %d)x(%d, %d)   mlp (n, %d)x(%d, %d)"
          % (hidden, hidden, hidden, hidden, hidden, intermediate))

    rows = {}
    for n in n_tokens:
        _shape_check(one, n, context, past)
        xf_gpu = time_cuda(xf_step(model, past, n, one, context), warmup, repeats,
                           device=device)
        xf_wall = time_wall(xf_step(model, past, n, one, context), max(2, warmup // 3),
                            max(10, repeats // 4), device=device)
        a = torch.randn(n, hidden, device=device, dtype=torch.float16)
        mm_proj = _scale_stats(
            time_cuda(mm_step(a, w_proj, matmul_iters), warmup, repeats, device=device),
            matmul_iters)
        mm_mlp = _scale_stats(
            time_cuda(mm_step(a, w_mlp, matmul_iters), warmup, repeats, device=device),
            matmul_iters)
        del a
        rows[n] = {"xf_gpu": xf_gpu, "xf_wall": xf_wall, "mm_proj": mm_proj, "mm_mlp": mm_mlp}
        print("%4d tokens  done" % n)

    # THE BASELINE IS MEASURED TWICE - the exact discriminator trap #16 was missing. Every
    # ratio below divides by rows[1]; if the GPU's clock drifted across the sweep, that drift
    # would land in every one of them, indistinguishably from a real effect.
    xf_gpu_after = time_cuda(xf_step(model, past, 1, one, context), warmup, repeats,
                             device=device)
    drift = ((rows[1]["xf_gpu"]["median_ms"] - xf_gpu_after["median_ms"])
             / rows[1]["xf_gpu"]["median_ms"])

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    return rows, drift, xf_gpu_after, peak_gb


def _fmt(stat):
    return "%8.3f ms (%4.1f%%)" % (stat["median_ms"], 100 * stat["rel_iqr"])


def report(rows, drift, xf_gpu_after, peak_gb, device_total_gb, n_tokens):
    base_gpu = rows[1]["xf_gpu"]["median_ms"]
    base_proj = rows[1]["mm_proj"]["median_ms"]
    base_mlp = rows[1]["mm_mlp"]["median_ms"]

    print()
    print("=" * 100)
    print("%5s  %-18s  %-18s  %-18s  %-18s  %7s  %7s  %7s"
          % ("n", "xf gpu", "xf wall", "matmul proj", "matmul mlp",
             "xf rat", "proj rat", "mlp rat"))
    for n in n_tokens:
        r = rows[n]
        rat_xf = r["xf_gpu"]["median_ms"] / base_gpu
        rat_proj = r["mm_proj"]["median_ms"] / base_proj
        rat_mlp = r["mm_mlp"]["median_ms"] / base_mlp
        print("%5d  %-18s  %-18s  %-18s  %-18s  %7.3f  %7.3f  %7.3f"
              % (n, _fmt(r["xf_gpu"]), _fmt(r["xf_wall"]), _fmt(r["mm_proj"]),
                 _fmt(r["mm_mlp"]), rat_xf, rat_proj, rat_mlp))
    print("=" * 100)
    print("ratios are median_ms(n) / median_ms(n=1) for that column; IQR is relative to the")
    print("column's own median. 'xf' = transformer forward (CUDA-event GPU time); 'wall' =")
    print("the same call, synchronized wall clock; 'proj'/'mlp' = bare torch.matmul controls.")

    print()
    print("%-34s %8.3f ms  (IQR %5.1f%% of median)"
          % ("xf, n=1  [re-measured after sweep]", xf_gpu_after["median_ms"],
             100 * xf_gpu_after["rel_iqr"]))
    print("%-34s %+8.1f%%   %s"
          % ("baseline drift over the sweep", 100 * drift,
             "clocks steady" if abs(drift) < MAX_DRIFT else "CLOCKS MOVED"))
    print("%-34s %.2f GB of %.2f GB%s"
          % ("allocator peak", peak_gb, device_total_gb,
             "  !! SPILLED (trap #12)" if peak_gb > device_total_gb else ""))

    unstable = []
    for n in n_tokens:
        for col in ("xf_gpu", "xf_wall", "mm_proj", "mm_mlp"):
            if rows[n][col]["rel_iqr"] > UNSTABLE_REL_IQR:
                unstable.append("%s@n=%d (%.1f%%)" % (col, n, 100 * rows[n][col]["rel_iqr"]))
    print()
    if unstable:
        print("!! UNSTABLE (rel IQR > %.0f%%): %s" % (100 * UNSTABLE_REL_IQR, ", ".join(unstable)))
        print("!! Ratios built from these are noise, not signal - re-run on an idle GPU.")
    else:
        print("all timings stable: rel IQR <= %.0f%% everywhere." % (100 * UNSTABLE_REL_IQR))

    # --- the discriminating verdict ---
    print()
    print("-" * 100)
    print("VERDICT")
    print("-" * 100)

    drifting = abs(drift) >= MAX_DRIFT
    if drifting:
        print("Baseline moved %+.1f%% across the sweep (limit %.0f%%). Trap #16 applies: any"
              % (100 * drift, 100 * MAX_DRIFT))
        print("sub-unity ratio below is CONFOUNDED by clock drift and this run cannot")
        print("discriminate the hypotheses. Re-run on steadier clocks before reading further.")
        return

    threshold = MIN_PLAUSIBLE_B  # 0.98 - reused: the same "physically dubious" line trust.py draws

    def stable_dips(col):
        """n where median_ms(n)/median_ms(1) < threshold AND both n=1 and n's own
        measurement are individually stable. An unstable point is excluded, not counted as
        a dip either way - trust.py's rule applied here: a quantity is judged by the
        measurements it is computed from, and noise is not evidence of anything."""
        dips, excluded = [], []
        base_ok = rows[1][col]["rel_iqr"] <= UNSTABLE_REL_IQR
        for n in n_tokens:
            if n == 1:
                continue
            ok = base_ok and rows[n][col]["rel_iqr"] <= UNSTABLE_REL_IQR
            ratio = rows[n][col]["median_ms"] / rows[1][col]["median_ms"]
            if not ok:
                excluded.append(n)
            elif ratio < threshold:
                dips.append(n)
        return dips, excluded

    dips_xf, excl_xf = stable_dips("xf_gpu")
    dips_proj, excl_proj = stable_dips("mm_proj")
    dips_mlp, excl_mlp = stable_dips("mm_mlp")
    dips_wall, excl_wall = stable_dips("xf_wall")

    print("baseline held to %+.1f%% (< %.0f%% limit): drift does not explain what follows."
          % (100 * drift, 100 * MAX_DRIFT))
    print("(dips are counted only where BOTH the n=1 baseline and n's own timing were")
    print(" stable, per column; an unstable point is excluded, not counted either way)")
    print()
    print("xf (GPU)    dips below %.2f at n = %-14s  excluded as noisy: %s"
          % (threshold, dips_xf or "none", excl_xf or "none"))
    print("xf (wall)   dips below %.2f at n = %-14s  excluded as noisy: %s"
          % (threshold, dips_wall or "none", excl_wall or "none"))
    print("matmul proj dips below %.2f at n = %-14s  excluded as noisy: %s"
          % (threshold, dips_proj or "none", excl_proj or "none"))
    print("matmul mlp  dips below %.2f at n = %-14s  excluded as noisy: %s"
          % (threshold, dips_mlp or "none", excl_mlp or "none"))
    print()

    # Flat-within-noise is itself informative (probe_step_cost.py's C5 finding, seen again
    # here from a different angle): if xf_gpu barely moves at all from n=1 to the largest n
    # that ran, the transformer forward is overhead-dominated at this scale and any dip
    # below 1.0 is more likely measurement wobble around a flat line than a genuine
    # sub-unity effect - which is a THIRD possible read this script must not suppress.
    xf_growth = rows[max(n_tokens)]["xf_gpu"]["median_ms"] / base_gpu
    flat = xf_growth < 1.15

    if not dips_xf:
        print("NO STABLE ANOMALY on this device/model: no n>1 transformer forward, measured")
        print("stably, came in below %.0f%% of the n=1 baseline." % (100 * threshold))
        if flat:
            print("The forward time is essentially FLAT from n=1 to n=%d (%.2fx growth for"
                  % (max(n_tokens), xf_growth))
            print("a %dx increase in tokens fed) - consistent with probe_step_cost.py's C5"
                  % max(n_tokens))
            print("finding that batch/step-1 decode cost is overhead-, not arithmetic-,")
            print("bound at this scale. A flat line has no room for a reliable sub-unity")
            print("dip to stand out from noise, on this GPU and this model.")
        print("This does not clear the T4 finding - different silicon (sm_86 vs sm_75), a")
        print("different model, a different scale - it only says the anomaly is not")
        print("universal, or is too small to separate from noise here. Re-run on Tier C")
        print("against the pairs that showed b(k) < 1 before concluding either way.")
    elif dips_proj or dips_mlp:
        print("REPRODUCES IN BARE MATMUL: the dip at n = %s appears in torch.matmul alone,"
              % sorted(set(dips_proj) | set(dips_mlp)))
        print("with no transformer code, no attention, no KV cache involved. HYPOTHESIS 1")
        print("(GEMV -> GEMM kernel-path switch) is SUPPORTED: something about matrix-vector")
        print("vs matrix-matrix multiplication on this device makes n=1 disproportionately")
        print("slow. Hypotheses 2 and 4 (transformer- or harness-specific) are NOT needed to")
        print("explain the anomaly, though they are not thereby ruled out as ALSO present.")
        if dips_wall:
            print("The dip also shows in wall-clock time, so it is not purely a host-")
            print("dispatch artefact (hypothesis 5 alone does not fit either).")
    else:
        print("TRANSFORMER-SPECIFIC (tentatively): the dip at n = %s is stable in the full" % dips_xf)
        print("forward but NEITHER bare-matmul control shows a stable dip at the same n.")
        print("HYPOTHESIS 1 is NOT SUPPORTED by this run - whatever makes n=1 slow needs the")
        print("surrounding transformer code (cache bookkeeping, attention-mask construction,")
        print("an SDPA backend choice keyed on sequence length: hypothesis 2), or is specific")
        print("to how this probe builds the call (hypothesis 4 - but `_shape_check` passed at")
        print("every n above, so the shapes fed were exactly as intended).")
        if not dips_wall:
            print("It also does not show in wall-clock time, which is odd for a GPU-side")
            print("kernel effect and worth re-running before trusting this branch.")
        if flat:
            print("Caution: the forward time is nearly flat (%.2fx over %dx the tokens), so"
                  % (xf_growth, max(n_tokens)))
            print("this 'dip' is a small wobble on a flat line, not a large effect - treat")
            print("this branch as a lead to re-run with more repeats, not a settled result.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="single model to probe. Small by default so this runs on a 4.29 GB "
                         "card; pass a Tier C pair member (e.g. "
                         "meta-llama/Llama-3.2-3B-Instruct) to re-run this on a T4.")
    ap.add_argument("--quantisation", default="fp16", choices=["fp16", "nf4", "int8"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--n-tokens", type=int, nargs="+", default=N_TOKENS)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--burn-in", type=float, default=4.0,
                    help="seconds of synthetic load before timing (trap #19); 0 disables")
    ap.add_argument("--baseline-gb", type=float, default=0.0,
                    help="VRAM the platform holds before this script runs; 0.0 headless, "
                         "pass ~0.83 on the Windows Tier L laptop (plan/04 section 3)")
    ap.add_argument("--matmul-iters", type=int, default=50,
                    help="matmuls batched into one timed window for the bare-matmul control "
                         "(see mm_step) - a single call at these shapes is microseconds, "
                         "close enough to CUDA-event/launch-overhead noise to be unreliable")
    ap.add_argument("--json", default=None, help="write the raw measurements here")
    args = ap.parse_args()

    print("=" * 100)
    print("PROBE: is b(k) < 1 a GEMV/GEMM kernel-path effect, or something else?")
    print("=" * 100)
    print("torch    : %s" % torch.__version__)
    _, device_total_gb = contention_check(args.baseline_gb)

    tok, model = load_model(args.model, args.device, args.quantisation)
    params = sum(p.numel() for p in model.parameters())
    print("model    : %-42s %.2fB params (%s) on %s"
          % (args.model, params / 1e9, args.quantisation, args.device))
    print("n tokens : %s" % args.n_tokens)
    print("context  : %d" % args.context)

    try:
        rows, drift, xf_gpu_after, peak_gb = sweep(
            model, tok, args.device, args.context, args.n_tokens, args.warmup, args.repeats,
            args.burn_in, args.matmul_iters)
    except RuntimeError as exc:
        # Broadly, on purpose - OOM wears three exception types on this project (trap #14).
        text = str(exc)
        if not any(s in text for s in ("out of memory", "CUBLAS_STATUS", "CUDA error",
                                       "cudaError")):
            raise
        print()
        print("OUT OF MEMORY at context=%d: %s" % (args.context, text.splitlines()[0][:110]))
        print("Nothing is reported. Reduce --context, --n-tokens, or use a smaller --model.")
        return

    report(rows, drift, xf_gpu_after, peak_gb, device_total_gb, args.n_tokens)

    if args.json:
        payload = {
            "model": args.model, "quantisation": args.quantisation, "context": args.context,
            "n_tokens": args.n_tokens, "drift": drift, "peak_gb": peak_gb,
            "device_total_gb": device_total_gb,
            "rows": {str(n): {col: {k: v for k, v in stat.items()}
                              for col, stat in r.items()}
                    for n, r in rows.items()},
            "xf_gpu_after": xf_gpu_after,
        }
        with open(args.json, "w") as handle:
            json.dump(payload, handle, indent=2)
        print()
        print("written: %s" % args.json)


if __name__ == "__main__":
    main()
