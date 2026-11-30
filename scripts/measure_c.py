"""M2 action 5 - MEASURE `c`, the draft/target cost ratio, instead of estimating it.

Every improvement-factor number in this project rests on `c`, and `c` has never been
measured. plan/04 section 3 takes 0.33-0.39 for the Llama-3.2 1B->3B pair from parameter
counts; plan/13 section 4.6 lists that as the first caveat on E0.2's whole verdict, because
the wall-clock table there moves with it.

WHAT THE LITERATURE ASSUMES, AND WHAT THIS CHECKS

    IF(k) = E[L] / (k*c + 1)

The `+ 1` is the target's verification pass, charged as if verifying k+1 tokens costs the
same as decoding 1. That is the standard memory-bandwidth argument and it is plausible -
but it is an assumption, stated nowhere as measured, and it sits under every speedup claim
in both disputed papers. So this measures three things, not one:

    t_draft     one draft token, warm cache          -> c    = t_draft / t_target_1
    t_target_1  one target token, warm cache         -> the AR baseline step
    t_verify(k) target over k+1 tokens, warm cache   -> b(k) = t_verify(k) / t_target_1

and reports the honest form

    IF(k) = E[L] / (k*c + b(k))

If b(k) is 1.0 the literature's formula is safe and we have measured that it is. If b(k)
grows with k, every published IF is optimistic by exactly the amount it grows, and that is
a result rather than a caveat.

TWO COSTS, DELIBERATELY BOTH REPORTED

    c_raw     forward pass only. Comparable with the literature's c.
    c_engine  specaudit.draft.propose end to end - forward, float32 softmax, entropy, and
              the (V,) device-to-host copy per token. What OUR engine actually pays.

They are not the same number and conflating them would overstate our own throughput.

INSTRUMENTS (HANDOFF section 6, all three learned the hard way)

    timing   CUDA events for GPU-only work; synchronised perf_counter where CPU work is
             part of the cost being measured (c_engine). Never bare wall-clock.
    memory   max_memory_allocated + reset_peak_memory_stats, never mem_get_info (trap #13).
    fit      allocator peak vs device total, never absence of an OOM (trap #12).

WHERE THIS MAY RUN

    Tier C (Kaggle T4), one process on the GPU, through the notebook UI - trap #2 and
    trap #9. Tier L is disqualified twice over: sm_86 vs sm_75 kernel incomparability
    (plan/04 section 5) and the WDDM host-RAM spill that collapses throughput ~25x with no
    exception raised (trap #12). --pair tier-l is allowed here ONLY as a smoke test and
    labels its own output unusable.

Run: python scripts/measure_c.py --pair speckv --k 2 4 6 8
"""
import argparse
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, ".")
from specaudit.draft import propose as draft_propose
from specaudit.engine import _crop
from specaudit.loading import load_pair
from specaudit.trust import assess

# plan/04 section 3. `estimate` is the parameter-count figure this script exists to replace.
PAIRS = {
    "speckv":     ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct",
                   "fp16", (0.33, 0.39), "SpecKV reproduction"),
    # INT8 target, NOT fp16. plan/04 section 3: "Qwen2.5-7B must be INT8 on a T4: FP16 is
    # 15.2 GB and leaves no room for the draft or KV cache." Loading it fp16 on a 2xT4 box
    # does not fail - it silently shards across both cards and every forward crosses PCIe.
    #
    # `[FACT]` 28 Aug: bitsandbytes INT8 CANNOT DELIVER THAT on Kaggle. bitsandbytes 0.50.x
    # needs torch >= 2.11 for its compiled kernels and Kaggle ships 2.10.0+cu128, so it
    # prints "Skipping import of cpp extensions", the quantizer never engages, and the 7B
    # materialises in FP16 - dying at `Loading weights: 329/339` with 14.40 GiB resident,
    # 130 MiB short. Twice, identically (runs at 00:09 and 10:27, versions 3 and 5).
    #
    # `[OURS]` Hence a PRE-QUANTISED INT8 checkpoint. This keeps plan/04's requirement
    # exactly - Qwen2.5-7B at INT8, not a retreat to 4-bit - and deletes the step that
    # fails, since nothing is quantised at load time. The difference to declare in the
    # write-up: GPTQ-Int8 is a different scheme from bitsandbytes LLM.int8(), so this `c`
    # is INT8-by-GPTQ. That is not a preference; it is the only INT8 route this stack runs.
    # `[FACT]` 28 Aug, later the same day: the pre-quantised route is ALSO blocked.
    # `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8` needs optimum + gptqmodel>=7.0.0, and gptqmodel
    # 7.x has no wheel for Kaggle's platform - pip tries to build from source and fails with
    # "Getting requirements to build wheel did not run successfully".
    #
    # `[OURS]` So the target goes back to the fp16 repo quantised on load, with the ONE
    # change that matters: bitsandbytes is now pinned BELOW 0.50 whenever torch < 2.11
    # (`_pip_for` in the session script), which is the version constraint that silently
    # disabled the quantizer, and its int8 kernel is exercised by a functional probe before
    # any step runs. If that probe fails, the step SKIPS - it no longer proceeds to load
    # 14.4 GB of fp16 and die 130 MiB from the end.
    "headline":   ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct",
                   "int8", (0.07, 0.07), "C3 headline pair"),
    # plan/04 section 3 specifies GPTQ 4-bit for the target, NOT fp16: compression is
    # confound #6, and Acceptance Dynamics' own target is GPTQ-quantised. TheBloke's repo
    # is public, so this pair does not need meta-llama gated access.
    "acceptance": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TheBloke/Llama-2-7B-Chat-GPTQ",
                   "gptq", (0.56, 0.56), "Acceptance Dynamics reproduction"),
    # Smoke tests only. Tier L timings never appear in results (plan/04 section 5).
    "tier-l":     ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct",
                   "nf4", (0.33, 0.39), "Tier L - NOT A RESULT"),
    # A model against ITSELF. c must come out at 1.0 and b(k) must be the honest cost of
    # k+1 tokens over 1 - so this validates the harness, not the pair. If c_raw is not
    # ~1.0 here, the timing code is wrong and no other number it prints can be trusted.
    "self":       ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
                   "fp16", (1.00, 1.00), "harness self-check - NOT A RESULT"),
}
NOT_A_RESULT = ("tier-l", "self")

# plan/13 section 4.2. Recomputing that table against a measured c is the point of this run.
E_L_FIXED_4 = 3.73     # SpecKV's fixed gamma=4 baseline
E_L_SPECKV = 5.82      # SpecKV-fast
K_BAR_SPECKV = 7.87    # recovered in E0.2 from their released data, not taken from the paper


# Relative IQR above this means the GPU is not holding still. On an idle T4 a decode step
# repeats to within ~1-2%; anything near 10% is contention or thermal throttling, and every
# ratio computed from it inherits the wobble.
UNSTABLE_REL_IQR = 0.05


def _stats(samples):
    """Median and IQR. A mean over GPU timings is hostage to one scheduler hiccup.

    `rel_iqr` is the point of this function as much as the median: it is what separates
    "the code is wrong" from "the machine is busy", and those two have identical symptoms.
    """
    ordered = sorted(samples)
    n = len(ordered)
    median = statistics.median(ordered)
    iqr = ordered[int(0.75 * n)] - ordered[int(0.25 * n)]
    return {
        "median_ms": median,
        "iqr_ms": iqr,
        "rel_iqr": iqr / median if median else float("inf"),
        "min_ms": ordered[0],
        "n": n,
    }


def time_cuda(fn, warmup, repeats, device=None):
    """GPU time via CUDA events. Correct for pure device work, and blind to CPU work -
    which is exactly why c_engine is NOT measured with this.

    `device` is REQUIRED to be right when the pair is split across two cards. Events are
    created on the current device and `torch.cuda.synchronize()` syncs only the current
    device, so timing a model on cuda:1 from a cuda:0 context measures the wrong stream and
    returns numbers that look ordinary. Everything below therefore runs inside an explicit
    device context.
    """
    with torch.cuda.device(device if device is not None else torch.cuda.current_device()):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
    return _stats(samples)


def time_wall(fn, warmup, repeats, device=None):
    """Synchronised wall-clock, for costs that include CPU work (the float32 softmax on
    host, the per-token (V,) device-to-host copy). Trap #9 applies with full force."""
    with torch.cuda.device(device if device is not None else torch.cuda.current_device()):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    return _stats(samples)


@torch.no_grad()
def burn_in(device, seconds=4.0):
    """Drive the clocks up before measuring anything.

    `[OURS]` A T4 idles at a low SM clock and takes seconds of sustained load to boost. The
    28 Aug session ran its harness self-check FIRST, on a cold card, and got 15.6% and 28%
    repeat spread - INCONCLUSIVE, on a harness already known good. Per-measurement warmup
    does not fix this: it is a handful of iterations, over before the clock responds. So the
    card is loaded deliberately, once, before the first timing.
    """
    x = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        x = torch.mm(x, x).clamp_(-1.0, 1.0)
    torch.cuda.synchronize(device)
    del x
    torch.cuda.empty_cache()


@torch.no_grad()
def warm_cache(model, ids):
    """A cache holding exactly ids.shape[1] tokens, as a real decode step would see."""
    return model(input_ids=ids, use_cache=True).past_key_values


def contention_check(baseline_gb):
    """Trap #9 cost this project a 3-4x timing error once already. mem_get_info is the
    wrong instrument for HEADROOM (trap #13) but it is the right one here: before we
    allocate anything, device usage above the platform's own floor means somebody else is
    on the GPU.

    That floor is not zero everywhere. A headless T4 sits at ~0 GB; this Windows laptop
    holds ~0.83 GB for the display driver before any of our code runs (plan/04 section 3
    budgets against 4.29 - 0.83). Hence --baseline-gb: hard-coding one machine's floor
    would either cry wolf on Tier L or stay silent on Tier C, and the second is worse.
    """
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 1e9
    print("device            : %s" % torch.cuda.get_device_name(0))
    print("VRAM total        : %.2f GB" % (total / 1e9))
    print("used before load  : %.2f GB   (platform baseline allowed: %.2f GB)"
          % (used, baseline_gb))
    if used > baseline_gb + 0.30:
        print()
        print("!! %.2f GB is in use before this script allocated anything, against a"
              % used)
        print("!! declared baseline of %.2f GB. Another process is on the GPU."
              % baseline_gb)
        print("!! Trap #9: timings taken under contention have been wrong by 3-4x in this")
        print("!! project, enough to invert a conclusion. Clear the GPU and re-run.")
        print("!! Do not report anything printed below.")
        print()
    return used, total / 1e9


@torch.no_grad()
def measure_context(tok, draft, target, base, context, args):
    """All timings at one context length. Returns the row, prints as it goes.

    THE no_grad IS LOAD-BEARING, and its absence is not a slow leak you can ignore.
    Without it every forward builds an autograd graph, and the warm KV cache holds
    references into it - so the graph is never collected and the cache accumulates one
    iteration's activations per repeat. On a 15.6 GB T4 that filled the device before the
    first timing came out, with an 8.9 GB pair that fits three times over. `engine.py` and
    `draft.py` both carry this decorator; the harness that times them did not.
    """
    target_dev = next(target.parameters()).device
    draft_dev = next(draft.parameters()).device
    ids = base.repeat(1, context // base.shape[1] + 1)[:, :context].to(target_dev)
    ids_draft = ids.to(draft_dev)
    one = torch.tensor([[int(base[0, -1])]], device=target_dev)
    one_draft = one.to(draft_dev)
    # `propose` feeds only the suffix its cache does not cover, so it needs one token more
    # than the cache holds - exactly the engine's steady state, where the cache ends at the
    # committed prefix and the newly emitted token has not been attended to yet.
    ids_plus = torch.cat([ids_draft, one_draft], dim=1)
    torch.cuda.empty_cache()
    for dev in {draft_dev, target_dev}:
        torch.cuda.reset_peak_memory_stats(dev)

    # The regression gate for the paragraph above. A decorator is easy to drop in a
    # refactor and the symptom is a confusing OOM three functions away, not a failure here.
    assert not torch.is_grad_enabled(), \
        "grad is enabled inside measure_context: the KV caches will retain the autograd " \
        "graph and the device will fill before any timing is produced"

    weights_gb = sum(torch.cuda.memory_allocated(d)
                     for d in {draft_dev, target_dev}) / 1e9
    draft_past = warm_cache(draft, ids_draft)
    target_past = warm_cache(target, ids)
    for dev in {draft_dev, target_dev}:
        burn_in(dev, args.burn_in)
    # Printed BEFORE any timing, so a memory anomaly is visible as an anomaly rather than
    # surfacing later as an OOM that invites a wrong explanation.
    print()
    print("weights resident  : %.2f GB" % weights_gb)
    print("after warm caches : %.2f GB   (context %d)"
          % (sum(torch.cuda.memory_allocated(d)
                 for d in {draft_dev, target_dev}) / 1e9, context))

    def step(model, past, n, token=None):
        """One incremental forward of n tokens against a cache of `context`, with the cache
        cropped back afterwards so every repeat sees byte-identical state. `_crop` is the
        engine's own rollback, so this times the path the engine really walks."""
        def run():
            model(input_ids=(token if token is not None else one).repeat(1, n),
                  past_key_values=past, use_cache=True)
            _crop(past, context)
        return run

    t_draft = time_cuda(step(draft, draft_past, 1, one_draft),
                        args.warmup, args.repeats, device=draft_dev)
    t_target_1 = time_cuda(step(target, target_past, 1), args.warmup, args.repeats,
                           device=target_dev)
    c_raw = t_draft["median_ms"] / t_target_1["median_ms"]

    print()
    print("-" * 78)
    print("context %d tokens" % context)
    print("-" * 78)
    print("%-34s %8.3f ms  (IQR %5.1f%% of median)"
          % ("draft, 1 token", t_draft["median_ms"], 100 * t_draft["rel_iqr"]))
    print("%-34s %8.3f ms  (IQR %5.1f%% of median)"
          % ("target, 1 token  [AR baseline]", t_target_1["median_ms"],
             100 * t_target_1["rel_iqr"]))
    print("%-34s %8.3f      estimate was %.2f-%.2f"
          % ("c_raw = t_draft / t_target_1", c_raw, *args.estimate))

    def propose_run(k):
        """Full proposal cost: forward + float32 softmax + entropy + one (V,)
        device-to-host copy PER TOKEN. Measured against a WARM cache - passing
        past_key_values=None would recompute the whole prefix on every call and inflate
        c_engine several-fold, which is a cost the engine does not actually pay."""
        def run():
            proposal = draft_propose(draft, ids_plus, k, past_key_values=draft_past)
            _crop(proposal.past_key_values, context)
        return run

    per_k = {}
    for k in args.k:
        t_verify = time_cuda(step(target, target_past, k + 1), args.warmup,
                             args.repeats, device=target_dev)
        # Wall-clock, not CUDA events: the host copy and the numpy work are CPU-side and
        # events cannot see them.
        t_propose = time_wall(propose_run(k), max(2, args.warmup // 3),
                              max(10, args.repeats // 5), device=draft_dev)
        per_k[k] = {
            "t_verify": t_verify,
            "t_propose": t_propose,
            "b": t_verify["median_ms"] / t_target_1["median_ms"],
            "c_engine": (t_propose["median_ms"] / k) / t_target_1["median_ms"],
        }

    print()
    # THE BASELINE IS MEASURED TWICE, and this is not belt-and-braces.
    # Every b(k) divides by t_target_1, which was timed BEFORE the k sweep. If the GPU's
    # clocks drift between the two - and they ramp under sustained load - that drift lands
    # in every ratio, systematically and invisibly. The 27 Aug T4 run produced b(k) < 1 for
    # the SpecKV pair at every k, which says verifying nine tokens is cheaper than
    # verifying one. That is either drift or a real kernel-selection effect (a 1-token
    # forward takes a GEMV path; k+1 tokens takes a small GEMM, which can be faster), and
    # only a second baseline can tell them apart.
    t_target_after = time_cuda(step(target, target_past, 1), args.warmup, args.repeats,
                               device=target_dev)
    drift = (t_target_1["median_ms"] - t_target_after["median_ms"]) / t_target_1["median_ms"]

    print()
    print("%-34s %8.3f ms  (IQR %5.1f%% of median)"
          % ("target, 1 token  [re-measured]", t_target_after["median_ms"],
             100 * t_target_after["rel_iqr"]))
    print("%-34s %+8.1f%%   %s"
          % ("baseline drift over the sweep", 100 * drift,
             "clocks steady" if abs(drift) < 0.03 else "CLOCKS MOVED"))

    print()
    print("%4s  %11s  %10s  %13s  %9s"
          % ("k", "verify ms", "b(k)", "propose/tok", "c_engine"))
    print("%4s  %11s  %10s  %13s  %9s" % ("", "", "lit. = 1", "ms", ""))
    for k in args.k:
        r = per_k[k]
        print("%4d  %11.3f  %10.3f  %13.3f  %9.3f"
              % (k, r["t_verify"]["median_ms"], r["b"],
                 r["t_propose"]["median_ms"] / k, r["c_engine"]))

    # `c` and `b(k)` are judged SEPARATELY (specaudit.trust). They share a process and a
    # baseline but not their inputs, and a verdict about one was previously discarding the
    # other: a self-check that measured a known 1.0 ratio as 1.010 reported INCONCLUSIVE
    # because two verification timings were noisy.
    trust = assess(draft_rel_iqr=t_draft["rel_iqr"],
                   target_rel_iqr=t_target_1["rel_iqr"],
                   verify_rel_iqr={k: per_k[k]["t_verify"]["rel_iqr"] for k in args.k},
                   b_values={k: per_k[k]["b"] for k in args.k},
                   drift=drift)

    print()
    print("%-12s %-14s %s" % ("quantity", "verdict", "why"))
    print("%-12s %-14s %s" % ("c", "TRUSTWORTHY" if trust.c.ok else "NOT TRUSTWORTHY",
                              "; ".join(trust.c.reasons) or "inputs stable, baseline steady"))
    print("%-12s %-14s %s" % ("b(k)", "TRUSTWORTHY" if trust.b.ok else "NOT TRUSTWORTHY",
                              "; ".join(trust.b.reasons) or "inputs stable, values plausible"))

    sub_unity = [k for k in args.k if per_k[k]["b"] < 0.98]
    drifting = abs(drift) >= 0.03
    if sub_unity:
        print()
        print("!! b(k) < 1 at k = %s: verifying k+1 tokens measured CHEAPER than decoding"
              % ", ".join(str(k) for k in sub_unity))
        print("!! one token, which cannot be true of the work done.")
        if drifting:
            print("!! The baseline moved %+.1f%% across the sweep, which explains it."
                  % (100 * drift))
            print("!! ARTEFACT: the ratios inherit the drift. Re-run on steady clocks.")
        else:
            print("!! The baseline held to %+.1f%%, so drift does NOT explain it."
                  % (100 * drift))
            print("!! Candidate real cause: a 1-token forward takes a GEMV path while k+1")
            print("!! tokens takes a small GEMM, and the GEMM is better occupied. If that")
            print("!! holds, the literature's `+1` term is CONSERVATIVE, not optimistic -")
            print("!! a finding in its own right. Confirm before reporting either way.")

    worst_b = max(per_k[k]["b"] for k in args.k)
    print()
    if not trust.b.ok:
        print("b(k) reaches %.3f, but it is NOT TRUSTWORTHY above - do not report it."
              % worst_b)
    elif worst_b <= 1.05:
        print("b(k) <= 1.05 at every k: the literature's `+1` term is SOUND for this pair")
        print("on this device - now measured rather than assumed.")
    else:
        print("b(k) reaches %.3f. The `+1` in IF(k) = E[L]/(k*c+1) UNDERSTATES the"
              % worst_b)
        print("verification pass by %.0f%%, so every IF computed with it - SpecKV's and"
              % ((worst_b - 1) * 100))
        print("our own plan/13 section 4.2 table - is optimistic by at least that much.")

    nearest = lambda want: min(args.k, key=lambda x: abs(x - want))
    print()
    print("E0.2 recomputed with the MEASURED c   (plan/13 section 4.2 assumed 0.33-0.39)")
    print("%-26s %10s %10s %9s" % ("", "lit. form", "honest", "delta"))
    for name, e_l, k_used in (("fixed gamma=4", E_L_FIXED_4, 4),
                              ("SpecKV-fast (k_bar=7.87)", E_L_SPECKV, K_BAR_SPECKV)):
        b = per_k[nearest(k_used)]["b"]
        lit = e_l / (k_used * c_raw + 1.0)
        honest = e_l / (k_used * c_raw + b)
        print("%-26s %10.3f %10.3f %8.1f%%"
              % (name, lit, honest, (honest / lit - 1) * 100))

    fixed = E_L_FIXED_4 / (4 * c_raw + per_k[nearest(4)]["b"])
    fast = E_L_SPECKV / (K_BAR_SPECKV * c_raw + per_k[nearest(8)]["b"])
    print()
    print("SpecKV-fast vs fixed gamma=4 on measured c: %+.1f%%" % ((fast / fixed - 1) * 100))
    print("E0.2 reported -2.6% to +1.4% across the ESTIMATED range.")

    # Per device: with a split pair the interesting peak is the TARGET's card, and a
    # single summed number would hide which card is under pressure.
    peaks = {str(d): torch.cuda.max_memory_allocated(d) / 1e9
             for d in {draft_dev, target_dev}}
    peak = max(peaks.values())
    print()
    print("allocator peak    : %s   (trap #13: this, never mem_get_info)"
          % ", ".join("%s %.2f GB" % (d, v) for d, v in sorted(peaks.items())))
    if peak > args.device_total_gb:
        print()
        print("!! SPILLED. %.2f GB allocated on a %.2f GB device, and no OutOfMemoryError"
              % (peak, args.device_total_gb))
        print("!! was raised - trap #12, the driver paged to host RAM instead. EVERY timing")
        print("!! at this context length is contaminated and must be discarded. Reduce")
        print("!! --context or --k, or move to a device that fits the pair.")

    return {
        "t_draft": t_draft, "t_target_1": t_target_1, "c_raw": c_raw, "peak_gb": peak,
        "trustworthy": trust.c.ok,
        "c_trustworthy": trust.c.ok, "c_reasons": trust.c.reasons,
        "b_trustworthy": trust.b.ok, "b_reasons": trust.b.reasons,
        "baseline_drift": drift,
        "t_target_after": t_target_after,
        "per_k": {str(k): {"b": per_k[k]["b"], "c_engine": per_k[k]["c_engine"],
                           "t_verify_ms": per_k[k]["t_verify"]["median_ms"],
                           "t_propose_ms": per_k[k]["t_propose"]["median_ms"]}
                  for k in args.k},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="speckv", choices=sorted(PAIRS))
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--context", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--burn-in", type=float, default=4.0,
                    help="seconds of synthetic load per device before timing, to bring the "
                         "clocks up. 0 disables. A cold T4 gave 15-28%% repeat spread.")
    ap.add_argument("--baseline-gb", type=float, default=0.0,
                    help="VRAM the platform holds before our code runs. 0.0 on a headless "
                         "T4; pass 0.83 on the Windows Tier L laptop (plan/04 section 3).")
    ap.add_argument("--split-devices", action="store_true",
                    help="EXPERIMENTAL CONDITION, not an optimisation: put the draft on "
                         "cuda:1 and the target on cuda:0. Tests whether co-residency on "
                         "one card inflates c through shared HBM bandwidth and L2. The "
                         "resulting c compares two different dies with independent clocks, "
                         "so it is reported as its own condition and never mixed with "
                         "single-device numbers.")
    ap.add_argument("--json", default=None, help="write the raw measurements here")
    args = ap.parse_args()

    draft_name, target_name, quant, estimate, label = PAIRS[args.pair]
    args.estimate = estimate

    print("=" * 78)
    print("MEASURING c  -  %s  (%s, %s)" % (args.pair, label, quant))
    print("=" * 78)
    if args.pair == "tier-l":
        print()
        print(">> SMOKE TEST ONLY. Tier L timings never appear in results: sm_86 vs sm_75")
        print(">> kernel incomparability (plan/04 section 5), and past ~1024 tokens this")
        print(">> machine spills to host RAM with no exception raised (trap #12). A c")
        print(">> measured here would look plausible and be wrong by an order of magnitude.")
        print()
    if args.pair == "self":
        print()
        print(">> HARNESS SELF-CHECK. One model against itself, so the only correct answer")
        print(">> is c_raw ~ 1.0. Anything else means the timing code is wrong.")
        print()
    _, args.device_total_gb = contention_check(args.baseline_gb)

    places = {}
    if args.split_devices:
        count = torch.cuda.device_count()
        if count < 2:
            print("--split-devices needs 2 GPUs; this box has %d. Aborting rather than"
                  % count)
            print("silently falling back to one card - a fallback is how the headline")
            print("pair got sharded across two cards unnoticed in the first place.")
            return
        places = {"draft_device": "cuda:1", "target_device": "cuda:0"}
        print()
        print(">> SPLIT-DEVICE CONDITION: draft on cuda:1, target on cuda:0.")
        print(">> This is a CONTROLLED COMPARISON, not a speedup. `c` here is a ratio")
        print(">> across two dies with independent clocks and thermal states, so it is")
        print(">> only interpretable NEXT TO a single-device run of the same pair.")
        print()

    pair = load_pair(draft_name, target_name, quantisation=quant, **places)
    tok, draft, target = pair.tokenizer, pair.draft, pair.target
    print("draft             : %-40s on %s"
          % (draft_name, next(draft.parameters()).device))
    print("target            : %-40s on %s"
          % (target_name, next(target.parameters()).device))

    base = tok("The capital of France is", return_tensors="pt").input_ids
    results = {"pair": args.pair, "quantisation": quant, "estimate": list(estimate),
               "device": torch.cuda.get_device_name(0), "k": args.k, "contexts": {}}

    for context in args.context:
        try:
            results["contexts"][str(context)] = measure_context(
                tok, draft, target, base, context, args)
        except RuntimeError as exc:
            # Caught BROADLY on purpose. Running out of VRAM here has surfaced as at least
            # three different things: torch.OutOfMemoryError, torch.AcceleratorError
            # ("CUDA error: out of memory"), and a bare RuntimeError carrying
            # CUBLAS_STATUS_EXECUTION_FAILED from a gemm that could not get scratch space.
            # All three are RuntimeError subclasses; matching on the exact type misses two
            # of the three. And a refused allocation is the HONEST failure - the same
            # pressure absorbed silently by host RAM is trap #12, which corrupts the
            # timings instead of stopping them.
            text = str(exc)
            if not any(s in text for s in ("out of memory", "CUBLAS_STATUS",
                                           "CUDA error", "cudaError")):
                raise
            print()
            print("context %d: OUT OF MEMORY - %s" % (context, type(exc).__name__))
            print("  %s" % text.splitlines()[0][:110])
            print("Nothing is reported for this length. The CUDA context may now be")
            print("poisoned, so the sweep stops here rather than reporting suspect")
            print("timings for anything after it.")
            torch.cuda.empty_cache()
            break

    measured = [ctx for ctx in args.context if str(ctx) in results["contexts"]]
    if not measured:
        print()
        print("NOTHING MEASURED: the pair did not fit at any requested context length.")
        return

    print()
    print("=" * 78)
    cs = [results["contexts"][str(ctx)]["c_raw"] for ctx in measured]
    print("c_raw across contexts %s: %s"
          % (measured, ", ".join("%.3f" % v for v in cs)))
    if len(cs) > 1 and max(cs) / min(cs) > 1.15:
        print("c MOVES WITH CONTEXT by %.0f%%. It is not a constant of the pair, and any"
              % ((max(cs) / min(cs) - 1) * 100))
        print("single-number c - ours or the literature's - hides that.")
    if args.pair == "self":
        drift = max(abs(v - 1.0) for v in cs)
        # The self-check validates `c` and nothing else, so it asks about `c` only. A b(k)
        # warning is about a different measurement and must not reach this verdict.
        clean = all(results["contexts"][str(ctx)]["c_trustworthy"] for ctx in measured)
        print("HARNESS SELF-CHECK: worst deviation from c = 1.0 is %.3f" % drift)
        if drift <= 0.10 and clean:
            print("  PASS - the harness measures a known ratio correctly.")
        elif not clean:
            # The distinction that matters. A busy machine and a broken harness produce
            # the SAME symptom, and calling the first one the second sends whoever reads
            # this next hunting a defect that is not there.
            print("  INCONCLUSIVE - the timings `c` is computed from were flagged unstable")
            print("  above, so this says nothing about the harness. Re-run on an idle GPU.")
            print("  (A b(k) warning alone does NOT reach this branch: b(k) is a different")
            print("  measurement and the self-check does not validate it.)")
        else:
            print("  FAIL - timings were stable and the ratio is still off. The harness")
            print("  itself is wrong; fix it before trusting any pair.")
    if args.pair in NOT_A_RESULT:
        print("REMINDER: --pair %s. Nothing above may be reported." % args.pair)
    print("=" * 78)

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(results, handle, indent=2)
        print("written: %s" % args.json)


if __name__ == "__main__":
    main()
