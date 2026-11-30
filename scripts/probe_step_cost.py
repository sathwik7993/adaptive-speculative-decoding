"""Why is `c` 9x the parameter-count estimate? One decisive measurement.

M2's first result (27 Aug, Tesla T4): the headline pair's measured c is 0.619, against an
estimate of 0.07 taken from parameter counts. The SpecKV pair measured 0.584 against 0.386.
The estimator is not imprecise, it is measuring the wrong thing - and NFR-3's 1.5x gate
does not survive the correction, so the reason matters.

    pair       params    layers   MEASURED
    speckv      0.386     0.571      0.584
    headline    0.064     0.857      0.619

`[OURS]` Depth predicts the SpecKV pair to within 2%; parameter count is off by 51%. The
HYPOTHESIS that follows is that a batch-1 decode step is dominated by a fixed per-step,
per-layer cost - kernel launches, Python dispatch, cache bookkeeping - rather than by the
memory traffic of reading the weights. If so, a draft cannot be made cheap by making it
SMALL, only by making it SHALLOW, and the entire c-from-parameter-counts convention in the
speculative-decoding literature is unsound at batch 1.

Two ratios fitting is not a mechanism, so this script tests the hypothesis directly instead
of arguing for it.

THE TEST

    Time one decode step at batch sizes 1, 2, 4, 8, 16.

    Bandwidth-bound: the weights are read once per step regardless of batch, so a larger
    batch amortises them - time stays flat and THROUGHPUT rises linearly. Cost per step
    tracks parameter count, and the literature's estimator is right.

    Overhead-bound: the step costs the same because the work was never the bottleneck -
    time stays flat for a different reason, and the tell is that it stays flat even at
    batch 1 -> 2, where a bandwidth-bound model has spare capacity anyway.

`[OURS]` So flatness alone does not discriminate. The discriminator is WHERE the curve
breaks: an overhead-bound step stays flat far past the point where the arithmetic should
have started costing something, and its per-step time is close to a small multiple of the
layer count times a constant, independent of hidden size. Both models are therefore probed
together and their curves compared: the draft and the target differ ~6x in parameters and
~1.2x in depth, so bandwidth and overhead predict very different SHAPES.

    bandwidth-bound  ->  t_draft / t_target stays near the parameter ratio at every batch
    overhead-bound   ->  the ratio starts near the LAYER ratio and only falls toward the
                         parameter ratio once the batch is large enough to make the
                         arithmetic dominate

Run: python scripts/probe_step_cost.py --pair headline
"""
import argparse
import statistics
import sys

import torch

sys.path.insert(0, ".")
from specaudit.engine import _crop
from specaudit.loading import load_pair

sys.path.insert(0, "scripts")
from measure_c import PAIRS, burn_in, time_cuda, warm_cache

BATCHES = [1, 2, 4, 8, 16]


@torch.no_grad()
def probe(model, ids, batch, context, warmup, repeats):
    """One decode step at `batch`, against a warm cache of `context` tokens."""
    # The model's own device, not the default one: events and synchronize are per-device.
    device = next(model.parameters()).device
    wide = ids.to(device).repeat(batch, 1)
    past = warm_cache(model, wide)
    one = wide[:, -1:].contiguous()

    def run():
        model(input_ids=one, past_key_values=past, use_cache=True)
        _crop(past, context)

    stats = time_cuda(run, warmup, repeats, device=device)
    del past
    torch.cuda.empty_cache()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="headline", choices=sorted(PAIRS))
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--burn-in", type=float, default=4.0,
                    help="seconds of synthetic load per device before timing")
    args = ap.parse_args()

    draft_name, target_name, quant, estimate, label = PAIRS[args.pair]
    print("=" * 78)
    print("STEP-COST PROBE  -  %s  (%s)" % (args.pair, label))
    print("=" * 78)
    print("device : %s" % torch.cuda.get_device_name(0))

    pair = load_pair(draft_name, target_name, quantisation=quant)
    tok, draft, target = pair.tokenizer, pair.draft, pair.target

    d_layers = draft.config.num_hidden_layers
    t_layers = target.config.num_hidden_layers
    d_params = sum(p.numel() for p in draft.parameters())
    t_params = sum(p.numel() for p in target.parameters())
    layer_ratio = d_layers / t_layers
    param_ratio = d_params / t_params

    print("draft  : %-42s %2d layers, %.2fB params, on %s"
          % (draft_name, d_layers, d_params / 1e9, next(draft.parameters()).device))
    print("target : %-42s %2d layers, %.2fB params, on %s"
          % (target_name, t_layers, t_params / 1e9, next(target.parameters()).device))
    print()
    print("layer ratio     : %.3f     <- overhead-bound predicts this" % layer_ratio)
    print("parameter ratio : %.3f     <- bandwidth-bound predicts this" % param_ratio)
    print("plan estimate   : %.2f-%.2f" % estimate)
    print()

    for dev in {next(draft.parameters()).device, next(target.parameters()).device}:
        burn_in(dev, args.burn_in)

    base = tok("The capital of France is", return_tensors="pt").input_ids
    ids = base.repeat(1, args.context // base.shape[1] + 1)[:, :args.context].to("cuda")

    print("%6s  %12s  %12s  %9s  %14s  %14s"
          % ("batch", "draft ms", "target ms", "c", "draft tok/s", "target tok/s"))
    rows = []
    for batch in args.batches:
        try:
            d = probe(draft, ids, batch, args.context, args.warmup, args.repeats)
            t = probe(target, ids, batch, args.context, args.warmup, args.repeats)
        except RuntimeError as exc:
            if not any(s in str(exc) for s in ("out of memory", "CUBLAS_STATUS",
                                               "CUDA error")):
                raise
            print("%6d  out of memory - stopping the sweep here" % batch)
            torch.cuda.empty_cache()
            break
        c = d["median_ms"] / t["median_ms"]
        rows.append((batch, d["median_ms"], t["median_ms"], c))
        print("%6d  %12.3f  %12.3f  %9.3f  %14.1f  %14.1f"
              % (batch, d["median_ms"], t["median_ms"], c,
                 batch / (d["median_ms"] / 1000), batch / (t["median_ms"] / 1000)))

    if len(rows) < 2:
        print("\nNot enough points to conclude.")
        return

    print()
    print("-" * 78)
    print("VERDICT")
    print("-" * 78)

    # Scaling of the DRAFT from batch 1 to the largest batch that ran. Bandwidth-bound work
    # amortises: 16x the tokens for far less than 16x the time. Overhead-bound work does the
    # same thing for a different reason, so this is reported, not used as the discriminator.
    first, last = rows[0], rows[-1]
    growth = last[1] / first[1]
    span = last[0] / first[0]
    print("draft step time grew %.2fx while batch grew %.0fx" % (growth, span))

    # The discriminator: where does c sit, and does it MOVE toward the parameter ratio as
    # the batch grows? Overhead is per-step and does not amortise with batch, so its share
    # shrinks as real arithmetic is added.
    c_lo, c_hi = rows[0][3], rows[-1][3]
    print("c at batch %d = %.3f ;  c at batch %d = %.3f" % (first[0], c_lo, last[0], c_hi))
    print("layer ratio %.3f | parameter ratio %.3f" % (layer_ratio, param_ratio))

    def closer(value):
        return "LAYER" if abs(value - layer_ratio) < abs(value - param_ratio) else "PARAM"

    print()
    print("at batch %d, c is closer to the %s ratio" % (first[0], closer(c_lo)))
    print("at batch %d, c is closer to the %s ratio" % (last[0], closer(c_hi)))
    print()
    moved = (c_lo - c_hi) / max(1e-9, c_lo - param_ratio) if c_lo > param_ratio else 0.0
    if closer(c_lo) == "LAYER" and c_hi < c_lo - 0.02:
        print("OVERHEAD-BOUND at batch 1, CONFIRMED. c starts near the layer ratio and")
        print("falls %.0f%% of the way toward the parameter ratio as the batch grows -" % (100 * moved))
        print("which is what a fixed per-step cost does when real arithmetic is added")
        print("alongside it. A draft is made cheap by being SHALLOW, not by being SMALL,")
        print("and c-from-parameter-counts is unsound at batch 1.")
    elif closer(c_lo) == "PARAM":
        print("BANDWIDTH-BOUND. c already sits near the parameter ratio at batch 1, so the")
        print("literature's estimator is sound here and the gap between estimate and")
        print("measurement has some other cause. Do NOT report a launch-overhead story.")
    else:
        print("INCONCLUSIVE. c is near the layer ratio but does not fall as the batch")
        print("grows. That is consistent with overhead, and also with the target being")
        print("equally overhead-bound. Probe a deeper batch range or a third model before")
        print("claiming a mechanism.")


if __name__ == "__main__":
    main()
