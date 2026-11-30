"""E1 / G1 - the correctness gate. plan/06 section 10: 100% exact-match at T=0, HARD HALT.

Speculative decoding is lossless by construction, so anything below 100% is a bug in our
code, not a property of the models. plan/11 section 4 says the likely culprit is KV
rollback - but ADR-0004 showed a shipped generation_config produces an identical symptom
and is a 30-second check, so verify the config before hunting the cache.

Run: python scripts/g1_exact_match.py [--pair small]
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from functools import partial

from specaudit.draft import propose as draft_propose
from specaudit.engine import generate
from specaudit.equivalence import compare, noise_floor_for
from specaudit.loading import load_pair

PAIRS = {
    # plan/04 section 3: Tier L development pair. SpecKV's own pair, in a compression
    # level SpecKV profiled. Budgeted at 3.0-3.2 GB against 3.47 GB free.
    "tier-l": ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "nf4"),
    "small":  ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "fp16"),
}

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Q: What is 17 times 24? A: Let's think step by step.",
    "Explain why the sky appears blue:",
    "Write a haiku about winter:",
    "The three laws of thermodynamics are",
    "import numpy as np\ndef softmax(x):",
    "Q: If a train travels 60 km in 45 minutes, what is its speed? A:",
]


def vram():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9, total / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="tier-l", choices=sorted(PAIRS))
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--noise-floor", type=float, default=None,
                    help="override the measured inter-path noise floor")
    args = ap.parse_args()

    draft_name, target_name, quant = PAIRS[args.pair]
    print("G1 exact-match gate")
    print("  draft  : %s" % draft_name)
    print("  target : %s" % target_name)
    print("  quant  : %s   k=%d   max_new_tokens=%d\n" % (quant, args.k, args.max_new_tokens))

    used_before, total = vram()
    t0 = time.time()
    pair = load_pair(draft_name, target_name, quantisation=quant)
    used_after, _ = vram()
    print("tokenizer identity : VERIFIED (FR-15)")
    print("generation_config  : neutralised (ADR-0004)")
    print("load time          : %.1fs" % (time.time() - t0))
    print("VRAM after load    : %.2f GB used of %.2f GB (weights ~%.2f GB)\n"
          % (used_after, total, used_after - used_before))

    floor = args.noise_floor or noise_floor_for(quant)
    # `[FACT]` The MODEL's ids, not the tokenizer's single one. Qwen2.5-0.5B-Instruct
    # declares [151645, 151643] here and 151645 there, emits the one the tokenizer does
    # not know about, and that mismatch is the whole of the "G1 fails at 48 tokens"
    # finding - see docs/audits/g1-token-horizon-2026-08-28.md.
    stop_ids = pair.target.generation_config.eos_token_id
    if stop_ids is None:
        stop_ids = pair.tokenizer.eos_token_id
    print("  stop ids: %s (tokenizer alone says %s)" % (stop_ids, pair.tokenizer.eos_token_id))
    print("noise floor        : %.3f (measured, ADR-0005)" % floor)
    print("")

    propose = partial(draft_propose, pair.draft)
    eos = pair.tokenizer.eos_token_id
    real_failures, ties, accepted, proposed, steps_total = 0, 0, 0, 0, 0

    print("%-44s %6s %8s %9s %7s" % ("PROMPT", "TOKENS", "MATCH", "TIE-GAP", "ACCEPT"))
    print("-" * 80)
    for text in PROMPTS:
        ids = pair.tokenizer(text, return_tensors="pt").input_ids.to("cuda")
        result = generate(propose, pair.target, ids, max_new_tokens=args.max_new_tokens,
                          k=args.k, rng=np.random.default_rng(0), eos_token_id=stop_ids)
        ours = [int(t) for t in result.tokens]

        reference = pair.target.generate(
            ids, max_new_tokens=len(ours), do_sample=False, repetition_penalty=1.0,
            pad_token_id=eos)
        expected = reference[0, ids.shape[1]:].tolist()

        report = compare(pair.target, ids, ours, expected, noise=floor)
        if report.exact:
            verdict, gap = "EXACT", ""
        elif report.length_mismatch:
            # Not a divergence: they agreed on every token both produced and stopped in
            # different places. Reported as itself, with no gap, because there is no
            # divergent position for a gap to describe.
            real_failures += 1
            verdict, gap = "STOP", "%d/%d" % report.length_mismatch
        elif report.tie_explained:
            ties += 1
            verdict, gap = "TIE", "%.5f" % report.gap
        else:
            real_failures += 1
            verdict, gap = "FAIL", "%.5f" % report.gap
        a = sum(int(s.n_accepted) for s in result.steps)
        accepted += a
        proposed += args.k * len(result.steps)
        steps_total += len(result.steps)
        print("%-44s %6d %8s %9s %6.1f%%"
              % (text[:42].replace(chr(10), " "), len(ours), verdict, gap,
                 100.0 * a / max(1, args.k * len(result.steps))))

    exact = len(PROMPTS) - ties - real_failures
    print(chr(10) + "=" * 80)
    print("EXACT-MATCH      : %.1f%% (%d/%d prompts)"
          % (100.0 * exact / len(PROMPTS), exact, len(PROMPTS)))
    print("TIE-ADJUSTED     : %.1f%% (%d/%d)  <- the gate (ADR-0005)"
          % (100.0 * (exact + ties) / len(PROMPTS), exact + ties, len(PROMPTS)))
    print("  divergences at tie-breakable positions: %d (not defects)" % ties)
    print("ACCEPTANCE RATE  : %.1f%% (%d of %d proposed)"
          % (100.0 * accepted / max(1, proposed), accepted, proposed))
    print("MEAN ACCEPTED    : %.2f tokens/step over %d steps"
          % (accepted / max(1, steps_total), steps_total))
    print("PEAK VRAM        : %.2f GB of %.2f GB" % (vram()[0], total))
    print("=" * 80)
    if real_failures:
        print("\nG1 FAILED - HARD HALT. Check generation_config first (ADR-0004), "
              "then KV rollback.")
        return 1
    print("\nG1 PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
