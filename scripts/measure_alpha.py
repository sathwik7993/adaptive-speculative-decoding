"""Measure E[L] and the acceptance rate on a real draft/target pair, and settle NFR-3.

WHY THIS MEASURES E[L] AND NOT JUST alpha
-----------------------------------------

The improvement factor is `IF(k) = E[L](k) / (k*c + b(k))`. Every term on the right is now
measured except `E[L]`, and `alpha` only ever entered as a way to *predict* `E[L]` when it
had not been measured, through the geometric model

    E[L](k) = (1 - alpha^(k+1)) / (1 - alpha)

which assumes each proposed token is accepted independently with the same probability.

`[OURS]` **This project has spent its whole life arguing that assumption is false.** H1a, C1
and the entire draft-signal audit rest on acceptance being *predictable* from draft-time
signals - which is precisely the claim that acceptance is not i.i.d. Feeding one alpha into
a geometric formula to obtain a verdict on NFR-3 would therefore contradict the project's
own hypothesis in the act of testing it.

So this script measures `E[L](k)` **directly** - it is an observable, one number per step -
and reports `alpha` as a derived summary. It then prints how far the geometric model's
prediction sits from the measurement. That gap is not noise to be smoothed over: it is a
first quantitative reading on how badly the i.i.d. assumption fails, on the same pair the
speedup claim is about.

HOW alpha IS ESTIMATED, AND THE TRAP IN THE OBVIOUS WAY
------------------------------------------------------

`scripts/g1_exact_match.py` prints `accepted / (k * steps)`. That is a fine progress
indicator and a **biased** estimator of alpha, because speculation stops at the first
rejection: a step that accepts 2 of 8 never evaluates the other 5, yet the denominator
charges for all 8. `[OURS]` The bias is downward and grows with k, which is the worst
possible direction here - it would make large k look worse than it is and bias the choice
of best-k, the exact quantity NFR-3 is defined at.

The estimator used here counts only tokens actually **evaluated**: a step accepting `j` of
`k` evaluated `j` tokens plus, if `j < k`, the one that was rejected.

    alpha_hat = sum(j) / sum(min(j + 1, k))

Run:
    python scripts/measure_alpha.py --pair headline --k 2 4 6 8
"""
import argparse
import json
import pathlib
import sys
import time
from functools import partial

import numpy as np
import torch

sys.path.insert(0, ".")
from specaudit.draft import propose as draft_propose      # noqa: E402
from specaudit.engine import generate                     # noqa: E402
from specaudit.loading import load_pair                   # noqa: E402

# Kept deliberately in step with scripts/measure_c.py's PAIRS. `[OURS]` The headline pair's
# target is INT8 because plan/04 section 3 requires it to fit one T4 - and because the c it
# is paired with (0.201) was measured in exactly that configuration. Measuring E[L] on a
# differently-quantised target and dividing by that c would be an instrument mismatch of the
# trap #17 family: internally consistent, and wrong.
PAIRS = {
    "headline": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "int8"),
    "speckv":   ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "nf4"),
    "small":    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "fp16"),
}

# `[OURS]` A PILOT set, not the M4 corpus. plan/06 section 6 names GSM8K, MATH, MT-Bench and
# HumanEval, and reports published E[L] differing by domain (0.914 reasoning vs 1.065 chat on
# their scale). A single pooled number would therefore hide the thing most likely to decide
# NFR-3, so these carry domain tags and are reported per domain as well as pooled. Treat the
# per-domain rows as indicative: four prompts is an estimate of a mean, not of a distribution.
PROMPTS = [
    ("math", "Q: If a train travels 60 km in 45 minutes, what is its speed in km/h? A:"),
    ("math", "Q: A shop sells pens at 3 for 12 rupees. How much do 10 pens cost? A:"),
    ("math", "Q: What is 17 times 24? A: Let's think step by step."),
    ("math", "Q: The sum of three consecutive integers is 72. What are they? A:"),
    ("code", "def fibonacci(n):"),
    ("code", "import numpy as np\ndef softmax(x):"),
    ("code", "class Stack:\n    def __init__(self):"),
    ("code", "# Return the longest common prefix of a list of strings.\ndef lcp(words):"),
    ("chat", "Explain why the sky appears blue:"),
    ("chat", "Write a haiku about winter:"),
    ("chat", "Summarise the causes of the French Revolution in three sentences:"),
    ("chat", "What advice would you give someone learning to cook for the first time?"),
    ("fact", "The three laws of thermodynamics are"),
    ("fact", "The capital of France is"),
    ("fact", "The main differences between TCP and UDP are"),
    ("fact", "Photosynthesis converts"),
    # `[OURS]` Prompts 17-32, added after v12. The FIRST SIXTEEN ARE UNCHANGED and in the
    # same order, so `--prompts 16` reproduces v12 exactly - the run is deterministic
    # (greedy, seeded), which makes that a real cross-session reproducibility check rather
    # than a courtesy. Appending rather than rewriting is the point: v12's estimand stays
    # available for comparison instead of being silently replaced by a wider one.
    ("math", "Q: A rectangle has perimeter 34 cm and width 6 cm. What is its area? A:"),
    ("math", "Q: What is 15% of 240? A:"),
    ("math", "Q: A car uses 7 litres per 100 km. How much for a 350 km trip? A:"),
    ("math", "Q: Solve for x: 4x - 7 = 21. A:"),
    ("code", "def binary_search(arr, target):"),
    ("code", "import json\ndef load_config(path):"),
    ("code", "# Reverse the words in a sentence, keeping punctuation attached.\ndef reverse_words(s):"),
    ("code", "class LinkedList:\n    def append(self, value):"),
    ("chat", "Describe the difference between weather and climate:"),
    ("chat", "Write a short thank-you note to a colleague who covered your shift:"),
    ("chat", "What are the trade-offs of working from home?"),
    ("chat", "Explain recursion to someone who has never programmed:"),
    ("fact", "The layers of the Earth's atmosphere are"),
    ("fact", "A relational database index speeds up queries because"),
    ("fact", "The primary colours of light are"),
    ("fact", "HTTP status codes in the 400 range indicate"),
]

# The measured Tier C values this script divides by. Defaults, not constants: both are
# overridable, and every printed IF names the c it used.
C_DEFAULT = 0.201                       # headline pair, INT8, T4, context 512, v11
B_MEASURED = {2: 1.2115, 4: 1.2005, 8: 1.4386}


def b_for(k):
    """b(k) at an arbitrary k, linearly interpolated between the three measured points.

    `[OURS]` Interpolation is honest here and extrapolation is not: b(k) is measured at
    k = 2, 4 and 8, so a k inside that range is bracketed by data. Beyond k = 8 the last
    measured value is HELD rather than extended, because b(k) is rising there and
    continuing the slope would invent a number that flatters nothing but is still invented.
    Every such k is flagged in the output.
    """
    ks = sorted(B_MEASURED)
    if k <= ks[0]:
        return B_MEASURED[ks[0]], k < ks[0]
    if k >= ks[-1]:
        return B_MEASURED[ks[-1]], k > ks[-1]
    for lo, hi in zip(ks, ks[1:]):
        if lo <= k <= hi:
            span = (k - lo) / (hi - lo)
            return B_MEASURED[lo] + span * (B_MEASURED[hi] - B_MEASURED[lo]), False
    raise AssertionError("unreachable")


def geometric_el(alpha, k):
    """The literature's model: E[L] = (1 - a^(k+1)) / (1 - a), the value this script tests."""
    if abs(alpha - 1.0) < 1e-12:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def solve_alpha(el, k):
    """The alpha the geometric model would need to produce this E[L]. Bisection; monotone."""
    lo, hi = 0.0, 1.0 - 1e-12
    if el <= 1.0:
        return 0.0
    if el >= k + 1 - 1e-9:
        return 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if geometric_el(mid, k) < el:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def vram():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9, total / 1e9


def run_k(pair, propose, k, prompts, max_new_tokens, eos):
    """One k across every prompt, keeping PROMPT IDENTITY on every step.

    `[OURS]` The per-prompt grouping is not bookkeeping, it is what makes an error bar
    possible. Steps within one prompt are strongly dependent - they share a context, a
    topic and a continuation - so treating 214 steps as 214 independent observations
    would understate the uncertainty badly. The bootstrap below resamples PROMPTS, which
    is the level at which the sampling actually happened.
    """
    by_prompt = []
    for index, item in enumerate(prompts):
        ids = pair.tokenizer(item["text"], return_tensors="pt").input_ids.to("cuda")
        result = generate(propose, pair.target, ids, max_new_tokens=max_new_tokens,
                          k=k, rng=np.random.default_rng(0), eos_token_id=eos)
        # n_accepted is a property of the step and is NOT affected by generate() truncating
        # the final step's emitted tokens against max_new_tokens - the step still ran in
        # full. Counting emitted tokens instead would bias E[L] downward at the tail.
        by_prompt.append({"index": index, "group": item["group"],
                          "label": item.get("label", item["group"]),
                          "source_index": item.get("source_index"),
                          "accepts": [int(s.n_accepted) for s in result.steps]})
    return by_prompt


def bootstrap_if(by_prompt, k, c, b, draws=4000, seed=0, gate=1.5):
    """Cluster bootstrap over PROMPTS. Returns (lo, hi) 95% intervals for E[L] and IF.

    `[OURS]` Reported because the pooled verdict on this pair sits within a few percent of
    NFR-3's threshold, and a pass quoted without an interval is exactly the kind of claim
    this project was set up to audit in other people's work. If the gate lies inside the
    interval, the measurement has not decided the gate - and that is a result worth having
    rather than a defect to hide.
    """
    rng = np.random.default_rng(seed)
    groups = [p["accepts"] for p in by_prompt if p["accepts"]]
    n = len(groups)
    els, ifs = [], []
    denom = k * c + b
    for _ in range(draws):
        pick = rng.integers(0, n, size=n)
        steps = [j for i in pick for j in groups[i]]
        el = sum(steps) / len(steps) + 1.0
        els.append(el)
        ifs.append(el / denom)
    q = lambda a, p: float(np.percentile(a, p))
    ifs = np.asarray(ifs)
    return ({"lo": q(els, 2.5), "hi": q(els, 97.5)},
            {"lo": q(ifs, 2.5), "hi": q(ifs, 97.5),
             # A GATE IS ONE-SIDED. NFR-3 asks "is IF at least 1.5", not "is IF different
             # from 1.5", so the quantity that answers it is the one-sided lower bound -
             # the 5th percentile - and the probability mass above the threshold.
             #
             # `[OURS]` Recorded because this was got WRONG first: v13 was reported NOT
             # DECIDED on the grounds that 1.5 fell inside the two-sided 95% interval, and
             # the correction was noticed only after the numbers were in hand. Changing a
             # statistical criterion after seeing that the change favours your result is
             # exactly the move this project criticises elsewhere, so the reasoning has to
             # stand on its own: NFR-3's wording is one-sided, it was one-sided before any
             # data existed, and the two-sided interval is still printed beside it so a
             # reader can apply whichever they think right.
             "one_sided_lo": q(ifs, 5.0),
             "p_above_gate": float((ifs > gate).mean()),
             # `[OURS]` A SECOND threshold, because the requirement and the question are
             # not the same. NFR-3 asks whether speculation is worth 1.5x; parity asks
             # whether it is worth doing at all. A cell below 1.5 is a cell that misses
             # a target; a cell below 1.0 is a cell where the technique makes the system
             # SLOWER, and only the second is a reason not to ship it there.
             "p_above_parity": float((ifs > 1.0).mean())})


def group_verdicts(raw, ks, c, gate=1.5):
    """Per-group best-fixed-k, each group judged at ITS OWN optimum.

    `raw` is `{k: [{group, label, accepts}, ...]}` - the structure written to
    `raw_by_prompt` - so this runs offline from a stored run.

    `[OURS]` NFR-3 is defined at best-fixed-k, and best-fixed-k is a property of the
    workload, not of the corpus it was averaged into. Optimal k falls as acceptance
    falls, so reading a weak category off the POOLED best k charges it for speculating
    deeper than it ever would have chosen to. That is the difference between "roleplay
    is a net loss" and "roleplay is a net loss at a depth the maths prompts picked" -
    and only the first is a claim about roleplay.
    """
    out = {}
    groups = sorted({p["group"] for k in ks for p in raw.get(k, [])})
    for g in groups:
        best = None
        for k in ks:
            members = [p for p in raw.get(k, []) if p["group"] == g]
            row = summarise([j for p in members for j in p["accepts"]], k)
            if row is None:
                continue
            b, _ = b_for(k)
            row["b"] = b
            row["IF"] = row["E_L"] / (k * c + b)
            row["n_prompts"] = len(members)
            if best is None or row["IF"] > best["IF"]:
                best = dict(row, best_k=k, members=members)
        if best is not None:
            _, best["IF_ci95"] = bootstrap_if(best.pop("members"), best["best_k"], c,
                                              best["b"], gate=gate)
            out[g] = best
    return out


def print_group_verdicts(raw, ks, c, gate=1.5):
    """The per-group table, at each group's own best-fixed-k. Used by both output paths."""
    verdicts = group_verdicts(raw, ks, c, gate=gate)
    if not verdicts:
        return verdicts
    print()
    print("-" * 78)
    print("PER-GROUP VERDICT, each group at ITS OWN best-fixed-k")
    print("-" * 78)
    print("%-13s %4s %6s %6s %7s %7s %17s %8s %8s"
          % ("group", "n", "best k", "steps", "E[L]", "IF", "95% CI", "P>1.5", "P>1.0"))
    for g, v in sorted(verdicts.items(), key=lambda kv: kv[1]["IF"]):
        ci = v["IF_ci95"]
        print("%-13s %4d %6d %6d %7.2f %7.3f  %6.3f - %-6.3f %7.1f%% %7.1f%%"
              % (g, v["n_prompts"], v["best_k"], v["steps"], v["E_L"], v["IF"],
                 ci["lo"], ci["hi"], 100 * ci["p_above_gate"],
                 100 * ci["p_above_parity"]))
    print()
    print("`[OURS]` Two thresholds, because they answer different questions. P>1.5 is")
    print("NFR-3: is the speedup worth the requirement. P>1.0 is PARITY: is speculating")
    print("faster than not speculating at all. A group below 1.5 misses a target; a group")
    print("below 1.0 makes the system slower, and only that second finding says the")
    print("technique should not be used there.")
    below = [g for g, v in verdicts.items() if v["IF_ci95"]["hi"] < 1.0]
    near = [g for g, v in verdicts.items()
            if v["IF"] < 1.0 <= v["IF_ci95"]["hi"]]
    print()
    if below:
        print("NET LOSS, whole interval below parity: %s" % ", ".join(sorted(below)))
        print("On this pair speculative decoding is SLOWER than plain decoding there.")
    elif near:
        print("BELOW PARITY on the point estimate, interval still reaching above 1.0: %s"
              % ", ".join(sorted(near)))
        print("`[OURS]` That is a lead, not a result. Report the interval, not the point.")
    else:
        print("Every group clears parity: speculation pays somewhere in each of them.")
    return verdicts


def summarise(accepts, k):
    """E[L] and alpha from a list of per-step accepted counts."""
    n_steps = len(accepts)
    if not n_steps:
        return None
    accepted = sum(accepts)
    # Only tokens the target actually scored. A step accepting j of k evaluated j tokens,
    # plus the rejected one when j < k. See the module docstring.
    evaluated = sum(min(j + 1, k) for j in accepts)
    el = accepted / n_steps + 1.0            # a step emits n_accepted + 1 tokens
    alpha = accepted / evaluated if evaluated else 0.0
    return {"k": k, "steps": n_steps, "accepted": accepted, "evaluated": evaluated,
            "E_L": el, "alpha_hat": alpha,
            "alpha_naive": accepted / (k * n_steps),
            "E_L_geometric": geometric_el(alpha, k),
            "alpha_implied": solve_alpha(el, k),
            "mean_accepted": accepted / n_steps}


def apply_template(tokenizer, prompts):
    """Wrap each prompt as a single user turn, with the generation prompt appended.

    `[FACT]` FR-15 verifies the draft and target share a tokenizer, so ONE template covers
    both paths. If they did not, templating would silently change what the draft proposes
    relative to what the target verifies, and acceptance would collapse for a reason that
    has nothing to do with the workload.
    """
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(
            "this tokenizer has no chat_template, so --chat-template cannot be honoured. "
            "Failing rather than silently measuring the raw prompts again: a flag that "
            "quietly does nothing produces two 'conditions' that are the same condition.")
    out = []
    for item in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["text"]}],
            tokenize=False, add_generation_prompt=True)
        out.append(dict(item, text=text, raw_text=item["text"]))
    return out


def dump(args, quant, prompts, prompt_set, rows, domain_rows, raw, partial):
    """The single place results are serialised, used by the per-k write and the final one."""
    payload = {"pair": args.pair, "quantisation": quant, "c": args.c,
               "c_source": args.c_source, "b_measured": B_MEASURED,
               "device": torch.cuda.get_device_name(0),
               "max_new_tokens": args.max_new_tokens,
               "prompt_set": prompt_set,
               "chat_template": bool(args.chat_template),
               "partial": partial,
               "k_completed": sorted(raw),
               "prompts": prompts,
               "per_k": rows,
               "per_group": {str(k): v for k, v in domain_rows.items()},
               # The per-step accepted counts, grouped by prompt. `[OURS]` Kept because v12
               # stored only summaries and the interval could not be recomputed afterwards
               # without paying for the whole run again.
               "raw_by_prompt": {str(k): v for k, v in raw.items()}}
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def reanalyse(args):
    """Re-emit the verdict tables from a stored run. Same code paths, no GPU."""
    data = json.loads(pathlib.Path(args.reanalyse).read_text(encoding="utf-8"))
    raw = {int(k): v for k, v in data["raw_by_prompt"].items()}
    if args.regroup == "label":
        raw = {k: [dict(p, group=p.get("label", p["group"])) for p in v]
               for k, v in raw.items()}
    c = args.c if args.c != C_DEFAULT else data["c"]
    print("=" * 78)
    print("REANALYSIS of %s" % args.reanalyse)
    print("=" * 78)
    print("pair %s (%s), device %s, c = %.3f [%s]"
          % (data["pair"], data["quantisation"], data["device"], c, data["c_source"]))
    print("no model was loaded; every number below comes from the stored per-step counts")
    print()
    print("%3s %7s %9s %10s %8s %11s %17s %9s"
          % ("k", "steps", "E[L]", "alpha", "b(k)", "IF", "95% CI (2-sided)", "P(IF>1.5)"))
    best = None
    for k in sorted(raw):
        accepts = [j for p in raw[k] for j in p["accepts"]]
        row = summarise(accepts, k)
        b, _ = b_for(k)
        row["IF"] = row["E_L"] / (k * c + b)
        _, row["IF_ci95"] = bootstrap_if(raw[k], k, c, b)
        print("%3d %7d %9.3f %10.4f %8.3f %11.3f %7.3f - %-7.3f %8.1f%%"
              % (k, row["steps"], row["E_L"], row["alpha_hat"], b, row["IF"],
                 row["IF_ci95"]["lo"], row["IF_ci95"]["hi"],
                 100 * row["IF_ci95"]["p_above_gate"]))
        if best is None or row["IF"] > best["IF"]:
            best = dict(row, k=k, b=b)
    print()
    ci = best["IF_ci95"]
    print("BEST-FIXED-K : k=%d, IF = %.3f" % (best["k"], best["IF"]))
    print("  one-sided 95%% lower bound  %.3f" % ci["one_sided_lo"])
    print("  P(IF > 1.5)                %.1f%%" % (100 * ci["p_above_gate"]))
    print("  two-sided 95%% CI           [%.3f, %.3f]" % (ci["lo"], ci["hi"]))
    print()
    if ci["one_sided_lo"] >= 1.5:
        print("NFR-3 : MET at the one-sided 95% level - MARGINALLY.")
        if ci["lo"] < 1.5:
            print("The two-sided interval still contains 1.5. Quote the interval, always.")
    else:
        print("NFR-3 : NOT DECIDED at the one-sided 95% level.")
    print_group_verdicts(raw, sorted(raw), c)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="headline", choices=sorted(PAIRS))
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--c", type=float, default=C_DEFAULT,
                    help="the measured draft/target cost ratio to divide by")
    ap.add_argument("--c-source", default="v11, headline INT8, T4, context 512",
                    help="printed next to every IF, so no number travels without provenance")
    ap.add_argument("--prompts", type=int, default=None, help="use only the first N prompts")
    ap.add_argument("--workloads", nargs="+", default=None, metavar="NAME",
                    help="use the plan/06 workloads instead of the built-in pilot set: "
                         "gsm8k, math (primary), mt_bench, humaneval (controls)")
    ap.add_argument("--per-workload", type=int, default=24,
                    help="prompts drawn from each workload (seeded, indices recorded); "
                         "0 means the WHOLE benchmark, which removes the sampling step "
                         "rather than making it larger")
    ap.add_argument("--group-by", choices=("workload", "label"), default="workload",
                    help="what the per-group tables break down by. `[OURS]` `label` is "
                         "for MT-Bench: it is eight categories, not a chat set, and its "
                         "weakest category (roleplay, IF 0.92) was measured on three "
                         "prompts drawn incidentally. Grouping by category makes each "
                         "cell a unit of analysis with its own best-k and its own "
                         "interval, instead of a footnote under a benchmark average.")
    ap.add_argument("--workload-seed", type=int, default=0)
    ap.add_argument("--chat-template", action="store_true",
                    help="wrap every prompt with the tokenizer's chat template. `[OURS]` The "
                         "models are Instruct variants and every measurement so far has fed "
                         "them raw continuations, which is off-distribution - and MT-Bench, "
                         "the one workload that fails NFR-3, is the one most penalised by "
                         "that. This flag exists to test that explanation, and it is applied "
                         "to ALL workloads rather than only the failing one: applying it "
                         "where the result is inconvenient and not elsewhere would make the "
                         "comparison unfalsifiable.")
    ap.add_argument("--json", default=None)
    ap.add_argument("--regroup", choices=("workload", "label"), default=None,
                    help="with --reanalyse, re-key the per-group tables by sub-label "
                         "instead of by the group the run recorded. `[OURS]` Free: it "
                         "asks a new question of data already paid for. MT-Bench's "
                         "categories were carried through the pipeline precisely so that "
                         "this would be possible without another GPU session.")
    ap.add_argument("--reanalyse", default=None, metavar="JSON",
                    help="recompute every verdict from a previous run's stored raw data, "
                         "with no GPU and no model. `[OURS]` This is the whole reason "
                         "`raw_by_prompt` is written: v12 stored summaries only, and when "
                         "the statistics needed correcting its numbers could not be "
                         "revisited without paying for the entire run again.")
    args = ap.parse_args()

    if args.reanalyse:
        return reanalyse(args)

    draft_name, target_name, quant = PAIRS[args.pair]
    if args.workloads:
        from specaudit.workloads import digest, load_all
        n_each = args.per_workload or None
        loaded = load_all(args.workloads, n_each, seed=args.workload_seed)
        # `group` is the unit the per-group table breaks down by. For the plan/06 run that
        # is the WORKLOAD, not the domain: gsm8k and math are both "math" domain but are
        # different benchmarks, and collapsing them would hide a disagreement between them.
        prompts = [{"text": p["text"],
                    "group": p["label"] if args.group_by == "label" else p["workload"],
                    "label": p["label"], "source_index": p["index"]} for p in loaded]
        prompt_set = "plan/06 workloads (%s), %s each, seed %d, grouped by %s, digest %s" % (
            ", ".join(args.workloads), n_each if n_each else "ALL",
            args.workload_seed, args.group_by, digest(loaded))
    else:
        chosen = PROMPTS[:args.prompts] if args.prompts else PROMPTS
        prompts = [{"text": t, "group": d, "label": d} for d, t in chosen]
        prompt_set = "built-in pilot set, %d prompts" % len(prompts)

    degenerate = draft_name == target_name

    print("=" * 78)
    print("MEASURING E[L] AND ACCEPTANCE  -  %s (%s target)" % (args.pair, quant))
    print("=" * 78)
    if degenerate:
        print("!! SELF-PAIR: the draft IS the target, so at temperature 0 it accepts")
        print("!! everything by construction and alpha is 1.0 as a matter of arithmetic,")
        print("!! not of measurement. Useful ONLY as a plumbing check. Every IF and every")
        print("!! NFR-3 verdict below is meaningless and must not be quoted.")
        print()
    print("draft             : %s" % draft_name)
    print("target            : %s" % target_name)
    print("prompt set        : %s" % prompt_set)
    print("prompts           : %d across %d groups, %d new tokens each"
          % (len(prompts), len({p["group"] for p in prompts}), args.max_new_tokens))
    print("k sweep           : %s" % ", ".join(str(k) for k in args.k))
    print("greedy            : temperature 0, the regime G1 verifies")

    used_before, total = vram()
    t0 = time.time()
    pair = load_pair(draft_name, target_name, quantisation=quant)
    used_after, _ = vram()
    print("device            : %s" % torch.cuda.get_device_name(0))
    print("load time         : %.1fs" % (time.time() - t0))
    print("weights resident  : %.2f GB of %.2f GB" % (used_after - used_before, total))
    print("tokenizer identity: VERIFIED (FR-15)")

    if args.chat_template:
        prompts = apply_template(pair.tokenizer, prompts)
        prompt_set += " + CHAT TEMPLATE"
        print("chat template     : APPLIED to every prompt (single user turn)")
        example = prompts[0]["text"]
        print("  example wrapper : %s" % repr(example[:96]))
    else:
        print("chat template     : not applied (prompts fed raw)")

    propose = partial(draft_propose, pair.draft)
    eos = pair.tokenizer.eos_token_id

    rows, domain_rows, raw = [], {}, {}
    for k in args.k:
        t = time.time()
        by_prompt = run_k(pair, propose, k, prompts, args.max_new_tokens, eos)
        raw[k] = by_prompt
        accepts = [j for p in by_prompt for j in p["accepts"]]
        row = summarise(accepts, k)
        row["seconds"] = time.time() - t
        rows.append(row)
        per_group = {}
        for p in by_prompt:
            per_group.setdefault(p["group"], []).extend(p["accepts"])
        domain_rows[k] = {d: summarise(a, k) for d, a in sorted(per_group.items())}
        print("  k=%-2d  %4d steps in %5.1f s  E[L]=%.3f  alpha=%.4f"
              % (k, row["steps"], row["seconds"], row["E_L"], row["alpha_hat"]), flush=True)
        # `[OURS]` Written after EVERY k, not once at the end. The plan/06 sweep is long
        # enough to run into STEP_TIMEOUT, and a run that dies holding all of its data is
        # how run 4 lost an entire session cap. A partial file with two of three k values
        # is a result; an empty one is a repeat of the run.
        if args.json:
            dump(args, quant, prompts, prompt_set, rows, domain_rows, raw, partial=True)

    print()
    print("-" * 78)
    print("MEASURED, per k")
    print("-" * 78)
    print("%3s %7s %9s %10s %11s %11s" % ("k", "steps", "E[L]", "alpha_hat",
                                          "alpha_naive", "mean_acc"))
    for r in rows:
        print("%3d %7d %9.3f %10.4f %11.4f %11.3f"
              % (r["k"], r["steps"], r["E_L"], r["alpha_hat"], r["alpha_naive"],
                 r["mean_accepted"]))
    print()
    print("`alpha_naive` is accepted/(k*steps), what g1_exact_match.py prints. It is biased")
    print("DOWNWARD because tokens after the first rejection are never evaluated; the gap")
    print("between the two columns is that bias, and it grows with k.")

    print()
    print("-" * 78)
    print("DOES THE GEOMETRIC MODEL HOLD?  (the i.i.d. assumption behind alpha)")
    print("-" * 78)
    print("%3s %11s %13s %9s %14s" % ("k", "E[L] meas.", "E[L] from a_hat", "error",
                                      "a implied by E[L]"))
    worst = 0.0
    for r in rows:
        err = r["E_L_geometric"] / r["E_L"] - 1.0
        worst = max(worst, abs(err))
        print("%3d %11.3f %13.3f %8.1f%% %14.4f"
              % (r["k"], r["E_L"], r["E_L_geometric"], 100 * err, r["alpha_implied"]))
    print()
    if worst < 0.05:
        print("The geometric model reproduces measured E[L] to within %.1f%% at every k."
              % (100 * worst))
        print("On this pair the i.i.d. approximation is adequate for IF arithmetic.")
    else:
        print("The geometric model is off by up to %.1f%%. Acceptance is NOT i.i.d. here,"
              % (100 * worst))
        print("which is what this project's own hypothesis predicts - so every IF quoted")
        print("from an alpha rather than from a measured E[L] carries that error.")
        print("Use the MEASURED E[L] column below. That is why this script measures it.")

    print()
    print("-" * 78)
    print("NFR-3:  IF(k) = E[L](k) / (k*c + b(k))   with c = %.3f  [%s]"
          % (args.c, args.c_source))
    print("-" * 78)
    print("%3s %9s %8s %10s %11s %17s %9s"
          % ("k", "E[L]", "b(k)", "k*c+b(k)", "IF", "95% CI (2-sided)", "P(IF>1.5)"))
    best = None
    for r in rows:
        b, extrapolated = b_for(r["k"])
        denom = r["k"] * args.c + b
        improvement = r["E_L"] / denom
        lit = r["E_L"] / (r["k"] * args.c + 1.0)
        el_ci, if_ci = bootstrap_if(raw[r["k"]], r["k"], args.c, b)
        flag = " *" if extrapolated else ""
        print("%3d %9.3f %8.3f%-2s %10.3f %11.3f %7.3f - %-7.3f %8.1f%%"
              % (r["k"], r["E_L"], b, flag, denom, improvement,
                 if_ci["lo"], if_ci["hi"], 100 * if_ci["p_above_gate"]))
        r.update({"b": b, "b_extrapolated": extrapolated, "IF": improvement, "IF_lit": lit,
                  "E_L_ci95": el_ci, "IF_ci95": if_ci})
        if best is None or improvement > best["IF"]:
            best = r
    print()
    print("The interval is a CLUSTER bootstrap over prompts, not over steps: steps within")
    print("one prompt share a context and are not independent observations.")
    if any(r["b_extrapolated"] for r in rows):
        print("  * b(k) held at the nearest measured k - b is measured at 2, 4 and 8 only.")

    print()
    print("BEST-FIXED-K : k=%d, IF = %.3f" % (best["k"], best["IF"]))
    gate = 1.5
    if degenerate:
        print("NFR-3 : NO VERDICT - this is a self-pair (see the banner at the top).")
        print("BEST-FIXED-K above is a plumbing check, not a result.")
    elif best["IF_ci95"]["one_sided_lo"] >= gate:
        print("NFR-3 (>= %.1fx at best-fixed-k) : **MET at the one-sided 95%% level**"
              % gate)
        print("  point estimate  %.3f  at k=%d" % (best["IF"], best["k"]))
        print("  one-sided 95%% lower bound  %.3f  (>= %.1f)"
              % (best["IF_ci95"]["one_sided_lo"], gate))
        print("  P(IF > %.1f)  %.1f%%   two-sided 95%% CI [%.3f, %.3f]"
              % (gate, 100 * best["IF_ci95"]["p_above_gate"],
                 best["IF_ci95"]["lo"], best["IF_ci95"]["hi"]))
        if best["IF_ci95"]["lo"] < gate:
            print("  NOTE: the TWO-SIDED interval still contains the gate. The gate is a")
            print("  one-sided requirement so the bound above is the right test, but this")
            print("  is a MARGINAL pass and must be quoted with its interval, never bare.")
    elif best["IF"] >= gate:
        print("NFR-3 (>= %.1fx at best-fixed-k) : **NOT DECIDED**  -  point estimate %.3f"
              % (gate, best["IF"]))
        print("clears %.1fx, but the one-sided 95%% lower bound is %.3f and P(IF>%.1f) is"
              % (gate, best["IF_ci95"]["one_sided_lo"], gate))
        print("only %.1f%%. `[OURS]` A point estimate above a threshold, with an interval"
              % (100 * best["IF_ci95"]["p_above_gate"]))
        print("reaching below it, is not a pass. More prompts would narrow this.")
    else:
        print("NFR-3 (>= %.1fx at best-fixed-k) : NOT MET  -  %.3f < %.1f"
              % (gate, best["IF"], gate))
        print("  E[L] would need to reach %.3f at k=%d to clear it."
              % (gate * (best["k"] * args.c + best["b"]), best["k"]))
        print("  one-sided 95%% lower bound %.3f, P(IF > %.1f) = %.1f%%"
              % (best["IF_ci95"]["one_sided_lo"], gate,
                 100 * best["IF_ci95"]["p_above_gate"]))
    print()
    print("This verdict is for %s prompts at %d new tokens, greedy, on this device."
          % (args.pair, args.max_new_tokens))
    print("It is NOT a workload-general claim - see the per-domain table.")

    print()
    print("-" * 78)
    print("PER GROUP  (workload when --workloads is used, else pilot domain)")
    print("-" * 78)
    domains = sorted({p["group"] for p in prompts})
    print("%-10s %s" % ("group", " ".join("%13s" % ("k=%d E[L]/IF" % k) for k in args.k)))
    for d in domains:
        cells = []
        for k in args.k:
            r = domain_rows[k].get(d)
            if r is None:
                cells.append("%13s" % "-")
                continue
            b, _ = b_for(k)
            cells.append("%13s" % ("%.2f / %.2f" % (r["E_L"], r["E_L"] / (k * args.c + b))))
        print("%-10s %s" % (d, " ".join(cells)))
    spread = {}
    for d in domains:
        best_d = max(domain_rows[k][d]["E_L"] / (k * args.c + b_for(k)[0]) for k in args.k)
        spread[d] = best_d
    lo_d, hi_d = min(spread, key=spread.get), max(spread, key=spread.get)
    print()
    print("best-k IF ranges %.2f (%s) to %.2f (%s) across domains."
          % (spread[lo_d], lo_d, spread[hi_d], hi_d))
    if (spread[lo_d] < gate) != (spread[hi_d] < gate):
        print("The %.1fx gate is met in some domains and not others. A single pooled"
              % gate)
        print("verdict would hide that, so NFR-3 must be reported per workload.")

    print_group_verdicts(raw, args.k, args.c, gate=gate)

    labels = {}
    for pr in raw[best["k"]]:
        labels.setdefault((pr["group"], pr.get("label")), []).extend(pr["accepts"])
    if len(labels) > len(domains):
        print()
        print("-" * 78)
        print("BY SUB-LABEL at the pooled best k=%d" % best["k"])
        print("`[FACT]` MT-Bench is eight categories, not a homogeneous chat set; MATH")
        print("carries its subject. A group mean can hide a category that behaves")
        print("differently from the label on the group.")
        print("-" * 78)
        b_best, _ = b_for(best["k"])
        for (group, label), acc in sorted(labels.items()):
            row = summarise(acc, best["k"])
            print("  %-11s %-22s n=%-4d E[L]=%.2f  IF=%.2f"
                  % (group, label, row["steps"], row["E_L"],
                     row["E_L"] / (best["k"] * args.c + b_best)))

    print()
    print("allocator peak    : %.2f GB   (trap #13: this, never mem_get_info)"
          % (torch.cuda.max_memory_allocated(0) / 1e9))

    if args.json:
        dump(args, quant, prompts, prompt_set, rows, domain_rows, raw, partial=False)
        print("written: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
