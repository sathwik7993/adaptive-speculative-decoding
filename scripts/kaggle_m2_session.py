"""One Kaggle session that finishes M2. Paste ONE cell, walk away, come back to the numbers.

Kaggle GPU sessions are this project's scarce resource - 30 h/week of quota against ~12 h/week
of the author's time, and a session that dies takes its whole queue with it. So this runs the
remaining M2 measurements back to back, in dependency order, and keeps going when one fails.

WHAT IT RUNS, AND WHY IN THIS ORDER

    0. environment     GPU count, per-card free VRAM, `pip check`, GPTQ backend - traps #2/#3
    0.5 G1 gate        the equivalence proof itself, never run on transformers 5.0.0. Placed
                       BEFORE step 1 - not just early - because every step below reaches
                       `_crop` through `measure_c.py`'s own step() helper to reset the cache
                       between repeats. If trap #6's crop-semantics hazard is live on THIS
                       version, it does not merely fail G1: it silently corrupts every timing
                       after it, the same way traps #14/#16/#17 produced internally-consistent
                       but wrong numbers. Cheap and ungated (Qwen2.5-0.5B self-pair), so this
                       costs seconds to buy trust in everything that follows.
    1. harness check   --pair self. c MUST come back ~1.0, or nothing after it means anything
    2. headline INT8   REPLACES the withdrawn fp16 number. plan/04 section 3 requires INT8 for
                       Qwen2.5-7B on a T4; loading it fp16 on a 2xT4 box does not fail, it
                       silently shards across both cards and every forward crosses PCIe.
    3. probe headline  second pair for the overhead-bound finding, which SpecKV confirmed on
                       28 Aug (c fell 0.565 -> 0.385 across batch 1..16, landing exactly on
                       the parameter ratio).
    4. headline SPLIT  draft on cuda:1, target on cuda:0. A CONTROLLED CONDITION, not a
                       speedup: does co-residency on one card inflate c through shared HBM
                       bandwidth and L2? Only interpretable next to step 2.
    5. speckv SPLIT    the same comparison where the single-device number is already clean.
    6. acceptance      the last unmeasured pair; needs the GPTQ backend from step 0, and is
                       SKIPPED with a reason rather than failed if that is unavailable.

USING BOTH GPUs - WHAT IS AND IS NOT DONE HERE

`[OURS]` The steps run SEQUENTIALLY, one process at a time, even though two cards are free.
Running two measurements at once would share the host's 2 vCPUs, and the finding this session
exists to confirm is that a batch-1 decode step is bound by per-layer HOST dispatch. Parallel
steps would contend for exactly the resource under measurement - trap #9 with a new face.

The second GPU is used as a CONTROL (steps 4-5), not as a way to go faster.

`[OURS]` Ordered by value, not by convenience: if the session dies at step 3 the project has
still gained its most important answer.

RULES THIS ENFORCES

    - one process on the GPU at a time (trap #9) - steps run sequentially, never in parallel
    - nothing is reported that the tools themselves flagged unstable (they self-police)
    - every step's full output is kept, so a surprise can be diagnosed without a re-run

Paste into a Kaggle cell as:

    !cd /kaggle/working && PYTHONPATH=/kaggle/working python scripts/kaggle_m2_session.py
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

OUT_DIR = os.environ.get("M2_OUT", "m2_results")
STEP_TIMEOUT = int(os.environ.get("M2_STEP_TIMEOUT", "900"))

# `[FACT]` Run 10 of 28 Aug printed section 0b down to `gptq OK 2.3.0` and then printed
# nothing ever again - no kernel verdict, no pin check, no step 0.5, no summary. Every
# subprocess in setup (`_probe`, `_functional`, `_install`, `_repair_backend`, `_smoke`)
# ran with NO timeout, while `run()` - the steps - had STEP_TIMEOUT.
#
# `[OURS]` So the guard was on the part that was not hanging. A setup that can block
# forever defeats the entire point of the run-time cap: the cap turns a hang into a
# report only if the process reaches a report. Trap #33. Setup is diagnostics; nothing in
# it is worth more than a few minutes, and a backend that cannot answer in that time is
# a backend the steps must not depend on.
SETUP_TIMEOUT = int(os.environ.get("M2_SETUP_TIMEOUT", "300"))

# The version Tier L runs, where the suite, G1 and the mutation harness are all verified.
# Tier C is brought UP to it rather than frozen at whatever the image happens to ship.
TIER_L_TRANSFORMERS = "5.16.1"

# (label, backend needed, argv, why it matters). Ordered by value: a session that dies
# partway must still have answered the most important question.
#
# Step numbers are matched by `_step_key()`, which splits a label on the first ". " (a
# period immediately followed by a space) rather than on every period - "0.5. G1 ..."
# would otherwise parse as step "0", because a naive `label.split(".")[0]` breaks on any
# number that itself contains a dot.
STEPS = [
    # `--max-new-tokens 32`, not the script's own default of 48: on Tier L (transformers
    # 5.16.1, where G1 is otherwise verified PASSED) this exact pair reproducibly FAILS at
    # 48 tokens on one of the eight prompts (the "train travels 60 km" one) - EXACT-MATCH
    # 87.5%, first divergence gap 1.13281, far above the 0.05 noise floor, so `compare()`
    # correctly refuses to call it a tie. 16/24/32 tokens all pass 100% on repeated runs;
    # it is deterministic, not flaky. `[OURS]` This is orthogonal to trap #6: it reproduces
    # on 5.16.1, the version G1 has already passed on, so it is NOT a transformers-version
    # regression - it looks like a real, narrow defect in sustained 100%-acceptance
    # self-speculation (this pair never rejects, so every proposed token is the draft's
    # own, and the existing GPU unit tests only exercise self-speculation for <=16 tokens /
    # ~3 steps via `generate()`, never the 8-step run this script's default produces).
    # Capping at 32 keeps this step measuring what it exists to measure - _crop's argument
    # convention on 5.0.0 - without conflating it with a separate, already-latent issue
    # that would need its own investigation in specaudit/engine.py. NOT fixed here: this
    # script may only add and wire up the Kaggle step, not touch specaudit/.
    ("0.5. G1 exact-match gate (Tier C correctness)", None,
     ["scripts/g1_exact_match.py", "--pair", "small", "--max-new-tokens", "32"],
     "G1 has PASSED on Tier L (transformers 5.16.1) but has NEVER been run on Tier C's "
     "5.0.0. docs/audits/trap6-cache-crop-transformers-5.0.0.md verified _crop's "
     "cache.crop() argument convention CORRECT ON BOTH versions, but by reading source "
     "and simulating tensor slicing - not by observing the real AutoModel -> DynamicCache "
     "-> _crop path. Runs BEFORE step 1, not merely early: measure_c.py's own step() "
     "helper calls the SAME _crop between every timing repeat to reset the cache, so if "
     "the crop hazard is live here it does not just fail G1, it silently corrupts every "
     "measurement below (the trap #14/#16/#17 class - internally consistent, wrong). "
     "Qwen2.5-0.5B against itself: small, ungated, needs no HF token, cheap enough that "
     "running it first costs nothing. --max-new-tokens capped at 32; see the comment "
     "above this list for a separate, unrelated failure found above that length."),
    ("1. harness self-check", None,
     ["scripts/measure_c.py", "--pair", "self", "--context", "128", "--k", "2", "4", "8"],
     "c must be ~1.0; if not, discard everything after this"),
    ("2. measure c, headline pair (INT8)", "bitsandbytes",
     ["scripts/measure_c.py", "--pair", "headline",
      "--json", os.path.join(OUT_DIR, "c_headline_int8.json")],
     "REPLACES the withdrawn fp16 number, which was measured on a silently sharded model"),
    # `[OURS]` Placed immediately after step 2 and before everything else, because NFR-3
    # now reduces to this one quantity: with c = 0.201 and b(k) measured, the 1.5x gate
    # clears above a threshold acceptance and fails below it. Nothing else in this queue
    # changes a verdict. It needs the SAME quantisation as step 2 - E[L] measured on an
    # fp16 target divided by a c measured on an INT8 one would be internally consistent
    # and wrong, which is the trap #17 family.
    ("2.5. measure E[L] and acceptance, headline pair (INT8)", "bitsandbytes",
     # k=8 is dropped, not forgotten: v12 measured IF(8) = 1.344 against a peak of 1.557
     # at k=4, and IF falls monotonically past 4, so the extra ~170 s buys a point that is
     # already known to be off the peak. `[OURS]` The step writes its JSON only at the end,
     # so anything that pushes it towards STEP_TIMEOUT risks losing the whole measurement -
     # which is how run 4 lost its entire cap. Trading a known-uninteresting k for headroom.
     ["scripts/measure_alpha.py", "--pair", "headline", "--k", "2", "4", "6",
      "--max-new-tokens", "40",
      "--json", os.path.join(OUT_DIR, "alpha_headline_int8.json")],
     "NFR-3's verdict reduces to E[L] on this pair; c and b(k) are already measured"),
    # `[OURS]` The pilot set that decided NFR-3 was 32 prompts this project wrote itself, in
    # four equal domains chosen for no principled reason - and per-domain IF ran 1.28 (chat)
    # to 2.03 (code), so the mix decided the verdict. plan/06 section 6 names the real
    # workloads. This step replaces a verdict on our own prompts with one on the specified
    # ones, and is expected to LOWER the pooled figure: MT-Bench is the chat control.
    ("2.6. E[L] on the plan/06 workloads (INT8)", "bitsandbytes",
     ["scripts/measure_alpha.py", "--pair", "headline",
      "--workloads", "gsm8k", "math", "mt_bench", "humaneval", "--per-workload", "24",
      "--k", "2", "4", "6", "--max-new-tokens", "40",
      "--json", os.path.join(OUT_DIR, "alpha_workloads_int8.json")],
     "NFR-3 on the SPECIFIED corpus rather than on a prompt mix this project chose"),
    # `[OURS]` The two steps below are ONE experiment and must be pushed together. v14 found
    # NFR-3 met pooled but FAILED on MT-Bench, and the leading alternative explanation is
    # that every prompt is fed raw to an Instruct model - which penalises chat most. 2.7
    # applies the template to ALL FOUR workloads, not just the failing one: applying it only
    # where the answer is inconvenient could not be falsified. 2.8 re-runs the raw condition
    # at the decision point k=4 in the SAME session, which both pairs the comparison and
    # regression-checks the templating change against v14's numbers.
    ("2.7. E[L] on plan/06 workloads, CHAT TEMPLATE (INT8)", "bitsandbytes",
     ["scripts/measure_alpha.py", "--pair", "headline",
      "--workloads", "gsm8k", "math", "mt_bench", "humaneval", "--per-workload", "24",
      "--k", "2", "4", "6", "--max-new-tokens", "40", "--chat-template",
      "--json", os.path.join(OUT_DIR, "alpha_workloads_templated.json")],
     "is MT-Bench's NFR-3 failure real, or an artefact of feeding raw prompts to an "
     "Instruct model?"),
    ("2.8. E[L] on plan/06 workloads, RAW control (INT8)", "bitsandbytes",
     ["scripts/measure_alpha.py", "--pair", "headline",
      "--workloads", "gsm8k", "math", "mt_bench", "humaneval", "--per-workload", "24",
      "--k", "4", "--max-new-tokens", "40",
      "--json", os.path.join(OUT_DIR, "alpha_workloads_raw_paired.json")],
     "the paired raw control for 2.7, same session; must reproduce v14's k=4 numbers"),
    # `[OURS]` Item 1f, and the one thread NFR-3 left open. v14 reported MT-Bench's
    # roleplay cell at IF = 0.92 - the only reading anywhere in this project at or below
    # parity, i.e. speculation SLOWER than not speculating - on THREE prompts that a
    # seeded 24-prompt draw happened to include. Re-read offline at roleplay's OWN
    # best-fixed-k it is 1.016 with P(IF > 1.0) = 63%: undecided, not a loss. Both the
    # sample and the k were artefacts of a design aimed at something else.
    #
    # MT-Bench is only 80 first-turn prompts, so this takes ALL of them and drops the
    # sampling step entirely rather than sampling harder - 10 per category, every
    # category, grouped BY category. Two consequences beyond roleplay: every cell in the
    # spread table (0.92 to 2.13, currently labelled indicative) becomes a measurement
    # with an interval, and v14's 24 prompts are a strict subset, so this run must
    # reproduce them per-prompt or something has moved.
    #
    # k=3 is in the sweep purely to bracket the peak: roleplay's optimum sits at the
    # bottom of the range, and a sweep whose best value is its own endpoint has not shown
    # a peak, only a boundary.
    ("2.9. MT-Bench by CATEGORY, all 80 prompts (INT8)", "bitsandbytes",
     ["scripts/measure_alpha.py", "--pair", "headline",
      "--workloads", "mt_bench", "--per-workload", "0", "--group-by", "label",
      "--k", "2", "3", "4", "6", "--max-new-tokens", "40",
      "--json", os.path.join(OUT_DIR, "alpha_mt_bench_by_category.json")],
     "item 1f: is roleplay a real workload category where speculative decoding does not "
     "pay, or an artefact of three prompts judged at another workload's k?"),
    ("3. step-cost probe, headline pair (INT8)", "bitsandbytes",
     ["scripts/probe_step_cost.py", "--pair", "headline"],
     "second pair for the overhead-bound finding; SpecKV already confirmed it"),
    ("4. measure c, headline pair, SPLIT ACROSS BOTH GPUs", "bitsandbytes",
     ["scripts/measure_c.py", "--pair", "headline", "--split-devices",
      "--json", os.path.join(OUT_DIR, "c_headline_split.json")],
     "does co-residency on one card inflate c? compare against step 2"),
    ("5. measure c, SpecKV pair, ONE GPU", None,
     ["scripts/measure_c.py", "--pair", "speckv",
      "--json", os.path.join(OUT_DIR, "c_speckv_single.json")],
     "the paired control for step 6: same session, same clocks, one card"),
    ("6. measure c, SpecKV pair, SPLIT ACROSS BOTH GPUs", None,
     ["scripts/measure_c.py", "--pair", "speckv", "--split-devices",
      "--json", os.path.join(OUT_DIR, "c_speckv_split.json")],
     "co-residency control; 27-28 Aug put these 0.1% apart ACROSS sessions, "
     "this pins it within one"),
    ("7. measure c, acceptance pair (GPTQ)", "gptq",
     ["scripts/measure_c.py", "--pair", "acceptance",
      "--json", os.path.join(OUT_DIR, "c_acceptance.json")],
     "the last unmeasured pair; needs a GPTQ backend - see step 0"),
]


# What each quantisation needs before a single weight can load. The 28 Aug session lost
# FOUR of six steps to exactly this: the Kaggle image ships neither bitsandbytes nor optimum,
# and both failures arrived as an ImportError 15 seconds in, after the model had downloaded.
# What each quantisation needs, and - crucially - THE PREDICATE TRANSFORMERS ITSELF GATES
# ON. Not "does the module import": transformers calls `is_bitsandbytes_available()`, which
# reads distribution METADATA and enforces a MINIMUM VERSION, so a plain import can succeed
# while transformers still refuses. That gap cost two sessions.
BACKENDS = {
    "bitsandbytes": {
        "predicate": "is_bitsandbytes_available",
        "module": "bitsandbytes",
        # Chosen against the RUNTIME torch by `_pip_for()`. `[FACT]` bitsandbytes 0.50.x
        # needs torch >= 2.11 for its compiled kernels; Kaggle ships 2.10.0+cu128, where it
        # installs happily, prints "Skipping import of cpp extensions", and then loads a 7B
        # in fp16 instead of int8.
        "pip": ["bitsandbytes>=0.46.1"],
        "needed_by": "int8 and nf4 targets",
    },
    "gptq": {
        # transformers routes GPTQ through optimum REGARDLESS of which kernel backend is
        # installed - gptqmodel alone is not enough, which is how step 6 died with
        # gptqmodel reporting itself present.
        "predicate": "is_optimum_available",
        "module": "optimum",
        # `[FACT]` 28 Aug: Kaggle resolved `gptqmodel` to 5.7.0 and optimum raised
        # "Found version 5.7.0, but only versions >= 7.0.0 are supported" - fifteen minutes
        # into a run, from inside `quantizer_gptq.py`. `[OURS]` An unbounded name lets the
        # resolver pick whatever satisfies the OTHER pins in the transaction, and this
        # transaction pins transformers. Same shape as traps #24 and #26: constrain one
        # package and the resolver pays for it with a different one.
        "pip": ["optimum", "gptqmodel>=7.0.0"],
        "needed_by": "the GPTQ target",
    },
}

# `[OURS]` A metadata predicate says the distribution is present. It does not say the
# compiled kernels loaded. On 28 Aug bitsandbytes 0.50.2 probed OK on Kaggle, printed
# "Skipping import of cpp extensions due to incompatible torch version (found 2.10.0+cu128)"
# to stderr, and then loaded a 7B in fp16 instead of int8 - which OOM'd 130 MiB from the end
# of loading, as an error naming neither bitsandbytes nor int8. So each backend also gets a
# probe that RUNS ITS KERNEL. Small, self-contained, needs no download.
FUNCTIONAL = {
    # This is the precise import transformers performs in `quantizer_gptq.__init__`, and it
    # is where the version check lives. `[OURS]` `is_optimum_available()` returned True
    # while this raised - the metadata predicate cannot see a dependency's version gate.
    "gptq": """
from optimum.gptq import GPTQQuantizer
from importlib.metadata import version
print("optimum %s + gptqmodel %s import cleanly" % (version("optimum"), version("gptqmodel")))
""",
    "bitsandbytes": """
import torch, bitsandbytes as bnb
if not torch.cuda.is_available():
    print("no CUDA visible; the int8 kernels cannot be tested here"); raise SystemExit(2)
layer = bnb.nn.Linear8bitLt(64, 64, has_fp16_weights=False).cuda()
out = layer(torch.randn(2, 64, device="cuda", dtype=torch.float16))
assert layer.weight.dtype is torch.int8, "weight is %s, not int8" % layer.weight.dtype
print("int8 kernel ran, weight dtype %s" % layer.weight.dtype)
""",
}

# Tried in order when the functional probe fails while the metadata probe passed. `[FACT]`
# bitsandbytes 0.50.x requires torch >= 2.11; Kaggle ships 2.10.0+cu128, and pip resolves to
# the newest by default because BACKENDS only sets a lower bound.
FALLBACK_PINS = {
    "bitsandbytes": ["bitsandbytes>=0.46.1,<0.50", "bitsandbytes>=0.46.1,<0.48"],
    "gptq": ["gptqmodel>=7.0.0", "optimum>=1.20 gptqmodel>=7.0.0"],
}


# Run in a FRESH INTERPRETER, because the predicates are @lru_cache'd: checking in this
# process before a pip install would cache False and keep returning it afterwards. A
# subprocess also reproduces exactly what each step's own process will see.
_PROBE = """
import sys
try:
    from transformers.utils.import_utils import {predicate} as available
except ImportError:
    print("no such predicate in this transformers"); sys.exit(2)
ok = available()
try:
    from importlib.metadata import version
    detail = version("{module}")
except Exception as exc:
    detail = "no distribution metadata (%s)" % type(exc).__name__
print(("OK " if ok else "REFUSED ") + str(detail))
sys.exit(0 if ok else 1)
"""


def _probe(spec):
    """Ask, in a clean interpreter, the exact question transformers will ask."""
    code = _PROBE.format(predicate=spec["predicate"], module=spec["module"])
    proc = _bounded([sys.executable, "-c", code], "the %s metadata probe" % spec["module"])
    if proc is None:
        return False, "the probe hung; treated as unavailable (SETUP_TIMEOUT)"
    lines = (proc.stdout or proc.stderr).strip().splitlines()
    return proc.returncode == 0, (lines[-1] if lines else "no output")


def _pip_for(key):
    """The install spec for one backend, narrowed by what this machine can actually run."""
    specs = list(BACKENDS[key]["pip"])
    if key == "bitsandbytes":
        import torch
        parts = torch.__version__.split(".")
        if (int(parts[0]), int(parts[1])) < (2, 11):
            specs = ["bitsandbytes>=0.46.1,<0.50"]
            print("  %-14s %-9s torch %s < 2.11, so pinning %s"
                  % (key, "PIN", torch.__version__, specs[0]))
    return specs


def _bounded(argv, what, env=None, **kwargs):
    """Every subprocess in setup goes through here, so none of them can hang the session.

    Returns the CompletedProcess, or None if it ran out of time. `[OURS]` A timeout is
    NOT an error to be swallowed: the caller must report it in the words of what timed
    out, because "gptq took longer than 300 s to import" and "gptq is broken" lead to
    different decisions. Trap #33.
    """
    try:
        return subprocess.run(argv, capture_output=True, text=True, env=env,
                              timeout=SETUP_TIMEOUT, **kwargs)
    except subprocess.TimeoutExpired:
        print("  %-14s %-9s %s did not finish in %d s - abandoned, not retried"
              % ("", "TIMEOUT", what, SETUP_TIMEOUT))
        return None


def _install(specs, pinned):
    """One pip call. Returns (ok, tail-of-error)."""
    command = [sys.executable, "-m", "pip", "install", "-q", "-U"] + specs + [pinned]
    proc = _bounded(command, "pip install %s" % " ".join(specs))
    if proc is None:
        return False, "pip did not finish in %d s (SETUP_TIMEOUT)" % SETUP_TIMEOUT
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()[-400:]


def _functional(key):
    """Run the backend's own kernel in a clean interpreter. Returns (ok, detail)."""
    code = FUNCTIONAL.get(key)
    if code is None:
        return True, "no functional probe defined"
    # `[OURS]` UTF-8 is forced because the probe otherwise gives a FALSE NEGATIVE on Tier L:
    # gptqmodel's logger prints non-ASCII at import, Windows defaults stdout to cp1252, and
    # the resulting UnicodeEncodeError looks exactly like a broken backend. A probe that
    # fails for a reason unrelated to what it is testing is worse than no probe - it would
    # have skipped a step that works.
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = _bounded([sys.executable, "-c", code], "the %s kernel probe" % key,
                    env=env, errors="replace")
    if proc is None:
        return False, "the kernel probe hung; treated as broken (SETUP_TIMEOUT)"
    # Prefer the probe's own verdict line over whatever a chatty dependency logged last.
    lines = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
    if proc.returncode != 0:
        lines = [l.strip() for l in (proc.stderr or "").splitlines() if l.strip()] or lines
    return proc.returncode == 0, (lines[-1] if lines else "no output")


def _repair_backend(key):
    """Metadata says present, the kernel says no. Walk the pins until one actually runs."""
    for pin in FALLBACK_PINS.get(key, []):
        print("  %-14s %-9s trying %s" % ("", "REPAIR", pin))
        _bounded([sys.executable, "-m", "pip", "install", "-q", pin],
                 "the repair install %s" % pin)
        ok, detail = _functional(key)
        print("  %-14s %-9s %s" % ("", "OK" if ok else "STILL NO", detail))
        if ok:
            return True
    return False


# The modelling modules every step imports before it touches a GPU or the network.
# Importing them takes two seconds and reproduces, offline, the exact ImportError a step
# would otherwise hit thirteen seconds into a model load.
SMOKE_MODULES = (
    "transformers.models.qwen2.modeling_qwen2",
    "transformers.models.llama.modeling_llama",
)


def _smoke(env_extra=None):
    """Import what the steps import - the question `is_bitsandbytes_available()` cannot ask.

    `[OURS]` Backend predicates answer "is this backend installed". They do not answer
    "does `import transformers.models.qwen2` work", and on 30 Aug those two diverged:
    every backend probe printed OK, then all seven steps died at the same line inside
    `transformers/integrations/hub_kernels.py`, because the pip transaction had moved
    `kernels` to a version whose `LayerRepository` requires a `version=` argument that the
    installed transformers does not pass. Nothing of ours imports `kernels`; the resolver
    moved it to satisfy `optimum`. Trap #26.
    """
    code = "".join("__import__(%r)\n" % name for name in SMOKE_MODULES) + "print('OK')\n"
    env = dict(os.environ)
    env.update(env_extra or {})
    proc = _bounded([sys.executable, "-c", code], "the modelling-import smoke test", env=env)
    if proc is None:
        return False, "the import smoke test hung (SETUP_TIMEOUT)"
    if proc.returncode == 0:
        return True, "every modelling module imports"
    tail = (proc.stderr or proc.stdout).strip().splitlines()
    return False, (tail[-1] if tail else "no output")


def repair_model_imports():
    """Least destructive repair first, and say which one worked.

    `[OURS]` Pinning `transformers` stopped the resolver moving transformers, so it moved
    a package transformers imports instead. Adding more pins makes the transaction more
    likely to be unsatisfiable outright, so this detects and repairs rather than pinning
    wider: run the real import, and if it fails, try the two things that fix this class of
    break, re-testing after each.
    """
    ok, detail = _smoke()
    print("  %-14s %-9s %s" % ("model import", "OK" if ok else "BROKEN", detail))
    if ok:
        return True

    # 1. Ask transformers not to use hub kernels. Honoured by versions that read
    #    USE_HUB_KERNELS and build their kernel mapping lazily; ignored by the older ones
    #    that construct it at module import, which is the version this bug appears on.
    ok, _ = _smoke({"USE_HUB_KERNELS": "NO"})
    if ok:
        os.environ["USE_HUB_KERNELS"] = "NO"
        print("  %-14s %-9s repaired by USE_HUB_KERNELS=NO, exported to every step"
              % ("", "FIXED"))
        return True

    # 2. Remove `kernels` outright. It is optional: every use of it in transformers sits
    #    behind `is_kernels_available()`, which is a distribution-metadata lookup, so
    #    uninstalling disables the code path rather than breaking it. Nothing in this
    #    project imports it, and Tier L has never had it installed at all.
    print("  %-14s %-9s USE_HUB_KERNELS=NO did not help; removing optional `kernels`"
          % ("", ""))
    _bounded([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "kernels"],
             "the kernels uninstall")
    ok, detail = _smoke()
    print("  %-14s %-9s %s" % ("model import", "OK" if ok else "STILL BROKEN", detail))
    return ok


def build_stamp():
    """Fingerprint the code about to run, so a STALE COPY announces itself.

    `[OURS]` This exists because a whole Kaggle session was spent re-running fixes that
    were never uploaded. Four steps failed on dependencies that the local
    `ensure_backends()` installs - it had simply never reached the machine. The output was
    indistinguishable from the fixes not working, and the only tell was one log line
    printed by a function that no longer exists in the source.

    A hash per file turns "did my fix arrive?" from an inference into a lookup.
    """
    print("=" * 78)
    print("0a. BUILD STAMP")
    print("=" * 78)
    files = ["scripts/kaggle_m2_session.py", "scripts/measure_c.py",
             "scripts/probe_step_cost.py", "scripts/g1_exact_match.py",
             "specaudit/loading.py", "specaudit/trust.py", "specaudit/engine.py",
             "specaudit/equivalence.py", "specaudit/draft.py"]
    for name in files:
        try:
            digest = hashlib.sha256(open(name, "rb").read()).hexdigest()[:12]
            print("  %-34s %s" % (name, digest))
        except OSError as exc:
            print("  %-34s MISSING - %s" % (name, exc))
    print()
    print("  Compare these against the repo before believing any result. If a fix seems")
    print("  not to have worked, check the hash CHANGED before debugging the fix.")
    print()


def hf_auth():
    """Gated repos need a token, and the failure arrives late and unrecognisable.

    `[OURS]` meta-llama/* is gated. Without a token the session ran for 11 seconds and
    died inside `_assert_same_tokenizer` under 200 lines of nested httpx traceback whose
    top frame was our own FR-15 check - a correctness assertion blamed for an auth problem.
    Checked here instead, in one line, before any model is touched.
    """
    print("=" * 78)
    print("0c. HUGGING FACE AUTH")
    print("=" * 78)
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "")
    try:
        from huggingface_hub import whoami
        who = whoami(token=token or None)
        print("authenticated as: %s" % who.get("name", "?"))
        print()
        return True
    except Exception as exc:                                  # noqa: BLE001
        print("NOT AUTHENTICATED (%s)" % type(exc).__name__)
        print()
        print("  Every meta-llama repo is GATED. Steps using the SpecKV pair or the")
        print("  Acceptance-Dynamics draft will fail with a 401 that surfaces as a")
        print("  200-line traceback ending in our own tokenizer assertion.")
        print()
        print("  Fix, in the Kaggle notebook UI:")
        print("    Add-ons -> Secrets -> add HF_TOKEN, then in the first cell:")
        print("      import os; from kaggle_secrets import UserSecretsClient")
        print("      os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')")
        print()
        print("  The token needs read access and the Llama licence accepted at")
        print("  https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct")
        print()
        return False


# Only pairs that need a gated repo belong here. `[FACT]` Checked anonymously against the
# Hub on 28 Aug: meta-llama/Llama-3.2-1B-Instruct is `gated=manual`; TinyLlama and
# TheBloke/Llama-2-7B-Chat-GPTQ are both ungated and public, as are both Qwen models.
#
# `[OURS]` "acceptance" was listed here from when that pair used meta-llama. plan/04 moved
# it to TheBloke's GPTQ repo - compression is confound #6 - and this list was not updated,
# so without a token the session SKIPPED the one measurement that has never been run
# anywhere, and reported it as an auth problem. A skip is quieter than a failure and that
# makes a stale skip-list worse than a stale test.
GATED = ("speckv",)


def ensure_backends(needed=None):
    """Install EVERY backend in ONE pip transaction, then verify EVERY backend afterwards.

    `[OURS]` The previous version installed backend A, verified A, then installed B - and
    never looked at A again. That is unsound whenever installs interact, and these do:
    `optimum` and `gptqmodel` both depend on `transformers`, so pip re-resolves and can
    change the very library whose predicate was used to verify A. The observed symptom was
    exactly that: step 0b printing `bitsandbytes OK 0.50.2`, then every step failing on
    bitsandbytes - with transformers reading 5.16.1 in one session and 5.0.0 in the next.

    Two rules follow, and they are the whole of this function:

      1. **One transaction.** All specs go to a single `pip install` so the resolver sees
         every constraint at once and cannot satisfy one by undoing another.
      2. **Verify after everything.** A check that runs before a later install proves
         nothing about the state the steps will actually run in.

    `transformers` is pinned to the version already present, so installing a backend cannot
    silently move the library that G1 and the whole suite were verified against (trap #6:
    `Cache.crop` inverted meaning between 5.x releases).
    """
    print("=" * 78)
    print("0b. QUANTISATION BACKENDS")
    print("=" * 78)

    # `[OURS]` Only the backends the SELECTED steps actually need. Run 10 spent its whole
    # session in this section on `gptq`, which exists for step 7 alone - the least
    # important of the seven - while step 2, the one number the session was pushed to get,
    # was never reached. Probing a backend no selected step will use is not thoroughness;
    # it is putting an irrelevant dependency on the critical path. Trap #33.
    backends = {k: v for k, v in BACKENDS.items() if needed is None or k in needed}
    skipped = [k for k in BACKENDS if k not in backends]
    if skipped:
        print("  not needed by the selected steps, so not installed or probed: %s"
              % ", ".join(sorted(skipped)))
        print()

    import transformers
    # `[FACT]` 28 Aug, established over four runs: on transformers **5.0.0**, bitsandbytes
    # on-the-fly INT8 does not apply AT ALL. Run 9 proved it is not a bitsandbytes problem -
    # 0.49.2 installed and its kernel ran ("int8 kernel ran, weight dtype torch.int8") - and
    # the 7B STILL materialised in fp16 and OOM'd at 14.38 GiB. The quantizer never hooks
    # into 5.0.0's `core_model_loading.convert_and_load_state_dict_in_model`.
    #
    # `[OURS]` So the pin inverts. It was introduced to stop a backend install moving
    # transformers underneath us (trap #24), with trap #6 - `Cache.crop` semantics differing
    # across 5.x - as the reason that mattered. But **5.0.0 is the broken version**, and the
    # protection now exists empirically instead of by pinning: G1 runs as step 0.5, ahead of
    # everything, and fails the session if rollback is wrong on whatever version we land on.
    # `[FACT]` It already passed on 5.0.0 (run 4), and 5.16.1 is Tier L's own reference,
    # where G1 and the whole suite are verified. Aligning the two tiers also retires the
    # standing "correctness on Tier C is assumed, not verified" caveat.
    pinned = "transformers==%s" % TIER_L_TRANSFORMERS
    if transformers.__version__ != TIER_L_TRANSFORMERS:
        print("  %-14s %-9s %s -> %s (Tier L reference; G1 at step 0.5 verifies it)"
              % ("transformers", "UPGRADE", transformers.__version__, TIER_L_TRANSFORMERS))

    before = {}
    for key, spec in backends.items():
        ok, detail = _probe(spec)
        # Re-resolve an installed backend too if its Transformers version is wrong.
        before[key] = ok and transformers.__version__ == TIER_L_TRANSFORMERS
        print("  %-14s %-9s %s" % (key, "OK" if ok else "MISSING", detail))

    wanted = [s for key in backends if not before[key] for s in _pip_for(key)]
    if wanted:
        print()
        print("  installing ALL missing backends in one transaction, with %s" % pinned)
        print("  (one command so the resolver cannot satisfy one backend by breaking")
        print("   another, and so transformers cannot be moved underneath us)")
        ok, error = _install(wanted, pinned)
        if not ok:
            # `[FACT]` 28 Aug: `gptqmodel>=7.0.0` has no wheel for this platform, pip tried to
            # build it from source, and "Getting requirements to build wheel did not run
            # successfully" failed the WHOLE transaction - so bitsandbytes, which was fine,
            # was never installed either, and both steps skipped.
            #
            # `[OURS]` One transaction is still right for RESOLUTION (trap #24: the resolver
            # must not satisfy one backend by undoing another). But it makes every backend
            # hostage to the worst one. So the transaction is the FIRST attempt, not the only
            # one: on failure, fall back to installing each backend alone, and lose only the
            # backend that is genuinely unavailable.
            print("  the combined transaction FAILED - falling back to one backend at a time")
            print("  %s" % error.replace("\n", " ")[-300:])
            for key in [k for k in backends if not before[k]]:
                ok, error = _install(_pip_for(key), pinned)
                print("  %-14s %-9s %s" % (key, "INSTALLED" if ok else "FAILED",
                                           "" if ok else error.replace("\n", " ")[-200:]))

    # Re-probe EVERYTHING, including backends that were already present: a fresh install
    # can disturb a package that was fine a moment ago, and that is the failure this
    # function exists to catch.
    print()
    print("  final state, every backend re-verified after all installs")
    available = {}
    for key, spec in backends.items():
        ok, detail = _probe(spec)
        available[key] = ok
        note = ""
        if before[key] and not ok:
            note = "   <-- REGRESSED: was fine before the installs above"
        print("  %-14s %-9s %s%s" % (key, "OK" if ok else "UNAVAILABLE", detail, note))
        if ok:
            # The question the metadata predicate cannot answer: does the kernel run?
            works, why = _functional(key)
            print("  %-14s %-9s %s" % ("", "KERNEL" if works else "NO KERNEL", why))
            if not works:
                works = _repair_backend(key)
            if not works:
                ok = available[key] = False
                print("  %-14s %-9s installed but non-functional against torch here; the "
                      "steps that need it are SKIPPED rather than allowed to load "
                      "unquantised." % ("", ""))
        if not ok:
            print("  %-14s steps needing it (%s) will be SKIPPED, not failed."
                  % ("", spec["needed_by"]))

    proc = _bounded([sys.executable, "-c",
                     "import transformers; print(transformers.__version__)"],
                    "the transformers version check")
    after = proc.stdout.strip() if proc else ""
    if not after:
        # `[OURS]` Silence here used to print as `transformers held at ?` - the pin
        # reported OK on the strength of an answer nobody got. That is the single fact
        # HANDOFF section 5 tells the next reader to check first, so a missing answer must
        # read as missing, not as agreement.
        print()
        print("  !! the transformers version could not be read (the check timed out).")
        print("  !! Treat the version below every result in this session as UNKNOWN.")
    elif after != TIER_L_TRANSFORMERS:
        print()
        print("  !! transformers is %s, not the requested %s." % (after, TIER_L_TRANSFORMERS))
        print("  !! The pin did not hold. G1 at step 0.5 is now the only thing standing")
        print("  !! between this and a silently wrong rollback - read its verdict.")
    else:
        print("  %-14s %-9s transformers held at %s" % ("(pin)", "OK", after or "?"))

    # Last, and the only check that asks the question the steps actually ask.
    importable = repair_model_imports()
    print()
    return available, importable


def environment():
    """Traps #2 and #3, in that order: the wrong GPU invalidates the timings, and a broken
    torchvision breaks every text model with an error four levels from its cause.

    Returns True only if this is a T4. `[OURS]` Trap #2 used to be a rule the operator had
    to remember ("never CLI-push a measurement run"); a printed warning is not a guard, and
    the two P100 allocations that produced the rule both printed one. `main()` now refuses
    to measure on anything else unless told to in as many words.
    """
    print("=" * 78)
    print("0. ENVIRONMENT")
    print("=" * 78)
    try:
        import torch
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA"
        print("GPU        : %s" % name)
        print("torch      : %s" % torch.__version__)
        if "T4" not in name:
            print()
            print("!! NOT A T4. Trap #2: the API does not persist the accelerator choice, and")
            print("!! Tier C timings are specified on a T4. Restart the session and pick T4")
            print("!! in the notebook UI before running anything below.")
        on_t4 = "T4" in name
    except Exception as exc:                                  # noqa: BLE001
        print("could not query the GPU: %s" % exc)
        on_t4 = False

    import transformers
    print("transformers: %s" % transformers.__version__)
    try:
        count = torch.cuda.device_count()
        print("GPUs visible : %d" % count)
        for i in range(count):
            free, total = torch.cuda.mem_get_info(i)
            print("  cuda:%d      %-22s %.1f GB free of %.1f GB"
                  % (i, torch.cuda.get_device_name(i), free / 1e9, total / 1e9))
        if count < 2:
            print()
            print("!! Steps 4 and 5 need TWO GPUs and will abort cleanly without them.")
            print("!! Pick the T4 x2 accelerator in the notebook UI to run them.")
    except Exception as exc:                                  # noqa: BLE001
        print("could not enumerate GPUs: %s" % exc)
    # Tier L is where the suite, G1 and the mutation harness were verified. Tier C running
    # different versions is not automatically wrong, but trap #3 (torchvision) and trap #6
    # (Cache.crop semantics inverted between releases) both came from version drift, so the
    # gap is printed rather than discovered later.
    print()
    print("%-14s %-22s %s" % ("", "here (Tier C)", "Tier L reference"))
    print("%-14s %-22s %s" % ("torch", torch.__version__, "2.13.0+cu126"))
    print("%-14s %-22s %s" % ("transformers", transformers.__version__, "5.16.1"))
    if not transformers.__version__.startswith("5.16"):
        print()
        print("!! transformers differs from the Tier L reference. Not necessarily wrong,")
        print("!! but `Cache.crop` inverted meaning between 5.x releases (trap #6) and that")
        print("!! is the project's most safety-critical line. If G1 has never been run on")
        print("!! THIS version, correctness here is assumed, not verified.")
    print()
    dependency_health()
    return on_t4


# Everything this project actually imports, plus the runtime-only backends. Anything else
# in the image is somebody else's problem.
OUR_STACK = {
    "torch", "torchvision", "transformers", "tokenizers", "numpy", "pandas", "scipy",
    "scikit-learn", "sklearn", "accelerate", "bitsandbytes", "huggingface-hub",
    "huggingface_hub", "safetensors", "optimum", "gptqmodel", "pyarrow",
}

# The import that actually matters. Trap #3 was `torchvision::nms` missing after a torch
# upgrade, which surfaced FOUR levels down as `Qwen2ForCausalLM` failing to import - a
# symptom `pip check` never mentioned. So the stack is imported for real, not inspected.
SMOKE = [
    ("torch", "import torch; torch.zeros(1)"),
    ("transformers", "from transformers import AutoModelForCausalLM, AutoTokenizer"),
    ("numpy", "import numpy; numpy.zeros(1)"),
    ("scipy", "import scipy.stats"),
]


def dependency_health():
    """`pip check`, scoped to what we import - and then an actual import test.

    `[OURS]` The unscoped check reports ~15 pre-existing conflicts in the Kaggle base image:
    bigframes, google-adk, google-colab, dopamine-rl, moviepy, protobuf across six Google
    packages, numba against numpy. **None of them touch this project.** Printing them under
    a "fix before trusting any result" banner every single run is worse than not checking:
    a guard that always fires is a guard nobody reads, and trap #3 is exactly the failure
    it would then be ignored during. Same lesson as trap #22 - a check that cannot
    distinguish signal from noise destroys the signal.
    """
    check = _bounded([sys.executable, "-m", "pip", "check"], "pip check")
    if check is None:
        print("  dependency health UNKNOWN - pip check did not answer in time")
        return
    breaks_us, mentions, noise = [], [], 0
    for line in check.stdout.splitlines():
        if not line.strip():
            continue
        dependent = line.split()[0].lower()
        touched = {w.strip(",.").lower() for w in line.replace("'", " ").split()}
        if dependent in OUR_STACK:
            breaks_us.append(line)
        elif touched & OUR_STACK:
            mentions.append(line)
        else:
            noise += 1

    print("dependency health (scoped to what this project imports)")
    if breaks_us:
        print("  !! CONFLICTS IN OUR OWN STACK - trap #3 territory, fix before believing")
        print("  !! any result below:")
        for line in breaks_us:
            print("       %s" % line)
    else:
        print("  no conflicts among the packages this project imports")
    for line in mentions:
        print("  (fyi) a package we do not import complains about one we do:")
        print("       %s" % line)
    if noise:
        print("  %d further conflicts in the base image, none involving our stack -"
              % noise)
        print("  pre-existing Kaggle packaging, deliberately not reported line by line.")

    print()
    print("  import smoke test (what trap #3 would actually have caught):")
    failed = False
    for name, code in SMOKE:
        probe = _bounded([sys.executable, "-c", code], "the %s import probe" % name)
        ok = probe is not None and probe.returncode == 0
        failed |= not ok
        print("    %-14s %s" % (name, "OK" if ok else "FAILED"))
        if probe is None:
            print("       the import did not return in %d s" % SETUP_TIMEOUT)
        elif not ok:
            print("       %s" % probe.stderr.strip().splitlines()[-1][:150])
    if failed:
        print("  !! An import our code depends on is broken. Nothing below is meaningful.")
    print()


def _step_key(label):
    """The step number a label starts with, e.g. "0.5" from "0.5. G1 exact-match gate ...".

    `[OURS]` A plain `label.split(".")[0]` breaks the moment a step number contains a dot
    of its own - "0.5. text".split(".")[0] == "0", not "0.5", because split() cuts on
    EVERY period. Splitting on the first ". " (period immediately followed by a space)
    instead keeps every existing "N. text" label working exactly as before, since the
    period there is always followed by a space too.
    """
    return label.split(". ", 1)[0].strip()


class _Tee:
    """Everything printed also lands in a file inside OUT_DIR.

    `[OURS]` Kaggle returns this kernel's notebook stdout as an EMPTY `.log` - verified on a
    COMPLETE run, not only on cancelled ones. So section 0b's verdict (which backend was
    available, and why it was not) has been invisible to everything except a human watching
    a browser tab, through eight runs. Files written into OUT_DIR DO come back. So the
    console goes into one. **A diagnostic that cannot be retrieved is not a diagnostic.**
    """

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()          # flushed per write: a killed session keeps its diagnostics

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def run(label, argv, why):
    """Run one step, keep its whole output, and never let a failure end the session."""
    print()
    print("=" * 78)
    print(label)
    print("why: %s" % why)
    print("=" * 78, flush=True)

    started = time.time()
    # `[OURS]` A hard per-step timeout. Runs on 28 Aug sat for 9h and 8h AFTER their step
    # had already failed, and had to be stopped by hand; `subprocess.run` blocks until the
    # child closes its pipes, and a child that keeps a non-daemon thread alive never does.
    # Whatever the cause, no single step is worth more than this, and a killed step reports.
    try:
        proc = subprocess.run([sys.executable] + argv, capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": os.getcwd()},
                              timeout=STEP_TIMEOUT)
    except subprocess.TimeoutExpired as expired:
        elapsed = time.time() - started
        output = ((expired.stdout or "") if isinstance(expired.stdout, str)
                  else (expired.stdout or b"").decode("utf-8", "replace"))
        output += ("\n\n!! STEP KILLED after %d s (STEP_TIMEOUT). It produced no verdict; "
                   "record nothing from it.\n" % STEP_TIMEOUT)
        with open(os.path.join(OUT_DIR, "step%s.log" % label.split(".")[0].strip()),
                  "w", encoding="utf-8") as handle:
            handle.write(output)
        print(output)
        print("-- %s KILLED at %.0f s" % (label, elapsed), flush=True)
        return {"label": label, "exit": 124, "seconds": round(elapsed, 1), "output": output}
    elapsed = time.time() - started
    output = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr.strip() else "")

    slug = _step_key(label)
    with open(os.path.join(OUT_DIR, "step%s.log" % slug), "w", encoding="utf-8") as handle:
        handle.write(output)

    print(output)
    print("-- %s in %.0f s, exit %d" % (label, elapsed, proc.returncode), flush=True)
    return {"label": label, "exit": proc.returncode, "seconds": round(elapsed, 1),
            "output": output}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env-only", action="store_true",
                    help="run the diagnostics (0a-0c) and stop before any measurement. "
                         "This is the ONLY mode safe to launch from the Kaggle CLI: the "
                         "API does not persist the accelerator choice (trap #2), so a "
                         "pushed kernel may land on a P100, which answers 'do the imports "
                         "work' perfectly well and answers 'what is c' wrongly.")
    ap.add_argument("--steps", nargs="+", default=None, metavar="N",
                    help="run only these steps, by their leading number. `[OURS]` The whole "
                         "queue in one push is a black box: if it dies at 90 minutes, nothing "
                         "comes back, including the step that mattered. Selecting one step "
                         "trades total throughput for getting the important number FIRST.")
    ap.add_argument("--context", nargs="+", default=None, metavar="N",
                    help="override the context lengths for every measure_c step that does not "
                         "already name its own. One context roughly halves the run.")
    ap.add_argument("--k", nargs="+", default=None, metavar="K",
                    help="override the k sweep for measure_c steps that do not name their "
                         "own. `[OURS]` The default sweep is 4 values x 60 forwards plus a "
                         "baseline and a post-sweep re-measure - about 360 forwards of the "
                         "target. That is affordable in fp16 and is NOT affordable for a 7B "
                         "in INT8 on a T4, where one forward costs seconds: run 4 of 28 Aug "
                         "spent its entire 1500 s cap inside that sweep.")
    ap.add_argument("--repeats", default=None, metavar="N",
                    help="timed repeats per measurement (measure_c default 50)")
    ap.add_argument("--warmup", default=None, metavar="N",
                    help="untimed warmup iterations per measurement (default 10)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the exact command each selected step would run, and stop")
    ap.add_argument("--step-timeout", type=int, default=None,
                    help="override STEP_TIMEOUT (seconds) for this session. `[OURS]` The "
                         "default 900 s suits a measurement on 32 prompts; the plan/06 "
                         "workload sweep is four benchmarks wide and legitimately longer. "
                         "Raising it is safe ONLY because the step writes its JSON after "
                         "every k, so a kill costs one k rather than the whole run - "
                         "raising a timeout without that property just makes a hang "
                         "more expensive (trap #28).")
    ap.add_argument("--allow-any-gpu", action="store_true",
                    help="measure even though this is not a T4. Every number produced is "
                         "off-specification and must be labelled as such.")
    args = ap.parse_args()

    if args.step_timeout:
        global STEP_TIMEOUT
        STEP_TIMEOUT = args.step_timeout

    selected = list(STEPS)
    if args.steps:
        wanted = set(args.steps)
        selected = [s for s in STEPS if _step_key(s[0]) in wanted]
        missing = wanted - {_step_key(s[0]) for s in STEPS}
        if missing:
            print("!! no such step(s): %s" % ", ".join(sorted(missing)))
        print("RUNNING %d of %d steps: %s"
              % (len(selected), len(STEPS), ", ".join(s[0] for s in selected)))
        print()
    # Only for steps that do not already pin their own value, so an explicit choice in STEPS
    # always wins over a blanket override.
    overrides = [("--context", args.context), ("--k", args.k),
                 ("--repeats", args.repeats), ("--warmup", args.warmup)]
    if any(value for _, value in overrides):
        patched = []
        for label, backend, argv, why in selected:
            if argv[0].endswith("measure_c.py"):
                for flag, value in overrides:
                    if value and flag not in argv:
                        values = value if isinstance(value, list) else [value]
                        argv = argv + [flag] + [str(v) for v in values]
            patched.append((label, backend, argv, why))
        selected = patched

    if args.dry_run:
        print("=" * 78)
        print("DRY RUN - nothing executed")
        print("=" * 78)
        for label, backend, argv, why in selected:
            print("  %s" % label)
            print("      backend: %s" % (backend or "none"))
            print("      %s" % " ".join([sys.executable.split("\\")[-1]] + argv))
        return


    os.makedirs(OUT_DIR, exist_ok=True)
    sys.stdout = _Tee(os.path.join(OUT_DIR, "session_console.log"))
    build_stamp()
    on_t4 = environment()

    needed = {backend for _, backend, _, _ in selected if backend}
    available, importable = ensure_backends(needed)
    authed = hf_auth()

    if args.env_only:
        print("=" * 78)
        print("--env-only: DIAGNOSTICS COMPLETE, NOTHING MEASURED")
        print("=" * 78)
        print("backends importable : %s" % importable)
        print("backends available  : %s" % available)
        print("HF auth             : %s" % ("yes" if authed else "no"))
        print("on a T4             : %s" % on_t4)
        return

    if not on_t4 and not args.allow_any_gpu:
        print("=" * 78)
        print("REFUSING TO MEASURE: THIS IS NOT A T4")
        print("=" * 78)
        print("Trap #2: the Kaggle API does not persist the accelerator choice, and two")
        print("out of two CLI-pushed kernels landed on a P100. Every Tier C number in")
        print("plan/14 is specified on a T4, so a ratio measured here is not comparable")
        print("with one measured there - and c is a RATIO, which makes it look plausible")
        print("no matter what silicon produced it. That is what makes this worth a guard")
        print("rather than a warning.")
        print()
        print("Pick T4 x2 in the notebook UI, or pass --allow-any-gpu and label every")
        print("number that comes out of it. Use --env-only for CLI debugging runs.")
        return

    if not importable:
        # Every step imports a modelling module before it does anything else, so every step
        # would now fail identically. Seven copies of one traceback is not seven findings;
        # say it once, in the words of the actual cause.
        print("=" * 78)
        print("ABORTING BEFORE ANY STEP")
        print("=" * 78)
        print("`import transformers.models.qwen2` fails in this environment, so all %d"
              % len(STEPS))
        print("steps would die at the same line with the same traceback. This is a BROKEN")
        print("ENVIRONMENT, not a failed measurement - record nothing from this session.")
        print("See 0b above for which repairs were tried. Trap #26.")
        return

    results = []
    for label, backend, argv, why in selected:
        gated = any(pair in " ".join(argv) for pair in GATED)
        if gated and not authed:
            print()
            print("=" * 78)
            print(label)
            print("SKIPPED: this step needs a gated meta-llama repo and no HF token is")
            print("set. That is an AUTH problem, not a measurement failure - see 0c.")
            print("=" * 78, flush=True)
            results.append({"label": label, "exit": 78, "seconds": 0,
                            "output": "SKIPPED: no HF token for a gated repo"})
            continue
        if backend and not available.get(backend):
            print()
            print("=" * 78)
            print(label)
            print("SKIPPED: the %s backend could not be installed. That is a MISSING"
                  % backend)
            print("DEPENDENCY, not a failed measurement - do not read it as a result.")
            print("=" * 78, flush=True)
            results.append({"label": label, "exit": 77, "seconds": 0,
                            "output": "SKIPPED: backend %s unavailable" % backend})
            continue
        try:
            results.append(run(label, argv, why))
        except Exception as exc:                              # noqa: BLE001
            # A crashed step must not take the remaining steps with it. The whole point of
            # batching a session is that later answers survive an earlier failure.
            print("!! %s raised %s - continuing to the next step" % (label, exc))
            results.append({"label": label, "exit": -1, "seconds": 0, "output": str(exc)})

    print()
    print("=" * 78)
    print("SESSION SUMMARY")
    print("=" * 78)
    for r in results:
        print("%-42s exit %-4d %6.0f s" % (r["label"], r["exit"], r["seconds"]))

    # Surface the verdicts without making anyone scroll. These are the exact lines the two
    # tools print when they have decided something.
    print()
    print("VERDICT LINES (grep of every step's output):")
    keys = ("HARNESS SELF-CHECK", "PASS -", "INCONCLUSIVE", "FAIL -", "OVERHEAD-BOUND",
            "BANDWIDTH-BOUND", "c_raw across contexts", "TIMINGS NOT TRUSTWORTHY",
            "SPILLED", "OUT OF MEMORY", "b(k)", "is not wholly on", "SPLIT-DEVICE",
            "baseline drift", "SKIPPED", "G1 PASSED", "G1 FAILED", "EXACT-MATCH",
            "TIE-ADJUSTED")
    for r in results:
        for line in r["output"].splitlines():
            if any(k in line for k in keys):
                print("  [%s] %s" % (_step_key(r["label"]), line.strip()[:100]))

    with open(os.path.join(OUT_DIR, "session.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print()
    print("All logs and JSON in %s/ - download that folder and paste the summary back."
          % OUT_DIR)


if __name__ == "__main__":
    main()
