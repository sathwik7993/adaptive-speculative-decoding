"""Tier C: collect the HEADLINE pair's trace corpus, and analyse it in-session.

    !cd /kaggle/working && PYTHONPATH=/kaggle/working python scripts/kaggle_collect_session.py

WHAT THIS RUNS, AND WHY IN THIS ORDER

    0. environment     GPU model, free VRAM per card, versions against the Tier L
                       reference. Refuses to start if the 7B INT8 target cannot fit -
                       better to fail in 10 seconds than after a 15 GB download.
    1. prompt check    The prompt digest MUST equal the Tier L run's
                       `55a1363cbf829750`. That is what makes this a ONE-VARIABLE
                       comparison - same 80 GSM8K prompts, same T, same k, same
                       budget, different PAIR - rather than two runs that merely
                       sound comparable.
    2. collect         Both decode seeds from a SINGLE model load. `[OURS]` On this
                       tier the 7B target costs far more to load than to run
                       (161 ms/token measured, against a multi-GB download), and
                       loading it twice would also put two 15 GB fp16 staging copies
                       through Kaggle's host RAM at once.
    3. analyse         The full E5 grid and A5, in-session, on the CPU. plan/04
                       section 4: a Kaggle session is ephemeral, and a corpus that is
                       not analysed before it dies can cost a week. Running the
                       analysis here means the session yields an ANSWER even if the
                       corpus download later fails.
    4. summary         Hashes and headline numbers in one block to copy back.

`[OURS]` Collection is NOT a timing measurement, so nothing here is timed and no
number it prints may be quoted as one (traps #9 and #12). That is also why this
session is allowed to use the GPU freely, where `kaggle_m2_session.py` must not.
"""
import json
import os
import subprocess
import sys
import time

# The Tier L cell this run is the counterpart of. Same prompts, same temperature,
# same k, same budget - the PAIR is the only thing that differs.
TIER_L_PROMPT_DIGEST = "55a1363cbf829750"
TIER_L_REFERENCE = {"alpha": 0.7891, "a5_raw": 0.2060, "corpus": "gsm8k-n80-t07"}

WORKLOAD = "gsm8k"
N_PROMPTS = 80
K = 4
MAX_NEW_TOKENS = 48
TEMPERATURE = 0.7
DECODE_SEEDS = [0, 1]
OUT = os.environ.get("TIER_C_OUT", "corpora/headline-n80-t07")

# 7B INT8 weights measured at 9.71 GB resident with a 9.91 GB allocator peak on a T4
# (docs/audits/headline-int8-c-2026-08-28.md). Anything under this cannot run it.
MIN_FREE_GB = 11.0


def rule(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def environment():
    """Returns (ok, notes). Refuses early rather than after a multi-GB download."""
    rule("0. ENVIRONMENT")
    import torch
    import transformers
    print("torch %-16s (Tier L reference 2.13.0+cu126)" % torch.__version__)
    print("transformers %-10s (Tier L reference 5.16.1)" % transformers.__version__)
    try:
        import bitsandbytes
        print("bitsandbytes %s" % bitsandbytes.__version__)
    except Exception as exc:                                    # noqa: BLE001
        print("bitsandbytes MISSING (%s) - INT8 cannot load" % type(exc).__name__)
        return False, "bitsandbytes missing"

    if not torch.cuda.is_available():
        return False, "no CUDA device"
    count = torch.cuda.device_count()
    print("GPUs visible: %d" % count)
    usable = []
    for i in range(count):
        free, total = torch.cuda.mem_get_info(i)
        name = torch.cuda.get_device_name(i)
        ok = free / 1e9 >= MIN_FREE_GB
        print("  cuda:%d  %-22s %5.1f GB free of %5.1f GB   %s"
              % (i, name, free / 1e9, total / 1e9, "usable" if ok else "TOO SMALL"))
        if ok:
            usable.append(i)
    if not usable:
        print("\nThe 7B INT8 target needs ~%.0f GB free. `[OURS]` Refusing now rather"
              % MIN_FREE_GB)
        print("than after the download: an OOM 20 minutes in looks like a code fault.")
        return False, "no card with %.0f GB free" % MIN_FREE_GB
    return True, usable


def prompt_check():
    """The one-variable guarantee, checked by hash instead of asserted in a comment."""
    rule("1. PROMPT SET")
    sys.path.insert(0, ".")
    from specaudit import workloads
    prompts = workloads.load(WORKLOAD, N_PROMPTS, seed=0)
    digest = workloads.digest(prompts)
    print("%s x %d, digest %s" % (WORKLOAD, len(prompts), digest))
    print("Tier L counterpart               %s" % TIER_L_PROMPT_DIGEST)
    if digest != TIER_L_PROMPT_DIGEST:
        print("\nMISMATCH. This would not be a one-variable comparison against")
        print("`corpora/%s`, so the headline claim could not be made."
              % TIER_L_REFERENCE["corpus"])
        return False
    print("MATCH - pair is the only variable against the Tier L cell.")
    return True


def collect(device):
    rule("2. COLLECT  (both decode seeds, one model load)")
    cmd = [sys.executable, "-u", "scripts/collect_traces.py",
           "--pair", "headline", "--workloads", WORKLOAD,
           "--per-workload", str(N_PROMPTS), "--k", str(K),
           "--max-new-tokens", str(MAX_NEW_TOKENS),
           "--temperature", str(TEMPERATURE), "--seed", "0",
           "--decode-seed", *[str(s) for s in DECODE_SEEDS],
           "--tier", "C", "--device", "cuda:%d" % device,
           "--out", OUT, "--run-id", "headline-n80-t07"]
    print(" ".join(cmd) + "\n")
    started = time.time()
    proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": os.getcwd()})
    print("\ncollection exited %d after %.0f s (NOT a benchmark - traps #9, #12)"
          % (proc.returncode, time.time() - started))
    return proc.returncode == 0


def analyse(out_dirs):
    rule("3. ANALYSE  (CPU, in-session - the session may not survive to be re-run)")
    results = {}
    for out in out_dirs:
        print("\n--- %s ---" % out)
        proc = subprocess.run(
            [sys.executable, "-u", "scripts/audit_signals.py", out,
             "--resamples", "2000", "--out", "%s/signal_audit.json" % out],
            env={**os.environ, "PYTHONPATH": os.getcwd()},
            capture_output=True, text=True)
        text = proc.stdout or proc.stderr
        # Print the parts a human reads first; the JSON keeps everything.
        for line in text.splitlines():
            if any(t in line for t in ("alpha", "A5", "raw ", "sampling ", "records,",
                                       "SIDE, PAIRED", "AGGREGATION, PAIRED")):
                print("  " + line.strip())
        results[out] = proc.returncode
    return results


def summary(out_dirs):
    rule("4. SUMMARY  -  copy this block back")
    print("Tier L counterpart: corpora/%s  alpha %.4f  A5 %.4f"
          % (TIER_L_REFERENCE["corpus"], TIER_L_REFERENCE["alpha"],
             TIER_L_REFERENCE["a5_raw"]))
    for out in out_dirs:
        try:
            manifest = json.load(open("%s/manifest.json" % out))
            side = json.load(open("%s/collection.json" % out))
        except Exception as exc:                                # noqa: BLE001
            print("  %-36s UNREADABLE (%s)" % (out, type(exc).__name__))
            continue
        print("  %-36s sha %s  decode_seed %s  n_prompts %s  %.0f s"
              % (out, manifest["content_sha256"][:16], side.get("decode_seed"),
                 side.get("n_prompts"), side.get("seconds", 0)))
        print("  %-36s prompt_digest %s" % ("", side.get("prompt_digest")))
    print("\n`[OURS]` Two corpora, same prompts, different decoding randomness. They are")
    print("NOT shards: do not merge them. The comparison between them is trap #44's")
    print("check - if a conclusion differs across the two, it is not a conclusion.")
    print("\nDownload /kaggle/working/corpora before the session ends.")


def main():
    os.chdir(os.environ.get("TIER_C_ROOT", os.getcwd()))
    ok, info = environment()
    if not ok:
        print("\nREFUSING TO RUN: %s" % info)
        return 1
    if not prompt_check():
        return 1
    if not collect(info[0]):
        print("\nCollection failed. Nothing downstream is meaningful; stopping.")
        return 1
    out_dirs = ["%s-d%d" % (OUT, s) for s in DECODE_SEEDS]
    analyse(out_dirs)
    summary(out_dirs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
