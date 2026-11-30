"""One command for the Tier L correctness gates, with durable, timestamped evidence.

`[OURS]` docs/audits/number-traceability-2026-08-28.md found 30+ quantitative claims about
G1, the mutation harness (scripts/mutate_rollback.py) and the unit suite with no backing
file anywhere in the repo - including "2/2 rollback mutants killed" written down, per
HANDOFF.md, before the mutants had actually run. The pattern every time: a Tier L terminal
scrolled away and only the transcribed number survived.

This script is the fix: it runs the three Tier L gates, captures their verbatim console
output, and writes one JSON verdict per gate into a timestamped run directory under
`tier_l_results/`. The JSON always says whether the gate actually ran - `"status"` is one
of `PASSED`, `FAILED`, or `NOT RUN` (with a `reason`), and a gate that could not be
executed at all (no CUDA, an OOM before any verdict printed, a missing dependency) is
NEVER reported as passed. That distinction is the entire point.

Run: python scripts/run_tier_l_gates.py
Exit code: 0 only if every gate's status is PASSED; 1 otherwise.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, ".")

OUT_ROOT = "tier_l_results"


def sha256_12(path):
    """First 12 hex chars of the file's SHA-256, or "MISSING" if it can't be read.

    Same convention as `build_stamp()` in scripts/kaggle_m2_session.py: a hash per file
    turns "did this actually run against the code I think it did" from an inference into
    a lookup.
    """
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()[:12]
    except OSError:
        return "MISSING"


# Substrings that mean "this environment could not run the gate at all", distinct from
# "the gate ran and found a defect". Matched case-insensitively against the gate's
# combined stdout+stderr. `[OURS]` This list is deliberately narrow: an unmatched non-zero
# exit defaults to FAILED, never to NOT RUN, because silently downgrading a real failure
# into "environment problem" would be worse than the traceability gap this script exists
# to close.
INFRA_SIGNATURES = (
    ("out of memory", "CUDA out of memory (device does not have room for this gate's models)"),
    ("outofmemoryerror", "CUDA out of memory (device does not have room for this gate's models)"),
    ("no cuda gpus are available", "no CUDA device available on this machine"),
    ("torch.cuda.is_available() is false", "no CUDA device available on this machine"),
    ("cuda_visible_devices", "CUDA device not visible to this process"),
    ("modulenotfounderror", "a required Python dependency is not installed"),
    ("401 client error", "Hugging Face auth required for a gated model repo"),
    ("gated repo", "Hugging Face auth required for a gated model repo"),
)


def classify_result(returncode, output):
    """Turn a subprocess result into (status, reason).

    status is one of "PASSED", "FAILED", "NOT RUN". reason is populated only for
    "NOT RUN" - a FAILED gate's reason is the console log, not a one-liner, and a PASSED
    gate needs none.
    """
    if returncode == 0:
        return "PASSED", None
    lowered = output.lower()
    for needle, reason in INFRA_SIGNATURES:
        if needle in lowered:
            return "NOT RUN", reason
    return "FAILED", None


def environment_stamp():
    """Enough detail to interpret a verdict later: what ran it, and on what.

    Same fields `scripts/kaggle_m2_session.py`'s `environment()`/`build_stamp()` print for
    Tier C, captured as data instead of a print statement so it survives past the
    terminal.
    """
    import torch
    import transformers

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "NO CUDA"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "gpu_name": gpu_name,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


DEFAULT_TIMEOUT_SECONDS = 30 * 60


def run_gate(name, argv, specaudit_files, out_dir, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    """Run one gate to completion, capture it verbatim, and write durable artifacts.

    Writes `<name>.log` (the gate's raw stdout+stderr, unedited) and `<name>.json` (the
    machine-readable verdict) into `out_dir`, and returns the same dict that was written.

    `[OURS]` The single most important property here: if the subprocess cannot even be
    started (missing interpreter, missing script), or never finishes, that is caught and
    reported as "NOT RUN" - never as a silent hang of the whole runner, and never as
    "PASSED".
    """
    os.makedirs(out_dir, exist_ok=True)
    started = datetime.now(timezone.utc)
    t0 = time.time()

    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_seconds,
                               env={**os.environ, "PYTHONPATH": os.getcwd()})
        output = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr.strip() else "")
        status, reason = classify_result(proc.returncode, output)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        partial_stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        output = partial_stdout + "\n[TIMED OUT after %ss]" % timeout_seconds
        status = "NOT RUN"
        reason = "timed out after %ss with no verdict printed" % timeout_seconds
        exit_code = None
    except OSError as exc:
        # The command could not even be launched (e.g. missing interpreter/script).
        output = "COULD NOT LAUNCH: %r\ncommand: %s" % (exc, " ".join(map(str, argv)))
        status, reason = "NOT RUN", "could not launch the gate: %s" % exc
        exit_code = None

    duration = time.time() - t0
    finished = datetime.now(timezone.utc)

    log_path = os.path.join(out_dir, "%s.log" % name)
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(output)

    result = {
        "gate": name,
        "command": list(map(str, argv)),
        "status": status,
        "reason": reason,
        "exit_code": exit_code,
        "started_at_utc": started.isoformat(),
        "finished_at_utc": finished.isoformat(),
        "duration_seconds": round(duration, 1),
        "console_log_file": os.path.basename(log_path),
        "environment": environment_stamp(),
        "specaudit_file_hashes": {path: sha256_12(path) for path in specaudit_files},
    }

    json_path = os.path.join(out_dir, "%s.json" % name)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    return result


def overall_exit_code(results):
    """0 only if every gate's status is PASSED.

    `[OURS]` A gate that could not be run is not a clean bill of health. Folding NOT RUN
    into a green exit code would recreate the exact failure mode this script exists to
    close - a caller (a CI step, a habit of glancing at `$?`) treating "didn't run" as
    "ran and passed".
    """
    return 0 if all(r["status"] == "PASSED" for r in results) else 1


# Which specaudit/*.py files each gate actually exercises, read off each gate's own
# imports (scripts/g1_exact_match.py, scripts/mutate_rollback.py -> tests/test_engine.py,
# tests/test_*.py -> tests/fixture.py) rather than hashing the whole directory
# regardless of relevance. Same manual-list convention as `build_stamp()` in
# scripts/kaggle_m2_session.py - re-check this list by hand if those imports change.
GATES = [
    {
        "name": "unit_suite",
        "argv": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
        "specaudit_files": [
            "specaudit/corpus.py", "specaudit/draft.py", "specaudit/engine.py",
            "specaudit/equivalence.py", "specaudit/sampling.py", "specaudit/trust.py",
        ],
    },
    {
        "name": "g1_exact_match",
        "argv": [sys.executable, "scripts/g1_exact_match.py", "--pair", "tier-l"],
        "specaudit_files": [
            "specaudit/draft.py", "specaudit/engine.py", "specaudit/equivalence.py",
            "specaudit/loading.py",
        ],
    },
    {
        "name": "mutation_harness",
        "argv": [sys.executable, "scripts/mutate_rollback.py"],
        "specaudit_files": [
            "specaudit/draft.py", "specaudit/engine.py", "specaudit/equivalence.py",
        ],
    },
]


def main():
    run_dir_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join(OUT_ROOT, run_dir_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("TIER L GATES  ->  %s" % out_dir)
    print("=" * 78)

    results = []
    for gate in GATES:
        print()
        print("-" * 78)
        print(gate["name"])
        print("-" * 78, flush=True)
        try:
            result = run_gate(gate["name"], gate["argv"], gate["specaudit_files"], out_dir)
        except Exception as exc:                                  # noqa: BLE001
            # The runner itself must survive one gate blowing up in a way run_gate did not
            # anticipate - the remaining gates still need to run and be recorded honestly.
            result = {"gate": gate["name"], "status": "NOT RUN",
                      "reason": "runner raised %r before a verdict was produced" % exc,
                      "exit_code": None}
            print("!! %s: %s" % (gate["name"], result["reason"]))
        results.append(result)
        print("%s -> %s%s" % (gate["name"], result["status"],
                               " (%s)" % result["reason"] if result.get("reason") else ""))

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump({"run_dir": out_dir, "gates": results}, handle, indent=2)

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for result in results:
        print("  %-20s %s" % (result["gate"], result["status"]))
    print()
    print("Artifacts written to %s/" % out_dir)

    return overall_exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
