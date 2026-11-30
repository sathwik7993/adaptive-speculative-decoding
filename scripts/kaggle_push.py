"""Push the M2 session to Kaggle, wait for it, bring the log back. One command, no clicking.

WHY THIS EXISTS

Four Tier C sessions were lost to the same shape of problem: the environment broke in a way
that took ten seconds to diagnose and a whole human round trip to observe. Copy a cell into
a browser, run it, wait, read a screenful, paste it back, fix, repeat. Each cycle cost the
author an evening, and the loop was so slow that fixes were batched - which is how two
independent bugs (traps #24 and #26) arrived in the same run and were mistaken for one.

`[OURS]` The fix is not a better guess. It is a **feedback loop the agent can run
unattended**: push, poll, pull, read. Minutes instead of evenings, and the failures come
back one at a time.

TRAP #2, AND WHY THIS IS NOW SAFE

The rule was "never CLI-push a measurement run", because two out of two pushed kernels
landed on a P100 while the notebook UI honoured T4. `[FACT]` That rule predates the
`machine_shape` field in kernel metadata, which this script sets explicitly and which the
server round-trips (pull it back and it is still there).

But a metadata field is a request, not a guarantee, so the guarantee lives downstream:
`kaggle_m2_session.py` reads the actual device at runtime and **refuses to measure on
anything that is not a T4**. A misallocation therefore self-reports instead of quietly
producing a plausible-looking ratio - which is the only reason `c` was dangerous here at
all. `c` is a ratio; it looks reasonable whatever silicon produced it.

USAGE

    python scripts/kaggle_push.py --env-only     # diagnostics, ~2 min, nothing measured
    python scripts/kaggle_push.py                # the full M2 queue
    python scripts/kaggle_push.py --no-wait      # push and return immediately
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_kaggle_bundle import cell_text                      # noqa: E402

SLUG = "sathwikchappala/major-project-runs"

# Kaggle's UI offers exactly one T4 option and it is the two-card one, so this single
# string is what "T4 x2" means over the API. The session prints `GPUs visible` either way,
# which is what actually settles it.
MACHINE_SHAPE = "NvidiaTeslaT4"

# The image the author's own sessions run on. Pinned deliberately: unpinning would fix the
# `kernels` breakage by moving to an image that does not have it, and would then diverge
# from what the notebook UI runs. The repair ladder in `ensure_backends()` is the fix.
DOCKER_IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
                "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")

TERMINAL = ("complete", "error", "cancelacknowledged", "cancelrequested")


def notebook(cell):
    """A one-cell notebook. Nothing is carried over from the previous version's outputs."""
    return {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": cell.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def metadata(code_file):
    return {
        "id": SLUG,
        "title": SLUG.split("/")[1],
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "docker_image": DOCKER_IMAGE,
        "machine_shape": MACHINE_SHAPE,
    }


def kaggle(*argv, **kwargs):
    return subprocess.run([sys.executable, "-m", "kaggle"] + list(argv),
                          capture_output=True, text=True, **kwargs)


def _normalise(word):
    """One status vocabulary, whatever the CLI decided to print this week.

    `[FACT]` On 28 Aug the CLI printed `complete`; the next day the same command printed
    `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` - the enum's repr, not its value. `[OURS]` The
    poller compared that against a list of bare words, matched nothing, and reported a
    finished kernel as "still running" until its budget expired. Trap #32. A status parser
    that trusts an external tool's formatting is a parser that will silently invert its
    answer one day, and the failure mode is indistinguishable from a hang - which is the
    one thing this whole script exists to tell apart.
    """
    word = word.strip().lower().replace(" ", "").replace("_", "")
    return word.rsplit(".", 1)[-1]


def status(version=None):
    """Returns the lowercased status word, or '' if the CLI said something unexpected.

    `[FACT]` Pushing a new version does NOT cancel the version already running - on 28 Aug,
    versions 2 and 3 of this kernel were observed RUNNING at the same time. `[OURS]` And the
    bare slug reports only the LATEST version, so a poller started before a later push
    silently switches to watching a different run and reports "still running" about a session
    it was never waiting for. That is what happened: the full-queue poller timed out at 7200 s
    describing the single-step run that had superseded it. Always address a version.
    """
    target = SLUG if version is None else "%s/%s" % (SLUG, version)
    out = kaggle("kernels", "status", target).stdout.strip()
    # "<slug> has status \"complete\"" - take what is between the quotes.
    if '"' in out:
        return _normalise(out.split('"')[1])
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-only", action="store_true",
                    help="run diagnostics 0a-0c and stop; nothing is measured")
    ap.add_argument("--allow-any-gpu", action="store_true")
    ap.add_argument("--steps", nargs="+", default=None, metavar="N",
                    help="run only these session steps, by leading number")
    ap.add_argument("--context", nargs="+", default=None, metavar="N",
                    help="override context lengths for measure_c steps")
    ap.add_argument("--k", nargs="+", default=None, metavar="K",
                    help="override the k sweep for measure_c steps")
    ap.add_argument("--step-timeout", default=None,
                    help="seconds any single session step may run before it is killed")
    ap.add_argument("--repeats", default=None, help="timed repeats per measurement")
    ap.add_argument("--warmup", default=None, help="warmup iterations per measurement")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--version", default=None,
                    help="poll and pull THIS kernel version rather than whatever is latest. "
                         "A new push does not cancel a running version, and the bare slug "
                         "reports only the latest one.")
    ap.add_argument("--wait-only", action="store_true",
                    help="skip the push; poll the run already in flight and pull its log")
    ap.add_argument("--timeout", type=int, default=1500,
                    help="HARD CAP on the kernel's run time, in seconds, enforced by Kaggle "
                         "itself. `[OURS]` On 28 Aug two pushes ran for 9h and 8h after "
                         "failing in the first 3 minutes, burned 21h of a 30h weekly quota, "
                         "and had to be stopped by hand - and their logs only came back "
                         "AFTER cancellation. A cap turns a hang into a report. Trap #28.")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks")
    ap.add_argument("--budget", type=int, default=7200, help="seconds before giving up")
    ap.add_argument("--work", default=None, help="scratch dir for the push payload")
    args = ap.parse_args()

    session_args = []
    if args.env_only:
        session_args.append("--env-only")
    if args.allow_any_gpu:
        session_args.append("--allow-any-gpu")
    if args.steps:
        session_args += ["--steps"] + [str(s) for s in args.steps]
    if args.context:
        session_args += ["--context"] + [str(c) for c in args.context]
    if args.k:
        session_args += ["--k"] + [str(k) for k in args.k]
    if args.step_timeout:
        session_args += ["--step-timeout", str(args.step_timeout)]
    if args.repeats:
        session_args += ["--repeats", str(args.repeats)]
    if args.warmup:
        session_args += ["--warmup", str(args.warmup)]

    root = pathlib.Path(__file__).resolve().parent.parent
    work = pathlib.Path(args.work) if args.work else root / ".kaggle-push"
    work.mkdir(parents=True, exist_ok=True)

    cell, expected = cell_text(root, session_args)
    code_file = "major-project-runs.ipynb"
    (work / code_file).write_text(json.dumps(notebook(cell), indent=1), encoding="utf-8")
    (work / "kernel-metadata.json").write_text(json.dumps(metadata(code_file), indent=2),
                                               encoding="utf-8")

    print("=" * 78)
    print("PUSHING %s" % SLUG)
    print("=" * 78)
    print("session args   : %s" % (" ".join(session_args) or "(none - full queue)"))
    print("machine_shape  : %s" % MACHINE_SHAPE)
    print("run-time cap   : %d s  (Kaggle stops it; a hang becomes a report)" % args.timeout)
    print("bundled files  : %d" % len(expected))
    for name in ("scripts/kaggle_m2_session.py", "scripts/measure_c.py"):
        print("hash %-26s %s" % (name.split("/")[-1], expected[name]))
    print()

    if not args.wait_only:
        push = kaggle("kernels", "push", "-p", str(work), "--accelerator", MACHINE_SHAPE,
                      "-t", str(args.timeout))
        print((push.stdout + push.stderr).strip())
        if push.returncode != 0:
            return 1
        if args.no_wait:
            return 0

    print()
    started = time.time()
    last = None
    while time.time() - started < args.budget:
        time.sleep(args.poll)
        now = status(args.version)
        if now != last:
            print("  %5.0f s  %s" % (time.time() - started, now or "?"), flush=True)
            last = now
        if now in TERMINAL:
            break
    else:
        print("  gave up waiting after %d s; the kernel is still running" % args.budget)
        return 2

    out = work / "output"
    out.mkdir(exist_ok=True)
    pull = kaggle("kernels", "output",
                  SLUG if args.version is None else "%s/%s" % (SLUG, args.version),
                  "-p", str(out), "-o")
    print((pull.stdout + pull.stderr).strip())

    logs = sorted(out.glob("*.log"))
    print()
    print("=" * 78)
    print("KERNEL LOG  (%s)" % (logs[0].name if logs else "none found"))
    print("=" * 78)
    for path in logs:
        # Kaggle's .log is a JSON array of {stream, time, data} records; print the data.
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
            for record in records:
                sys.stdout.write(record.get("data", ""))
        except Exception:                                      # noqa: BLE001
            sys.stdout.write(path.read_text(encoding="utf-8", errors="replace"))
    print()
    print("artifacts in %s" % out)
    return 0 if last == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
