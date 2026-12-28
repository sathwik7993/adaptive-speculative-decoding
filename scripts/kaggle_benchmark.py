"""Prepare the T4 INT8 backend before importing any model code in the timed process."""
import subprocess
import sys

from kaggle_m2_session import ensure_backends, TIER_L_TRANSFORMERS


def main():
    available, importable = ensure_backends({"bitsandbytes"})
    if not available.get("bitsandbytes") or not importable:
        raise SystemExit("INT8 kernel or model imports unavailable")
    version = subprocess.check_output(
        [sys.executable, "-c", "import transformers; print(transformers.__version__)"],
        text=True).strip()
    if version != TIER_L_TRANSFORMERS:
        raise SystemExit("fast engine requires transformers " + TIER_L_TRANSFORMERS)
    subprocess.run([sys.executable, "-u", "scripts/fast_bench.py", *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()
