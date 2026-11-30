"""Build the optional Rust extension and install it into THIS Python.

    python scripts/build_native.py            build (release) + install
    python scripts/build_native.py --remove   uninstall; everything falls back to Python

`[OURS]` Run it with the interpreter the demo uses (run_demo.bat calls bare `python`).
Stop the Streamlit dashboard first: a running process locks the installed .pyd on
Windows. Needs Rust (rustup, stable MSVC toolchain) and maturin (`pip install maturin`).
The demo never needs this: without the extension, specaudit falls back to Python.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "rust" / "specaudit_rs"
WHEELS = CRATE / "target" / "wheels"


def run(cmd, env=None):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove", action="store_true")
    args = ap.parse_args()
    if args.remove:
        run([sys.executable, "-m", "pip", "uninstall", "-y", "specaudit_rs"])
        return
    env = dict(os.environ)
    cargo_bin = Path.home() / ".cargo" / "bin"     # rustup's default; often not yet on
    if shutil.which("cargo") is None and cargo_bin.exists():   # PATH in old shells
        env["PATH"] = str(cargo_bin) + os.pathsep + env.get("PATH", "")
    if WHEELS.exists():
        shutil.rmtree(WHEELS)
    run([sys.executable, "-m", "maturin", "build", "--release",
         "-m", str(CRATE / "Cargo.toml"), "-i", sys.executable], env=env)
    wheel = next(WHEELS.glob("specaudit_rs-*.whl"))
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps",
         str(wheel)])
    out = subprocess.run([sys.executable, "-c",
                          "from specaudit import _native; print(_native.backend())"],
                         cwd=ROOT, capture_output=True, text=True)
    print(out.stdout or out.stderr)


if __name__ == "__main__":
    main()
