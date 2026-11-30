"""What credentials this machine has, without printing any of them.

    python scripts/check_env.py
    python scripts/check_env.py --install-kaggle-token

Every secret is rendered by `specaudit.env.mask` - a four-character prefix and a
length. `[OURS]` That is deliberate and not paranoia theatre: this output is the
kind of thing that gets pasted into a chat or an issue when something is broken,
and a token that reaches a transcript has to be revoked. A prefix and a length
answer every question you actually have ("is one set", "is it the one I just
pasted", "did I paste it with a trailing space") and answer none you don't.

`--install-kaggle-token` is the one action here that writes anything: it copies
KAGGLE_API_TOKEN from .env to ~/.kaggle/access_token, where the Kaggle CLI looks.
It is opt-in because writing a secret to a new location as a side effect of a
command called "check" would be a surprise, and surprises with secrets are how
they end up somewhere they should not be.
"""
import argparse
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from specaudit.env import ENV_PATH, SECRET_KEYS, load_env, mask  # noqa: E402

# key -> (what needs it, what to do when it is missing)
CHECKS = [
    ("HF_TOKEN", "gated HF repos and pushing",
     "https://huggingface.co/settings/tokens - NOT needed for the Qwen2.5 pair, "
     "which is ungated and cached locally"),
    ("KAGGLE_API_TOKEN", "the Kaggle CLI (current KGAT_ path)",
     "https://www.kaggle.com/settings -> Create New Token, then re-run with "
     "--install-kaggle-token"),
    ("KAGGLE_USERNAME", "the dataset namespace, NOT auth",
     "your Kaggle handle - only needed to push or pull a dataset"),
]

ACCESS_TOKEN_PATH = pathlib.Path.home() / ".kaggle" / "access_token"

# Captured at import, BEFORE anything loads the file, so "did this come from the
# shell or from .env?" stays answerable. `[OURS]` The first version asked
# `load_env()` which keys it had set and called the rest ambient - but `main()`
# had already loaded once, so load_env() set nothing the second time and every
# key was reported as ambient. A provenance check that reads the state it just
# mutated answers a question about itself; the snapshot has to predate the load.
AMBIENT = {k: v for k, v in os.environ.items() if v.strip()}


def report():
    load_env()
    from_file = [k for k, _, _ in CHECKS
                 if os.environ.get(k, "").strip() and k not in AMBIENT]
    print("\n.env: %s" % (ENV_PATH if ENV_PATH.is_file() else "%s (ABSENT)" % ENV_PATH))
    print("      %d of %d known key(s) came from the file: %s\n"
          % (len(from_file), len(CHECKS), ", ".join(from_file) or "-"))

    missing = []
    for key, needed_for, fix in CHECKS:
        value = os.environ.get(key, "").strip()
        shown = mask(value) if key in SECRET_KEYS else (value or "(unset)")
        source = ""
        if value and key in AMBIENT:
            # It was already in the ambient environment, so the file did not set
            # it. Worth saying: it is the usual cause of "I changed .env and
            # nothing changed".
            source = "  [from the environment, NOT .env]"
        print("  %-18s %-28s %s%s" % (key, shown, needed_for, source))
        if not value:
            missing.append((key, fix))

    print("\n  ~/.kaggle/access_token: %s"
          % ("present (%d bytes)" % ACCESS_TOKEN_PATH.stat().st_size
             if ACCESS_TOKEN_PATH.is_file() else "absent"))

    if missing:
        print("\n  Not set - fill the blank key in .env, or export it:")
        for key, fix in missing:
            print("    %-18s %s" % (key, fix))
    print("\n  Kaggle NOTEBOOKS do not see this file. HF_TOKEN for Tier C goes in")
    print("  Add-ons -> Secrets, never in a cell and never in the repo.\n")
    return missing


def install_kaggle_token():
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        print("KAGGLE_API_TOKEN is empty; nothing to install.")
        return 1
    ACCESS_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACCESS_TOKEN_PATH.write_text(token, encoding="utf-8")
    try:
        os.chmod(ACCESS_TOKEN_PATH, 0o600)
    except OSError:
        pass
    print("wrote %s (%s)" % (ACCESS_TOKEN_PATH, mask(token)))
    # Windows ignores the mode bits entirely - saying so is more useful than a
    # chmod that returns success and changes nothing.
    if os.name == "nt":
        print("NOTE: on Windows chmod 600 is a no-op. The file is readable by any\n"
              "      process running as you. That is the same exposure as .env.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--install-kaggle-token", action="store_true",
                    help="copy KAGGLE_API_TOKEN to ~/.kaggle/access_token")
    args = ap.parse_args()
    if args.install_kaggle_token:
        load_env()
        return install_kaggle_token()
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
