"""Local credentials, loaded from `.env`, with a bias against surprises.

Three properties this module exists to guarantee, none of which a bare
`python-dotenv` call gives you:

1. **The real environment wins.** A value already in `os.environ` is never
   overwritten by the file. On Kaggle, `HF_TOKEN` comes from Secrets and there
   is no `.env` at all; on Tier L it comes from the file. Code that calls
   `load_env()` behaves identically in both places, and a shell export made for
   one command is not silently reverted by a stale file.
2. **An empty value is not a value.** `.env` ships with every key present and
   blank, so `os.environ.get("HF_TOKEN")` would otherwise return `""` - which
   is truthy enough to reach an API and be rejected there, turning a missing
   credential into a confusing 401 far from its cause. Blank lines are skipped
   and `require()` refuses them.
3. **A secret is never returned by anything that prints.** `mask()` is the only
   way this module renders a token, and it renders a prefix and a length. The
   Kaggle token that had to be revoked in August was revoked because it reached
   a transcript; nothing here can put one there.
"""
import os
import pathlib

ENV_PATH = pathlib.Path(__file__).resolve().parent.parent / ".env"

# Keys whose value is a credential. `check_env.py` masks these and prints the
# rest verbatim; anything not listed here is assumed non-secret.
SECRET_KEYS = ("HF_TOKEN", "KAGGLE_API_TOKEN")


def parse_env(text):
    """`KEY=value` lines to a dict. Blank values are DROPPED, not stored as ""."""
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        # Tolerate quotes a human might add by habit; a token contains neither.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value:
            out[key] = value
    return out


def load_env(path=None, override=False):
    """Load `.env` into `os.environ`. Returns the keys it actually set.

    `override=False` (the default) means the ambient environment wins - see the
    module docstring. A missing file is not an error: on Kaggle there is none.
    """
    path = pathlib.Path(path) if path is not None else ENV_PATH
    if not path.is_file():
        return []
    loaded = []
    for key, value in parse_env(path.read_text(encoding="utf-8")).items():
        if override or not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return loaded


def require(name, why=""):
    """Return a credential or raise with the fix, never a partial guess.

    `[OURS]` The alternative - returning None and letting the caller reach an
    API without it - converts "you have not filled in .env" into an HTTP 401
    raised somewhere else entirely, which is a worse bug than a missing one.
    """
    load_env()
    value = os.environ.get(name, "").strip()
    if value:
        return value
    hint = " (%s)" % why if why else ""
    raise RuntimeError(
        "%s is not set%s.\n"
        "  Fill it in %s - the key is already there, blank - or export it for\n"
        "  this shell. Never paste it into a chat transcript.\n"
        "  On Kaggle this comes from Add-ons -> Secrets instead, not from .env."
        % (name, hint, ENV_PATH)
    )


def mask(value):
    """A token rendered safely: enough to tell two apart, not enough to use."""
    if not value:
        return "(unset)"
    value = str(value)
    if len(value) <= 8:
        return "%s (%d chars)" % ("*" * len(value), len(value))
    return "%s...%s (%d chars)" % (value[:4], value[-2:], len(value))
