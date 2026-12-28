"""The optional Rust extension (`rust/specaudit_rs`): the one place that decides if it runs.

`[OURS]` Python is the reference; Rust is an optional speed-up of the same functions
(concepts_brief.md, ADR-0007). No other module imports `specaudit_rs` directly. They ask
this module, and anything that reports a timing prints `backend()` next to it, so a
number can never be credited to the wrong implementation.

    SPECAUDIT_BACKEND=auto|python|native   default auto: Rust if built AND fresh
    SPECAUDIT_REQUIRE_NATIVE=1             any fallback to Python is an error

A build is fresh when the source hash compiled into it equals the hash of the crate's
sources on disk now. An edited-but-not-rebuilt crate is therefore "stale", not silently
used.

Build:  python scripts/build_native.py
"""
import hashlib
import importlib
import os
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "rust" / "specaudit_rs"
BACKENDS = ("auto", "python", "native")


def source_hash(root=CRATE):
    """sha256 over Cargo.toml, build.rs and Cargo.lock (each when present) and every
    src/**/*.rs, as b"<relative path>\\0<bytes>\\0", files in sorted path order.
    build.rs computes the same value at compile time."""
    root = Path(root)
    files = [root / f for f in ("Cargo.toml", "build.rs", "Cargo.lock")
             if (root / f).exists()] + sorted((root / "src").rglob("*.rs"))
    h = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


def select_backend(env, import_native, current_hash):
    """(extension module or None, reason). Pure: env, importer and hash are passed in."""
    choice = env.get("SPECAUDIT_BACKEND", "auto")
    if choice not in BACKENDS:
        raise ValueError("SPECAUDIT_BACKEND=%r; expected one of %s" % (choice, BACKENDS))
    require = env.get("SPECAUDIT_REQUIRE_NATIVE") == "1"
    if choice == "python":
        reason = "python (forced by SPECAUDIT_BACKEND=python)"
    else:
        try:
            module = import_native()
        except ImportError:
            reason = "python (Rust extension not built: python scripts/build_native.py)"
        else:
            built = getattr(module, "SOURCE_HASH", None)
            if built == current_hash():
                return module, "native specaudit_rs %s (%s)" % (module.__version__,
                                                               built[:12])
            reason = ("python (Rust extension is stale: built from %s, sources now %s; "
                      "rebuild with python scripts/build_native.py)"
                      % (str(built)[:12], current_hash()[:12]))
    if require or choice == "native":
        raise RuntimeError("Rust backend required but not usable: " + reason)
    return None, reason


def _import():
    return importlib.import_module("specaudit_rs")


def _hash_on_disk():
    # Without the crate sources (a copied-out install) there is nothing to be stale
    # against; trust the build.
    if not (CRATE / "Cargo.toml").exists():
        return getattr(_import(), "SOURCE_HASH", None)
    return source_hash()


_SELECTED = None


def _selected():
    """The backend choice, made once on first use - not at import, so an environment
    that demands an absent build fails where the backend is used, and the pure
    functions above stay importable and testable under any environment."""
    global _SELECTED
    if _SELECTED is None:
        _SELECTED = select_backend(os.environ, _import, _hash_on_disk)
    return _SELECTED


def __getattr__(name):
    # `_native.NATIVE` (extension module or None) and `_native.REASON`, chosen lazily.
    if name == "NATIVE":
        return _selected()[0]
    if name == "REASON":
        return _selected()[1]
    raise AttributeError(name)


def backend():
    """One line naming the implementation in use and why, for logs and result files."""
    return _selected()[1]


def ngram_index(tokens=(), n_max=4, n_min=2):
    """A prompt-lookup index from the backend in use (see specaudit.ngram.NgramIndex)."""
    native = _selected()[0]
    if native is not None:
        return native.NgramIndex([int(t) for t in tokens], n_max, n_min)
    from specaudit.ngram import NgramIndex
    return NgramIndex(tokens, n_max=n_max, n_min=n_min)


def lookup_plan(prompt, tokens):
    """Offline (available, agreeing) lengths for each position, for n=4..2."""
    prompt = list(map(int, prompt))
    tokens = list(map(int, tokens))
    native = _selected()[0]
    if native is not None:
        return native.lookup_plan(prompt, tokens)
    return python_lookup_plan(prompt, tokens)


def python_lookup_plan(prompt, tokens):
    """Reference implementation for integer lists, also used for timing parity."""
    from specaudit.ngram import NgramIndex
    index = NgramIndex(prompt)
    plan = []
    for i, token in enumerate(tokens):
        copy = index.propose(len(tokens) - i)
        accepted = next((j for j, t in enumerate(copy) if t != tokens[i + j]), len(copy))
        plan.append((len(copy), accepted))
        index.extend([token])
    return plan
