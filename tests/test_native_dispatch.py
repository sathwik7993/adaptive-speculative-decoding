"""Which backend runs: one module (`specaudit._native`) decides, and says so.

`[OURS]` A timing credited to Rust that Python actually produced is the failure this
guards against (concepts_brief.md, risk 7). So: a missing or stale build falls back to
Python only in `auto` mode, never silently when Rust was asked for, and every choice
carries a reason that outputs can print.
"""
import unittest
from types import SimpleNamespace

from specaudit import _native

HASH = "a" * 64


def importer(module=None):
    """Stands in for importing the compiled extension: returns it, or fails like a
    missing build does."""
    def load():
        if module is None:
            raise ImportError("No module named 'specaudit_rs'")
        return module
    return load


BUILT = SimpleNamespace(__version__="0.1.0", SOURCE_HASH=HASH)


def select(env, module=BUILT, source_hash=HASH):
    return _native.select_backend(env, importer(module), lambda: source_hash)


class TestSelectBackend(unittest.TestCase):

    def test_auto_uses_a_fresh_build(self):
        native, why = select({})
        self.assertIs(native, BUILT)
        self.assertIn("0.1.0", why)

    def test_auto_falls_back_to_python_when_not_built(self):
        native, why = select({}, module=None)
        self.assertIsNone(native)
        self.assertIn("not built", why)

    def test_auto_falls_back_to_python_when_the_build_is_stale(self):
        native, why = select({}, source_hash="b" * 64)
        self.assertIsNone(native)
        self.assertIn("stale", why)

    def test_python_forced_ignores_a_fresh_build(self):
        native, why = select({"SPECAUDIT_BACKEND": "python"})
        self.assertIsNone(native)
        self.assertIn("forced", why)

    def test_native_asked_for_but_missing_or_stale_is_an_error(self):
        with self.assertRaises(RuntimeError):
            select({"SPECAUDIT_BACKEND": "native"}, module=None)
        with self.assertRaises(RuntimeError):
            select({"SPECAUDIT_BACKEND": "native"}, source_hash="b" * 64)

    def test_require_native_turns_any_fallback_into_an_error(self):
        with self.assertRaises(RuntimeError):
            select({"SPECAUDIT_REQUIRE_NATIVE": "1"}, module=None)
        with self.assertRaises(RuntimeError):
            select({"SPECAUDIT_REQUIRE_NATIVE": "1", "SPECAUDIT_BACKEND": "python"})

    def test_an_unknown_backend_name_is_refused(self):
        with self.assertRaises(ValueError):
            select({"SPECAUDIT_BACKEND": "rust"})


class TestImportHasNoSideEffects(unittest.TestCase):

    def test_module_imports_even_when_the_environment_demands_an_absent_build(self):
        # Choosing the backend happens on first use, so the pure functions above stay
        # testable (and importable) under any environment.
        import os
        import subprocess
        import sys
        env = dict(os.environ, SPECAUDIT_BACKEND="no-such-backend")
        out = subprocess.run([sys.executable, "-c",
                              "import specaudit._native as n; print(n.select_backend)"],
                             env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)


class TestSourceHash(unittest.TestCase):

    def test_hash_changes_when_any_source_file_changes(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_bytes(b"[package]\n")
            (root / "src" / "lib.rs").write_bytes(b"fn a() {}\n")
            first = _native.source_hash(root)
            self.assertEqual(first, _native.source_hash(root))
            (root / "src" / "lib.rs").write_bytes(b"fn b() {}\n")
            self.assertNotEqual(first, _native.source_hash(root))
            (root / "src" / "lib.rs").write_bytes(b"fn a() {}\n")
            (root / "src" / "more.rs").write_bytes(b"\n")
            self.assertNotEqual(first, _native.source_hash(root))

    def test_hash_covers_build_script_and_lock_file_when_present(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_bytes(b"x")
            (root / "src" / "lib.rs").write_bytes(b"y")
            before = _native.source_hash(root)
            (root / "build.rs").write_bytes(b"fn main() {}")
            with_build = _native.source_hash(root)
            (root / "Cargo.lock").write_bytes(b"pyo3 0.27.2")
            with_lock = _native.source_hash(root)
            self.assertEqual(len({before, with_build, with_lock}), 3)

    def test_known_value(self):
        # Worked by hand: sha256 of b"Cargo.toml\0x\0src/lib.rs\0y\0".
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_bytes(b"x")
            (root / "src" / "lib.rs").write_bytes(b"y")
            self.assertEqual(_native.source_hash(root),
                             "8494eb22aa95d907b5df83561f1a6d35bb8985f01fcd5b872d96d360c9ee5bf0")


if __name__ == "__main__":
    unittest.main()
