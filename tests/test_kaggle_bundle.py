"""The bundle must be self-sufficient, because Tier C cannot be patched.

Trap #23: a session was lost whole to ONE file that was not in `FILES`, dying with
`ModuleNotFoundError` after every model had already downloaded. The build stamp
catches a stale upload; it cannot catch a file that was never listed. `[OURS]` The
only check that can is to unpack the bundle somewhere empty and import everything
it claims to run - which is what the machine will do, ten minutes and several
gigabytes later.
"""
import base64
import importlib.util
import io
import pathlib
import re
import shutil
import subprocess
import sys
import unittest
import zipfile

ROOT = pathlib.Path(".").resolve()
TMP = pathlib.Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
                   "C--Productivity-major-project-ideas/"
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/bundle_tests")

sys.path.insert(0, str(ROOT / "scripts"))
import make_kaggle_bundle as bundle  # noqa: E402


class Sessions(unittest.TestCase):
    def test_benchmark_prepares_int8_before_the_fresh_process(self):
        from unittest.mock import patch
        import kaggle_benchmark as kb
        text, _ = bundle.cell_text(ROOT, session="benchmark")
        compile(text, "cell", "exec")
        self.assertIn("scripts/kaggle_benchmark.py", text)
        self.assertIn("t4_benchmark.json", text)
        with patch.object(kb, "ensure_backends") as setup, \
                patch.object(kb.subprocess, "check_output", return_value=kb.TIER_L_TRANSFORMERS), \
                patch.object(kb.subprocess, "run") as run:
            setup.return_value = ({"bitsandbytes": False}, True)
            with self.assertRaises(SystemExit):
                kb.main()
            run.assert_not_called()
            setup.return_value = ({"bitsandbytes": True}, True)
            kb.main()
            setup.assert_called_with({"bitsandbytes"})
            self.assertIn("scripts/fast_bench.py", run.call_args.args[0])

    def test_every_named_session_is_in_the_file_list(self):
        # A session whose own script is unbundled fails on the GPU, not the laptop.
        for name, entry in bundle.SESSIONS.items():
            self.assertIn(entry, bundle.FILES,
                          "session %r runs %s, which is not bundled" % (name, entry))

    def test_every_bundled_file_exists(self):
        for name in bundle.FILES:
            self.assertTrue((ROOT / name).exists(), "%s is listed but missing" % name)

    def test_an_unknown_session_fails_at_build_time(self):
        with self.assertRaises(SystemExit):
            bundle.cell_text(ROOT, session="does-not-exist")


class TheBundleStandsAlone(unittest.TestCase):
    """Unpack into an empty directory and import what the session will import."""

    @classmethod
    def setUpClass(cls):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)
        cell, cls.expected = bundle.cell_text(ROOT, session="collect")
        b64 = re.search(r'BUNDLE = "([^"]+)"', cell).group(1)
        zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))).extractall(TMP)

    def test_the_cell_unpacks_every_listed_file(self):
        for name in self.expected:
            self.assertTrue((TMP / name).is_file(), "%s did not unpack" % name)

    def test_benchmark_imports_in_isolation(self):
        code = ("import sys; sys.path.insert(0, 'scripts'); import kaggle_benchmark, "
                "fast_bench, collect_traces, app.demo_core, specaudit.fast_engine, "
                "specaudit.equivalence, specaudit.controller, specaudit.loading")
        subprocess.run([sys.executable, "-c", code], cwd=TMP, check=True)

    def test_the_collect_session_and_its_scripts_import_in_isolation(self):
        scripts = ["scripts/collect_traces.py", "scripts/audit_signals.py",
                   "scripts/merge_corpora.py", "scripts/kaggle_collect_session.py"]
        for rel in scripts:
            code = ("import sys; sys.path.insert(0, %r); import importlib.util as u; "
                    "s = u.spec_from_file_location('m', %r); m = u.module_from_spec(s); "
                    "s.loader.exec_module(m)" % (str(TMP), str(TMP / rel)))
            proc = subprocess.run([sys.executable, "-c", code], cwd=str(TMP),
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0,
                             "%s does not import from the bundle alone:\n%s"
                             % (rel, proc.stderr[-600:]))


class TheSessionRefusesBeforeItSpends(unittest.TestCase):
    def test_the_headline_prompt_digest_is_pinned_to_the_tier_l_run(self):
        # The one-variable guarantee. If `workloads.load` ever changes its sampling,
        # this catches it here rather than after a Tier C run that cannot be compared.
        spec = importlib.util.spec_from_file_location(
            "kcs", ROOT / "scripts/kaggle_collect_session.py")
        session = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(session)
        sys.path.insert(0, str(ROOT))
        from specaudit import workloads
        prompts = workloads.load(session.WORKLOAD, session.N_PROMPTS, seed=0)
        self.assertEqual(workloads.digest(prompts), session.TIER_L_PROMPT_DIGEST)

    def test_the_vram_floor_exceeds_the_measured_int8_footprint(self):
        # 9.71 GB resident, 9.91 GB allocator peak, measured on a T4 in
        # docs/audits/headline-int8-c-2026-08-28.md. The floor must clear that.
        spec = importlib.util.spec_from_file_location(
            "kcs", ROOT / "scripts/kaggle_collect_session.py")
        session = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(session)
        self.assertGreater(session.MIN_FREE_GB, 9.91)


if __name__ == "__main__":
    unittest.main()
