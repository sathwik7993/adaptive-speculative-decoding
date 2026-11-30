"""The decode-draw variance instrument, and the five ways it could report a small
number that means nothing.

`[OURS]` Every refusal in `decode_variance.py` guards a way of making `SD_decode`
come out too SMALL - the direction that flatters the project by making the published
intervals look complete. Repeated seeds, a T = 0 corpus, and too few draws all shrink
a spread toward zero without looking wrong in the output. Those get tests here; so
does the arithmetic that turns the spread into a corrected interval.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import unittest

import numpy as np

from specaudit.corpus import make_dummy_corpus, write_corpus

TMP = pathlib.Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
                   "C--Productivity-major-project-ideas/"
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/decvar_tests")
SCRIPT = str(pathlib.Path("scripts/decode_variance.py").resolve())

SPEC = importlib.util.spec_from_file_location(
    "decode_variance", pathlib.Path("scripts/decode_variance.py"))
dv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dv)


def _corpus(path, prompt_ids, decode_seed=None, **overrides):
    df = make_dummy_corpus(n_steps=len(prompt_ids) * 3)
    df = df.iloc[:len(prompt_ids) * 3].reset_index(drop=True)
    df["prompt_id"] = [p for p in prompt_ids for _ in range(3)]
    df["temperature"] = overrides.pop("temperature", 0.7)
    for key, value in overrides.items():
        df[key] = value
    write_corpus(df, path)
    meta = {"n_prompts": len(prompt_ids)}
    if decode_seed is not None:
        meta["decode_seed"] = decode_seed
    (pathlib.Path(path) / "collection.json").write_text(json.dumps(meta),
                                                        encoding="utf-8")
    return df


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args],
                          capture_output=True, text=True, cwd=".")


class Refusals(unittest.TestCase):
    def setUp(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)
        self.prompts = ["gsm8k:%d" % i for i in range(6)]

    def _four(self, **kw):
        paths = []
        for s in range(4):
            path = TMP / ("c%d" % s)
            _corpus(path, self.prompts, decode_seed=s, **kw)
            paths.append(str(path))
        return paths

    def test_three_seeds_are_refused(self):
        # An SD from three points has a 95% interval spanning a factor of ~4. Trap #44
        # was recorded precisely because TWO points already looked like a measurement.
        paths = self._four()[:3]
        r = _run(*paths)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a", (r.stdout + r.stderr))

    def test_temperature_zero_is_refused(self):
        # At T = 0 decoding is deterministic: the spread is not small, it is undefined,
        # and a printed 0.0000 would read as "measured, and negligible".
        paths = self._four(temperature=0.0)
        r = _run(*paths)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("deterministic", r.stdout + r.stderr)

    def test_differing_prompt_sets_are_refused(self):
        # Holding the prompt set FIXED is the entire reason the spread isolates the
        # decode draw; without it the number silently becomes prompt + decode.
        paths = self._four()
        _corpus(TMP / "c3", self.prompts[:-1] + ["gsm8k:99"], decode_seed=3)
        r = _run(*paths)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("different prompt set", r.stdout + r.stderr)

    def test_a_differing_factor_is_refused(self):
        paths = self._four()
        _corpus(TMP / "c3", self.prompts, decode_seed=3, target_quant="nf4")
        r = _run(*paths)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Only the decode seed may vary", r.stdout + r.stderr)

    def test_repeated_decode_seeds_are_refused(self):
        # Two copies of one draw are one draw. Counting them twice shrinks the SD.
        paths = self._four()
        _corpus(TMP / "c3", self.prompts, decode_seed=2)
        r = _run(*paths)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("repeated decode seeds", r.stdout + r.stderr)


class SeedProvenance(unittest.TestCase):
    def test_a_corpus_older_than_the_flag_falls_back_to_seed(self):
        # `corpora/gsm8k-n80-t07` predates --decode-seed and has no such key; its
        # decode randomness came from --seed. Reading 0 there is correct, not a default.
        TMP.mkdir(parents=True, exist_ok=True)
        df = _corpus(TMP / "old", ["gsm8k:1", "gsm8k:2"], decode_seed=None, seed=7)
        self.assertEqual(dv.decode_seed_of(TMP / "old", df), 7)

    def test_an_explicit_decode_seed_wins_over_seed(self):
        df = _corpus(TMP / "new", ["gsm8k:1", "gsm8k:2"], decode_seed=3, seed=7)
        self.assertEqual(dv.decode_seed_of(TMP / "new", df), 3)


class TheArithmetic(unittest.TestCase):
    def test_inflation_is_the_pythagorean_combination(self):
        # SE_total = sqrt(SE_prompt^2 + SD_decode^2). If SD equals the prompt SE the
        # published interval was too narrow by exactly sqrt(2).
        values = [1.0, 1.0, 1.0, 1.0]
        got = dv.summarise("flat", values, prompt_se=0.01)
        self.assertEqual(got["sd_decode"], 0.0)
        self.assertAlmostEqual(got["inflation"], 1.0, places=12)
        self.assertAlmostEqual(got["se_total"], 0.01, places=12)

        # A prompt SE equal to the decode SD means the published interval was too
        # narrow by exactly sqrt(2) - the case worth being able to recognise.
        v = [0.0, 0.02, 0.0, 0.02]
        got = dv.summarise("moving", v, prompt_se=float(np.std(v, ddof=1)))
        self.assertAlmostEqual(got["ratio"], 1.0, places=12)
        self.assertAlmostEqual(got["inflation"], np.sqrt(2), places=12)
        self.assertAlmostEqual(got["se_total"], np.sqrt(2) * got["sd_decode"],
                               places=12)

    def test_sd_is_the_sample_sd_not_the_population_one(self):
        # ddof=1. With eight seeds the difference is 7%, which is the same order as
        # the effect this whole run exists to measure.
        v = [0.1, 0.2, 0.3, 0.4]
        got = dv.summarise("q", v, prompt_se=0.01)
        self.assertAlmostEqual(got["sd_decode"], float(np.std(v, ddof=1)), places=12)
        self.assertNotAlmostEqual(got["sd_decode"], float(np.std(v)), places=4)

    def test_the_sd_interval_widens_as_seeds_get_fewer(self):
        wide = dv.sd_interval(0.01, 3)
        narrow = dv.sd_interval(0.01, 30)
        self.assertLess(wide[0], narrow[0])
        self.assertGreater(wide[1], narrow[1])
        # It brackets the point estimate rather than being centred on it.
        self.assertLess(narrow[0], 0.01)
        self.assertGreater(narrow[1], 0.01)


class TheSubsetPathMustMatchThePublishedInstrument(unittest.TestCase):
    def test_a_divergence_from_the_published_audit_is_reported(self):
        # The split check recomputes statistics on prompt subsets. If that path ever
        # drifts from `audit_signals.py`, the ratio it prints would compare two
        # different statistics - so the whole-set values are asserted equal first.
        TMP.mkdir(parents=True, exist_ok=True)
        df = _corpus(TMP / "agree", ["gsm8k:%d" % i for i in range(8)], decode_seed=0)
        published = {"rows": [{"side": "draft", "signal": "entropy",
                               "aggregation": "per_token", "statistic": "spearman",
                               "rho": 0.123456789}],
                     "paired": []}
        problems = dv.check_agreement(df, "entropy", published)
        self.assertTrue(problems, "a wrong published rho must be caught")
        self.assertIn("rho_draft_entropy", problems[0])


if __name__ == "__main__":
    unittest.main()
