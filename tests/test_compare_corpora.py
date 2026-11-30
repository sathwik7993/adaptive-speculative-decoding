"""Cross-corpus comparison, and the two ways it could quietly lie.

`[OURS]` This tool exists because changing a factor changes which proposals are
accepted, so two arms have different accept vectors, different evaluated masks and
different step counts - and `audit_signals.py`'s pairing needs matching n. What the
arms do share is the prompt set. Both tests below guard the places where that
sharing could be assumed rather than checked.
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
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/compare_tests")
SCRIPT = str(pathlib.Path("scripts/compare_corpora.py").resolve())

SPEC = importlib.util.spec_from_file_location(
    "compare_corpora", pathlib.Path("scripts/compare_corpora.py"))
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def _corpus(path, prompt_ids, **overrides):
    df = make_dummy_corpus(n_steps=len(prompt_ids) * 3)
    df = df.iloc[:len(prompt_ids) * 3].reset_index(drop=True)
    df["prompt_id"] = [p for p in prompt_ids for _ in range(3)]
    for key, value in overrides.items():
        df[key] = value
    write_corpus(df, path)
    return df


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args],
                          capture_output=True, text=True, cwd=".")


class Refusals(unittest.TestCase):
    def setUp(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)
        self.a, self.b = TMP / "a", TMP / "b"

    def test_differing_prompt_sets_are_refused(self):
        # Without the same prompts in both arms there is no cluster to pair on, and
        # the bootstrap would silently compare different populations.
        _corpus(self.a, ["gsm8k:1", "gsm8k:2"])
        _corpus(self.b, ["gsm8k:2", "gsm8k:3"])
        r = _run(str(self.a), str(self.b), "--resamples", "20")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("prompt sets differ", r.stdout + r.stderr)

    def test_two_factors_differing_is_refused_without_an_explicit_flag(self):
        # A two-factor difference cannot be attributed to either one, and a table of
        # differences invites exactly that attribution.
        # `make_dummy_corpus` already defaults target_quant to "int8", so BOTH arms
        # are set explicitly - a "variant" that happens to match the default is not a
        # variant, and the first version of this test made exactly that mistake.
        _corpus(self.a, ["gsm8k:1", "gsm8k:2"], target_quant="nf4", temperature=0.0)
        _corpus(self.b, ["gsm8k:1", "gsm8k:2"], target_quant="int8", temperature=0.7)
        r = _run(str(self.a), str(self.b), "--resamples", "20")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("more than one factor differs", r.stdout + r.stderr)

    def test_one_factor_differing_is_accepted_and_named(self):
        _corpus(self.a, ["gsm8k:1", "gsm8k:2"], target_quant="nf4")
        _corpus(self.b, ["gsm8k:1", "gsm8k:2"], target_quant="int8")
        r = _run(str(self.a), str(self.b), "--labels", "nf4", "int8",
                 "--resamples", "40")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("target_quant", r.stdout)


class AlphaIsARatioOfSums(unittest.TestCase):
    def test_a_long_prompt_is_not_weighted_like_a_short_one(self):
        # `sum j / sum min(j+1, k)` is the estimator. Averaging per-prompt alphas
        # would weight a 3-step prompt like a 20-step one and is a different, wrong
        # quantity - the mistake the alpha estimator was originally fixed for.
        table = {"p1": (30, 40), "p2": (1, 4)}      # 0.750 and 0.250
        got = compare._alpha_fn(table)(["p1", "p2"])
        self.assertAlmostEqual(got, 31 / 44, places=12)
        self.assertNotAlmostEqual(got, (0.75 + 0.25) / 2, places=3)

    def test_alphas_by_prompt_keeps_numerator_and_denominator_apart(self):
        df = _corpus(TMP / "c", ["gsm8k:1", "gsm8k:2"])
        table = compare.alphas_by_prompt(df)
        self.assertEqual(sorted(table), ["gsm8k:1", "gsm8k:2"])
        for accepted, evaluated in table.values():
            self.assertLessEqual(accepted, evaluated)
            self.assertIsInstance(accepted, int)


class TheBootstrapIsPaired(unittest.TestCase):
    def test_identical_arms_give_a_difference_of_exactly_zero(self):
        prompts = ["p%d" % i for i in range(20)]
        values = {p: float(i) for i, p in enumerate(prompts)}
        fn = lambda ps: float(np.mean([values[p] for p in ps]))   # noqa: E731
        point, lo, hi, _ = compare.bootstrap_difference(prompts, fn, fn, n=200)
        self.assertEqual(point, 0.0)
        # Paired: the SAME resample feeds both arms, so every replicate is zero too.
        self.assertEqual((lo, hi), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
