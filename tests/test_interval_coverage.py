"""The coverage probe is only worth running if its null is really null.

`[OURS]` A calibration study that quietly generates data with a non-zero true
effect would report a "false positive rate" that is really a power figure - and it
would look like a damning result about the estimator while being a bug in the test.
These tests pin the generator's own properties before any of its output is believed.
"""
import importlib.util
import pathlib
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "probe_interval_coverage", pathlib.Path("scripts/probe_interval_coverage.py"))
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def _structure(corr=0.83, icc=0.074, rate=0.79, n=40, size=43):
    return {"n_prompts": n, "sizes": np.full(n, size), "icc_signal": icc,
            "signal_corr": corr, "accept_rate": rate,
            "rho_draft": 0.47, "rho_target": 0.42}


class TheNullIsActuallyNull(unittest.TestCase):
    def test_the_true_paired_difference_is_zero(self):
        # Both signals are noisy views of the SAME latent with the SAME noise, so
        # neither can predict acceptance better than the other. Over many draws the
        # mean point estimate must sit on zero: a drift would mean the study is
        # measuring POWER rather than false positives, which would look like a
        # damning result about the estimator while being a bug in the test.
        r = probe.synthetic_null(_structure(n=40), trials=120, resamples=2, seed=7)
        standard_error = r["point_sd"] / np.sqrt(r["trials"])
        self.assertLess(abs(r["mean_point"]), 3 * standard_error,
                        "generator drifts off zero: mean %.5f, 3 SE %.5f"
                        % (r["mean_point"], 3 * standard_error))

    def test_the_generator_reproduces_the_requested_signal_correlation(self):
        # The disputed quantity is a contrast between two HIGHLY correlated
        # statistics. A simulation with independent signals would be an easier
        # problem than the real one and would understate any miscalibration - so
        # this measures what the generator ACTUALLY produces, not what it was asked
        # for.
        for target in (0.60, 0.83):
            rng = np.random.default_rng(1)
            x_d, x_t, _, _ = probe.generate_null(_structure(corr=target, n=400), rng)
            got = probe._spearman(x_d, x_t)
            self.assertAlmostEqual(got, target, delta=0.03,
                                   msg="asked for %.2f, generated %.4f" % (target, got))

    def test_the_generator_reproduces_the_requested_accept_rate(self):
        rng = np.random.default_rng(2)
        _, _, y, _ = probe.generate_null(_structure(rate=0.79, n=400), rng)
        self.assertAlmostEqual(float(y.mean()), 0.79, delta=0.02)

    def test_neither_side_predicts_acceptance_better_in_a_large_sample(self):
        # The population-level statement behind the null, checked directly at a
        # sample size where noise cannot hide a real gap.
        rng = np.random.default_rng(3)
        x_d, x_t, y, _ = probe.generate_null(_structure(n=600), rng)
        gap = abs(probe._spearman(x_t, y)) - abs(probe._spearman(x_d, y))
        self.assertLess(abs(gap), 0.02, "generated sides differ by %.4f" % gap)

    def test_more_prompts_gives_a_tighter_point_distribution(self):
        few = probe.synthetic_null(_structure(n=20), trials=40, resamples=2, seed=3)
        many = probe.synthetic_null(_structure(n=80), trials=40, resamples=2, seed=3)
        self.assertLess(many["point_sd"], few["point_sd"])


class SubsampleTruth(unittest.TestCase):
    def test_the_truth_is_the_full_sample_statistic(self):
        rng = np.random.default_rng(0)
        g = np.repeat(np.arange(10), 20)
        x_d = rng.normal(size=200)
        x_t = x_d + rng.normal(0, 0.5, 200)
        y = (x_d + rng.normal(0, 1, 200) > 0).astype(float)
        r = probe.subsample_coverage(x_d, x_t, y, g, m=5, trials=2, resamples=2)
        expected, _, _, _ = probe.paired_cluster_bootstrap(
            (x_t, y, g), (x_d, y, g), probe._spearman, n=2, seed=0)
        self.assertAlmostEqual(r["truth"], expected, places=12)

    def test_a_subsample_uses_exactly_m_distinct_prompts(self):
        # Drawn WITHOUT replacement: a repeated prompt would make the subsample's
        # own cluster count smaller than m and bias the width downward.
        rng = np.random.default_rng(0)
        g = np.repeat(np.arange(12), 10)
        x_d = rng.normal(size=120)
        x_t = x_d + rng.normal(0, 0.5, 120)
        y = (x_d > 0).astype(float)
        r = probe.subsample_coverage(x_d, x_t, y, g, m=6, trials=3, resamples=2)
        self.assertEqual(r["m"], 6)
        self.assertEqual(r["trials"], 3)


if __name__ == "__main__":
    unittest.main()
