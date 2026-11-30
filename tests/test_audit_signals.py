"""The offline signal audit: what counts as an observation, and what an interval is over.

`[OURS]` Two mistakes are available here and both are silent - they produce a number of
the right shape and the wrong value:

1. **Counting the abandoned tail.** The target verifies all k proposals in one forward
   pass, so a target-side signal EXISTS at every position. Acceptance does not: after the
   first rejection the remaining proposals were abandoned, not judged. Scoring them would
   add positions whose "acceptance" is an artefact of the step ending. This is the same
   rule the alpha estimator uses - denominator `min(j+1, k)`, not `k`.
2. **Bootstrapping over steps.** Steps inside one prompt share a context and are not
   independent draws; resampling them gives an interval far too narrow.
"""
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from scripts.audit_signals import (_pearson, _rank, _spearman, cluster_bootstrap,
                                   evaluated_mask, observations)


def record(prompt_id, k, n_accepted, draft_entropy):
    accept = [1] * n_accepted + [0] * (k - n_accepted)
    return {"prompt_id": prompt_id, "k": k, "accept_vector": accept,
            "draft_entropy": list(draft_entropy),
            "target_entropy": list(draft_entropy)}


class TestEvaluatedPositions(unittest.TestCase):

    def test_evaluated_count_is_min_n_accepted_plus_one_and_k(self):
        for n_accepted, expected in ((0, 1), (1, 2), (3, 4), (4, 4)):
            with self.subTest(n_accepted=n_accepted):
                mask = evaluated_mask([1] * n_accepted + [0] * (4 - n_accepted), 4)
                self.assertEqual(int(mask.sum()), expected)

    def test_the_rejected_position_is_evaluated_and_the_tail_is_not(self):
        mask = evaluated_mask([1, 1, 0, 0], 4)
        self.assertTrue(mask[2], "the position that was REJECTED was still judged")
        self.assertFalse(mask[3], "the position after a rejection was never judged")

    def test_step_aggregation_uses_ALL_k_not_the_evaluated_prefix(self):
        """`[OURS]` Aggregating over the evaluated prefix would leak the label.

        The evaluated window is `min(n_accepted + 1, k)` positions long, so its LENGTH is
        a function of the outcome being predicted: a step that accepted 4 averages 4
        values, one that accepted 0 averages 1. The feature would then encode n_accepted
        through its own sample size, and the correlation would partly be measuring that.

        A controller sees all k draft signals before any verification happens, so the
        step-level feature is over all k. Only the PER-TOKEN analysis restricts to
        evaluated positions, where acceptance is defined.
        """
        df = pd.DataFrame([record("p:1", 4, 1, [0.0, 0.0, 9.0, 9.0])])
        x, y, g = observations(df, "draft", "entropy", "step_mean")
        self.assertAlmostEqual(float(x[0]), 4.5, places=6,
                               msg="mean must be over all 4 proposals, not the first 2")
        x, y, g = observations(df, "draft", "entropy", "step_extremal")
        self.assertAlmostEqual(float(x[0]), 9.0, places=6,
                               msg="worst-case must see the whole step")

    def test_observations_drops_the_abandoned_tail(self):
        df = pd.DataFrame([record("p:1", 4, 1, [0.1, 0.2, 0.3, 0.4])])
        x, y, g = observations(df, "draft", "entropy", "per_token")
        self.assertEqual(len(x), 2, "k=4 with 1 accepted gives 2 evaluated positions")
        np.testing.assert_allclose(x, [0.1, 0.2])
        np.testing.assert_allclose(y, [1.0, 0.0])


class TestCorrelationStatistics(unittest.TestCase):

    def test_spearman_carries_a_sign(self):
        x = np.array([1.0, 2, 3, 4, 5])
        self.assertAlmostEqual(_spearman(x, 2 * x), 1.0, places=6)
        self.assertAlmostEqual(_spearman(x, -2 * x), -1.0, places=6)

    def test_ranks_average_ties(self):
        np.testing.assert_allclose(_rank(np.array([1.0, 1, 2, 3, 3])),
                                   [0.5, 0.5, 2.0, 3.5, 3.5])

    def test_spearman_sees_a_monotone_relation_pearson_understates(self):
        x = np.arange(1.0, 9.0)
        y = x ** 4                       # monotone, strongly non-linear
        self.assertAlmostEqual(_spearman(x, y), 1.0, places=6)
        self.assertLess(_pearson(x, y), 0.95,
                        "test is not exercising the difference between the two")

    def test_a_constant_signal_is_nan_not_zero(self):
        self.assertTrue(np.isnan(_pearson(np.ones(5), np.arange(5.0))))


class TestTheIntervalIsOverPrompts(unittest.TestCase):

    def test_resampling_is_over_prompts_not_observations(self):
        """Two prompts with opposite relations: a prompt-level resample must swing wide."""
        rng = np.random.default_rng(0)
        n = 40
        x = np.concatenate([np.linspace(0, 1, n), np.linspace(0, 1, n)])
        y = np.concatenate([np.linspace(0, 1, n), np.linspace(1, 0, n)])
        g = np.array(["a"] * n + ["b"] * n)
        lo, hi = cluster_bootstrap(x, y, g, _spearman, n=500)
        # Two clusters that disagree: some resamples draw two of one prompt, so the
        # interval must cover both the positive and the negative relation.
        self.assertLess(lo, -0.5)
        self.assertGreater(hi, 0.5)

    def test_more_prompts_narrow_the_interval(self):
        rng = np.random.default_rng(1)
        def interval(n_prompts):
            xs, ys, gs = [], [], []
            for p in range(n_prompts):
                x = rng.random(20)
                xs.extend(x); ys.extend(x + 0.1 * rng.random(20))
                gs.extend(["p%d" % p] * 20)
            lo, hi = cluster_bootstrap(np.array(xs), np.array(ys), np.array(gs),
                                       _spearman, n=400)
            return hi - lo
        self.assertLess(interval(20), interval(3),
                        "an interval over prompts must tighten as prompts are added")


if __name__ == "__main__":
    unittest.main(verbosity=2)
