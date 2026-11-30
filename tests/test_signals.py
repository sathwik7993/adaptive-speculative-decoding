"""Per-token signal definitions, pinned against hand-computed distributions.

`[OURS]` These live in their own file, on the CPU, because every other test of the signal
path needs a GPU and a model - which means the DEFINITIONS were never tested, only their
plumbing. Entropy in nats vs bits, margin in probability vs logit space, and pre- vs
post-temperature entropy are all silent errors: they produce plausible numbers that
correlate with acceptance and are wrong by a constant. plan/11 section 4 names the
temperature one "medium severity, easy to miss".

The expected values here are worked by hand from the distribution, not recomputed the way
the implementation computes them.
"""
import math
import unittest

import numpy as np

from specaudit.draft import token_signals


class TestSignalDefinitions(unittest.TestCase):

    def test_uniform_over_four_is_maximum_entropy(self):
        s = token_signals(np.full((1, 4), 0.25))
        self.assertAlmostEqual(float(s.entropy[0]), math.log(4), places=9,
                               msg="entropy must be in NATS, not bits (log2 4 = 2.0)")
        self.assertAlmostEqual(float(s.confidence[0]), 0.25, places=9)
        self.assertAlmostEqual(float(s.margin[0]), 0.0, places=9,
                               msg="a uniform distribution has no top-1/top-2 separation")

    def test_one_hot_is_zero_entropy_and_full_margin(self):
        p = np.array([[0.0, 1.0, 0.0, 0.0]])
        s = token_signals(p)
        self.assertAlmostEqual(float(s.entropy[0]), 0.0, places=9,
                               msg="0 log 0 must be taken as 0, not nan")
        self.assertAlmostEqual(float(s.confidence[0]), 1.0, places=9)
        self.assertAlmostEqual(float(s.margin[0]), 1.0, places=9)

    def test_worked_example(self):
        # H = -(0.5 ln 0.5 + 0.3 ln 0.3 + 0.2 ln 0.2), by hand.
        s = token_signals(np.array([[0.5, 0.3, 0.2]]))
        self.assertAlmostEqual(float(s.entropy[0]), 1.0296530140645737, places=9)
        self.assertAlmostEqual(float(s.confidence[0]), 0.5, places=9)
        self.assertAlmostEqual(float(s.margin[0]), 0.2, places=9,
                               msg="margin is top-1 MINUS top-2 in probability space")

    def test_signals_are_per_token_rows(self):
        s = token_signals(np.array([[0.25, 0.25, 0.25, 0.25],
                                    [0.0, 1.0, 0.0, 0.0],
                                    [0.5, 0.3, 0.1, 0.1]]))
        self.assertEqual(s.entropy.shape, (3,))
        self.assertEqual(s.confidence.shape, (3,))
        self.assertEqual(s.margin.shape, (3,))
        # Entropy falls as the distribution concentrates; margin rises with it.
        self.assertTrue(s.entropy[0] > s.entropy[2] > s.entropy[1])
        self.assertTrue(s.margin[0] < s.margin[2] < s.margin[1])

    def test_margin_never_exceeds_confidence(self):
        rng = np.random.default_rng(0)
        p = rng.random((50, 16))
        p /= p.sum(axis=-1, keepdims=True)
        s = token_signals(p)
        self.assertTrue(np.all(s.margin <= s.confidence + 1e-12))
        self.assertTrue(np.all(s.margin >= 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
