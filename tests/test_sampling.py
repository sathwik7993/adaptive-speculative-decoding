"""Reference tests for the modified rejection sampler.

Written BEFORE the engine exists. The engine's hardest correctness bug is KV-cache
rollback (plan/11 section 4), but rollback is only meaningful if the acceptance rule it
serves is right. These tests pin the rule at its seam, using synthetic distributions and
no model.

The spec under test is the speculative-decoding theorem: the token stream produced by
draft-propose + modified-rejection-verify is distributed EXACTLY as if sampled from the
target alone. That statement is the independent source of truth here - the expected
values are the target distribution p, never a value recomputed the way the sampler
computes it.
"""
import unittest

import numpy as np

from specaudit.sampling import speculative_step


def first_emitted(result, proposed):
    """The first token the step outputs, derived only from the public return value."""
    return proposed[0] if result.n_accepted >= 1 else result.emitted


class TestOutputMatchesTargetDistribution(unittest.TestCase):
    """The core guarantee: output is distributed as the target, not the draft."""

    def test_first_token_is_distributed_as_the_target(self):
        rng = np.random.default_rng(0)
        V, k, trials = 5, 3, 200_000

        # A draft that disagrees sharply with the target. If the acceptance rule were
        # wrong (e.g. accepting on q, or forgetting to renormalise the residual), the
        # empirical distribution would drift toward q and this test would fail.
        p = np.array([
            [0.50, 0.20, 0.15, 0.10, 0.05],   # position 0 - the one under test
            [0.10, 0.40, 0.20, 0.20, 0.10],
            [0.25, 0.25, 0.25, 0.15, 0.10],
            [0.05, 0.05, 0.30, 0.30, 0.30],   # bonus position
        ])
        q = np.array([
            [0.05, 0.10, 0.15, 0.30, 0.40],   # deliberately near-opposite of p[0]
            [0.40, 0.10, 0.20, 0.20, 0.10],
            [0.10, 0.10, 0.20, 0.30, 0.30],
        ])

        counts = np.zeros(V)
        for _ in range(trials):
            proposed = np.array([rng.choice(V, p=q[i]) for i in range(k)])
            result = speculative_step(p, q, proposed, rng)
            counts[first_emitted(result, proposed)] += 1

        empirical = counts / trials
        # 200k trials -> s.e. of a proportion is at most ~0.0011; 0.005 is ~4.5 sigma.
        np.testing.assert_allclose(empirical, p[0], atol=0.005)


class TestGreedyExactMatch(unittest.TestCase):
    """G1 in miniature: at T=0 the step must reproduce pure target decoding exactly.

    plan/06 section 10 makes 100% exact-match at T=0 a hard halt. That gate is an
    end-to-end check on a real model; this is the same property at the seam, where a
    failure is diagnosable in milliseconds instead of hours.
    """

    def test_emits_the_target_argmax_whatever_the_draft_proposes(self):
        rng = np.random.default_rng(7)
        V, k = 6, 4
        target_tokens = [3, 1, 5, 0, 2]          # what pure target decoding would emit
        p = np.zeros((k + 1, V))
        for i, tok in enumerate(target_tokens):
            p[i, tok] = 1.0                       # temperature 0 -> one-hot

        q = np.full((k, V), 1.0 / V)              # draft is uniform: usually wrong

        for _ in range(2000):
            proposed = np.array([rng.choice(V, p=q[i]) for i in range(k)])
            result = speculative_step(p, q, proposed, rng)

            # Every accepted token must be the target's own choice.
            for i in range(result.n_accepted):
                self.assertEqual(proposed[i], target_tokens[i])
            # And the emitted token must be the target's choice at that position.
            self.assertEqual(result.emitted, target_tokens[result.n_accepted])


class TestPositionIndexing(unittest.TestCase):
    """Each position must be verified against its OWN target distribution.

    An off-by-one into p - reusing p[0] throughout, or reading p[i+1] - is the exact
    error class plan/11 section 1 warns produces a corpus that loads cleanly and is
    confidently wrong.
    """

    def test_second_token_follows_the_second_target_distribution(self):
        rng = np.random.default_rng(11)
        V, k, trials = 5, 3, 200_000

        p = np.array([
            [0.60, 0.10, 0.10, 0.10, 0.10],
            [0.05, 0.55, 0.20, 0.15, 0.05],   # position 1 - deliberately unlike p[0]
            [0.20, 0.20, 0.20, 0.20, 0.20],
            [0.10, 0.10, 0.30, 0.30, 0.20],
        ])
        q = np.array([
            [0.20, 0.20, 0.20, 0.20, 0.20],
            [0.30, 0.10, 0.30, 0.20, 0.10],
            [0.20, 0.20, 0.20, 0.20, 0.20],
        ])

        counts = np.zeros(V)
        seen = 0
        for _ in range(trials):
            proposed = np.array([rng.choice(V, p=q[i]) for i in range(k)])
            result = speculative_step(p, q, proposed, rng)
            if result.n_accepted >= 1:            # position 1 was reached
                counts[proposed[1] if result.n_accepted >= 2 else result.emitted] += 1
                seen += 1

        self.assertGreater(seen, 20_000, "too few steps reached position 1 to test it")
        np.testing.assert_allclose(counts / seen, p[1], atol=0.008)


if __name__ == "__main__":
    unittest.main(verbosity=2)
