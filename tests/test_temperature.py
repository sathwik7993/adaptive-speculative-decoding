"""Temperature-scaled speculation: the sampling distribution, and what stays raw.

plan/11 section 4 flags pre- vs post-temperature entropy as a "medium severity, easy to
miss" error class, and `specaudit/draft.py` pre-committed to the resolution before any
sampling existed:

    entropy and confidence are computed from the model's RAW softmax (temperature 1),
    not from a temperature-scaled sampling distribution ... When temperature-scaled
    sampling lands, the scaled distribution becomes a SEPARATE field used only by the
    rejection sampler.

So there are two distributions per position and they must not be confused: `probs` is the
model's opinion and feeds the SIGNALS; `sampling_probs` is what the sampler draws from and
feeds the ACCEPTANCE RULE. A corpus that mixed them would load cleanly, correlate
plausibly, and be wrong by a factor nobody could see.
"""
import math
import unittest

import numpy as np

from specaudit.draft import scale_logits, token_signals


class TestScaledSamplingDistribution(unittest.TestCase):

    def test_temperature_one_is_the_plain_softmax(self):
        logits = np.array([[0.0, math.log(2), math.log(4)]])
        np.testing.assert_allclose(scale_logits(logits, 1.0),
                                   [[1 / 7, 2 / 7, 4 / 7]], rtol=1e-9)

    def test_temperature_sharpens_below_one_and_flattens_above(self):
        logits = np.array([[0.0, math.log(2), math.log(4)]])
        # T=0.5 squares the odds: exp(2*logits) = [1, 4, 16].
        np.testing.assert_allclose(scale_logits(logits, 0.5),
                                   [[1 / 21, 4 / 21, 16 / 21]], rtol=1e-9)
        # T=2 halves them: exp(0.5*logits) = [1, sqrt2, 2].
        z = 1 + math.sqrt(2) + 2
        np.testing.assert_allclose(scale_logits(logits, 2.0),
                                   [[1 / z, math.sqrt(2) / z, 2 / z]], rtol=1e-9)

    def test_temperature_zero_is_the_greedy_one_hot(self):
        logits = np.array([[0.0, math.log(2), math.log(4)]])
        np.testing.assert_allclose(scale_logits(logits, 0.0), [[0.0, 0.0, 1.0]])

    def test_scaling_is_shift_invariant(self):
        """A constant added to every logit must not move the distribution."""
        logits = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(scale_logits(logits, 0.7),
                                   scale_logits(logits + 100.0, 0.7), rtol=1e-9)

    def test_rows_are_scaled_independently(self):
        logits = np.array([[0.0, math.log(4)], [math.log(4), 0.0]])
        out = scale_logits(logits, 0.5)
        np.testing.assert_allclose(out[0], [1 / 17, 16 / 17], rtol=1e-9)
        np.testing.assert_allclose(out[1], [16 / 17, 1 / 17], rtol=1e-9)

    def test_extreme_logits_do_not_overflow(self):
        out = scale_logits(np.array([[900.0, 0.0, -900.0]]), 0.1)
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)

    def test_signals_are_NOT_computed_from_the_scaled_distribution(self):
        """The pre-committed rule, stated as a number.

        Raw entropy is a property of the model. Scaled entropy is a property of the
        sampling policy. Logging the second under the first's name is the trap.
        """
        logits = np.array([[0.0, math.log(2), math.log(4)]])
        raw = token_signals(scale_logits(logits, 1.0))
        scaled = token_signals(scale_logits(logits, 0.7))
        self.assertLess(float(scaled.entropy[0]), float(raw.entropy[0]),
                        "T<1 concentrates, so the two entropies must differ - if this "
                        "fails the test cannot detect the confusion it exists to catch")


# ---------------------------------------------------------------------------
# A synthetic target and draft. `[OURS]` The safety property at T > 0 is
# DISTRIBUTIONAL - the emitted token must be drawn from the target's sampling
# distribution however bad the draft is - and a distributional claim needs sample size,
# not realism. A 5-token vocabulary on the CPU gives 20,000 draws in seconds; the real
# 152k-vocabulary model would give a handful in the same time and could not detect a 5%
# distortion. Trap #12's lesson in a different register: "it ran" is not evidence.
# ---------------------------------------------------------------------------
import types

import torch

from specaudit.draft import DraftProposal
from specaudit.engine import speculate_step_uncached

VOCAB = 5
# Deliberately asymmetric: a uniform target would hide an indexing error.
TARGET_LOGITS = np.array([2.0, 0.5, -1.0, 0.0, 1.25])


def fake_target(logits_row):
    """A target whose next-token logits are the same at every position."""
    def call(input_ids, use_cache=False, past_key_values=None, **kw):
        n = input_ids.shape[1]
        rows = torch.tensor(np.tile(logits_row, (n, 1)), dtype=torch.float32)
        return types.SimpleNamespace(logits=rows.unsqueeze(0), past_key_values=None)
    return call


def fake_draft(sampling_probs, _unused=None):
    """A draft that samples from `sampling_probs` and reports it honestly.

    It takes `temperature` and `rng` because at T > 0 the engine supplies both - a draft
    adapter has to tolerate the engine's calling convention. It ignores `temperature` on
    purpose: this draft's distribution is fixed by the test, and that is what makes it
    adversarial. The guarantee under test is that the OUTPUT is unaffected by how wrong
    the draft's distribution is.
    """
    k_probs = np.asarray(sampling_probs, dtype=np.float64)

    def propose(input_ids, k, past_key_values=None, temperature=None, rng=None):
        rows = np.tile(k_probs, (k, 1))
        tokens = np.array([rng.choice(VOCAB, p=k_probs) for _ in range(k)])
        sig = token_signals(rows)
        return DraftProposal(tokens=tokens, probs=rows, sampling_probs=rows,
                             entropy=sig.entropy, confidence=sig.confidence,
                             margin=sig.margin, past_key_values=None)
    return propose


class TestOutputIsTargetDistributedAtTemperature(unittest.TestCase):
    """The safety property, at T > 0: a bad draft costs time, never correctness."""

    def run_steps(self, draft_probs, temperature, n=20000, k=1, seed=7):
        rng = np.random.default_rng(seed)
        target = fake_target(TARGET_LOGITS)
        propose = fake_draft(draft_probs)
        ids = torch.tensor([[0]])
        counts = np.zeros(VOCAB)
        for _ in range(n):
            out = speculate_step_uncached(propose, target, ids, k=k, rng=rng,
                                          temperature=temperature)
            counts[int(out.tokens[0])] += 1
        return counts / counts.sum()

    def assert_matches_target(self, empirical, temperature, n=20000):
        expected = scale_logits(TARGET_LOGITS[None, :], temperature)[0]
        # Total variation, against a generous multiple of the Monte-Carlo standard error.
        tv = 0.5 * np.abs(empirical - expected).sum()
        tolerance = 4.0 * VOCAB * math.sqrt(0.25 / n)
        self.assertLess(tv, tolerance,
                        "emitted distribution TV %.4f from the target sampling distribution, tolerance %.4f; empirical %s expected %s"
                        % (tv, tolerance, empirical, expected))

    def test_a_uniform_draft_still_emits_target_samples(self):
        uniform = np.full(VOCAB, 1.0 / VOCAB)
        self.assert_matches_target(self.run_steps(uniform, 0.7), 0.7)

    def test_an_adversarial_draft_still_emits_target_samples(self):
        """A draft that is confidently wrong: almost all mass on the target's worst token."""
        bad = np.array([0.01, 0.01, 0.96, 0.01, 0.01])
        self.assert_matches_target(self.run_steps(bad, 0.7), 0.7)

    def test_a_perfect_draft_still_emits_target_samples(self):
        """Self-speculation at T>0: acceptance is high, and the distribution is unchanged."""
        same = scale_logits(TARGET_LOGITS[None, :], 0.7)[0]
        self.assert_matches_target(self.run_steps(same, 0.7), 0.7)

    def test_the_guarantee_holds_at_a_second_temperature(self):
        uniform = np.full(VOCAB, 1.0 / VOCAB)
        self.assert_matches_target(self.run_steps(uniform, 1.3), 1.3)

    def test_a_longer_draft_window_does_not_change_the_distribution(self):
        """k is a SPEED knob. If it moved the distribution the controller could not exist."""
        uniform = np.full(VOCAB, 1.0 / VOCAB)
        self.assert_matches_target(self.run_steps(uniform, 0.7, n=20000, k=4), 0.7)

    def test_the_harness_can_detect_a_wrong_distribution(self):
        """A test that cannot fail is not a test: check the tolerance is not vacuous."""
        empirical = scale_logits(TARGET_LOGITS[None, :], 2.5)[0]
        with self.assertRaises(AssertionError):
            self.assert_matches_target(empirical, 0.7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
