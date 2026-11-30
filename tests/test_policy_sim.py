"""The exact T = 0 draft-length simulator (`specaudit.policy_sim`).

`[OURS]` Every policy comparison in the controller search runs through `simulate`, so
the claim "policy X beats best-fixed-k" is only as good as this file. Expected values
are worked by hand from the match vectors, never recomputed the way the code does.
"""
import unittest

import numpy as np

from specaudit.controller import ConfidenceStop, FixedK
from specaudit.policy_sim import simulate, step_cost

# Draft right, right, wrong, right, right, right, right, wrong.
MATCH = np.array([1, 1, 0, 1, 1, 1, 1, 0])
CONF = np.array([0.9, 0.8, 0.3, 0.95, 0.9, 0.2, 0.9, 0.9])


def sig(match=MATCH, conf=CONF):
    z = np.zeros(len(match))
    return dict(match=match, confidence=conf, entropy=z, margin=z)


class TestSimulate(unittest.TestCase):

    def test_fixed_k2_worked_example(self):
        # p0: draft 0,1 both right -> accept 2, +target token at 2 -> next p = 3.
        # p3: draft 3,4 right -> accept 2 -> p = 6.
        # p6: draft 6 right, 7 wrong -> accept 1, target supplies 7 -> p = 8, done.
        steps = simulate(FixedK(2), **sig())
        self.assertEqual([s.k for s in steps], [2, 2, 2])
        self.assertEqual([s.accepted for s in steps], [2, 2, 1])
        self.assertEqual(sum(s.emitted for s in steps), 8)

    def test_fixed_k4_worked_example(self):
        # p0: 0,1 right, 2 wrong -> accept 2, target fixes 2 -> p = 3.
        # p3: 3,4,5,6 right -> accept 4 + bonus at 7 -> p = 8, done.
        steps = simulate(FixedK(4), **sig())
        self.assertEqual([s.k for s in steps], [4, 4])
        self.assertEqual([s.accepted for s in steps], [2, 4])
        self.assertEqual(sum(s.emitted for s in steps), 8)

    def test_controller_is_asked_with_the_signal_of_each_drafted_position(self):
        # ConfidenceStop(0.5): p0 drafts 0 (.9), 1 (.8), 2 (.3 -> stop, still proposed).
        # accept 2 -> p = 3. p3 drafts 3 (.95), 4 (.9), 5 (.2 stop): all right -> accept 3,
        # target supplies 6 -> p = 7. p7 drafts 7 (.9) and hits k_max=4? no: end of data.
        steps = simulate(ConfidenceStop(tau=0.5, k_max=4), **sig())
        self.assertEqual([s.k for s in steps], [3, 3, 1])
        self.assertEqual([s.accepted for s in steps], [2, 3, 0])
        self.assertEqual(sum(s.emitted for s in steps), 8)

    def test_emitted_total_always_equals_sequence_length(self):
        rng = np.random.default_rng(0)
        m = (rng.random(200) < 0.7).astype(int)
        for k in (1, 3, 7):
            steps = simulate(FixedK(k), **sig(m, rng.random(200)))
            self.assertEqual(sum(s.emitted for s in steps), 200)


class TestHybrid(unittest.TestCase):
    """Prompt-lookup steps first, the draft model only when the context offers no copy."""

    def test_a_copy_step_is_taken_when_the_context_repeats(self):
        from specaudit.policy_sim import simulate_hybrid
        prompt = [7, 8, 9, 4]
        tokens = np.array([7, 8, 9, 4, 5])
        # p0: context 7 8 9 4 | suffix (9,4) -> copy? (9,4) only at the end; (4) alone is
        # below n_min=2 -> MODEL step. Draft right at 0 and 1, wrong at 2 (k=FixedK 3).
        match = np.array([1, 1, 0, 1, 1])
        steps = simulate_hybrid(FixedK(3), prompt=prompt, tokens=tokens, ngram_k=4,
                                **sig(match, np.ones(5)))
        self.assertEqual(steps[0].source, "draft")
        self.assertEqual((steps[0].k, steps[0].accepted), (3, 2))
        # p3: context 7 8 9 4 7 8 9 | suffix (7,8,9) at 0 -> copy 4, 7, 8, 9, cut to the
        # 2 positions left; the real continuation is 4, 5: accept 1, the target adds 5.
        self.assertEqual(steps[1].source, "copy")
        self.assertEqual((steps[1].k, steps[1].accepted, steps[1].emitted), (2, 1, 2))
        self.assertEqual(sum(s.emitted for s in steps), 5)

    def test_copy_steps_cost_no_draft_calls(self):
        table = {"target_ms": {1: 10.0, 2: 11.0, 3: 12.0, 4: 13.0}, "draft_ms": 5.0}
        self.assertAlmostEqual(step_cost(4, table=table, draft_calls=0), 13.0)
        self.assertAlmostEqual(step_cost(4, table=table), 13.0 + 4 * 5.0)


class TestStepCost(unittest.TestCase):

    def test_linear_model(self):
        self.assertAlmostEqual(step_cost(4, c=0.25), 2.0)

    def test_measured_table_overrides_the_linear_model(self):
        # target time for verifying k tokens, draft time per token, in ms
        table = {"target_ms": {1: 20.0, 2: 21.0, 3: 22.0}, "draft_ms": 5.0}
        self.assertAlmostEqual(step_cost(2, table=table), 21.0 + 2 * 5.0)


if __name__ == "__main__":
    unittest.main()
