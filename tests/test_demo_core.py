"""The demo's own arithmetic: what the dashboard tells a viva panel.

`[OURS]` The dashboard is not a measurement instrument (FR-21), but every number it
shows is still a claim made out loud to examiners. These tests pin those numbers to
worked examples, so a refactor of the UI cannot quietly change what is said.

Three seams, in increasing cost:

  1. `summarise` - counts and the improvement factor, from step outcomes (no model);
  2. `verdict` - the plain-language equivalence label (no model);
  3. `run_demo` - one real decode on the fp16 fixture, which must equal pure target
     decoding (GPU).
"""
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:
    HAVE_CUDA = False

from app.demo_core import run_demo, segments, summarise, verdict
from specaudit.equivalence import MatchReport


def step(proposed, n_accepted, emitted):
    """A StepOutcome-shaped stub: the fields the demo reads, nothing more."""
    k = len(proposed)
    av = np.zeros(k, dtype=np.int64)
    av[:n_accepted] = 1
    return SimpleNamespace(proposed_tokens=np.array(proposed), n_accepted=n_accepted,
                           accept_vector=av,
                           tokens=np.array(list(proposed[:n_accepted]) + [emitted]))


# Worked by hand: drafts of 4, 4 and 2 tokens; 4, 1 and 0 accepted.
# Emitted = (4+1) + (1+1) + (0+1) = 8 tokens from 3 target calls and 10 draft calls.
# IF at c = 0.20 = 8 / (3 + 0.2 * 10) = 8 / 5 = 1.6.
STEPS = [step([1, 2, 3, 4], 4, 5), step([6, 7, 8, 9], 1, 10), step([11, 12], 0, 13)]


class TestSummarise(unittest.TestCase):

    def test_counts_match_the_worked_example(self):
        s = summarise(STEPS, c=0.20)
        self.assertEqual(s.emitted, 8)
        self.assertEqual(s.target_calls, 3)
        self.assertEqual(s.draft_calls, 10)
        self.assertEqual(s.k_per_step, [4, 4, 2])
        self.assertEqual(s.accepted_per_step, [4, 1, 0])

    def test_normal_decoding_needs_one_target_call_per_token(self):
        s = summarise(STEPS, c=0.20)
        self.assertEqual(s.normal_target_calls, 8)
        self.assertEqual(s.target_calls_saved, 5)

    def test_improvement_factor_matches_the_worked_example(self):
        self.assertAlmostEqual(summarise(STEPS, c=0.20).improvement_factor, 1.6)
        # c = 0: drafting is free, so IF is tokens per target call, 8 / 3.
        self.assertAlmostEqual(summarise(STEPS, c=0.0).improvement_factor, 8 / 3)

    def test_mean_tokens_per_target_call(self):
        self.assertAlmostEqual(summarise(STEPS, c=0.20).tokens_per_target_call, 8 / 3)

    def test_truncated_output_counts_what_was_shown_not_what_was_computed(self):
        # generate() cuts the last step at max_new_tokens; the summary must use the
        # emitted length it is given, or IF is overstated on every short demo.
        s = summarise(STEPS, c=0.20, emitted=6)
        self.assertEqual(s.emitted, 6)
        self.assertAlmostEqual(s.improvement_factor, 6 / 5)

    def test_no_steps_is_refused(self):
        with self.assertRaises(ValueError):
            summarise([], c=0.20)


class TestSegments(unittest.TestCase):
    """What each step looks like on screen: kept, thrown away, and the target's own."""

    def test_each_step_splits_into_kept_discarded_and_target_token(self):
        segs = segments(STEPS)
        self.assertEqual(segs[0], {"kept": [1, 2, 3, 4], "discarded": [], "target": 5})
        self.assertEqual(segs[1], {"kept": [6], "discarded": [7, 8, 9], "target": 10})
        self.assertEqual(segs[2], {"kept": [], "discarded": [11, 12], "target": 13})

    def test_truncation_drops_tokens_past_the_emitted_length(self):
        # 6 emitted: step 0 gives 5, step 1 gives only its kept token 6.
        segs = segments(STEPS, emitted=6)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[1], {"kept": [6], "discarded": [7, 8, 9], "target": None})


class TestVerdict(unittest.TestCase):

    def test_identical(self):
        level, _ = verdict(MatchReport(True, False, None, None))
        self.assertEqual(level, "identical")

    def test_divergence_at_a_tie_is_allowed_and_says_why(self):
        level, text = verdict(MatchReport(False, True, 7, 0.06))
        self.assertEqual(level, "tie")
        self.assertIn("8", text)          # 1-based word position for a human reader

    def test_real_divergence_is_a_defect(self):
        level, _ = verdict(MatchReport(False, False, 3, 2.5))
        self.assertEqual(level, "defect")

    def test_stopping_in_a_different_place_is_its_own_case(self):
        level, _ = verdict(MatchReport(False, False, None, None, length_mismatch=(10, 12)))
        self.assertEqual(level, "length")


@unittest.skipUnless(HAVE_CUDA, "needs CUDA and the Qwen2.5-0.5B fixture")
class TestFastSegments(unittest.TestCase):
    """Colouring for the graphed engine's runs, worked by hand."""

    def run_(self, tokens, steps, proposals):
        from app.demo_core import ArmRun
        return ArmRun("x", tokens, "", 1.0, steps=steps, proposals=proposals)

    def test_prefill_token_then_kept_discarded_and_the_big_models_own(self):
        from app.demo_core import fast_segments
        from specaudit.policy_sim import SimStep
        # prefill 10 | 1 2 3 kept, 9 rejected, big model 20 | 4 kept, 5 rejected, 30
        run = self.run_([10, 1, 2, 3, 20, 4, 30],
                        [SimStep(1, 4, 3, 4), SimStep(5, 2, 1, 2, source="copy")],
                        [[1, 2, 3, 9], [4, 5]])
        self.assertEqual(fast_segments(run), [
            {"kept": [], "discarded": [], "target": 10, "copy": False},
            {"kept": [1, 2, 3], "discarded": [9], "target": 20, "copy": False},
            {"kept": [4], "discarded": [5], "target": 30, "copy": True}])

    def test_a_step_cut_at_the_end_of_the_answer_shows_only_what_was_emitted(self):
        from app.demo_core import fast_segments
        from specaudit.policy_sim import SimStep
        # all 3 proposals accepted but only 2 tokens fit the budget
        run = self.run_([10, 1, 2], [SimStep(1, 3, 3, 2)], [[1, 2, 3]])
        self.assertEqual(fast_segments(run)[1],
                         {"kept": [1, 2], "discarded": [], "target": None, "copy": False})


class TestRunDemo(unittest.TestCase):
    """One real decode, the way the dashboard runs it, on the fp16 fixture.

    `[OURS]` fp16 makes the bar byte-identical rather than tie-adjusted
    (controller_pilot/RESULT.md), so anything but "identical" here is a defect.
    """

    @classmethod
    def setUpClass(cls):
        from tests.fixture import load_fixture_model
        cls.tok, cls.model = load_fixture_model()

    def test_adaptive_run_matches_the_big_model_alone(self):
        from specaudit.controller import ConfidenceStop
        run = run_demo(self.tok, self.model, self.model, "What is 12 times 7?",
                       ConfidenceStop(tau=0.6, k_max=4), k_max=4, max_new_tokens=24)
        self.assertEqual(run.level, "identical", run.message)
        self.assertEqual(run.tokens, run.reference)
        self.assertEqual(run.summary.emitted, len(run.tokens))
        self.assertTrue(all(1 <= k <= 4 for k in run.summary.k_per_step))
        shown = sum(len(s["kept"]) + (s["target"] is not None) for s in run.segments)
        self.assertEqual(shown, len(run.tokens))
        self.assertEqual(run.text, self.tok.decode(run.tokens, skip_special_tokens=True))


if __name__ == "__main__":
    unittest.main()
