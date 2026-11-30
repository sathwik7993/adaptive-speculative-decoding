"""Leakage is not one column, and excluding one column does not close it.

`[FACT]` Measured on the Tier L pilot corpus, 7 Sep 2026: at temperature 0,

    p_target_over_draft x draft_confidence  ==  target_confidence   <=>   accepted

reconstructs the accept vector on **342 of 345** evaluated positions (99.13%; the three
misses are exact ties at fp tolerance). All three columns are in the corpus by design.

`[OURS]` CONTEXT.md names `p_target/p_draft` as "the canonical hazard", which is true and
too narrow: the hazard is not that one column, it is that a controller can COMBINE logged
target-side columns to recover the label. At greedy this is not even a statistical leak -
acceptance is a deterministic function of the two distributions, so any feature set with a
target side in it is disqualified by construction rather than by degree.

Trap #36's lesson applied to itself: writing the rule down is not a control. This file is
the control.
"""
import unittest

from specaudit.corpus import DRAFT_SIDE, TARGET_SIDE, controller_features


class TestOnlyDraftSideSignalsReachAController(unittest.TestCase):

    def test_draft_side_features_are_allowed(self):
        self.assertEqual(controller_features(DRAFT_SIDE), list(DRAFT_SIDE))

    def test_the_canonical_hazard_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            controller_features(["draft_entropy", "p_target_over_draft"])
        self.assertIn("p_target_over_draft", str(ctx.exception))

    def test_every_target_side_column_is_refused_not_just_the_named_one(self):
        for col in TARGET_SIDE:
            with self.subTest(column=col):
                with self.assertRaises(ValueError):
                    controller_features(["draft_entropy", col])

    def test_the_combination_that_reconstructs_the_label_is_refused(self):
        """The measured leak: ratio x draft confidence == target confidence."""
        with self.assertRaises(ValueError):
            controller_features(["p_target_over_draft", "draft_confidence",
                                 "target_confidence"])

    def test_provenance_columns_are_not_signals_and_are_allowed(self):
        self.assertEqual(controller_features(["draft_entropy", "step_start_pos", "k"]),
                         ["draft_entropy", "step_start_pos", "k"])

    def test_refusal_names_every_offending_column(self):
        with self.assertRaises(ValueError) as ctx:
            controller_features(["target_entropy", "target_margin"])
        message = str(ctx.exception)
        self.assertIn("target_entropy", message)
        self.assertIn("target_margin", message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
