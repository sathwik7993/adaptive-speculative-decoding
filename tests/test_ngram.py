"""Prompt-lookup drafting (`specaudit.ngram`): free draft tokens copied from the context.

`[OURS]` On the laptop a model draft token costs 0.50 of a target step, while verifying
8 tokens costs 1.5 target steps in total (graph_ms_laptop.json). A draft that costs
nothing pays whenever it is right at all. Expected values below are worked by hand.
"""
import unittest

from specaudit.ngram import NgramIndex, lookup


class TestLookup(unittest.TestCase):

    def test_copies_what_followed_the_last_earlier_occurrence_of_the_suffix(self):
        #           0  1  2  3  4  5  6  7  8
        context = [5, 6, 7, 8, 9, 1, 2, 5, 6]
        # suffix (5, 6) occurred at 0..1, followed by 7, 8, 9, 1, 2
        self.assertEqual(lookup(context, k=3), [7, 8, 9])

    def test_prefers_the_longest_matching_suffix(self):
        context = [1, 2, 3, 9, 2, 3, 4, 1, 2, 3]
        # (1,2,3) matches at 0 -> continues 9; (2,3) alone would match later at 4 -> 4.
        self.assertEqual(lookup(context, k=1, n_max=3), [9])

    def test_among_equal_matches_takes_the_most_recent(self):
        context = [1, 2, 7, 1, 2, 8, 1, 2]
        self.assertEqual(lookup(context, k=1, n_max=2), [8])

    def test_no_match_returns_nothing(self):
        self.assertEqual(lookup([1, 2, 3, 4], k=4), [])

    def test_continuation_is_cut_at_the_end_of_the_context(self):
        context = [3, 4, 5, 3, 4]
        # (3,4) at 0 is followed by 5, 3, 4 - and that is all there is.
        self.assertEqual(lookup(context, k=8), [5, 3, 4])

    def test_a_single_token_match_is_not_used_below_n_min(self):
        self.assertEqual(lookup([1, 9, 1], k=2, n_min=2), [])
        self.assertEqual(lookup([1, 9, 1], k=2, n_min=1), [9, 1])


class TestNgramIndex(unittest.TestCase):
    """The incremental index must propose exactly what `lookup` returns on the same
    sequence; `lookup` stays the reference definition of the rule. The full parity
    suite, run against every backend, is tests/test_native_parity.py."""

    def test_proposes_the_worked_example_after_tokens_arrive_one_by_one(self):
        index = NgramIndex()
        for t in [5, 6, 7, 8, 9, 1, 2, 5, 6]:
            index.extend([t])
        self.assertEqual(index.propose(3), [7, 8, 9])


if __name__ == "__main__":
    unittest.main()
