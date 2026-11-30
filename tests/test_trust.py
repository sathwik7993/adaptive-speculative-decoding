"""`c` and `b(k)` are judged separately - regression test for a real discarded measurement.

The numbers in `test_clean_c_survives_noisy_b` are not invented. They are the Tier C harness
self-check of 28 Aug 2026, which measured a KNOWN ratio of 1.0 as 1.010 with a baseline
holding to +0.2%, and was reported INCONCLUSIVE because two verification timings were noisy.

No GPU: this is arithmetic over recorded statistics, so it runs in milliseconds and belongs
in the ordinary suite rather than behind a Tier C session.
"""
import unittest

from specaudit.trust import MIN_PLAUSIBLE_B, UNSTABLE_REL_IQR, assess


class TestTrustIsPerQuantity(unittest.TestCase):

    def test_clean_c_survives_noisy_b(self):
        """The bug: a b(k) problem invalidated a perfect c.

        Tier C self-check, 28 Aug 2026. c = 1.010 against a known 1.0.
        """
        result = assess(draft_rel_iqr=0.034, target_rel_iqr=0.047,
                        verify_rel_iqr={2: 0.071, 4: 0.068, 8: 0.030},
                        b_values={2: 0.932, 4: 0.931, 8: 0.901},
                        drift=0.002)

        self.assertTrue(result.c.ok,
                        "c was measured from two timings that both held inside %.0f%% with "
                        "the baseline steady, so it is trustworthy regardless of what the "
                        "verification timings did. Reasons given: %s"
                        % (100 * UNSTABLE_REL_IQR, result.c.reasons))
        self.assertFalse(result.b.ok, "b(k) dipped AND sat below 1.0; it is not trustworthy")

    def test_drift_condemns_both(self):
        """Baseline drift is the one fault that lands in every ratio: c and b share it."""
        result = assess(draft_rel_iqr=0.01, target_rel_iqr=0.01,
                        verify_rel_iqr={2: 0.01}, b_values={2: 1.00}, drift=0.041)
        self.assertFalse(result.c.ok)
        self.assertFalse(result.b.ok)

    def test_noisy_draft_condemns_c_but_not_b(self):
        """The draft appears in c and nowhere in b(k)."""
        result = assess(draft_rel_iqr=0.242, target_rel_iqr=0.01,
                        verify_rel_iqr={2: 0.01}, b_values={2: 1.01}, drift=0.0)
        self.assertFalse(result.c.ok)
        self.assertTrue(result.b.ok,
                        "b(k) does not use the draft timing at all: %s" % result.b.reasons)

    def test_clean_run_passes_both(self):
        result = assess(draft_rel_iqr=0.012, target_rel_iqr=0.009,
                        verify_rel_iqr={2: 0.011, 8: 0.014},
                        b_values={2: 0.995, 8: 1.021}, drift=-0.004)
        self.assertTrue(result.c.ok, result.c.reasons)
        self.assertTrue(result.b.ok, result.b.reasons)

    def test_sub_unity_b_is_caught_even_when_monotonic(self):
        """Trap #16: values can rise smoothly and still all be impossible."""
        result = assess(draft_rel_iqr=0.01, target_rel_iqr=0.01,
                        verify_rel_iqr={2: 0.01, 4: 0.01, 8: 0.01},
                        b_values={2: 0.951, 4: 0.959, 8: 0.973}, drift=0.009)
        self.assertTrue(result.c.ok, "c is unaffected by b(k) being impossible")
        self.assertFalse(result.b.ok)
        self.assertTrue(any("< %.2f" % MIN_PLAUSIBLE_B in r for r in result.b.reasons),
                        "the sub-unity reason must be named explicitly: %s" % result.b.reasons)


if __name__ == "__main__":
    unittest.main()
