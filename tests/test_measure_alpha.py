"""Tests for the acceptance estimators that NFR-3's verdict is computed from.

`[OURS]` These are worth more than most tests in this repo, because a bug here produces no
error and no implausible number - it produces a slightly wrong speedup, in a project whose
whole contribution is that slightly wrong speedups are the field's problem. The failure mode
this file exists to prevent is the one that already happened once with `c = 0.619`: an
internally consistent measurement, quoted downstream, wrong.

The central check simulates acceptance that is i.i.d. **by construction**. That is the one
regime where the right answer is known independently of the code under test, so the
estimator can be checked against truth rather than against itself.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from compare_conditions import paired                       # noqa: E402
from measure_alpha import (B_MEASURED, b_for, geometric_el,  # noqa: E402
                           group_verdicts,
                           solve_alpha, summarise)


def simulate(alpha, k, n_steps, seed=0):
    """n_steps of speculation where each token is accepted i.i.d. with probability alpha."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_steps):
        j = 0
        while j < k and rng.random() < alpha:
            j += 1
        out.append(j)
    return out


class TestAlphaEstimator(unittest.TestCase):

    def test_it_recovers_an_alpha_that_is_true_by_construction(self):
        for alpha in (0.4, 0.6, 0.8, 0.95):
            for k in (2, 4, 8):
                with self.subTest(alpha=alpha, k=k):
                    got = summarise(simulate(alpha, k, 20000), k)["alpha_hat"]
                    self.assertAlmostEqual(
                        got, alpha, delta=0.02,
                        msg="alpha_hat must recover the generating alpha; it is the "
                            "denominator that decides this, and the wrong denominator "
                            "produces a plausible number rather than an error")

    def test_the_naive_estimator_is_biased_low_and_worsens_with_k(self):
        # Not a test of our code so much as of the reason our code differs from
        # g1_exact_match.py's progress line. If this ever stops holding, the docstring
        # explaining why measure_alpha.py exists is wrong and should be rewritten.
        errors = []
        for k in (2, 4, 8):
            s = summarise(simulate(0.8, k, 20000), k)
            self.assertLess(s["alpha_naive"], s["alpha_hat"],
                            "accepted/(k*steps) must under-report alpha")
            errors.append(s["alpha_hat"] - s["alpha_naive"])
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], errors[2])

    def test_full_acceptance_and_no_acceptance_are_not_special_cased_wrongly(self):
        never = summarise([0] * 100, k=4)
        self.assertEqual(never["alpha_hat"], 0.0)
        self.assertEqual(never["E_L"], 1.0)      # a rejected step still emits one token
        always = summarise([4] * 100, k=4)
        self.assertEqual(always["alpha_hat"], 1.0)
        self.assertEqual(always["E_L"], 5.0)     # k accepted + 1 emitted

    def test_E_L_counts_the_emitted_token(self):
        # E[L] is tokens EMITTED per step, which is n_accepted + 1: the target always
        # contributes one token, whether it corrects a rejection or extends a full accept.
        self.assertAlmostEqual(summarise([2, 2, 2], k=4)["E_L"], 3.0)


class TestGeometricModel(unittest.TestCase):

    def test_solve_alpha_inverts_geometric_el(self):
        for alpha in (0.05, 0.3, 0.5, 0.743, 0.9, 0.99):
            for k in (1, 2, 4, 8, 16):
                with self.subTest(alpha=alpha, k=k):
                    self.assertAlmostEqual(
                        solve_alpha(geometric_el(alpha, k), k), alpha, places=5)

    def test_the_model_fits_when_it_is_true(self):
        # If the simulated data is genuinely i.i.d., the model's prediction must match the
        # measurement - so a large gap on REAL data is evidence about the data, not a bug.
        for k in (2, 4, 8):
            s = summarise(simulate(0.7, k, 20000), k)
            self.assertAlmostEqual(s["E_L_geometric"] / s["E_L"], 1.0, delta=0.02)

    def test_alpha_one_does_not_divide_by_zero(self):
        self.assertEqual(geometric_el(1.0, 5), 6.0)


class TestBInterpolation(unittest.TestCase):

    def test_measured_points_are_returned_exactly(self):
        for k, want in B_MEASURED.items():
            self.assertEqual(b_for(k)[0], want)
            self.assertFalse(b_for(k)[1], "a measured k is not an extrapolation")

    def test_between_measured_points_it_interpolates_and_is_not_flagged(self):
        value, extrapolated = b_for(6)
        self.assertFalse(extrapolated)
        self.assertGreater(value, B_MEASURED[4])
        self.assertLess(value, B_MEASURED[8])

    def test_outside_the_measured_range_it_holds_and_says_so(self):
        # b(k) is rising at k=8; continuing the slope would invent data. Holding is a
        # choice, and the flag is what stops the choice being invisible downstream.
        far, extrapolated = b_for(32)
        self.assertTrue(extrapolated)
        self.assertEqual(far, B_MEASURED[8])
        self.assertTrue(b_for(1)[1])



class TestPerGroupBestK(unittest.TestCase):
    """`[OURS]` Item 1f. Judging a workload at the POOLED best k judges it at a k that
    other workloads chose. Optimal k falls as acceptance falls, so a weak category is
    charged for speculating deeper than it ever would have - which is the difference
    between "roleplay is a net loss" and "roleplay is a net loss at somebody else's k".
    The expected values below are computed by hand from IF = E[L] / (k*c + b(k)), not
    by calling the code.
    """

    def _raw(self):
        # `patient` accepts exactly one token per step whatever k is, so E[L] = 2.0 at
        # every k and deeper speculation is pure cost. `eager` accepts every proposed
        # token, so E[L] = k+1 and deeper is always better.
        raw = {}
        for k in (2, 4, 6):
            raw[k] = (
                [{"group": "patient", "label": "patient", "accepts": [1] * 20}
                 for _ in range(5)]
                + [{"group": "eager", "label": "eager", "accepts": [k] * 20}
                   for _ in range(5)])
        return raw

    def test_each_group_gets_its_own_best_k(self):
        out = group_verdicts(self._raw(), [2, 4, 6], c=0.201)
        # patient: IF = 2/(2*.201+1.2115) = 1.239 at k=2, and falls from there.
        self.assertEqual(out["patient"]["best_k"], 2)
        self.assertAlmostEqual(out["patient"]["IF"], 2.0 / (2 * 0.201 + 1.2115), places=3)
        # eager: IF = 7/(6*.201+1.31955) = 2.772 at k=6, and rises to there.
        self.assertEqual(out["eager"]["best_k"], 6)
        self.assertAlmostEqual(out["eager"]["IF"], 7.0 / (6 * 0.201 + 1.31955), places=3)

    def test_the_pooled_best_k_is_not_imposed_on_a_group(self):
        # The pooled set peaks at k=6 (eager dominates the token count). A per-group
        # verdict that simply reused it would report patient at 0.79 instead of 1.24 -
        # i.e. would call a category a net loss that is not one at its own k.
        out = group_verdicts(self._raw(), [2, 4, 6], c=0.201)
        self.assertNotEqual(out["patient"]["best_k"], out["eager"]["best_k"])
        self.assertGreater(out["patient"]["IF"], 1.0)

    def test_a_group_is_given_an_interval_and_a_probability_of_paying_at_all(self):
        """`[OURS]` The gate NFR-3 names is 1.5, but the question item 1f asks of
        roleplay is whether IF clears **1.0** - whether speculating beats not
        speculating. A cell can fail the requirement and still be worth running; only
        a cell below parity is actively harmful, and those are different findings.
        """
        # Five prompts accept one token per step, five accept none. At k=2 that is a
        # pooled E[L] of 1.5 and IF = 1.5/1.6135 = 0.930 - below parity, on a set whose
        # members straddle it. A resample of ten prompts must therefore sometimes land
        # above 1.0 and sometimes below.
        raw = {2: [{"group": "borderline", "label": "borderline", "accepts": [1] * 20}
                   for _ in range(5)]
                  + [{"group": "borderline", "label": "borderline", "accepts": [0] * 20}
                     for _ in range(5)]}
        out = group_verdicts(raw, [2], c=0.201)["borderline"]
        self.assertAlmostEqual(out["IF"], 1.5 / (2 * 0.201 + 1.2115), places=3)
        self.assertLess(out["IF_ci95"]["lo"], out["IF"])
        self.assertGreater(out["IF_ci95"]["hi"], out["IF"])
        self.assertGreater(out["IF_ci95"]["p_above_parity"], 0.0)
        self.assertLess(out["IF_ci95"]["p_above_parity"], 1.0)

    def test_a_group_comfortably_above_parity_is_certain_of_it(self):
        out = group_verdicts(self._raw(), [2, 4, 6], c=0.201)["eager"]
        self.assertEqual(out["IF_ci95"]["p_above_parity"], 1.0)
        self.assertEqual(out["IF_ci95"]["p_above_gate"], 1.0)




class TestPairingAcrossRegroupedRuns(unittest.TestCase):
    """`[OURS]` A run that groups MT-Bench BY CATEGORY and one that groups it by
    benchmark describe the same prompts under different group names. Pairing on
    (group, source_index) finds nothing in common between them and reports "the two runs
    share no prompts" - which is true of the keys and false of the data. The reproduction
    check that the 80-prompt run must pass against version 14's 24 depends on being able
    to pair on the source index alone.
    """

    def test_pairing_on_the_source_index_alone_matches_regrouped_runs(self):
        by_benchmark = {"raw_by_prompt": {"4": [
            {"group": "mt_bench", "label": "roleplay", "source_index": 7,
             "accepts": [1, 2]}]}}
        by_category = {"raw_by_prompt": {"4": [
            {"group": "roleplay", "label": "roleplay", "source_index": 7,
             "accepts": [1, 2]},
            {"group": "coding", "label": "coding", "source_index": 9, "accepts": [3]}]}}
        with self.assertRaises(ValueError):
            paired(by_benchmark, by_category, 4, c=0.201)
        result = paired(by_benchmark, by_category, 4, c=0.201, key="source_index")
        self.assertEqual(result["n_prompts"], 1)
        self.assertAlmostEqual(result["delta"], 0.0, places=9)
        # `[OURS]` A delta of zero says the two runs AGREE ON AVERAGE. The claim this
        # project actually makes about its reproductions - "the same integer sequence for
        # every prompt, not merely the same aggregate" - is strictly stronger, and it was
        # checked by hand the last three times. A tool that can state it can also be
        # wrong out loud.
        self.assertTrue(result["identical"])

    def test_identical_is_false_when_only_the_aggregate_agrees(self):
        # Same total accepted, different step sequences: a delta of zero, and NOT a
        # reproduction. This is the case the aggregate check cannot see.
        one = {"raw_by_prompt": {"4": [
            {"group": "g", "label": "g", "source_index": 1, "accepts": [1, 3]}]}}
        two = {"raw_by_prompt": {"4": [
            {"group": "g", "label": "g", "source_index": 1, "accepts": [3, 1]}]}}
        result = paired(one, two, 4, c=0.201, key="source_index")
        self.assertAlmostEqual(result["delta"], 0.0, places=9)
        self.assertFalse(result["identical"])


if __name__ == "__main__":
    unittest.main()
