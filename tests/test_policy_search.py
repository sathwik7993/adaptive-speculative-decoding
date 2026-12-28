"""Speed-ups inside scripts/policy_search.py must not change a single number.

`[OURS]` The search replays the same policy on the same prompt once per split, and asks
the CostAware calibrator the same question millions of times. Both are cached
(concepts_brief.md, stage 2). Exact equality, never "close": a last-bit change in a cost
sum can flip which policy wins a split.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import policy_search as ps  # noqa: E402
from specaudit.controller import ConfidenceStop, FixedK  # noqa: E402

TABLE = {"draft_ms": 3.6, "ar_ms": 7.3,
         "target_ms": {1: 7.6, 2: 7.8, 3: 8.0, 4: 8.5, 5: 9.3}}


def corpus(n_prompts=12, length=40, seed=0):
    rng = np.random.default_rng(seed)
    obj = lambda xs: np.array(xs, dtype=object)  # noqa: E731
    return {
        "match": obj([(rng.random(length) < 0.7).astype(int) for _ in range(n_prompts)]),
        "confidence": obj([rng.random(length) for _ in range(n_prompts)]),
        "entropy": obj([rng.random(length) * 3 for _ in range(n_prompts)]),
        "margin": obj([rng.random(length) for _ in range(n_prompts)]),
        "tokens": obj([rng.integers(0, 4, length) for _ in range(n_prompts)]),
        "prompt_ids": obj([list(rng.integers(0, 4, 10)) for _ in range(n_prompts)]),
    }


class TestScoreCache(unittest.TestCase):

    def test_cached_score_equals_uncached_over_overlapping_prompt_sets(self):
        data = corpus()
        for make in (lambda: FixedK(2), lambda: ConfidenceStop(0.6, 4),
                     ps.Hybrid(lambda: FixedK(3), 4)):
            cache = {}
            for idx in ([0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7], [7, 1, 9, 3], list(range(12))):
                self.assertEqual(ps.score(make, data, idx, TABLE, cache=cache),
                                 ps.score(make, data, idx, TABLE))

    def test_a_cache_is_filled_once_per_prompt(self):
        data = corpus()
        calls = []

        def make():
            calls.append(1)
            return FixedK(2)

        cache = {}
        ps.score(make, data, [0, 1, 2], TABLE, cache=cache)
        ps.score(make, data, [1, 2, 3], TABLE, cache=cache)
        self.assertEqual(len(calls), 4)   # prompts 0, 1, 2, 3, each replayed once


class TestSearchCacheEndToEnd(unittest.TestCase):
    """The cache wiring inside main(): which families may reuse replays across splits.
    A fitted family wrongly cached would reuse split-0 results in later splits; the
    summary JSON would then differ from an uncached run."""

    def run_search(self, d, extra):
        import contextlib
        import io
        import json
        out = Path(d) / ("out%d.json" % len(extra))
        argv = ["policy_search.py", "--positions", str(Path(d) / "pos.npz"),
                "--cost", str(Path(d) / "cost.json"), "--holdout", str(Path(d) / "hold.npz"),
                "--splits", "3", "--k-max", "4", "6", "--json", str(out)] + extra
        old = sys.argv
        try:
            sys.argv = argv
            with contextlib.redirect_stdout(io.StringIO()):
                ps.main()
        finally:
            sys.argv = old
        return out.read_bytes()

    def test_cached_and_uncached_searches_write_identical_bytes(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, n, seed in (("pos", 16, 0), ("hold", 6, 1)):
                data = corpus(n_prompts=n, length=50, seed=seed)
                data["max_new_tokens"] = np.array(50)
                data["workload"] = np.array(["a", "b"] * (n // 2))
                np.savez(Path(d) / (name + ".npz"), **data)
            (Path(d) / "cost.json").write_text(json.dumps(
                {"draft_ms": 3.6, "target_ar_ms": 7.3,
                 "target_ms": {str(k): 7.3 + 0.4 * k for k in range(1, 9)}}))
            self.assertEqual(self.run_search(d, []), self.run_search(d, ["--no-cache"]))

    def test_only_fitted_families_are_excluded_from_the_cache(self):
        self.assertEqual(set(ps.FITTED), {"CostAware (ours)", "copy + CostAware (ours)"})
        self.assertTrue(set(ps.FITTED) <= set(ps.FAMILIES))


class TestCalibratorMemo(unittest.TestCase):

    def test_memoized_prob_equals_a_fresh_calibrator_for_every_input(self):
        rng = np.random.default_rng(1)
        conf, ent, mar = rng.random(500), rng.random(500) * 3, rng.random(500)
        y = (rng.random(500) < conf).astype(int)
        cal = ps.Calibrator().fit(conf, ent, mar, y)
        # Ask repeatedly, including inputs that share one or two of the three signals.
        for _ in range(3):
            for c, e, m in zip(conf, ent, mar):
                for args in ((c, e, m), (c, e, 0.5), (c, 0.1, m), (0.5, e, m)):
                    fresh = ps.Calibrator(cal.w.copy())   # nothing asked before
                    self.assertEqual(cal.prob(*args), fresh.prob(*args))


if __name__ == "__main__":
    unittest.main()
