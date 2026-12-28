"""`simulate_hybrid` against a recording of its own output made before it was optimized.

`[OURS]` Kept out of tests/test_policy_sim.py on purpose: this replays 16 configurations
over all 410 corpus prompts (about 30 s), and the dashboard runs test_policy_sim live in
front of the jury. Skips when the golden or the frozen corpus is absent.
"""
import unittest

import numpy as np


class TestHybridGolden(unittest.TestCase):
    """`simulate_hybrid` must return the same steps, on every corpus prompt, as the
    version recorded before it was changed (scripts/bench_native.py golden, 30 Nov)."""

    def test_every_step_matches_the_recorded_golden(self):
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        golden = root / "tier_l_results" / "native" / "hybrid_golden.npz"
        if not golden.exists():
            self.skipTest("golden not recorded (scripts/bench_native.py golden)")
        sys.path.insert(0, str(root / "scripts"))
        import bench_native
        from specaudit import _native
        from specaudit.policy_sim import simulate_hybrid
        ref = np.load(golden)
        for key in ("positions", "holdout"):
            data = np.load(bench_native.FROZEN[key], allow_pickle=True)
            data = {k: data[k] for k in data.files}
            plans = [_native.lookup_plan(prompt, tokens)
                     for prompt, tokens in zip(data["prompt_ids"], data["tokens"])]
            for label, make, nk in bench_native.hybrid_configs():
                want = ref["%s|%s|steps" % (key, label)]
                off = ref["%s|%s|offsets" % (key, label)]
                for i in range(len(data["match"])):
                    got = bench_native.hybrid_steps(data, i, make, nk)
                    planned = simulate_hybrid(
                        make() if make else None, data["match"][i], data["confidence"][i],
                        data["entropy"][i], data["margin"][i], data["prompt_ids"][i],
                        data["tokens"][i], ngram_k=nk, lookup_plan=plans[i])
                    code = {"draft": 0, "copy": 1, "plain": 2}
                    self.assertEqual([(s.start, s.k, s.accepted, s.emitted, code[s.source])
                                      for s in planned], got)
                    self.assertEqual([list(s) for s in got], want[off[i]:off[i + 1]].tolist(),
                                     "%s %s prompt %d" % (key, label, i))


if __name__ == "__main__":
    unittest.main()
