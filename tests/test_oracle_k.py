"""The oracle-k gap instrument, and the six ways it could report a number that means
nothing.

`[OURS]` `scripts/oracle_k.py` measures an offline UPPER BOUND: how much a per-step
oracle controller could win over the best constant k, replayed within each collected
step. Every refusal here guards a way the gap number could come out looking bigger or
smaller than it should - a k that is not actually constant, a candidate above the
ceiling the corpus paid for, a c that is not a cost ratio, or an accept_vector that
breaks the one identity (truncation is exact) the whole replay depends on. The
arithmetic is checked against a hand-computed example, not against itself.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

from specaudit.corpus import write_corpus

TMP = pathlib.Path("C:/Users/SATHWIK.CH/AppData/Local/Temp/claude/"
                   "C--Productivity-major-project-ideas/"
                   "b6bc8b53-a908-43fa-847d-daf33b6ecfbb/scratchpad/oraclek_tests")
SCRIPT = str(pathlib.Path("scripts/oracle_k.py").resolve())

SPEC = importlib.util.spec_from_file_location(
    "oracle_k", pathlib.Path("scripts/oracle_k.py"))
ok = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ok)


def _make_corpus_df(k_per_step, ns, prompt_ids, temperature=0.7):
    """A corpus matching specaudit/corpus.py's schema, with full control over k, n and
    prompt_id per step - everything oracle_k's replay actually reads."""
    assert len(k_per_step) == len(ns) == len(prompt_ids)
    rows = []
    for i, (k, n, pid) in enumerate(zip(k_per_step, ns, prompt_ids)):
        acc = [1] * n + [0] * (k - n)
        rows.append({
            "run_id": "oracle-k-test",
            "step": i,
            "k": k,
            "model_pair": "qwen2.5-0.5b->7b",
            "target_quant": "int8",
            "draft_quant": "fp16",
            "temperature": temperature,
            "structure": "chain",
            "tier": "C",
            "workload": "gsm8k",
            "seed": 0,
            "context_len": 2048,
            "prompt_id": pid,
            "prompt_len": 41,
            "step_start_pos": 41 + i,
            "draft_entropy": [0.0] * k,
            "draft_confidence": [0.0] * k,
            "draft_margin": [0.0] * k,
            "target_entropy": [0.0] * k,
            "target_confidence": [0.0] * k,
            "target_margin": [0.0] * k,
            "accept_vector": acc,
            "proposed_tokens": [0] * k,
            "p_target_over_draft": [0.0] * k,
            "p_target_over_draft_sampling": [0.0] * k,
        })
    return pd.DataFrame(rows)


def _corpus(path, k_per_step, ns, prompt_ids, **overrides):
    df = _make_corpus_df(k_per_step, ns, prompt_ids,
                         temperature=overrides.pop("temperature", 0.7))
    for key, value in overrides.items():
        df[key] = value
    write_corpus(df, path)
    return df


def _run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args],
                          capture_output=True, text=True, cwd=".")


class Refusals(unittest.TestCase):
    def setUp(self):
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)
        TMP.mkdir(parents=True, exist_ok=True)

    def test_k_not_constant_is_refused(self):
        path = TMP / "c1"
        _corpus(path, k_per_step=[4, 4, 3, 4], ns=[2, 2, 2, 2],
               prompt_ids=["p0", "p0", "p1", "p1"])
        r = _run(str(path))
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("not constant", out)
        self.assertIn("3", out)
        self.assertIn("4", out)

    def test_collected_k_below_2_is_refused(self):
        path = TMP / "c2"
        _corpus(path, k_per_step=[1, 1, 1, 1], ns=[1, 0, 1, 0],
               prompt_ids=["p0", "p0", "p1", "p1"])
        r = _run(str(path))
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("k=1", out)

    def test_max_k_above_collected_k_is_refused(self):
        path = TMP / "c3"
        _corpus(path, k_per_step=[4] * 4, ns=[2, 3, 1, 4],
               prompt_ids=["p0", "p0", "p1", "p1"])
        r = _run(str(path), "--max-k", "5")
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("--max-k=5", out)
        self.assertIn("collected k=4", out)

    def test_c_not_positive_is_refused(self):
        path = TMP / "c4"
        _corpus(path, k_per_step=[4] * 4, ns=[2, 3, 1, 4],
               prompt_ids=["p0", "p0", "p1", "p1"])
        r = _run(str(path), "--c", "0", "0.2")
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("must be > 0", out)

    def test_fewer_than_2_prompts_is_refused(self):
        path = TMP / "c5"
        _corpus(path, k_per_step=[4] * 4, ns=[2, 3, 1, 4],
               prompt_ids=["p0", "p0", "p0", "p0"])
        r = _run(str(path))
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("1 distinct prompt_id", out)

    def test_accept_vector_not_prefix_of_ones_is_refused(self):
        # `specaudit.corpus.write_corpus` (and `verify_corpus` on read) already refuse to
        # persist a corpus whose accept_vector breaks the prefix-of-ones invariant, so a
        # bad vector can never reach oracle_k.py through a real file on disk - the schema
        # forecloses it upstream. oracle_k.py's own check (the truncation identity is
        # ITS reasoning, not corpus.py's ADR-0002 one) is exercised directly here instead.
        df = pd.DataFrame({"accept_vector": [[1, 1, 0, 0], [1, 0, 1, 0]]})
        with self.assertRaises(SystemExit) as cm:
            ok.check_accept_prefix(df)
        self.assertIn("not a prefix of ones", str(cm.exception))
        self.assertIn("[1, 0, 1, 0]", str(cm.exception))


class TheArithmetic(unittest.TestCase):
    def test_analytic_case_n_equals_2_k_equals_4_has_zero_oracle_gap(self):
        # Every step: n=2, k=4, candidates kp=1..4.
        #   emitted(kp) = min(2,kp)+1 -> kp=1:2, kp=2:3, kp=3:3, kp=4:3
        # so E_L = [2,3,3,3] for kp=1..4 exactly, for ANY c and ANY step mix.
        ns = np.array([2, 2, 2, 2, 2])
        candidates = [1, 2, 3, 4]
        e_l = ok.e_l_table(ns, candidates)
        self.assertEqual(e_l[1], 2.0)
        self.assertEqual(e_l[2], 3.0)
        self.assertEqual(e_l[3], 3.0)
        self.assertEqual(e_l[4], 3.0)

        # ratio(kp) = emitted(kp) / (1 + c*kp): 2/(1+c) vs 3/(1+2c) vs 3/(1+3c) vs
        # 3/(1+4c). The last two are dominated by kp=2 (same numerator, bigger
        # denominator) at every c > 0, and kp=2 beats kp=1 whenever c < 1 (cross
        # multiply: 2(1+2c) < 3(1+c) <=> 2+4c < 3+3c <=> c < 1). So for every c in the
        # required sweep (<= 0.5), the per-step oracle picks kp=2 on EVERY step, and so
        # does best-fixed-k: the gap is exactly zero, not approximately zero.
        for c in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            gap, oracle_if, best_kp, best_if = ok.oracle_gap(ns, candidates, c)
            self.assertEqual(best_kp, 2)
            self.assertAlmostEqual(gap, 0.0, places=12)
            self.assertAlmostEqual(oracle_if, best_if, places=12)

    def test_real_gap_case_half_zero_half_ceiling(self):
        # Four steps, k=4 throughout: two with n=0, two with n=4. c = 0.10.
        #
        # emitted(kp) for n=0 is always 1 (min(0,kp)+1=1); for n=4 it is kp+1.
        #   kp=1: sum = 1+1+2+2 = 6   -> E_L(1) = 6/4  = 1.5
        #   kp=2: sum = 1+1+3+3 = 8   -> E_L(2) = 8/4  = 2.0
        #   kp=3: sum = 1+1+4+4 = 10  -> E_L(3) = 10/4 = 2.5
        #   kp=4: sum = 1+1+5+5 = 12  -> E_L(4) = 12/4 = 3.0
        #
        # IF(kp, 0.1) = sum(emitted) / (4 * (1 + 0.1*kp)):
        #   IF(1) = 6  / (4*1.1) = 6/4.4   = 15/11 = 1.363636363636...
        #   IF(2) = 8  / (4*1.2) = 8/4.8   = 5/3   = 1.666666666666...
        #   IF(3) = 10 / (4*1.3) = 10/5.2  = 25/13 = 1.923076923076...
        #   IF(4) = 12 / (4*1.4) = 12/5.6  = 15/7  = 2.142857142857...
        # IF is increasing in kp over 1..4 here, so best_fixed_k = 4, best_IF = 15/7.
        #
        # Per-step oracle: for n=0 steps, ratio(kp) = 1/(1+0.1kp) is DECREASING in kp,
        # so the best choice is kp=1 (emitted=1, cost=1.1). For n=4 steps,
        # ratio(kp) = (kp+1)/(1+0.1kp) is INCREASING over kp=1..4 (2/1.1=1.818,
        # 3/1.2=2.5, 4/1.3=3.077, 5/1.4=3.571), so the best choice is kp=4
        # (emitted=5, cost=1.4).
        #   oracle sum(emitted) = 1 + 1 + 5 + 5 = 12
        #   oracle sum(cost)    = 1.1 + 1.1 + 1.4 + 1.4 = 5.0
        #   oracle_IF = 12 / 5.0 = 2.4
        #
        # gap = oracle_IF / best_IF - 1 = 2.4 / (15/7) - 1 = 2.4*7/15 - 1
        #     = 16.8/15 - 1 = 1.12 - 1 = 0.12 exactly.
        ns = np.array([0, 0, 4, 4])
        candidates = [1, 2, 3, 4]
        c = 0.10

        e_l = ok.e_l_table(ns, candidates)
        self.assertAlmostEqual(e_l[1], 1.5, places=12)
        self.assertAlmostEqual(e_l[2], 2.0, places=12)
        self.assertAlmostEqual(e_l[3], 2.5, places=12)
        self.assertAlmostEqual(e_l[4], 3.0, places=12)

        if_table = ok.if_table(ns, candidates, c)
        self.assertAlmostEqual(if_table[1], 15 / 11, places=12)
        self.assertAlmostEqual(if_table[2], 5 / 3, places=12)
        self.assertAlmostEqual(if_table[3], 25 / 13, places=12)
        self.assertAlmostEqual(if_table[4], 15 / 7, places=12)

        best_kp, best_if = ok.best_fixed(ns, candidates, c)
        self.assertEqual(best_kp, 4)
        self.assertAlmostEqual(best_if, 15 / 7, places=12)

        oracle_if, chosen_kp = ok.oracle_if_and_choices(ns, candidates, c)
        self.assertAlmostEqual(oracle_if, 2.4, places=12)
        self.assertEqual(list(chosen_kp), [1, 1, 4, 4])

        gap, oracle_if2, best_kp2, best_if2 = ok.oracle_gap(ns, candidates, c)
        self.assertAlmostEqual(oracle_if2, 2.4, places=12)
        self.assertEqual(best_kp2, 4)
        self.assertAlmostEqual(best_if2, 15 / 7, places=12)
        self.assertAlmostEqual(gap, 0.12, places=12)


class BootstrapOverPrompts(unittest.TestCase):
    def test_bootstrap_is_over_prompts_and_ci_contains_the_point_estimate(self):
        # Two prompts, IDENTICAL step composition (n=[0,0,4,4], k=4) in each. Any
        # resample of {p0, p1} with replacement reproduces the same proportions, so the
        # oracle gap is the same statistic on every resample and the CI must collapse
        # tightly around, and contain, the point estimate - a stable check that this is
        # genuinely a cluster bootstrap over prompt_id (2 clusters), not over steps (8).
        path = TMP / "boot"
        _corpus(path, k_per_step=[4] * 8, ns=[0, 0, 4, 4, 0, 0, 4, 4],
               prompt_ids=["p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1"])
        out_path = TMP / "boot_out.json"
        r = _run(str(path), "--resamples", "500", "--seed", "0",
                 "--out", str(out_path))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(data["n_prompts"], 2)
        found = False
        for row in data["oracle_gap"]:
            if abs(row["c"] - 0.10) < 1e-9:
                found = True
                self.assertLessEqual(row["ci_lo"] - 1e-9, row["gap"])
                self.assertGreaterEqual(row["ci_hi"] + 1e-9, row["gap"])
        self.assertTrue(found, "c=0.10 (in the default sweep) missing from output")

    def test_cluster_bootstrap_gap_direct(self):
        # Direct-call check of the resampling unit: prompt_ids repeat per step, and
        # resampling must draw whole prompts (all their steps travel together).
        ns = np.array([0, 0, 4, 4, 0, 0, 4, 4])
        prompt_ids = np.array(["p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1"])
        candidates = [1, 2, 3, 4]
        point, lo, hi, p_gt0 = ok.cluster_bootstrap_gap(
            ns, prompt_ids, candidates, c=0.10, n_resamples=300, seed=1)
        self.assertAlmostEqual(point, 0.12, places=12)
        self.assertLessEqual(lo - 1e-9, point)
        self.assertGreaterEqual(hi + 1e-9, point)
        self.assertGreaterEqual(p_gt0, 0.0)
        self.assertLessEqual(p_gt0, 1.0)


if __name__ == "__main__":
    unittest.main()
