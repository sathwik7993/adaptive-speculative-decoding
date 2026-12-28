"""Eval contracts independent of model availability."""
import unittest
from types import SimpleNamespace

from app.demo_core import ArmRun
from scripts.fast_bench import arms_from, evaluate
from scripts.eval_report import diagnostics, report


class Demo:
    def __init__(self, bad_repeat=None):
        self.rotations = []
        self.bad_repeat = bad_repeat

    def run(self, question, arms, tokens, *, rotation, chat):
        self.rotations.append(rotation)
        runs = [ArmRun("plain", [1, 2], "", 2.0)]
        for name in arms:
            wrong = self.bad_repeat == len(self.rotations)
            runs.append(ArmRun(name, [1, 3] if wrong else [1, 2], "", 1.0,
                               level="defect" if wrong else "identical"))
        return SimpleNamespace(shape=(1, 6)), runs


class TestEvaluation(unittest.TestCase):
    def test_shared_target_drift_fails_even_when_all_methods_agree(self):
        from copy import deepcopy
        from scripts.eval_report import compare_reference
        rows, summary = evaluate(Demo(), [("fact", "q")], arms_from(["fixed:2"]), 2, 2)
        saved = dict(rows=rows, summary=summary, pair="laptop", chat=True, tokens=2)
        new = deepcopy(saved)
        self.assertEqual(compare_reference(new, saved)["same"], 1)
        for trial in new["rows"][0]["trials"]:
            for entry in trial["methods"].values():
                entry["sha256"] = "0" * 64
        self.assertEqual(compare_reference(new, saved)["different_indices"], [0])
        new["rows"][0]["question"] = "different"
        with self.assertRaises(ValueError):
            compare_reference(new, saved)
    def test_first_token_comparison_excludes_eager_fallback(self):
        from scripts.eval_report import prompt_summary
        bench = {"rows": [{"prompt_tokens": 41}, {"prompt_tokens": 150}],
                 "prompt_comparison": {"rows": [
                     {"index": 0, "width": 48, "prompt_tokens": 41,
                      "seconds": {"graph": [.03, .01], "eager": [.04, .04]}}],
                     "repeats": 2, "fallback_indices": [1], "geo_mean_speedup": 2., "wins": 1}}
        result = prompt_summary(bench)
        self.assertEqual(result["speedup"], 2.)
        self.assertEqual(result["compared"], 1)
        self.assertEqual(result["fallback"], 1)
        bench["prompt_comparison"]["rows"][0]["seconds"]["graph"][0] = .09
        with self.assertRaises(ValueError):
            prompt_summary(bench)
    def test_saved_evaluation_checks_the_raw_repeats(self):
        import json
        from scripts.eval_report import read_benchmark
        from unittest.mock import Mock
        rows, summary = evaluate(Demo(), [("fact", "q")], arms_from(["fixed:2"]), 2, 2)
        data = dict(rows=rows, summary=summary, tokens=2, repeats=2, pair="laptop", device="test")
        path = Mock()
        path.read_text.side_effect = lambda **kwargs: json.dumps(data)
        self.assertEqual(read_benchmark(path), data)
        self.assertEqual(diagnostics(data)[0]["min_repeat_ratio"], 2.0)
        first = rows[0]["trials"][0]["methods"]["fixed k=2"]
        first["seconds"] = 3.0
        self.assertIsNone(read_benchmark(path))
        first["seconds"] = 1.0
        first["sha256"] = "0" * 64
        self.assertIsNone(read_benchmark(path))

    def test_different_copy_lengths_are_not_paired(self):
        arms = arms_from(["fixed:2,copy4", "conf:0.8,4,copy8"])
        rows, summary = evaluate(Demo(), [("fact", "q")], arms, 2, 1)
        self.assertEqual(report({"rows": rows, "summary": summary}), [])

    def test_unrelated_and_incomplete_results_are_ignored(self):
        from scripts.eval_report import read_benchmark
        from unittest.mock import Mock
        for contents in ('{"rows":', '{"rows":[]}', '[]', '{"summary":{"a":{}},"rows":[1]}'):
            path = Mock()
            path.read_text.return_value = contents
            self.assertIsNone(read_benchmark(path))

    def test_an_earlier_mismatch_invalidates_the_pooled_result(self):
        arms = arms_from(["fixed:2"])
        rows, summary = evaluate(Demo(1), [("fact", "q")], arms, 2, 2)
        self.assertIsNone(summary["fixed k=2"]["geo_mean_speedup"])
        self.assertEqual(summary["fixed k=2"]["same"], 0)
        self.assertEqual(diagnostics(dict(rows=rows, summary=summary, repeats=2)), [])
        trials = rows[0]["trials"]
        self.assertEqual(trials[0]["methods"]["fixed k=2"]["level"], "defect")
        self.assertEqual(trials[1]["methods"]["fixed k=2"]["level"], "identical")

    def test_rotation_includes_the_plain_baseline(self):
        demo = Demo()
        arms = arms_from(["fixed:2", "conf:0.8,4,copy8"])
        rows, summary = evaluate(demo, [("code", "q")], arms, 2, 3)
        self.assertEqual(demo.rotations, [0, 1, 2])
        orders = [trial["order"] for trial in rows[0]["trials"]]
        for column in zip(*orders):
            self.assertEqual(set(column), {"plain", *arms})
        self.assertEqual(summary["fixed k=2"]["geo_mean_speedup"], 2.0)

    def test_repeated_labels_cannot_replace_an_arm(self):
        with self.assertRaises(ValueError):
            arms_from(["fixed:2", "fixed:2"])

    def test_paired_comparisons_hold_lookup_constant(self):
        arms = arms_from(["fixed:2", "fixed:2,copy8", "conf:0.8,4", "conf:0.8,4,copy8"])
        rows, summary = evaluate(Demo(), [("fact", "q")], arms, 2, 1)
        rows[0]["arms"]["fixed k=2"]["speedup"] = 1.0
        result = report({"rows": rows, "summary": summary})
        self.assertEqual(len(result), 4)
        adaptive = [r for r in result if r["baseline"].startswith("fixed")
                    and r["method"].startswith("adaptive")]
        self.assertEqual([r["gain_pct"] for r in adaptive], [100., 0.])
