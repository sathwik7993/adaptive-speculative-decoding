"""One speculation step becomes one trace record, with both entropy sides in it.

`[OURS]` plan/06 section 7 buys its whole design economy with one sentence: "if every
trace logs BOTH draft and target entropy at per-token granularity, then entropy side and
aggregation are computed offline from a single corpus - no extra GPU runs." The schema as
first written carried neither the target side nor the top-2 margin, so that factor would
have cost a re-run per cell, and it would have been discovered AFTER the corpus was
collected. plan/12 section 3 calls collecting the corpus once, wrong, the top risk in the
project.

These tests are on the CPU and use a hand-built outcome, so the schema contract is pinned
without a GPU. The GPU end of the same path is tests/test_trace.py.
"""
import unittest

import numpy as np
import pandas as pd

from specaudit.corpus import (ARRAY_COLUMNS, FORBIDDEN_AGGREGATES, PROVENANCE,
                              check_constraints, trace_record)
from specaudit.engine import StepOutcome


def traced_outcome(k=3, n_accepted=2):
    """A StepOutcome as a traced step produces one."""
    rng = np.random.default_rng(0)
    accept = np.zeros(k, dtype=np.int64)
    accept[:n_accepted] = 1
    return StepOutcome(
        tokens=np.arange(n_accepted + 1, dtype=np.int64),
        n_accepted=n_accepted,
        accept_vector=accept,
        entropy=rng.random(k), confidence=rng.random(k), margin=rng.random(k),
        proposed_tokens=rng.integers(0, 1000, size=k),
        target_entropy=rng.random(k), target_confidence=rng.random(k),
        target_margin=rng.random(k),
        target_probs_at_proposed=rng.random(k),
        draft_probs_at_proposed=rng.random(k),
        p_target_over_draft=rng.random(k),
        p_target_over_draft_sampling=rng.random(k),
    )


PROV = dict(run_id="t", step=0, k=3, model_pair="qwen2.5-0.5b->7b", target_quant="int8",
            draft_quant="fp16", temperature=0.0, structure="chain", tier="C",
            workload="mt_bench", seed=0, context_len=2048,
            prompt_id="mt_bench:7", prompt_len=41, step_start_pos=41)


class TestTheSchemaCarriesTheDesignsFreeFactors(unittest.TestCase):

    def test_both_entropy_sides_are_in_the_schema(self):
        for col in ("draft_entropy", "target_entropy"):
            self.assertIn(col, ARRAY_COLUMNS,
                          "plan/06 s7 makes entropy SIDE a free post-hoc factor; it is "
                          "only free if both sides are logged per token")

    def test_the_top_two_margin_is_in_the_schema(self):
        for col in ("draft_margin", "target_margin"):
            self.assertIn(col, ARRAY_COLUMNS,
                          "top-2 margin is one of the seven signals plan/06 s7 evaluates "
                          "in every cell, and it cannot be recovered from entropy")

    def test_prompt_identity_is_provenance(self):
        self.assertIn("prompt_id", PROVENANCE,
                      "the cluster bootstrap resamples PROMPTS; without a prompt id the "
                      "interval cannot be computed from the corpus at all")

    def test_target_side_aggregates_are_forbidden_too(self):
        for col in ("mean_target_entropy", "max_target_entropy"):
            self.assertIn(col, FORBIDDEN_AGGREGATES,
                          "ADR-0002 forbids aggregates; it does not stop at the draft side")


class TestTraceRecord(unittest.TestCase):

    def test_a_traced_step_becomes_a_valid_record(self):
        row = trace_record(traced_outcome(), **PROV)
        problems = check_constraints(pd.DataFrame([row]))
        self.assertEqual(problems, [], "\n".join(problems))

    def test_every_per_token_array_has_length_k(self):
        row = trace_record(traced_outcome(k=5, n_accepted=1), **dict(PROV, k=5))
        for col in ARRAY_COLUMNS:
            self.assertEqual(len(row[col]), 5, "%s is not length k" % col)

    def test_an_untraced_step_is_refused_rather_than_written_short(self):
        """`[OURS]` The corpus must not be silently collectable without the target side.

        That is the exact failure this slice exists to prevent, and a run that produces a
        corpus missing a whole factor SUCCEEDS unless something refuses.
        """
        outcome = traced_outcome()
        outcome.target_entropy = None
        with self.assertRaises(ValueError) as ctx:
            trace_record(outcome, **PROV)
        self.assertIn("trace", str(ctx.exception).lower())

    def test_no_aggregate_reaches_the_record(self):
        row = trace_record(traced_outcome(), **PROV)
        for col in FORBIDDEN_AGGREGATES:
            self.assertNotIn(col, row)

    def test_the_entropy_side_factor_is_computable_offline(self):
        """The point of the whole slice: both sides, both aggregations, no GPU."""
        rows = [trace_record(traced_outcome(k=3, n_accepted=i % 4), **dict(PROV, step=i))
                for i in range(20)]
        df = pd.DataFrame(rows)
        for side in ("draft", "target"):
            mean = df["%s_entropy" % side].apply(np.mean)          # step-aggregated
            worst = df["%s_entropy" % side].apply(np.max)          # extremal
            per_token = np.concatenate(df["%s_entropy" % side].tolist())  # per-token
            self.assertEqual(len(mean), 20)
            self.assertEqual(len(worst), 20)
            self.assertEqual(len(per_token), 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
