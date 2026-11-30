"""The G1 48-token 'failure' was a stopping-rule mismatch, not an equivalence failure.

`[FACT]` `docs/audits/g1-token-horizon-2026-08-28.md` recorded G1 failing at 48 tokens on
the self-pair with a top-2 gap of 1.13 - twenty times the fp16 noise floor - and called it
"the most consequential open question in the project". `scripts/g1_horizon_probe.py` showed
all four decoding paths (cached speculative, uncached speculative, HF generate, full
recompute) emit the SAME tokens. The sequences never diverged; they ended at different
places:

    Qwen2.5-0.5B-Instruct  tokenizer.eos_token_id        = 151645  <|im_end|>
                           generation_config.eos_token_id = [151645, 151643]

The model emitted 151643 (<|endoftext|>) at position 31. HF `generate` stops on either id
and returned 32 tokens; `specaudit.engine.generate`, given the single id the TOKENIZER
declares, ran on to 48. `compare()` then saw a shared 32-token prefix and unequal lengths,
took `idx = min(len(a), len(b))`, and measured the target's top-2 gap at a position that
was never a divergence at all - reporting a confident 1.13 as evidence of a defect.

Two defects, and the second is the dangerous one:

1. `generate()` accepted only one eos id where the model declares several.
2. `compare()` conflated "one sequence is a PREFIX of the other" with "the sequences
   DISAGREE at a position", and reported the first as the second, with a gap number that
   was real but measured on the wrong question.

`[OURS]` (2) is trap #16's shape again - a check that is internally consistent, produces a
plausible number, and answers a different question than the one asked. It cost the project
a standing "most consequential open question" and a caveat on its own correctness gate.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from specaudit.equivalence import MatchReport, classify_lengths  # noqa: E402


class TestPrefixIsNotADivergence(unittest.TestCase):
    """A shorter reference that AGREES everywhere is a stopping-rule difference."""

    def test_a_prefix_relationship_is_reported_as_its_own_outcome(self):
        # Exactly the failing shape: 48 ours, 32 reference, agreeing on all 32.
        ours = list(range(48))
        reference = list(range(32))
        verdict = classify_lengths(ours, reference)
        self.assertEqual(verdict, "prefix")

    def test_genuine_disagreement_is_not_called_a_prefix(self):
        ours = [1, 2, 3, 4]
        reference = [1, 2, 9, 4]
        self.assertEqual(classify_lengths(ours, reference), "diverges")

    def test_disagreement_before_a_length_difference_still_diverges(self):
        # Shorter reference AND a real disagreement inside the shared span: the
        # disagreement wins, because it is the stronger claim.
        ours = [1, 2, 3, 4, 5]
        reference = [1, 9]
        self.assertEqual(classify_lengths(ours, reference), "diverges")

    def test_identical_sequences_are_identical(self):
        self.assertEqual(classify_lengths([1, 2, 3], [1, 2, 3]), "identical")

    def test_a_prefix_is_not_scored_as_a_pass(self):
        """`[OURS]` The fix must not swing the other way. A length mismatch is still a
        finding - it means the two paths stopped somewhere different, which for a gate
        asserting exact equivalence is a real discrepancy. It must simply be reported as
        a STOPPING difference, with no logit gap attached, rather than dressed up as a
        token divergence with a number that answers a different question.
        """
        report = MatchReport(exact=False, tie_explained=False, first_divergence=None,
                             gap=None, length_mismatch=(48, 32))
        self.assertFalse(report.ok)
        self.assertIsNone(report.gap)


class TestEveryDeclaredEosStops(unittest.TestCase):
    """`generate()` must honour every id the model declares, not just the tokenizer's."""

    def test_a_list_of_eos_ids_is_accepted(self):
        from specaudit.engine import _eos_set
        self.assertEqual(_eos_set([151645, 151643]), {151645, 151643})

    def test_a_single_eos_id_still_works(self):
        from specaudit.engine import _eos_set
        self.assertEqual(_eos_set(151645), {151645})

    def test_none_means_do_not_stop(self):
        from specaudit.engine import _eos_set
        self.assertEqual(_eos_set(None), set())

    def test_the_qwen_case_that_caused_this(self):
        # `[FACT]` The exact configuration: the tokenizer declares one id, the generation
        # config declares two, and the model emitted the one only the config knows about.
        from specaudit.engine import _eos_set
        tokenizer_only = _eos_set(151645)
        config = _eos_set([151645, 151643])
        self.assertNotIn(151643, tokenizer_only)
        self.assertIn(151643, config)


if __name__ == "__main__":
    unittest.main()
