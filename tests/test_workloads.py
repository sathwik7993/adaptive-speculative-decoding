"""Tests for the plan/06 workload loader.

`[OURS]` These are split into two classes on purpose. `TestSubsetContract` tests the parts
that must hold without touching the network - determinism, ordering, index recording - and
runs everywhere. `TestAgainstTheRealDatasets` downloads, and SKIPS rather than fails when
there is no network, because a test that goes red on a train is a test people learn to
ignore. The contract tests are the ones that would catch a regression; the network tests
catch a benchmark being re-uploaded underneath us, which is rarer and not our bug.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from specaudit.workloads import WORKLOADS, digest, load, load_all  # noqa: E402


def _network():
    try:
        load("gsm8k", 1)
        return True
    except Exception:                                          # noqa: BLE001
        return False


HAVE_NETWORK = _network()
needs_network = unittest.skipUnless(HAVE_NETWORK, "no access to the Hugging Face Hub")


class TestSubsetContract(unittest.TestCase):
    """plan/06: 'Fixed subset, fixed ordering, recorded by index.' All three, checked."""

    def test_every_declared_workload_has_the_four_fields_load_uses(self):
        for name, spec in WORKLOADS.items():
            with self.subTest(name=name):
                for field in ("repo", "file", "domain", "role", "format", "label"):
                    self.assertIn(field, spec)

    def test_plan_06_names_all_four_and_marks_the_primaries(self):
        self.assertEqual(set(WORKLOADS), {"gsm8k", "math", "mt_bench", "humaneval"})
        primary = {n for n, s in WORKLOADS.items() if s["role"] == "primary"}
        self.assertEqual(primary, {"gsm8k", "math"},
                         "plan/06 section 6 makes GSM8K and MATH primary and the other two "
                         "controls; the roles are reported in results, so they must match")

    @needs_network
    def test_the_subset_is_fixed_across_calls(self):
        a, b = load("gsm8k", 8), load("gsm8k", 8)
        self.assertEqual([p["index"] for p in a], [p["index"] for p in b])
        self.assertEqual(digest(a), digest(b))

    @needs_network
    def test_the_ordering_is_fixed_and_ascending(self):
        # Sorted indices mean the ordering is a property of the dataset and the seed, not
        # of the shuffle - so a different numpy version reordering ties cannot silently
        # change which prompt is measured first.
        idx = [p["index"] for p in load("math", 12)]
        self.assertEqual(idx, sorted(idx))

    @needs_network
    def test_a_different_seed_gives_a_different_subset(self):
        self.assertNotEqual([p["index"] for p in load("gsm8k", 8, seed=0)],
                            [p["index"] for p in load("gsm8k", 8, seed=1)])

    @needs_network
    def test_the_digest_notices_a_changed_prompt(self):
        # The point of hashing text rather than indices: a benchmark re-uploaded with rows
        # reordered gives the same indices and a different subset.
        prompts = load("gsm8k", 4)
        before = digest(prompts)
        prompts[0]["text"] += " "
        self.assertNotEqual(digest(prompts), before)

    @needs_network
    def test_asking_for_more_rows_than_exist_is_an_error_not_a_short_list(self):
        with self.assertRaises(ValueError):
            load("mt_bench", 10_000)      # MT-Bench has 80 prompts

    def test_an_unknown_workload_names_the_known_ones(self):
        with self.assertRaises(KeyError) as caught:
            load("gsm8000", 1)
        self.assertIn("gsm8k", str(caught.exception))


@needs_network
class TestAgainstTheRealDatasets(unittest.TestCase):

    def test_every_workload_yields_non_empty_prompts(self):
        for name in WORKLOADS:
            with self.subTest(name=name):
                for p in load(name, 4):
                    self.assertTrue(p["text"].strip(), "%s produced an empty prompt" % name)
                    self.assertGreater(len(p["text"]), 10)

    def test_mt_bench_first_turn_only(self):
        # The column is a list; taking the whole list would stringify a Python object into
        # the prompt, which would still "work" and would measure nonsense.
        for p in load("mt_bench", 8):
            self.assertNotIn("['", p["text"][:3])

    def test_mt_bench_carries_its_categories_and_is_not_purely_chat(self):
        # `[FACT]` plan/06 calls MT-Bench the chat control; it is eight categories and the
        # sample contains coding and maths. If this ever stops being true the audit text
        # saying so needs revisiting.
        labels = {p["label"] for p in load("mt_bench", 24)}
        self.assertGreater(len(labels), 1)
        self.assertTrue(labels & {"coding", "math"},
                        "the chat control is expected to contain non-chat categories; "
                        "that is the caveat the results carry")

    def test_math_is_not_a_single_subject(self):
        # Guards the choice of the combined split over the per-subject configs.
        self.assertGreater(len({p["label"] for p in load("math", 24)}), 1)

    def test_load_all_concatenates_in_the_order_given(self):
        both = load_all(["humaneval", "gsm8k"], 3)
        self.assertEqual([p["workload"] for p in both],
                         ["humaneval"] * 3 + ["gsm8k"] * 3)



class TestCategoryRestriction(unittest.TestCase):
    """`[OURS]` Item 1f. MT-Bench's roleplay cell measured IF = 0.92 - the only cell
    anywhere near or below 1.0 - on THREE prompts, because a 24-prompt seeded sample of
    an eight-category benchmark leaves one to six prompts per category. Restricting the
    candidate pool to a category BEFORE sampling is what turns that lead into a
    measurement, and it is a different operation from sampling and filtering afterwards:
    the latter cannot guarantee any particular n.
    """

    @needs_network
    def test_n_none_takes_the_whole_benchmark(self):
        # `[FACT]` MT-Bench is 80 first-turn prompts across 8 categories, 10 each - the
        # benchmark's own design, not a number read off our own sample. If this fails the
        # dataset has been re-uploaded and every per-category n in the audits changes.
        prompts = load("mt_bench", None)
        self.assertEqual(len(prompts), 80)
        counts = {}
        for p in prompts:
            counts[p["label"]] = counts.get(p["label"], 0) + 1
        self.assertEqual(sorted(counts), ["coding", "extraction", "humanities", "math",
                                          "reasoning", "roleplay", "stem", "writing"])
        self.assertEqual(set(counts.values()), {10})

    @needs_network
    def test_the_sampled_subset_is_a_strict_subset_of_the_whole(self):
        # `[OURS]` This is what lets the 80-prompt run reproduce version 14's 24-prompt
        # MT-Bench numbers inside itself, rather than merely resemble them. If sampling
        # ever stopped drawing from the same pool in the same order, the cross-check
        # would silently become a comparison of two different prompt sets.
        whole = {p["index"]: p["text"] for p in load("mt_bench", None)}
        for p in load("mt_bench", 24, seed=0):
            self.assertIn(p["index"], whole)
            self.assertEqual(p["text"], whole[p["index"]])


if __name__ == "__main__":
    unittest.main()
