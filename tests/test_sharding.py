"""Splitting a collection across two cards must change nothing but the wall clock.

`[OURS]` Sharding is only safe because randomness is derived PER PROMPT. With one
stream consumed across the whole list - which is what this project did until
7 Sep 2026 - prompt i's sampled tokens depend on how many steps prompts 0..i-1
happened to take, so two shards cannot reproduce the unsharded run and neither can
a re-run with a different --max-new-tokens. None of that is visible in the corpus,
which is what makes it worth a test rather than a comment.
"""
import importlib.util
import pathlib
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "collect_traces", pathlib.Path("scripts/collect_traces.py"))
collect_traces = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collect_traces)
prompt_rng = collect_traces.prompt_rng


class PerPromptRng(unittest.TestCase):
    def test_the_same_prompt_and_seed_always_give_the_same_stream(self):
        a = prompt_rng(0, "gsm8k:17").random(8)
        b = prompt_rng(0, "gsm8k:17").random(8)
        np.testing.assert_array_equal(a, b)

    def test_a_prompt_stream_does_not_depend_on_its_neighbours(self):
        # The point of the whole change: draw prompt B's stream having drawn A's
        # first, and having not. Under the old single-stream design these differ.
        first = prompt_rng(0, "gsm8k:2").random(4)
        prompt_rng(0, "gsm8k:1").random(1000)
        second = prompt_rng(0, "gsm8k:2").random(4)
        np.testing.assert_array_equal(first, second)

    def test_different_prompts_get_different_streams(self):
        a = prompt_rng(0, "gsm8k:1").random(8)
        b = prompt_rng(0, "gsm8k:2").random(8)
        self.assertFalse(np.array_equal(a, b))

    def test_different_seeds_get_different_streams(self):
        a = prompt_rng(0, "gsm8k:1").random(8)
        b = prompt_rng(1, "gsm8k:1").random(8)
        self.assertFalse(np.array_equal(a, b))

    def test_the_derivation_is_stable_across_processes(self):
        # blake2b, not hash(): Python's hash is salted per process, so a stream
        # derived from it would silently differ between runs of the same command.
        self.assertEqual(prompt_rng(0, "gsm8k:1").random(1).tolist(),
                         [0.49347636818015017])


class ShardPartition(unittest.TestCase):
    """A stride partition must cover every prompt exactly once."""

    def test_two_shards_cover_the_list_exactly_once(self):
        prompts = list(range(80))
        a, b = prompts[0::2], prompts[1::2]
        self.assertEqual(sorted(a + b), prompts)
        self.assertEqual(set(a) & set(b), set())

    def test_stride_not_blocks_so_workload_is_not_confounded_with_card(self):
        # Prompts arrive grouped by workload. Contiguous blocks would put whole
        # workloads on one card, making any per-card effect indistinguishable
        # from a workload effect.
        workloads = ["gsm8k"] * 20 + ["math"] * 20 + ["mt_bench"] * 20 + ["humaneval"] * 20
        for shard in (workloads[0::2], workloads[1::2]):
            self.assertEqual(len(set(shard)), 4, "a shard is missing a workload")
            for name in set(workloads):
                self.assertEqual(shard.count(name), 10)


if __name__ == "__main__":
    unittest.main()
