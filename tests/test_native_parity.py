"""Every NgramIndex backend proposes exactly what `specaudit.ngram.lookup` returns.

`[OURS]` `lookup` is the reference definition of prompt-lookup drafting. Each backend that
is available here (Python always; the Rust extension when built and fresh) is checked
against it after every append. A backend that is not available is SKIPPED, never failed,
so the dashboard's test button stays green on a machine without Rust. Kept apart from
tests/test_ngram.py, which the dashboard runs live.
"""
import random
import unittest
from pathlib import Path

from specaudit import _native
from specaudit.ngram import lookup

CORPUS = Path(__file__).resolve().parents[1] / "tier_l_results" / "native" / \
    "positions_laptop_ids.npz"


class ParityCases:
    """Mixed into one TestCase per backend; `make(tokens, n_max, n_min)` builds an index."""

    make = None

    def assert_agrees_on_every_prefix(self, prompt, appends, n_max, n_min, ks):
        index = self.make(prompt, n_max, n_min)
        seq = list(prompt)
        for chunk in [[]] + appends:
            index.extend(chunk)
            seq += chunk
            for k in ks:
                self.assertEqual(list(index.propose(k)),
                                 lookup(seq, k=k, n_max=n_max, n_min=n_min),
                                 "len %d, k %d, n %d..%d" % (len(seq), k, n_min, n_max))

    def test_random_streams_over_tiny_vocabularies(self):
        rng = random.Random(1)
        for _ in range(300):
            vocab = rng.randint(2, 5)
            stream = [rng.randrange(vocab) for _ in range(rng.randint(0, 60))]
            cut = rng.randint(0, len(stream))
            appends, rest = [], stream[cut:]
            while rest:
                m = rng.randint(1, 9)
                appends.append(rest[:m]); rest = rest[m:]
            n_min = rng.randint(1, 3)
            n_max = rng.randint(n_min, 6)
            self.assert_agrees_on_every_prefix(stream[:cut], appends, n_max, n_min,
                                               ks=(0, 1, 4, 8, 12))

    def test_edge_cases(self):
        for prompt in ([], [7], [7, 7], [7, 7, 7, 7, 7, 7], [1, 2]):
            for n_max, n_min in ((4, 2), (1, 1), (8, 1), (2, 3)):
                self.assert_agrees_on_every_prefix(prompt, [[7], [7, 7, 7], [1]],
                                                   n_max, n_min, ks=(0, 1, 8))

    def test_large_token_ids(self):
        # Real vocabularies reach ~151k; ids must not be truncated or wrapped.
        big = [151_000, 2 ** 40, 151_000, 2 ** 40, 5, 151_000, 2 ** 40]
        self.assert_agrees_on_every_prefix(big[:3], [[t] for t in big[3:]], 4, 2, ks=(8,))

    def test_a_huge_k_returns_the_whole_tail(self):
        index = self.make([1, 2, 9, 9, 9, 1, 2], 4, 2)
        self.assertEqual(list(index.propose(2 ** 64 - 1)), [9, 9, 9, 1, 2])

    def test_numpy_int64_tokens_are_accepted(self):
        # Corpus and engine hand over numpy arrays; ids are int64 by contract.
        import numpy as np
        toks = np.array([5, 6, 7, 8, 9, 1, 2, 5], dtype=np.int64)
        index = self.make(toks, 4, 2)
        index.extend(np.array([6], dtype=np.int64))
        self.assertEqual(list(index.propose(3)), [7, 8, 9])

    def test_every_prefix_of_real_corpus_prompts(self):
        if not CORPUS.exists():
            self.skipTest("frozen corpus not built (scripts/bench_native.py freeze)")
        import numpy as np
        z = np.load(CORPUS, allow_pickle=True)
        for ids, toks in list(zip(z["prompt_ids"], z["tokens"]))[::19]:
            self.assert_agrees_on_every_prefix([int(t) for t in ids],
                                               [[int(t)] for t in toks], 4, 2, ks=(4, 8))

    def test_n_min_below_one_is_refused(self):
        with self.assertRaises(ValueError):
            self.make([], 4, 0)


class TestPythonIndex(ParityCases, unittest.TestCase):

    @staticmethod
    def make(tokens, n_max, n_min):
        from specaudit.ngram import NgramIndex
        return NgramIndex(tokens, n_max=n_max, n_min=n_min)


class TestNativeIndex(ParityCases, unittest.TestCase):

    def setUp(self):
        if _native.NATIVE is None:
            self.skipTest("Rust extension not in use: %s" % _native.REASON)

    @staticmethod
    def make(tokens, n_max, n_min):
        return _native.NATIVE.NgramIndex(list(tokens), n_max, n_min)


class TestFactory(unittest.TestCase):

    def test_factory_builds_an_index_from_the_backend_in_use(self):
        index = _native.ngram_index([5, 6, 7, 8, 9, 1, 2, 5, 6])
        self.assertEqual(list(index.propose(3)), [7, 8, 9])
        expect = "native" if _native.NATIVE is not None else "python"
        self.assertTrue(_native.backend().startswith(expect), _native.backend())


if __name__ == "__main__":
    unittest.main()
