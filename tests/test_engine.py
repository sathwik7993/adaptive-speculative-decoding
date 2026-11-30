"""Speculation step tests against a real target model.

The tracer bullet is the project's safety property (plan/03 section 8): because the
acceptance rule is never altered, a bad draft can only cost time, never correctness. So
the strongest available test is an ADVERSARIAL draft - one proposing deliberate garbage -
which must not change a single emitted token.

`speculate_step` takes `propose` as a callable precisely so a test can supply that draft.
"""
import unittest

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAVE_TORCH = torch.cuda.is_available()
except ImportError:
    HAVE_TORCH = False

from tests.fixture import FAMILY, MODEL, QUANTISATION, load_fixture_model
from specaudit.draft import DraftProposal
from specaudit.engine import generate, speculate_step, speculate_step_uncached
from specaudit.equivalence import compare, noise_floor_for



def adversarial_draft(vocab_size, rng):
    """A draft that proposes uniformly random tokens: almost always wrong."""
    def propose(input_ids, k, past_key_values=None):
        tokens = rng.integers(0, vocab_size, size=k)
        probs = np.full((k, vocab_size), 1.0 / vocab_size, dtype=np.float64)
        return DraftProposal(tokens=tokens, probs=probs, sampling_probs=probs,
                             entropy=np.full(k, np.log(vocab_size)),
                             confidence=np.full(k, 1.0 / vocab_size),
                             margin=np.zeros(k),
                             past_key_values=None)
    return propose


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestAdversarialDraftCannotChangeOutput(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    def greedy_reference(self, ids, n):
        # repetition_penalty=1.0: pure target decoding, per ADR-0004.
        out = self.model.generate(ids, max_new_tokens=n, do_sample=False,
                                  repetition_penalty=1.0,
                                  pad_token_id=self.tok.eos_token_id)
        return out[0, ids.shape[1]:].tolist()

    def test_garbage_proposals_still_emit_pure_target_decoding(self):
        rng = np.random.default_rng(0)
        propose = adversarial_draft(self.model.config.vocab_size, rng)

        for prompt in ("The capital of France is", "def fibonacci(n):"):
            with self.subTest(prompt=prompt):
                ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
                k = 6
                outcome = speculate_step(propose, self.model, ids, k=k, rng=rng)

                emitted = list(outcome.tokens)
                self.assertGreaterEqual(len(emitted), 1)
                expected = self.greedy_reference(ids, len(emitted))
                self.assertEqual(emitted, expected,
                                 "a bad draft changed the output; losslessness is broken")

                self.assertEqual(len(outcome.accept_vector), k)
                self.assertEqual(sum(outcome.accept_vector), outcome.n_accepted)
                self.assertTrue(0 <= outcome.n_accepted <= k)


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestSelfSpeculationAcceptsEverything(unittest.TestCase):
    """The live draft adapter, through the same seam.

    When draft and target are the same model, greedy decoding makes them agree at every
    position by construction, so every proposal must be accepted. Any rejection here means
    the verification window is misaligned - the off-by-one plan/11 section 1 warns about.
    """

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    def test_draft_equal_to_target_accepts_all_k(self):
        from functools import partial

        from specaudit.draft import propose as real_propose
        propose = partial(real_propose, self.model)
        rng = np.random.default_rng(1)

        for prompt in ("The capital of France is", "def fibonacci(n):"):
            with self.subTest(prompt=prompt):
                ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
                k = 6
                outcome = speculate_step(propose, self.model, ids, k=k, rng=rng)

                self.assertEqual(outcome.n_accepted, k,
                                 "self-speculation rejected: verification window is misaligned")
                self.assertEqual(list(outcome.accept_vector), [1] * k)
                self.assertEqual(len(outcome.tokens), k + 1)

                # k accepted + 1 bonus token must be pure target decoding.
                expected = self.greedy_reference(ids, k + 1)
                self.assertEqual(list(outcome.tokens), expected)

    greedy_reference = TestAdversarialDraftCannotChangeOutput.greedy_reference


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestCachedMatchesUncached(unittest.TestCase):
    """KV rollback is an OPTIMISATION that must not change behaviour.

    plan/11 section 4 calls the rollback the highest-severity code in the project. Rather
    than write it carefully and hope, slice 2's uncached implementation is kept as an
    oracle and the cached one must reproduce it token for token.

    The adversarial draft is used deliberately: it is rejected at position 0 every time,
    so every step rolls back the full k. A good draft would accept everything and never
    exercise the rollback at all.
    """

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    def run_steps(self, step_fn, prompt, n_steps, k, seed, stateful):
        rng = np.random.default_rng(seed)
        propose = adversarial_draft(self.model.config.vocab_size, np.random.default_rng(seed))
        ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
        emitted, state = [], None
        for _ in range(n_steps):
            kwargs = {"state": state} if stateful else {}
            out = step_fn(propose, self.model, ids, k=k, rng=rng, **kwargs)
            emitted.extend(int(x) for x in out.tokens)
            ids = torch.cat(
                [ids, torch.as_tensor(out.tokens, device=ids.device).unsqueeze(0)], dim=1)
            state = getattr(out, "state", None)
        return emitted

    def test_cached_rollback_reproduces_the_uncached_oracle(self):
        for prompt in ("The capital of France is", "def fibonacci(n):"):
            with self.subTest(prompt=prompt):
                oracle = self.run_steps(speculate_step_uncached, prompt, 4, 6, seed=5,
                                        stateful=False)
                cached = self.run_steps(speculate_step, prompt, 4, 6, seed=5,
                                        stateful=True)
                self.assertEqual(cached, oracle,
                                 "KV rollback changed the output; the cache is misaligned")

    def test_emitted_tokens_are_still_pure_target_decoding(self):
        prompt = "The capital of France is"
        emitted = self.run_steps(speculate_step, prompt, 4, 6, seed=5, stateful=True)
        ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
        expected = self.greedy_reference(ids, len(emitted))
        self.assertEqual(emitted, expected)

    greedy_reference = TestAdversarialDraftCannotChangeOutput.greedy_reference


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestGenerateIsLossless(unittest.TestCase):
    """G1 on the development pair: multi-step speculative decoding must be byte-identical
    to pure target decoding at T=0.

    plan/06 section 10 makes this a hard halt. Here it runs against a real model over many
    steps, with the two extremes of draft quality:

      - an adversarial draft, rejected every time  -> one token per step, maximum rollback
      - self-speculation, accepted every time      -> k+1 tokens per step, zero rollback

    Both must produce the same tokens as the target alone.
    """

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    greedy_reference = TestAdversarialDraftCannotChangeOutput.greedy_reference

    def test_adversarial_draft_generates_pure_target_output(self):
        for prompt in ("The capital of France is", "def fibonacci(n):"):
            with self.subTest(prompt=prompt):
                rng = np.random.default_rng(2)
                propose = adversarial_draft(self.model.config.vocab_size,
                                            np.random.default_rng(2))
                ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
                result = generate(propose, self.model, ids, max_new_tokens=16, k=6,
                                  rng=rng, eos_token_id=self.tok.eos_token_id)

                self.assertLessEqual(len(result.tokens), 16)
                self.assertEqual(list(result.tokens),
                                 self.greedy_reference(ids, len(result.tokens)))
                self.assertEqual(sum(s.n_accepted for s in result.steps), 0,
                                 "a uniform-random draft should never be accepted")

    def test_self_speculation_generates_pure_target_output(self):
        from functools import partial

        from specaudit.draft import propose as real_propose
        propose = partial(real_propose, self.model)
        ids = self.tok("The capital of France is",
                       return_tensors="pt").input_ids.to("cuda")
        result = generate(propose, self.model, ids, max_new_tokens=16, k=6,
                          rng=np.random.default_rng(3),
                          eos_token_id=self.tok.eos_token_id)

        self.assertEqual(list(result.tokens),
                         self.greedy_reference(ids, len(result.tokens)))
        # Draft and target agree by construction, so nothing should be rejected.
        self.assertTrue(all(s.n_accepted == 6 for s in result.steps[:-1]))


def partial_draft(model, wrong_after, vocab_size):
    """A draft correct for exactly `wrong_after` tokens, then deliberately wrong.

    Forces n_accepted == wrong_after exactly, which is the case neither the adversarial
    draft (always 0) nor self-speculation (always k) ever produces.
    """
    from specaudit.draft import propose as real_propose

    def propose(input_ids, k, past_key_values=None):
        proposal = real_propose(model, input_ids, k, past_key_values=past_key_values)
        if wrong_after < k:
            tokens = proposal.tokens.copy()
            # a token the target will not have chosen
            tokens[wrong_after] = (int(tokens[wrong_after]) + 7919) % vocab_size
            proposal = DraftProposal(tokens=tokens, probs=proposal.probs,
                                     sampling_probs=proposal.sampling_probs,
                                     entropy=proposal.entropy,
                                     confidence=proposal.confidence,
                                     margin=proposal.margin,
                                     past_key_values=proposal.past_key_values)
        return proposal
    return propose


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestPartialAcceptance(unittest.TestCase):
    """Every acceptance count from 0 to k, not just the two extremes.

    Slice 3 compared cached against the oracle using only self-speculation (n_accepted==k)
    and an adversarial draft (n_accepted==0). Partial acceptance - the case a real
    draft/target pair produces almost every step - was never exercised, and that is where
    the rollback bug was found.

    Only n_accepted=4 ever diverges, and it does so at emitted token 13, where the
    target's own top-2 logit gap is 0.03125 - below the measured fp16 floor of 0.05
    (ADR-0005). The cached run's step vector reads [4, 4, 3, 4, 4] rather than
    [4, 4, 4, 4]: the near-tie flips the DRAFT's argmax, which moves the deliberately
    corrupted position, so the acceptance count follows the tie rather than causing it.
    Hence `compare`, not `assertEqual` - the gate is "no divergence the target actually
    cared about", and it still fails loudly on a real rollback defect.
    """

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    def test_cached_matches_oracle_at_every_acceptance_count(self):
        k = 6
        prompt_ids = self.tok("The capital of France is",
                              return_tensors="pt").input_ids.to("cuda")
        noise = noise_floor_for(QUANTISATION, FAMILY)

        for wrong_after in range(k + 1):
            with self.subTest(n_accepted=wrong_after):
                results = {}
                for label, step_fn in (("oracle", speculate_step_uncached),
                                       ("cached", speculate_step)):
                    propose = partial_draft(self.model, wrong_after,
                                            self.model.config.vocab_size)
                    out = generate(propose, self.model, prompt_ids, max_new_tokens=20,
                                   k=k, rng=np.random.default_rng(4),
                                   eos_token_id=self.tok.eos_token_id, step_fn=step_fn)
                    results[label] = [int(x) for x in out.tokens]
                    if label == "oracle":
                        self.assertTrue(
                            all(s.n_accepted == wrong_after for s in out.steps[:-1]),
                            "draft did not force n_accepted=%d" % wrong_after)

                report = compare(self.model, prompt_ids, results["cached"],
                                 results["oracle"], noise=noise)
                self.assertTrue(
                    report.ok,
                    "cached diverges from oracle at n_accepted=%d: first difference at "
                    "emitted token %s, where the target's top-2 logit gap is %.5f - above "
                    "the measured %s/%s floor of %.3f. That is a real rollback defect, "
                    "not a tie-break." % (wrong_after, report.first_divergence,
                                          report.gap if report.gap is not None else -1.0,
                                          FAMILY, QUANTISATION, noise))


if __name__ == "__main__":
    unittest.main(verbosity=2)
