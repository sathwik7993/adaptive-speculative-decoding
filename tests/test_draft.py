"""Draft proposal tests, against a real model.

The draft proposes k tokens autoregressively with a KV cache. plan/11 section 4 names
KV-cache handling the highest-severity code in the project, so it is pinned here at the
draft level - before rejection sampling is layered on - where a divergence is cheap to
diagnose.

The reference is HuggingFace's own `model.generate(do_sample=False)`: an independent
implementation, not a recomputation of what `propose` does.
"""
import unittest

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAVE_TORCH = torch.cuda.is_available()
except ImportError:
    HAVE_TORCH = False

from tests.fixture import MODEL, load_fixture_model
from specaudit.draft import propose



@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestGreedyProposalMatchesReference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tok, cls.model = load_fixture_model()

    def test_greedy_proposal_equals_huggingface_generate(self):
        for prompt in ("The capital of France is",
                       "def fibonacci(n):",
                       "Q: What is 17 times 24? A: Let's think step by step."):
            with self.subTest(prompt=prompt):
                ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
                k = 8

                # repetition_penalty=1.0 is load-bearing, not tidiness. Qwen2.5 ships
                # generation_config.json with repetition_penalty=1.1, and generate()
                # applies it even under do_sample=False. That is a logits POST-processor,
                # not part of the model's distribution p, so leaving it on would compare
                # our raw-softmax decode against a penalised one and fail for reasons
                # unrelated to the KV cache. See plan/12 section 6.7.
                reference = self.model.generate(
                    ids, max_new_tokens=k, do_sample=False, repetition_penalty=1.0,
                    pad_token_id=self.tok.eos_token_id)
                expected = reference[0, ids.shape[1]:].tolist()

                result = propose(self.model, ids, k=k, temperature=0.0)

                self.assertEqual(list(result.tokens), expected,
                                 "incremental KV-cache decode diverged from generate()")
                self.assertEqual(len(result.entropy), k)
                self.assertEqual(len(result.confidence), k)
                # At T=0 the chosen token IS the argmax, so its probability is the max.
                chosen = result.probs[np.arange(k), result.tokens]
                np.testing.assert_allclose(chosen, result.confidence, rtol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
