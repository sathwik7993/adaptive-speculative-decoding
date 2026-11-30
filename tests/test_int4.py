"""Int4 weight-only quantisation on PyTorch's tinygemm kernel (`specaudit.int4`).

`[OURS]` bitsandbytes NF4 costs 15 ms per target token on the laptop and dequantises
the whole weight for every multi-token verify; `torch.ops.aten._weight_int4pack_mm` is
3x faster at one token and nearly flat to four (measured, scratchpad). Three seams:

  1. `Int4Linear` - computes x @ dequant(W).T for the weights it was given;
  2. `quantize_int4` - a whole model keeps answering like itself (top-1 agreement);
  3. the graphed engine on a quantised model equals that model's own `generate`.
"""
import unittest

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:
    HAVE_CUDA = False


PROMPTS = ["Explain why the sky is blue in two sentences.",
           "Write a python function to reverse a string.",
           "What is 17 times 23?", "Write a short poem about rain."]


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestInt4Linear(unittest.TestCase):

    def test_matches_the_dequantised_weight_it_stores(self):
        from specaudit.int4 import Int4Linear
        torch.manual_seed(0)
        lin = torch.nn.Linear(896, 4864, bias=True).to("cuda", torch.bfloat16)
        q = Int4Linear.from_linear(lin, group_size=128)
        x = torch.randn(3, 896, device="cuda", dtype=torch.bfloat16)
        want = x.float() @ q.dequantised().float().t() + lin.bias.float()
        got = q(x).float()
        self.assertLess(((got - want).norm() / want.norm()).item(), 0.01)

    def test_quantisation_error_is_small(self):
        from specaudit.int4 import Int4Linear
        torch.manual_seed(0)
        lin = torch.nn.Linear(1536, 256, bias=False).to("cuda", torch.bfloat16)
        q = Int4Linear.from_linear(lin, group_size=128)
        err = (q.dequantised().float() - lin.weight.float()).norm() / lin.weight.float().norm()
        self.assertLess(err.item(), 0.12)          # 4-bit, groups of 128: ~0.08 typical

    def test_keeps_leading_batch_dimensions(self):
        from specaudit.int4 import Int4Linear
        lin = torch.nn.Linear(896, 128, bias=True).to("cuda", torch.bfloat16)
        q = Int4Linear.from_linear(lin)
        self.assertEqual(tuple(q(torch.randn(1, 5, 896, device="cuda",
                                             dtype=torch.bfloat16)).shape), (1, 5, 128))


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestFusedProjections(unittest.TestCase):
    """q/k/v (and gate/up) read the same input, so one packed matmul can serve all three.

    `[OURS]` On the 0.5B draft the three attention projections cost 89 us as three
    kernels and 28 us as one; per-kernel fixed cost, not bandwidth, bounds a small model.
    """

    def setUp(self):
        torch.manual_seed(0)
        self.lins = [torch.nn.Linear(896, n, bias=True).to("cuda", torch.bfloat16)
                     for n in (896, 128, 128)]

    def test_fused_outputs_equal_the_separate_layers(self):
        from specaudit.int4 import Int4Linear, fuse_int4
        separate = [Int4Linear.from_linear(l, 64) for l in self.lins]
        fused = fuse_int4(self.lins, 64)
        x = torch.randn(1, 3, 896, device="cuda", dtype=torch.bfloat16)
        for one, part in zip(separate, [fused[0](x), fused[1](x), fused[2](x)]):
            torch.testing.assert_close(part.float(), one(x).float(), rtol=0.02, atol=0.02)

    def test_a_follower_called_on_a_different_input_still_answers_correctly(self):
        from specaudit.int4 import Int4Linear, fuse_int4
        fused = fuse_int4(self.lins, 64)
        x = torch.randn(1, 2, 896, device="cuda", dtype=torch.bfloat16)
        other = torch.randn(1, 2, 896, device="cuda", dtype=torch.bfloat16)
        fused[0](x)
        want = Int4Linear.from_linear(self.lins[1], 64)(other)
        torch.testing.assert_close(fused[1](other).float(), want.float(), rtol=0.02,
                                   atol=0.02)


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestQuantisedModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from app.demo_core import encode
        from specaudit.int4 import quantize_int4
        name = "Qwen/Qwen2.5-0.5B-Instruct"
        cls.tok = AutoTokenizer.from_pretrained(name)
        # ONE copy of the model: record the full model's answers and its own next-token
        # choices on them, then quantise that same object in place. Two resident copies
        # beside the fp16 fixture overran the 3 GB cap when the suite ran together.
        full = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
        full = full.cuda()
        cls.ids = encode(cls.tok, "Explain why the sky is blue in two sentences.").cuda()
        cls.texts = []
        with torch.no_grad():
            for q in PROMPTS:
                ids = encode(cls.tok, q).cuda()
                text = full.generate(ids, max_new_tokens=64, do_sample=False,
                                     repetition_penalty=1.0)
                choice = full(text).logits[0, ids.shape[1] - 1:-1].argmax(-1).cpu()
                cls.texts.append((ids, text, choice))
        cls.q = quantize_int4(full)

    @classmethod
    def tearDownClass(cls):
        # Free this class's GPU objects: the whole suite shares a 3 GB cap
        # (specaudit.loading.cap_gpu_memory) on a 4 GB laptop card.
        import gc
        for name in [n for n in vars(cls) if not n.startswith("_") and n not in ("tok",)]:
            if not callable(getattr(cls, name)):
                delattr(cls, name)
        gc.collect()
        torch.cuda.empty_cache()

    def test_no_dense_linear_layer_is_left(self):
        plain = [n for n, m in self.q.named_modules() if type(m) is torch.nn.Linear]
        self.assertEqual(plain, [])

    def test_the_input_embedding_stays_dense_and_untied_from_the_packed_head(self):
        emb = self.q.get_input_embeddings().weight
        self.assertEqual(emb.dtype, torch.bfloat16)
        self.assertEqual(tuple(emb.shape), (151936, 896))

    def test_quantised_model_mostly_agrees_with_the_full_one(self):
        # Teacher-forced on the full model's own answers: how often the int4 model picks
        # the same next token. Measured 0.874 at groups of 64 on these four prompts.
        agree = []
        with torch.no_grad():
            for ids, text, a in self.texts:
                b = self.q(text).logits[0, ids.shape[1] - 1:-1].argmax(-1).cpu()
                agree.append((a == b).float().mean().item())
        self.assertGreater(sum(agree) / len(agree), 0.85)

    def test_graphed_engine_reproduces_the_quantised_models_generate(self):
        from specaudit.equivalence import compare
        from specaudit.fast_engine import GraphModel, fast_autoregressive
        with torch.no_grad():
            ref = self.q.generate(self.ids, max_new_tokens=40, do_sample=False,
                                  repetition_penalty=1.0)[0, self.ids.shape[1]:].tolist()
        res = fast_autoregressive(GraphModel(self.q, max_len=256), self.ids, 40,
                                  eos_token_id=self.q.generation_config.eos_token_id)
        # bf16 logits are spaced 0.125 apart at magnitudes 16-32, so a graph and an eager
        # run may break a one-step tie differently. Two steps is the bar (measured gap at
        # the one divergence seen: 0.125).
        self.assertTrue(compare(self.q, self.ids, res.tokens, ref, noise=0.25).ok)


if __name__ == "__main__":
    unittest.main()
