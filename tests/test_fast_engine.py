"""The CUDA-graph decoding engine (`specaudit.fast_engine`).

`[OURS]` On the RTX 3050 laptop the eager draft step cost 54 ms against 62 ms for the
target (tier_l_results/policy_search/step_ms.json): the time went on kernel launches,
not arithmetic, so speculation could not win however good the draft-length policy was.
Replaying a captured CUDA graph removes the launches. These tests pin the one property
that makes that a speed-up rather than a different decoder: the tokens do not change.

Three seams:

  1. `GraphModel` - a graphed forward on a static cache reproduces greedy `generate`,
     and stepping again from an earlier position (rollback) reproduces it too;
  2. `fast_autoregressive` - the baseline the speed-up is measured against;
  3. `fast_generate` - speculative decoding on graphs equals the target alone, for a
     fixed and an adaptive draft length, including when drafts are rejected.
"""
import unittest

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:
    HAVE_CUDA = False

PROMPT = "Write a python function to check if a number is prime."


def reference(tok, model, ids, n):
    """Pure target decoding: what every fast path must reproduce."""
    out = model.generate(ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.0,
                         pad_token_id=tok.eos_token_id)
    return out[0, ids.shape[1]:].tolist()


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestGraphModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from app.demo_core import encode
        from tests.fixture import load_fixture_model
        cls.tok, cls.model = load_fixture_model()
        cls.ids = encode(cls.tok, PROMPT)
        cls.ref = reference(cls.tok, cls.model, cls.ids, 40)

    def test_graphed_greedy_decode_matches_generate(self):
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1,))
        logits = g.prefill(self.ids)
        tok = int(logits[-1].argmax())
        out, pos = [], self.ids.shape[1]
        for _ in range(40):
            out.append(tok)
            tok = int(g.step(pos, [tok])[-1].argmax())
            pos += 1
        self.assertEqual(out, self.ref)

    def test_stepping_again_from_an_earlier_position_reproduces_the_decode(self):
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1,))
        g.prefill(self.ids)
        n = self.ids.shape[1]
        for i in range(20):                      # run ahead, then rewind to 10
            g.step(n + i, [self.ref[i]])
        tok, out = self.ref[10], []
        for i in range(10, 40):
            out.append(tok)
            tok = int(g.step(n + i, [tok])[-1].argmax())
        self.assertEqual(out, self.ref[10:])

    def test_a_wide_step_scores_every_position_like_single_steps(self):
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1, 5))
        g.prefill(self.ids)
        rows = g.step(self.ids.shape[1], self.ref[:5])
        self.assertEqual(rows.argmax(-1).tolist(), self.ref[1:6])

    def test_a_new_prompt_after_a_long_one_is_not_contaminated(self):
        from app.demo_core import encode
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1,))
        g.prefill(encode(self.tok, "Tell me a very long story about dragons. " * 8))
        logits = g.prefill(self.ids)
        tok = int(logits[-1].argmax())
        out, pos = [], self.ids.shape[1]
        for _ in range(20):
            out.append(tok)
            tok = int(g.step(pos, [tok])[-1].argmax())
            pos += 1
        self.assertEqual(out, self.ref[:20])


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestBucketedAttention(unittest.TestCase):
    """Attention reads only a length bucket of the static cache, not all of it.

    `[OURS]` Profiled on the int4 draft: attending over all 1024 static slots (mostly
    masked) cost 1.53 ms of a 5.25 ms step, and expanding 2 KV heads to 14 for it another
    0.78 ms. A graph per (width, bucket) reads only up to the bucket that holds the
    current position. The danger is the bucket EDGE, so these decodes cross several.
    """

    @classmethod
    def setUpClass(cls):
        from app.demo_core import encode
        from tests.fixture import load_fixture_model
        cls.tok, cls.model = load_fixture_model()
        cls.ids = encode(cls.tok, PROMPT)
        cls.ref = reference(cls.tok, cls.model, cls.ids, 60)

    def test_decode_across_bucket_edges_matches_generate(self):
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1,), buckets=(48, 64, 80, 512))
        tok = int(g.prefill(self.ids)[-1].argmax())
        out, pos = [], self.ids.shape[1]
        for _ in range(60):                      # 41 -> 101: crosses 48, 64 and 80
            out.append(tok)
            tok = int(g.step(pos, [tok])[-1].argmax())
            pos += 1
        self.assertEqual(out, self.ref)

    def test_a_wide_step_straddling_an_edge_scores_every_position(self):
        from specaudit.fast_engine import GraphModel
        g = GraphModel(self.model, max_len=512, widths=(1, 5), buckets=(44, 512))
        g.prefill(self.ids)                      # 41 tokens; the window covers 41..45
        rows = g.step(self.ids.shape[1], self.ref[:5])
        self.assertEqual(rows.argmax(-1).tolist(), self.ref[1:6])


class CorruptDraft:
    """A draft that is confidently WRONG at every third position.

    `[OURS]` The fixture's draft and target are the same model, so every draft is
    accepted and the rejection path would never run. Removing the top choice at some
    positions forces rejections, which must cost speed and never change the output.
    """

    def __init__(self, inner, every=3):
        self.inner, self.every = inner, every
        self.max_len, self.widths = inner.max_len, inner.widths

    def prefill(self, input_ids):
        return self.inner.prefill(input_ids)

    def step(self, pos, tokens):
        rows = self.inner.step(pos, tokens).clone()
        if (pos + len(tokens)) % self.every == 0:
            rows[-1, rows[-1].argmax()] = float("-inf")
        return rows


@unittest.skipUnless(HAVE_CUDA, "needs a GPU")
class TestFastDecoding(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from app.demo_core import encode
        from specaudit.fast_engine import GraphModel
        from tests.fixture import load_fixture_model
        cls.tok, cls.model = load_fixture_model()
        cls.ids = encode(cls.tok, PROMPT)
        cls.ref = reference(cls.tok, cls.model, cls.ids, 48)
        cls.eos = cls.model.generation_config.eos_token_id
        cls.target = GraphModel(cls.model, max_len=512, widths=range(1, 8))
        cls.draft = GraphModel(cls.model, max_len=512, widths=(1, 2, 4, 8, 16))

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

    def test_autoregressive_baseline_matches_generate(self):
        from specaudit.fast_engine import fast_autoregressive
        res = fast_autoregressive(self.target, self.ids, 48, eos_token_id=self.eos)
        self.assertEqual(res.tokens, self.ref)
        self.assertEqual(res.target_calls, len(self.ref))
        self.assertGreater(res.seconds, 0)

    def test_fixed_k_matches_the_target_alone(self):
        from specaudit.controller import FixedK
        from specaudit.fast_engine import fast_generate
        res = fast_generate(self.draft, self.target, self.ids, FixedK(4), 48,
                            eos_token_id=self.eos)
        self.assertEqual(res.tokens, self.ref)
        # Same model on both sides: every draft is kept, so 4 + 1 tokens per step.
        self.assertTrue(all(s.accepted == s.k == 4 for s in res.steps[:-1]))

    def test_budget_caps_both_proposal_sources(self):
        from specaudit.controller import FixedK
        from specaudit.fast_engine import fast_generate
        from specaudit.policy_sim import simulate
        for n in (1, 2, 4, 7, 13):
            result = fast_generate(self.draft, self.target, self.ids, FixedK(4), n,
                                   self.eos, copy_k=6)
            self.assertEqual(result.tokens, self.ref[:n])
            for step in result.steps:
                self.assertLessEqual(step.k, n - step.start - 1)
            if n == 2:
                self.assertEqual(result.draft_calls, 0)
                self.assertEqual(result.steps[0].source, "plain")
            fixed = fast_generate(self.draft, self.target, self.ids, FixedK(4), n, self.eos)
            ones = [1] * n
            replay = simulate(FixedK(4), ones, ones, ones, ones, max_new_tokens=n)
            self.assertEqual(fixed.steps, replay[1:])
            self.assertEqual(fixed.draft_calls, sum(s.k for s in replay))
            self.assertEqual(fixed.target_calls, len(replay))

    def test_fused_draft_prefill_is_verified_and_skips_one_decode_call(self):
        from specaudit.controller import FixedK
        from specaudit.fast_engine import GraphModel, fast_autoregressive, fast_generate
        d = GraphModel(self.model, max_len=512, widths=(1, 2, 4), buckets=(128,),
                       reduce="confidence", graph_prompt=True)
        d.prefill(self.ids)
        d.warm_prompts()
        for n in (97, 32, 7, 33, 127, 128, 129):
            ids = self.ids.repeat(1, 20)[:, :n]
            expected = fast_autoregressive(self.target, ids, 7).tokens
            result = fast_generate(d, self.target, ids, FixedK(2), 7)
            self.assertEqual(result.tokens, expected, n)
            self.assertEqual(result.draft_calls, sum(s.k for s in result.steps) - int(n < 128))

    def test_padded_graph_prefill_replaces_old_prefix_across_chunks(self):
        from specaudit.fast_engine import GraphModel
        d = GraphModel(self.model, max_len=512, widths=(1, 32),
                       buckets=(128,), reduce="confidence")
        d.prefill(self.ids)
        d.step(0, [7] * 32)
        for n in (65, 32, 15, 129):
            ids = self.ids.repeat(1, 12)[:, :n]
            d.prefill(ids)
            expected = d.step(n, [5]).tolist()
            d.step(0, [13] * 32)
            d.prefill_draft(ids, ids[0].tolist())
            actual = d.step(n, [5]).tolist()
            self.assertEqual(actual[0], expected[0])
            self.assertAlmostEqual(actual[1], expected[1], delta=0.02)

    def test_confidence_only_graph_matches_target_and_refuses_margin(self):
        from specaudit.controller import ConfidenceStop
        from specaudit.fast_engine import GraphModel, fast_generate
        d = GraphModel(self.model, max_len=512, widths=(1, 2, 4),
                       buckets=(512,), reduce="confidence")
        result = fast_generate(d, self.target, self.ids, ConfidenceStop(.8, 4),
                               48, self.eos, copy_k=6)
        self.assertEqual(result.tokens, self.ref)
        with self.assertRaises(ValueError):
            fast_generate(d, self.target, self.ids, ConfidenceStop(.8, 4, signal="margin"),
                          48, self.eos)

    def test_eager_target_and_graphed_draft_rollback(self):
        from specaudit.controller import FixedK
        from specaudit.fast_engine import EagerTarget, fast_autoregressive, fast_generate
        target = EagerTarget(self.model, 4)
        ids = self.ids.cuda()
        plain = fast_autoregressive(target, ids, 24, self.eos)
        result = fast_generate(CorruptDraft(self.draft), target, ids, FixedK(4), 24, self.eos)
        self.assertEqual(result.tokens, plain.tokens)
        self.assertTrue(any(s.accepted < s.k for s in result.steps))

    def test_adaptive_with_rejections_matches_the_target_alone(self):
        from specaudit.controller import ConfidenceStop
        from specaudit.fast_engine import fast_generate
        res = fast_generate(CorruptDraft(self.draft), self.target, self.ids,
                            ConfidenceStop(tau=0.5, k_max=6), 48, eos_token_id=self.eos)
        self.assertEqual(res.tokens, self.ref)
        self.assertTrue(any(s.accepted < s.k for s in res.steps), "no rejection ran")
        # The first token comes from the target's prefill, not from a step.
        self.assertEqual(1 + sum(s.emitted for s in res.steps), len(res.tokens))
        self.assertEqual(res.target_calls, len(res.steps) + 1)   # + the prefill
        self.assertEqual(res.draft_calls, sum(s.k for s in res.steps))

    def test_prompt_lookup_copies_with_rejections_match_the_target_alone(self):
        from app.demo_core import encode
        from specaudit.controller import ConfidenceStop
        from specaudit.fast_engine import fast_generate
        ids = encode(self.tok, "Repeat this sentence exactly three times: the quick brown "
                               "fox jumps over the lazy dog.")
        ref = reference(self.tok, self.model, ids, 48)
        res = fast_generate(CorruptDraft(self.draft), self.target, ids,
                            ConfidenceStop(tau=0.5, k_max=6), 48, eos_token_id=self.eos,
                            copy_k=6)
        self.assertEqual(res.tokens, ref)
        self.assertTrue(any(s.source == "copy" for s in res.steps), "no copy step ran")
        self.assertTrue(any(s.source == "draft" for s in res.steps), "no draft step ran")

    def test_the_incremental_index_proposes_exactly_what_lookup_does(self):
        # copy_index=True swaps the per-step `lookup(seq)` rescan for one NgramIndex fed
        # the same tokens (concepts_brief.md, stage 6). Tokens AND every step's proposal
        # must be unchanged; SPECAUDIT_CHECK_INDEX=1 also compares the two on every step.
        import os
        from unittest import mock
        from app.demo_core import encode
        from specaudit.controller import ConfidenceStop
        from specaudit.fast_engine import fast_generate
        ids = encode(self.tok, "Repeat this sentence exactly three times: the quick brown "
                               "fox jumps over the lazy dog.")
        from specaudit import _native

        def run(**kw):
            with mock.patch.dict(os.environ, {"SPECAUDIT_CHECK_INDEX": "1"}):
                return fast_generate(CorruptDraft(self.draft), self.target, ids,
                                     ConfidenceStop(tau=0.5, k_max=6), 48,
                                     eos_token_id=self.eos, copy_k=6, **kw)

        base = run(copy_index=False)
        self.assertTrue(any(s.source == "copy" for s in base.steps), "no copy step ran")
        # Each backend explicitly, not whichever one `auto` happens to pick here.
        backends = {"python": (None, "python (test)")}
        try:
            native, why = _native.select_backend({}, _native._import, _native._hash_on_disk)
        except Exception as e:      # noqa: BLE001 - report, do not hide
            native, why = None, str(e)
        if native is not None:
            backends["native"] = (native, why)
        for name, chosen in backends.items():
            with self.subTest(backend=name), mock.patch.object(_native, "_SELECTED", chosen):
                res = run(copy_index=True)
                self.assertEqual(res.tokens, base.tokens, chosen[1])
                self.assertEqual(res.proposals, base.proposals, chosen[1])
        if native is None:
            self.skipTest("Rust index not exercised in the engine: " + why)

    def test_graphs_that_reduce_their_output_decode_the_same(self):
        # The demo's configuration: the target graph returns only its argmax tokens and
        # the draft graph only its four signals.
        from specaudit.controller import ConfidenceStop
        from specaudit.fast_engine import GraphModel, fast_autoregressive, fast_generate
        t = GraphModel(self.model, max_len=512, widths=range(1, 8), buckets=(128, 256),
                       reduce="argmax")
        d = GraphModel(self.model, max_len=512, widths=(1, 2, 4, 8), buckets=(128, 256),
                       reduce="signals")
        self.assertEqual(fast_autoregressive(t, self.ids, 48, self.eos).tokens, self.ref)
        res = fast_generate(d, t, self.ids, ConfidenceStop(0.8, 4), 48, self.eos, copy_k=6)
        self.assertEqual(res.tokens, self.ref)

    def test_fixed_k_with_rejections_matches_the_target_alone(self):
        from specaudit.controller import FixedK
        from specaudit.fast_engine import fast_generate
        res = fast_generate(CorruptDraft(self.draft, every=4), self.target, self.ids,
                            FixedK(6), 48, eos_token_id=self.eos)
        self.assertEqual(res.tokens, self.ref)


if __name__ == "__main__":
    unittest.main()
