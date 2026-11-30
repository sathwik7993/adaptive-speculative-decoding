"""The draft-length controller: it may change SPEED, never OUTPUT.

`[OURS]` The controller is the one component of this project that runs inside the hot
loop and makes a decision, so it is also the one that could quietly break the safety
property. plan/03 section 8 states that property: the acceptance rule is never altered,
so a bad controller costs time and nothing else. These tests are what turn that sentence
into something the suite can fail on.

Three things are checked, in increasing cost:

  1. the controller's decisions are exact and its refusals fire (no model);
  2. `propose` really stops where the controller said (a stub model, CPU);
  3. at T = 0 a controlled generation is BYTE-IDENTICAL to pure target decoding
     (the real model, GPU) - the same bar G1 sets.
"""
import math
import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    HAVE_TORCH = True
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:
    HAVE_TORCH = False
    HAVE_CUDA = False

from specaudit.controller import ConfidenceStop, DraftView, FixedK, draft_length


def _view(confidence=0.9, index=0, entropy=0.1, margin=0.5):
    return DraftView(index=index, n_proposed=index + 1, entropy=entropy,
                     confidence=confidence, margin=margin)


class TheViewIsDraftSideByConstruction(unittest.TestCase):
    """`[OURS]` The leakage boundary is the SIDE (CONTEXT.md). Here it is also the TYPE."""

    def test_the_view_carries_no_target_field(self):
        fields = set(DraftView.__dataclass_fields__)
        self.assertEqual(fields, {"index", "n_proposed", "entropy", "confidence", "margin"})
        for name in fields:
            self.assertNotIn("target", name)

    def test_the_view_is_frozen_so_a_controller_cannot_smuggle_state_into_it(self):
        v = _view()
        with self.assertRaises(Exception):
            v.confidence = 0.0


class FixedKIsTheComparator(unittest.TestCase):
    def test_it_draws_exactly_k_every_step(self):
        for k in (1, 2, 4, 8):
            self.assertEqual(draft_length(FixedK(k), [_view(index=i) for i in range(k)]), k)

    def test_it_never_stops_early_however_bad_the_signal_is(self):
        views = [_view(index=i, confidence=0.0, entropy=99.0, margin=0.0) for i in range(4)]
        self.assertEqual(draft_length(FixedK(4), views), 4)


class ConfidenceStopDecidesExactly(unittest.TestCase):
    """Hand-computed lengths. A controller whose stopping index is off by one is a
    controller that silently drafts the wrong number of tokens forever."""

    def test_it_stops_after_the_token_that_failed_not_before_it(self):
        # The failing token has ALREADY been proposed by the time its confidence is known,
        # so a stop at index j yields j+1 tokens, never j.
        views = [_view(index=0, confidence=0.90),
                 _view(index=1, confidence=0.20),   # fails here
                 _view(index=2, confidence=0.95)]
        self.assertEqual(draft_length(ConfidenceStop(tau=0.5, k_max=4), views), 2)

    def test_it_runs_to_k_max_when_every_token_passes(self):
        views = [_view(index=i, confidence=0.99) for i in range(4)]
        self.assertEqual(draft_length(ConfidenceStop(tau=0.5, k_max=4), views), 4)

    def test_k_min_holds_the_floor_even_when_the_first_token_fails(self):
        views = [_view(index=i, confidence=0.01) for i in range(4)]
        self.assertEqual(draft_length(ConfidenceStop(tau=0.5, k_max=4, k_min=1), views), 1)
        self.assertEqual(draft_length(ConfidenceStop(tau=0.5, k_max=4, k_min=3), views), 3)

    def test_entropy_stops_on_the_HIGH_side_because_its_sign_is_opposite(self):
        # `[OURS]` Entropy is negatively correlated with acceptance and confidence is
        # positively correlated. A controller that compares both with `<` is the sign
        # error this project has already made once, in prose.
        views = [_view(index=0, entropy=0.1), _view(index=1, entropy=5.0)]
        stop = ConfidenceStop(tau=1.0, k_max=4, signal="entropy")
        self.assertEqual(draft_length(stop, views), 2)

    def test_margin_behaves_like_confidence(self):
        views = [_view(index=0, margin=0.8), _view(index=1, margin=0.01)]
        self.assertEqual(
            draft_length(ConfidenceStop(tau=0.5, k_max=4, signal="margin"), views), 2)


class Refusals(unittest.TestCase):
    """`[OURS]` Every one of these produces a controller that still RUNS and quietly
    reports the wrong draft length, which is the failure mode worth refusing."""

    def test_k_min_below_one_is_refused(self):
        with self.assertRaisesRegex(ValueError, "k_min"):
            ConfidenceStop(tau=0.5, k_max=4, k_min=0)

    def test_k_max_below_k_min_is_refused(self):
        with self.assertRaisesRegex(ValueError, "k_max"):
            ConfidenceStop(tau=0.5, k_max=2, k_min=3)

    def test_an_unknown_signal_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "p_target_over_draft"):
            ConfidenceStop(tau=0.5, k_max=4, signal="p_target_over_draft")

    def test_a_non_finite_threshold_is_refused(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            ConfidenceStop(tau=float("nan"), k_max=4)

    def test_a_controller_returning_a_non_bool_is_refused(self):
        class Sneaky:
            k_max = 4
            def should_continue(self, view):
                return "yes"
        with self.assertRaisesRegex(TypeError, "bool"):
            draft_length(Sneaky(), [_view()])

    def test_fixed_k_below_one_is_refused(self):
        with self.assertRaisesRegex(ValueError, "k"):
            FixedK(0)


class _StubModel:
    """Emits a chosen top-1 probability per position, so the stop index is exact.

    `[OURS]` A real model would make the test's expected length a function of the
    model, which is the thing under test's dependency, not its specification.
    """

    def __init__(self, confidences, vocab=8):
        self.confidences = list(confidences)
        self.vocab = vocab
        self.calls = 0

    def __call__(self, input_ids=None, past_key_values=None, use_cache=True):
        p = self.confidences[min(self.calls, len(self.confidences) - 1)]
        self.calls += 1
        row = np.full(self.vocab, (1.0 - p) / (self.vocab - 1))
        row[0] = p
        # softmax(log q) == q, so the logits below reproduce `row` exactly.
        logits = torch.tensor(np.log(row), dtype=torch.float32).reshape(1, 1, self.vocab)
        return SimpleNamespace(logits=logits, past_key_values=None)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ProposeStopsWhereTheControllerSaid(unittest.TestCase):

    def _propose(self, confidences, controller):
        from specaudit.draft import propose
        model = _StubModel(confidences)
        ids = torch.tensor([[1, 2, 3]])
        out = propose(model, ids, k=4, controller=controller)
        return out, model

    def test_it_stops_early_and_every_returned_array_is_the_SHORTER_length(self):
        out, model = self._propose([0.9, 0.9, 0.1, 0.9], ConfidenceStop(tau=0.5, k_max=4))
        self.assertEqual(len(out.tokens), 3)
        for arr in (out.entropy, out.confidence, out.margin, out.probs,
                    out.sampling_probs):
            self.assertEqual(len(arr), 3, "a ragged proposal corrupts the trace record")
        self.assertEqual(model.calls, 3, "a stopped draft must not run extra forwards")

    def test_no_controller_is_exactly_the_old_behaviour(self):
        out, model = self._propose([0.1] * 4, None)
        self.assertEqual(len(out.tokens), 4)
        self.assertEqual(model.calls, 4)

    def test_fixed_k_matches_no_controller_token_for_token(self):
        a, _ = self._propose([0.3, 0.9, 0.1, 0.7], None)
        b, _ = self._propose([0.3, 0.9, 0.1, 0.7], FixedK(4))
        self.assertEqual(list(a.tokens), list(b.tokens))
        np.testing.assert_array_equal(a.confidence, b.confidence)

    def test_the_controller_sees_the_signals_of_the_token_just_proposed(self):
        seen = []

        class Recorder:
            k_max = 4
            def should_continue(self, view):
                seen.append((view.index, round(view.confidence, 6)))
                return True

        self._propose([0.9, 0.8, 0.7, 0.6], Recorder())
        self.assertEqual([i for i, _ in seen], [0, 1, 2, 3])
        self.assertEqual([c for _, c in seen], [0.9, 0.8, 0.7, 0.6])


@unittest.skipUnless(HAVE_CUDA, "needs torch + CUDA")
class AControlledGenerationIsStillPureTargetDecoding(unittest.TestCase):
    """The safety property, on the real model: changing k changes SPEED, not OUTPUT.

    `[OURS]` At T = 0 there is no randomness anywhere in the loop, so the emitted tokens
    are a function of the target alone and must not move when the draft length moves.
    This is G1 restated for a variable k, and it is the claim the demo makes to a viva.
    """

    @classmethod
    def setUpClass(cls):
        from tests.fixture import load_fixture_model
        cls.tok, cls.model = load_fixture_model()

    # `[OURS]` Reused, not re-written. A second definition of "pure target decoding" is
    # exactly how ADR-0004's `repetition_penalty=1.0` gets dropped - which is what the
    # first version of this file did, and it failed even with NO controller attached.
    _reference = None

    def _greedy(self, ids, n):
        from tests.test_engine import TestAdversarialDraftCannotChangeOutput as Ref
        return Ref.greedy_reference(self, ids, n)[:n]

    def _run(self, controller, prompt, n=16):
        from functools import partial

        from specaudit.draft import propose as real_propose
        from specaudit.engine import generate
        ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
        result = generate(partial(real_propose, self.model, controller=controller),
                          self.model, ids, max_new_tokens=n, k=6,
                          rng=np.random.default_rng(0),
                          eos_token_id=self.tok.eos_token_id)
        return ids, result

    def test_every_controller_emits_the_same_tokens_as_the_target_alone(self):
        controllers = [None, FixedK(6),
                       ConfidenceStop(tau=0.3, k_max=6),
                       ConfidenceStop(tau=0.95, k_max=6),      # stops almost always
                       ConfidenceStop(tau=0.0, k_max=6)]       # never stops
        for prompt in ("The capital of France is", "def fibonacci(n):"):
            baseline = None
            for c in controllers:
                with self.subTest(prompt=prompt, controller=type(c).__name__,
                                  tau=getattr(c, "tau", None)):
                    ids, result = self._run(c, prompt)
                    tokens = list(result.tokens)
                    self.assertEqual(tokens, self._greedy(ids, len(tokens)))
                    if baseline is None:
                        baseline = tokens
                    else:
                        self.assertEqual(tokens, baseline)

    def test_a_tight_threshold_really_does_shorten_the_drafts(self):
        _, loose = self._run(ConfidenceStop(tau=0.0, k_max=6), "The capital of France is")
        _, tight = self._run(ConfidenceStop(tau=0.95, k_max=6), "The capital of France is")
        loose_k = [len(s.accept_vector) for s in loose.steps]
        tight_k = [len(s.accept_vector) for s in tight.steps]
        self.assertTrue(all(x == 6 for x in loose_k), loose_k)
        self.assertLess(sum(tight_k) / len(tight_k), sum(loose_k) / len(loose_k),
                        "the controller changed nothing, so nothing is being tested")


if __name__ == "__main__":
    unittest.main()
