"""Target-side tracing: the factor plan/06 section 7 calls free, made actually free.

`[OURS]` plan/06 section 7's whole economy is that ENTROPY SIDE (draft vs target) and
AGGREGATION cost nothing, because "every trace logs BOTH draft and target entropy at
per-token granularity" and the factor is then computed offline. The engine computed the
target's argmax and threw the distribution away, and the corpus schema had no column to
put it in - so that factor would have cost a full re-run of every cell, discovered after
the corpus was collected. plan/12 section 3 names collecting the corpus once, wrong, as
the top risk in the project.

Two properties are pinned here:

1. **The oracle and the cached engine agree on every traced signal.** Tracing must not
   become a second place where the two implementations can drift.
2. **Tracing is OFF unless asked for.** A6 measures instrumentation distortion against
   timings; if tracing were always on there would be no "off" to compare against.
"""
import unittest

import numpy as np

try:
    import torch
    HAVE_TORCH = torch.cuda.is_available()
except ImportError:
    HAVE_TORCH = False

from specaudit.draft import token_signals


@unittest.skipUnless(HAVE_TORCH, "needs torch + CUDA")
class TestTracedStepMatchesTheOracle(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import functools
        from tests.fixture import load_fixture_model
        from specaudit.draft import propose
        cls.tok, cls.model = load_fixture_model()
        cls.propose = staticmethod(functools.partial(propose, cls.model))

    def steps(self, step_fn, prompt, n_steps, k, trace, stateful):
        from specaudit.engine import EngineState
        ids = self.tok(prompt, return_tensors="pt").input_ids.to("cuda")
        rng = np.random.default_rng(11)
        state, out = None, []
        for _ in range(n_steps):
            o = step_fn(self.propose, self.model, ids, k=k, rng=rng, trace=trace,
                        state=state)
            out.append(o)
            ids = torch.cat(
                [ids, torch.as_tensor(o.tokens, device=ids.device).unsqueeze(0)], dim=1)
            state = o.state if stateful else None
        return out

    def test_trace_is_off_unless_asked_for(self):
        from specaudit.engine import speculate_step
        o = self.steps(speculate_step, "The capital of France is", 1, 4,
                       trace=False, stateful=True)[0]
        for field in ("target_entropy", "target_confidence", "target_margin",
                      "p_target_over_draft"):
            self.assertIsNone(getattr(o, field),
                              "%s must be None when tracing is off (A6 needs an 'off')" % field)

    def test_cached_and_uncached_agree_on_every_traced_signal(self):
        from specaudit.engine import speculate_step, speculate_step_uncached
        prompt = "Q: What is 17 times 24? A: Let's think step by step."
        from specaudit.equivalence import signal_drift_for
        from tests.fixture import FAMILY, QUANTISATION
        tol = signal_drift_for(QUANTISATION, FAMILY)
        cached = self.steps(speculate_step, prompt, 4, 4, trace=True, stateful=True)
        oracle = self.steps(speculate_step_uncached, prompt, 4, 4, trace=True,
                            stateful=False)
        for i, (a, b) in enumerate(zip(cached, oracle)):
            with self.subTest(step=i):
                np.testing.assert_array_equal(a.tokens, b.tokens)
                for field in ("target_entropy", "target_confidence", "target_margin",
                              "p_target_over_draft", "margin"):
                    # ABSOLUTE, and measured rather than chosen. A relative tolerance
                    # fails on `margin` at near-ties, where top-1 minus top-2 is a
                    # difference of two nearly equal fp16 numbers: 101% relative drift
                    # on 2.3% of positions, at a median margin of 0.011 against 0.600
                    # overall. The absolute drift there is ordinary.
                    np.testing.assert_allclose(
                        getattr(a, field), getattr(b, field), rtol=0, atol=tol,
                        err_msg="cached and oracle disagree on %s at step %d" % (field, i))

    def test_target_entropy_matches_an_independent_forward_pass(self):
        """The oracle here is a plain full-sequence forward, not our own verification."""
        from specaudit.engine import speculate_step
        ids = self.tok("The capital of France is", return_tensors="pt").input_ids.to("cuda")
        k = 4
        rng = np.random.default_rng(3)
        o = speculate_step(self.propose, self.model, ids, k=k, rng=rng, trace=True)

        # Rebuild the exact window the target verified and recompute it from scratch.
        proposed = o.proposed_tokens
        window = torch.cat(
            [ids, torch.as_tensor(proposed, device=ids.device).unsqueeze(0)], dim=1)
        with torch.no_grad():
            logits = self.model(input_ids=window, use_cache=False).logits[0]
        prefix = ids.shape[1]
        rows = logits[prefix - 1:prefix - 1 + k].float()
        probs = torch.softmax(rows, dim=-1).cpu().numpy()
        expected = token_signals(probs)

        np.testing.assert_allclose(o.target_entropy, expected.entropy, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(o.target_confidence, expected.confidence,
                                   rtol=1e-3, atol=1e-4)

    def test_acceptance_at_temperature_zero_is_exactly_target_argmax_agreement(self):
        """`[OURS]` The honest limit on A5, and on the leakage rule.

        Acceptance is not *correlated* with the target's opinion of the proposed token at
        greedy - it IS that opinion: accepted exactly when the proposal is the target's
        argmax. `p_target/p_draft` itself is NOT the label (Spearman +0.64 on the pilot),
        but `p_target_over_draft * draft_confidence == target_confidence` recovers it on
        99.13% of positions, so the leakage boundary has to sit at the SIDE rather than at
        a named column - see `corpus.controller_features` and `tests/test_leakage.py`.
        """
        from specaudit.engine import speculate_step
        ids = self.tok("def fibonacci(n):", return_tensors="pt").input_ids.to("cuda")
        k = 6
        o = speculate_step(self.propose, self.model, ids, k=k,
                           rng=np.random.default_rng(5), trace=True)
        is_argmax = o.target_probs_at_proposed >= o.target_confidence - 1e-6
        np.testing.assert_array_equal(
            o.accept_vector.astype(bool), np.logical_and.accumulate(is_argmax),
            "at T=0 the accept vector must be the running AND of argmax agreement")


if __name__ == "__main__":
    unittest.main(verbosity=2)
