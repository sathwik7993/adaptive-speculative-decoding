"""The collector's flags must CHANGE the run, not just label it.

`[FACT]` `--temperature` was wired into the provenance dict and never into `generate()`.
A corpus collected with `--temperature 0.7` would have been stamped T = 0.7 and contained
T = 0 data: it loads, passes every constraint, analyses cleanly, and the design's
temperature factor would have compared greedy against greedy.

`[OURS]` This is the quietest failure available to a measurement project - a flag that
labels the data without changing it. Nothing downstream can detect it, because the label
is the only evidence of what was run. The control has to sit at the collector.
"""
import sys
import types
import unittest

import numpy as np
import torch

sys.path.insert(0, ".")

import specaudit.engine
from scripts.collect_traces import collect_prompt


class FakeTokenizer:
    def __call__(self, text, return_tensors=None):
        return types.SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))


def fake_pair():
    target = types.SimpleNamespace(
        parameters=lambda: iter([torch.zeros(1)]),
        generation_config=types.SimpleNamespace(eos_token_id=None))
    return types.SimpleNamespace(tokenizer=FakeTokenizer(), draft=object(), target=target)


def outcome(k=2, n_accepted=1):
    accept = np.array([1] * n_accepted + [0] * (k - n_accepted))
    return specaudit.engine.StepOutcome(
        tokens=np.arange(n_accepted + 1), n_accepted=n_accepted, accept_vector=accept,
        entropy=np.zeros(k), confidence=np.zeros(k), margin=np.zeros(k),
        proposed_tokens=np.zeros(k, dtype=np.int64),
        target_entropy=np.zeros(k), target_confidence=np.zeros(k),
        target_margin=np.zeros(k), target_probs_at_proposed=np.zeros(k),
        draft_probs_at_proposed=np.zeros(k), p_target_over_draft=np.zeros(k),
        p_target_over_draft_sampling=np.zeros(k))


PROV = dict(run_id="t", model_pair="a->b", target_quant="int8", draft_quant="fp16",
            structure="chain", tier="L", seed=0)
PROMPT = {"workload": "gsm8k", "index": 7, "text": "hi"}


class TestTheTemperatureFlagReachesTheEngine(unittest.TestCase):

    def setUp(self):
        self.seen = {}
        self.real = specaudit.engine.generate

        def spy(*a, **kw):
            self.seen.update(kw)
            return types.SimpleNamespace(tokens=np.array([1, 2]), steps=[outcome()])

        specaudit.engine.generate = spy
        self.addCleanup(lambda: setattr(specaudit.engine, "generate", self.real))

    def test_the_temperature_written_to_the_record_is_the_one_generate_ran(self):
        for temperature in (0.0, 0.7, 1.0):
            with self.subTest(temperature=temperature):
                rows, _ = collect_prompt(fake_pair(), PROMPT, k=2, max_new_tokens=4,
                                         rng=np.random.default_rng(0),
                                         temperature=temperature,
                                         provenance=dict(PROV, temperature=temperature))
                self.assertEqual(self.seen.get("temperature"), temperature,
                                 "the flag labelled the corpus without changing the run")
                self.assertEqual(rows[0]["temperature"], temperature)

    def test_tracing_is_requested_or_the_corpus_cannot_be_written(self):
        collect_prompt(fake_pair(), PROMPT, k=2, max_new_tokens=4,
                       rng=np.random.default_rng(0), temperature=0.7,
                       provenance=dict(PROV, temperature=0.7))
        self.assertIs(self.seen.get("trace"), True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
