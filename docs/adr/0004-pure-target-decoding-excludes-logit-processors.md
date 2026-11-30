# "Pure target decoding" means the raw softmax, with all logit processors disabled

The G1 gate compares speculative output against "pure target decoding" at T=0. We define
that as **the model's raw softmax with every logits post-processor neutralised** —
`repetition_penalty=1.0`, no `no_repeat_ngram_size`, no `min_length`, nothing from the
repo's shipped `generation_config.json`. Baselines, the equivalence audit and every
timing run use the same neutralised config.

## Why

`Qwen2.5-0.5B-Instruct` ships `generation_config.json` with `repetition_penalty: 1.1`, and
`generate()` applies it **even under `do_sample=False`**. Our raw greedy decode diverged
from `generate()` on 2 of 3 prompts purely because of it; with `repetition_penalty=1.0`
they match exactly.

Two reasons this must be excluded rather than matched:

1. **The speculative-decoding guarantee is about `p`, the model's distribution.** A logits
   post-processor is not part of `p`. Comparing a raw-softmax speculative decode against a
   penalised reference tests nothing meaningful.
2. **`repetition_penalty` is history-dependent.** Inside speculation the penalty would have
   to be computed against the *accepted* prefix, which is not known when the draft
   proposes. Applying it consistently across draft proposal and target verification is
   possible but is a research question of its own, and it is out of scope.

## Consequences

- **`plan/11` section 4's guidance is now known to be incomplete.** It says a G1 failure is
  "almost certainly KV rollback". A shipped `generation_config` produces the same symptom
  and is a 30-second check, so **check the generation config before hunting the cache.**
- Model loading must neutralise `generation_config` explicitly and assert it, rather than
  trusting the repo default. Different model repos ship different defaults, so this is a
  per-pair hazard, not a one-off.
- Baselines measure decoding without the penalty. This is a small, stateable deviation from
  "what a user running Qwen out of the box would get", and belongs in threats-to-validity.
