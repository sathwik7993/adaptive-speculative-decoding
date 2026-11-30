# Trap #6 audit: is `_crop` correct under transformers 5.0.0?

**Question.** Tier L (local) runs `transformers 5.16.1` and G1 has passed there. Tier C
(Kaggle) runs `transformers 5.0.0`, and G1 has never been run on it. HANDOFF.md's trap #6
says `Cache.crop` "inverted its meaning between 5.x releases." Does `specaudit/engine.py`'s
rollback still do the right thing on 5.0.0?

**Verdict: CORRECT ON BOTH** (for the specific call pattern the engine uses), with one
caveat on what "both" was actually checked against — see Scope below.

## What the engine calls

`specaudit/engine.py:101-114`, the single rollback helper, used for both the draft and
target caches (`engine.py:147-148`):

```python
def _crop(cache, length):
    if cache is None:
        return cache
    current = cache.get_seq_length()
    if current > length:
        cache.crop(-(current - length))
    return cache
```

`[FACT]` This calls `.crop()` with exactly one argument, and that argument is **always
strictly negative** — the branch only executes when `current > length`, so
`current - length >= 1` and its negation is `<= -1`. `_crop` never passes 0 and never
passes a positive number. `cache` here is whatever `model(..., use_cache=True)` returns
as `past_key_values` (`engine.py:131,148` for the target, `specaudit/draft.py:57-58` for
the draft) — a `transformers.DynamicCache`, composed per-layer of `DynamicLayer` objects,
for the model families this repo uses (Qwen2.5, Llama-3.2 — confirmed no sliding-window
layer class involved for these families; sliding-window caches are out of scope here).

## The two source versions, quoted

Installed locally (verified via `python -c "import transformers,pathlib;print(pathlib.Path(transformers.__file__).parent)"` → `transformers 5.16.1`):

`cache_utils.py:164-188`, `DynamicLayer.crop`:

```python
@deprecate_kwarg("max_length", new_name="tokens_to_remove", version="5.18")
def crop(self, tokens_to_remove: int) -> None:
    """
    Remove `tokens_to_remove` tokens from the current cache layer.
    """
    # Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
    if tokens_to_remove > 0:
        logger.warning_once(
            "Calling `crop` with a positive value is deprecated and will be removed in version 5.18. Please use a negative "
            "integer to remove that number of tokens from the cache instead."
        )
        current_length = self.get_seq_length()
        if tokens_to_remove >= current_length:
            return
        else:
            tokens_to_remove = self.get_seq_length() - tokens_to_remove

    if tokens_to_remove == 0:
        return

    self.keys = self.keys[..., : -abs(tokens_to_remove), :]
    self.values = self.values[..., : -abs(tokens_to_remove), :]
```

`cache_utils.py:1609-1617`, `Cache.crop` (the dispatcher `DynamicCache.crop` inherits,
fans the same value out to every layer):

```python
def crop(self, tokens_to_remove: int) -> None:
    for layer_idx in range(len(self.layers)):
        self.layers[layer_idx].crop(tokens_to_remove)
```

Fetched via `pip download transformers==5.0.0 --no-deps` (wheel unzipped to a scratch
dir, never installed into the active environment) — `cache_utils.py:140-152`,
`DynamicLayer.crop`:

```python
def crop(self, max_length: int) -> None:
    """
    Crop the past key values up to a new `max_length` in terms of tokens. `max_length` can also be negative
    to remove `max_length` tokens.
    """
    if max_length < 0:
        max_length = self.get_seq_length() - abs(max_length)

    if self.get_seq_length() <= max_length:
        return

    self.keys = self.keys[..., :max_length, :]
    self.values = self.values[..., :max_length, :]
```

`cache_utils.py:841-844`, `Cache.crop` in 5.0.0:

```python
def crop(self, max_length: int):
    """Crop the cache to the given length"""
    for layer_idx in range(len(self.layers)):
        self.layers[layer_idx].crop(max_length)
```

`get_seq_length()` (no layer_idx / default `layer_idx=0`, `Cache.get_seq_length`) is also
identical in both versions — `layers[0].get_seq_length()`, or 0 if no layers exist yet
(5.16.1: `cache_utils.py` around the `DynamicCache`-level accessor; 5.0.0:
`cache_utils.py:805-808`). This matters because `_crop` calls `cache.get_seq_length()`
before deciding whether to crop at all, and both versions agree on what that returns.

## Comparison

| | 5.0.0 | 5.16.1 |
|---|---|---|
| Positional arg name | `max_length` | `tokens_to_remove` (with `@deprecate_kwarg` back-compat for the old kwarg name `max_length`) |
| Negative argument | `max_length = seq_len - abs(max_length)`, then slice to `[:max_length]` → removes `abs(max_length)` tokens from the end | falls straight to `self.keys[..., :-abs(tokens_to_remove), :]` → removes `abs(tokens_to_remove)` tokens from the end |
| Positive argument | treated as an absolute target length, no warning | same absolute-length legacy path, but now emits a deprecation warning and is scheduled for removal in 5.18 |
| Zero | `seq_len <= 0` false in general → falls through to `[..., :0, :]`, i.e. **crops everything** | explicit early return, no-op |

`[FACT]` **The two versions are not inverted with respect to each other.** Both treat a
negative argument as "remove that many tokens from the end" and a positive argument as
"crop to this absolute length." What changes at the 5.18 boundary that HANDOFF.md/plan/12
are tracking is that the positive/absolute-length mode is deprecated in 5.16.1 (warns,
scheduled for removal) and was apparently unremarkable/undeprecated in 5.0.0 — i.e. the
change is **narrowing to one supported mode**, not a **sign flip of what one mode means**.
`_crop` already always uses the negative mode, so it sits on the stable side of that
change in both versions.

`[FACT]` The one behavioral difference found — a bare `crop(0)` is a no-op in 5.16.1 but
wipes the whole cache in 5.0.0 — cannot bite here: `_crop`'s guard (`if current > length`)
means the difference `current - length` is always `>= 1` before negation, so the argument
passed is always `<= -1`, never `0`.

## Empirical check

Copied both `crop` bodies verbatim (above) into a standalone script (no transformers
import, no install — pure tensor slicing) and ran `_crop`'s actual expression
(`cache.crop(-(current - length))`, `current=10, length=7`) through each:

```
arg passed: -3
5.0.0  result length: 7 kept tokens: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
5.16.1 result length: 7 kept tokens: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
IDENTICAL: True
```

`[FACT]` For the exact argument shape `_crop` produces, the two versions' `crop` bodies
are extensionally identical.

## Scope — what this does NOT cover

`[OURS]` This audit checked `crop` and `get_seq_length`, the only two `Cache` methods
`_crop`/`engine.py` calls. It did not check:
- `batch_select_indices`, `reorder_cache`, `batch_repeat_interleave` — unused by this
  engine.
- Sliding-window cache layers (`DynamicSlidingWindowLayer`) — not exercised by the
  Qwen2.5 / Llama-3.2 model families this repo runs, per `plan/00-INDEX.md` and
  `plan/12-revised-plan-january.md`; if a future model pair uses sliding-window
  attention, `DynamicSlidingWindowLayer.crop` in 5.0.0 raises `ValueError` once
  `get_seq_length() >= sliding_window`, which is new/different from `DynamicLayer` — a
  separate risk, not this one.
- Any transformers version between 5.0.0 and 5.16.1. HANDOFF.md's trap #6 note doesn't
  cite a specific version for when the sign/semantics allegedly inverted; nothing found in
  either endpoint's source supports an inversion having happened at all — only a
  deprecation-and-removal-by-5.18 of the positive/absolute-length mode, which `_crop`
  never uses.
- Whether `model(...).past_key_values` is actually a `DynamicCache` (vs. some other
  `Cache` subclass) in 5.0.0 for these specific model classes — inferred from `AutoModel`
  defaulting to `DynamicCache` when no cache is passed, not exhaustively traced through
  each model's `forward`.

## If this needs to be settled harder than reading + a tensor-slicing simulation

The smallest concrete test: run `tests/test_engine.py`'s G1 test (and/or
`tests/test_sampling.py`'s miniature G1) inside an environment with transformers 5.0.0
actually installed (e.g. Kaggle itself, or a disposable local venv/container — not the
active project environment). That runs the real `AutoModelForCausalLM` → real
`DynamicCache` → real `_crop` path end to end and would catch anything this source-level
diff missed (e.g. a model-specific cache class, or a code path this audit didn't
enumerate). Given the source-level and simulated-tensor evidence above, that run is
expected to pass — this audit did not find a mechanism by which it would fail — but it
has not been executed, and is the only way to convert "no inversion found by reading" into
"observed to work."

---

> **Follow-up, added 28 Aug (same day).** G1 was subsequently found to **fail at 48 tokens** on the
> Qwen2.5-0.5B self-pair, on `transformers` **5.16.1** — see
> [`g1-token-horizon-2026-08-28.md`](g1-token-horizon-2026-08-28.md). `[OURS]` **That failure is not
> evidence against this audit's verdict and must not be read as such.** Acceptance in the failing
> run is 100%, so `_crop` is never called with a truncating argument and the `crop` convention is
> not exercised at all. The two findings are independent. This audit's recommendation — run G1 on a
> real 5.0.0 environment — still stands, and the Kaggle session's new step 0.5 does exactly that,
> capped at 32 tokens so it completes rather than tripping the unrelated horizon failure.
