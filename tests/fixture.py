"""Shared model fixture.

Three GPU test classes each loaded Qwen2.5-0.5B in their own setUpClass, so the suite
paid the load four times and ran for 93s. At 12 h/week a slow suite stops being run, and
an unrun test protects nothing. lru_cache makes the load happen once per process.
"""
import functools

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@functools.lru_cache(maxsize=None)
def load_fixture_model(name=MODEL):
    """Return (tokenizer, model) on CUDA, loaded at most once per process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from specaudit.loading import cap_gpu_memory
    cap_gpu_memory()                   # leave the laptop GPU headroom (default 75%)

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    return tok, model.to("cuda").eval()


# The configuration the fixture runs in, so tests can look up the MEASURED noise floor
# (specaudit.equivalence) instead of hard-coding one. Trap #8: a floor measured on one
# configuration and applied to another manufactures false failures.
FAMILY = "qwen2.5"
QUANTISATION = "fp16"
