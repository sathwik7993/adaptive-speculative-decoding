"""Loading a draft/target pair, with the two assertions the plan requires at load time.

FR-15: tokenizer identity is VERIFIED, not assumed. Speculation compares token ids
between two models; if their vocabularies differ, acceptance statistics are silently
meaningless rather than loudly wrong.

ADR-0004: `generation_config` is neutralised explicitly. Model repos ship logit
post-processors - Qwen2.5 ships repetition_penalty=1.1, Llama-3.2 ships its own sampling
defaults - and `generate()` applies them even under do_sample=False. Pure target decoding
means the raw softmax, so every processor is disabled here rather than at each call site.
"""
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

NEUTRAL = {
    "do_sample": False,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "min_length": 0,
    "min_new_tokens": None,
    "length_penalty": 1.0,
}


@dataclass
class ModelPair:
    tokenizer: Any
    draft: Any
    target: Any
    draft_name: str
    target_name: str
    quantisation: str


def nf4_config():
    """NF4 via bitsandbytes. plan/04 section 3 sizes Tier L against exactly this."""
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16,
                              bnb_4bit_use_double_quant=True)


def _neutralise(model):
    """Strip every logit post-processor, then assert it took (ADR-0004)."""
    for field, value in NEUTRAL.items():
        if hasattr(model.generation_config, field):
            setattr(model.generation_config, field, value)
    penalty = getattr(model.generation_config, "repetition_penalty", 1.0)
    if penalty not in (1.0, None):
        raise RuntimeError("generation_config not neutralised: repetition_penalty=%s"
                           % penalty)
    return model


def _assert_same_tokenizer(draft_name, target_name):
    """FR-15. Compares full vocabularies, not just sizes: same size, different mapping is
    the failure mode that would corrupt acceptance silently."""
    a = AutoTokenizer.from_pretrained(draft_name)
    b = AutoTokenizer.from_pretrained(target_name)
    va, vb = a.get_vocab(), b.get_vocab()
    if va != vb:
        only_a = set(va) - set(vb)
        raise RuntimeError(
            "tokenizer mismatch between %s and %s: |draft|=%d |target|=%d, %d tokens "
            "only in draft" % (draft_name, target_name, len(va), len(vb), len(only_a)))
    return a


def int8_config():
    """INT8 via bitsandbytes. plan/04 section 3: Qwen2.5-7B MUST be INT8 on a T4 - fp16 is
    15.2 GB and leaves no room for the draft or the KV cache."""
    return BitsAndBytesConfig(load_in_8bit=True)


def _assert_placed(model, name, device):
    """Every parameter on ONE named device, or fail loudly.

    `[OURS]` This exists because the alternative happened. On a 2xT4 Kaggle session the
    headline pair was loaded without an explicit placement, did not fit on one card, and
    was silently sharded across both - so every target forward crossed PCIe and the
    measured cost ratio was of a configuration nobody chose. It did not error; it produced
    a plausible number. Same failure class as FR-15 and ADR-0004: a library default that
    changes the measurement without changing the code.
    """
    devices = {p.device for p in model.parameters()}
    if len(devices) != 1 or next(iter(devices)) != torch.device(device):
        raise RuntimeError(
            "%s is not wholly on %s: parameters are spread across %s. Timings taken on a "
            "sharded model include PCIe transfers and are not comparable with anything."
            % (name, device, sorted(str(d) for d in devices)))


# What each quantisation actually leaves behind in the parameter dtypes. `[OURS]` The flag
# `model.is_loaded_in_8bit` reports what was ASKED FOR and is set from the config; these are
# evidence of what ARRIVED. Only the second kind is worth asserting on.
_QUANT_EVIDENCE = {
    "int8": (torch.int8,),
    "nf4": (torch.uint8,),
}


def _assert_quantised(model, name, quantisation, role):
    """A target requested in 8-bit that arrives in fp16 must say so HERE.

    `[OURS]` This exists because the alternative happened, and cost a night. On Kaggle,
    `bitsandbytes` 0.50.2 printed one line to stderr -

        Skipping import of cpp extensions due to incompatible torch version.
        Please upgrade to torch >= 2.11.0 (found 2.10.0+cu128).

    - and then loaded Qwen2.5-7B in **fp16 anyway**. The quantisation did not apply and
    nothing raised. The run died 44 s later at `Loading weights: 329/339`, 130 MiB short of
    finishing, as a `torch.OutOfMemoryError` four levels inside `core_model_loading.py` that
    named neither bitsandbytes nor int8. `[FACT]` 14.40 GiB resident is fp16 for that model;
    int8 is about half.

    The lesson is the one traps #24 and #26 keep teaching from different angles: **a
    predicate that answers "is the backend installed" does not answer "did it do anything".**
    So this checks the parameters, not a flag.
    """
    if role != "target" or quantisation not in _QUANT_EVIDENCE:
        return
    params = list(model.parameters())
    count = sum(p.numel() for p in params)
    footprint = sum(p.numel() * p.element_size() for p in params)
    if not any(p.dtype in _QUANT_EVIDENCE[quantisation] for p in params):
        raise RuntimeError(
            "%s was requested as %s but no parameter has dtype %s - the quantisation did "
            "NOT apply. It is resident at %.2f bytes/parameter (%.2f GB over %.2fB "
            "parameters), which is the unquantised footprint. The usual cause is a "
            "%s backend whose compiled kernels failed to load against this torch build; "
            "check stderr above for a line about skipped cpp extensions. Continuing would "
            "either exhaust the device mid-load or measure a model nobody asked for."
            % (name, quantisation,
               "/".join(str(d) for d in _QUANT_EVIDENCE[quantisation]),
               footprint / max(count, 1), footprint / 1e9, count / 1e9,
               "bitsandbytes"))


def _assert_gptq(model, name, quantisation, role):
    """GPTQ packs into int32, so dtype evidence is less legible; trust the config instead."""
    if role != "target" or quantisation != "gptq":
        return
    config = getattr(model.config, "quantization_config", None)
    method = getattr(config, "quant_method", None) if config is not None else None
    if config is None:
        raise RuntimeError(
            "%s was requested as gptq but carries no quantization_config - it loaded "
            "unquantised. See the note in _assert_quantised." % name)
    if method is not None and "gptq" not in str(method).lower():
        raise RuntimeError(
            "%s was requested as gptq but reports quant_method=%r." % (name, method))
    # Footprint is the same evidence _assert_quantised uses, in the one form GPTQ makes
    # legible: packed int32 still lands well under 2 bytes per parameter.
    params = list(model.parameters())
    count = sum(p.numel() for p in params)
    footprint = sum(p.numel() * p.element_size() for p in params)
    if count and footprint / count > 1.9:
        raise RuntimeError(
            "%s carries a gptq config but is resident at %.2f bytes/parameter (%.2f GB) - "
            "that is an unquantised footprint, so the packing did not take effect."
            % (name, footprint / count, footprint / 1e9))


def _load_kwargs(quantisation, role, device):
    """Loading kwargs for one ROLE of the pair, because a pair need not be uniform.

    plan/04 section 3's Acceptance Dynamics row is a MIXED configuration - TinyLlama fp16
    draft against a Llama-2-7B-Chat-GPTQ 4-bit target - so draft and target cannot share
    one kwargs dict. Compression is confound #6; substituting fp16 for the target's GPTQ
    to keep the pair uniform would silently change the thing that cell exists to control.
    """
    index = torch.device(device).index or 0
    if quantisation == "nf4":
        return {"quantization_config": nf4_config(), "device_map": {"": index}}
    if quantisation == "int8":
        # plan/04 section 3: the headline TARGET is INT8 so it fits a T4 beside the draft.
        # The draft stays fp16 - quantising a 0.5B model saves nothing that matters and
        # would add a second compression level to a pair that is not studying compression.
        if role == "target":
            return {"quantization_config": int8_config(), "device_map": {"": index}}
        return {"dtype": torch.float16}
    if quantisation == "gptq":
        # The GPTQ repo ships its own quantization_config; passing one here would override
        # the packing the weights were actually saved with.
        if role == "target":
            return {"device_map": {"": index}}
        return {"dtype": torch.float16}
    if quantisation == "int4":
        # specaudit.int4: loaded dense in bf16 (tinygemm's activation dtype), then packed.
        # BOTH roles are packed - on the laptop the draft's fp16 weights made a draft step
        # cost 0.55 of a target step, which no draft-length policy can overcome.
        return {"dtype": torch.bfloat16}
    return {"dtype": torch.float16}


def cap_gpu_memory(device="cuda:0", fraction=None):
    """Let this process use at most `fraction` of the card (default 0.75, env override).

    `[OURS]` Asked for by the user on 22 Oct 2026: on the 4 GB laptop card, a run that
    takes every byte leaves Windows and the display nothing and can hang the machine.
    With a cap, PyTorch raises a clean OutOfMemoryError instead. The laptop pair peaks
    at 2.3 GB, so 0.75 (3 GB) leaves both headroom for it and ~1 GB for everything else.
    Set SPECAUDIT_GPU_FRACTION to change it (e.g. 0.95 on a Kaggle T4, nothing else there).
    """
    import os
    if not torch.cuda.is_available():
        return None
    if fraction is None:
        fraction = float(os.environ.get("SPECAUDIT_GPU_FRACTION", "0.75"))
    index = torch.device(device).index or 0
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    return fraction


def load_pair(draft_name, target_name, quantisation="nf4", device="cuda",
              draft_device=None, target_device=None):
    """Load a vocabulary-matched draft/target pair, ready for speculation.

    `draft_device` / `target_device` place the two models independently. They default to
    `device` - ONE card, which is what measuring a cost ratio requires, since two dies have
    independent clocks and a ratio across them compares two different pieces of silicon.
    Splitting is therefore an explicit request, never a fallback: see
    `scripts/measure_c.py --split-devices`, where it is a labelled experimental condition.
    """
    tokenizer = _assert_same_tokenizer(draft_name, target_name)
    if torch.device(device).index is None and device.startswith("cuda"):
        device = "cuda:0"
    places = {"draft": draft_device or device, "target": target_device or device}
    for where in set(places.values()):
        if str(where).startswith("cuda"):
            cap_gpu_memory(where)

    models = []
    for role, name in (("draft", draft_name), ("target", target_name)):
        where = places[role]
        kwargs = _load_kwargs(quantisation, role, where)
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        # device_map has already placed the model; .to() on top of it is at best a no-op
        # and at worst moves a quantised model off its own device map.
        if quantisation == "int4":
            # Packed from the CPU copy straight onto the device: never dense on the GPU.
            from specaudit.int4 import Int4Linear, quantize_int4
            model = quantize_int4(model.eval(), device=where)
            if not any(isinstance(m, Int4Linear) for m in model.modules()):
                raise RuntimeError("%s was requested as int4 but no layer was packed" % name)
        elif "device_map" not in kwargs:
            model = model.to(where)
        model = _neutralise(model.eval())
        _assert_placed(model, name, where)
        _assert_quantised(model, name, quantisation, role)
        _assert_gptq(model, name, quantisation, role)
        models.append(model)

    return ModelPair(tokenizer=tokenizer, draft=models[0], target=models[1],
                     draft_name=draft_name, target_name=target_name,
                     quantisation=quantisation)
