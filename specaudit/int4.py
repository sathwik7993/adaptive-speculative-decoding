"""Int4 weight-only quantisation on PyTorch's built-in tinygemm kernel.

`[OURS]` Why not bitsandbytes NF4, which the T4 runs use. On the RTX 3050 laptop, with
launch overhead removed by CUDA graphs (`specaudit.fast_engine`), a bnb NF4 target step
costs 15.0 ms at one token and ~29 ms at five: for more than one row bnb dequantises the
whole weight to fp16 and runs a dense matmul, so every verify pays a full weight
rewrite. `torch.ops.aten._weight_int4pack_mm` (the "tinygemm" kernel, sm80+, no triton
needed) reads the packed 4-bit weight directly and is about 3x faster than bf16 at one
row and nearly flat to four, which is the shape speculative verification needs.

Format. Asymmetric 4-bit, one (scale, zero) per group of `group_size` input columns:
    w = (q - 8) * scale + zero,   q in [0, 15]
which is tinygemm's convention. Activations must be bfloat16.

This changes the target model: an int4 target is a different model from the bf16 or
NF4 one, so its reference output is its OWN greedy decode, never the full model's.
Speculative decoding is lossless relative to whichever target it verifies with.
"""
import torch
from torch import nn


def _pack(q):
    """(N, K) ints in [0, 15] -> tinygemm's packed layout."""
    pairs = ((q[:, ::2] << 4) | q[:, 1::2]).to(torch.uint8)
    k = q.shape[1]
    for inner in (8, 4, 2):
        if k % (inner * 16) == 0:
            return torch.ops.aten._convert_weight_to_int4pack(pairs, inner)
    raise ValueError("in_features %d is not a multiple of 32" % k)


class Int4Linear(nn.Module):
    """A Linear whose weight is stored as packed int4 and multiplied by tinygemm."""

    def __init__(self, packed, scale_zero, q, group_size, in_features, out_features,
                 bias=None):
        super().__init__()
        self.group_size = group_size
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("packed", packed)
        self.register_buffer("scale_zero", scale_zero)      # (K/G, N, 2) bf16
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self._q = q        # kept only for `dequantised()`, dropped by `quantize_int4`

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear, group_size=128, clip_ratios=(1.0, 0.95, 0.9, 0.85, 0.8),
                    device=None):
        """Round-to-nearest with a per-group clipping search.

        `[OURS]` Plain min/max scaling spends the 16 levels on the group's two most
        extreme weights. Shrinking the range a little clips those two and gives every
        other weight finer steps; the ratio with the lowest squared error is kept per
        group (the "auto-clip" idea from AWQ, without activation statistics).
        """
        device = device or linear.weight.device
        n, k = linear.weight.shape
        if k % group_size:
            raise ValueError("in_features %d not divisible by group %d" % (k, group_size))
        # Row chunks: the 151936-row output head is ~0.9 GB per float32 temporary, and
        # the clip search holds several, which broke the 3 GB GPU cap at load time.
        q = torch.empty((n, k), dtype=torch.uint8, device=device)
        sz = torch.empty((k // group_size, n, 2), dtype=torch.bfloat16, device=device)
        for r0 in range(0, n, 8192):
            r1 = min(n, r0 + 8192)
            w = linear.weight.detach()[r0:r1].to(device).float()
            g = w.reshape(r1 - r0, k // group_size, group_size)
            lo0, hi0 = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
            mid = (lo0 + hi0) / 2
            best_err = lo = hi = None
            for r in clip_ratios:
                l, h = mid + (lo0 - mid) * r, mid + (hi0 - mid) * r
                st = (h - l).clamp(min=1e-8) / 15
                err = ((((g - l) / st).round().clamp(0, 15) * st + l - g) ** 2).sum(
                    -1, keepdim=True)
                if best_err is None:
                    best_err, lo, hi = err, l, h
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    lo, hi = torch.where(better, l, lo), torch.where(better, h, hi)
            scale = (hi - lo).clamp(min=1e-8) / 15
            q[r0:r1] = ((g - lo) / scale).round().clamp(0, 15).to(torch.uint8).reshape(
                r1 - r0, k)
            zero = lo + 8 * scale
            sz[:, r0:r1] = torch.stack([scale.squeeze(-1), zero.squeeze(-1)],
                                       -1).transpose(0, 1).to(torch.bfloat16)
            del w, g, lo0, hi0, mid, best_err, lo, hi, scale, zero
        bias = (None if linear.bias is None
                else linear.bias.detach().to(device, torch.bfloat16))
        return cls(_pack(q), sz, q, group_size, k, n, bias)

    @torch.no_grad()
    def dequantised(self):
        """The bf16 weight this layer actually multiplies by (for tests)."""
        if self._q is None:
            raise RuntimeError("integer codes were dropped after quantisation")
        sz = self.scale_zero.float().transpose(0, 1)                     # (N, K/G, 2)
        n, k = self.out_features, self.in_features
        q = self._q.float().reshape(n, k // self.group_size, self.group_size)
        w = (q - 8) * sz[..., :1] + sz[..., 1:]
        return w.reshape(n, k).to(torch.bfloat16)

    def forward(self, x):
        shape = x.shape
        y = torch.ops.aten._weight_int4pack_mm(
            x.reshape(-1, shape[-1]).to(torch.bfloat16), self.packed, self.group_size,
            self.scale_zero)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features)


class _Shared:
    """The one fused product a group of projections reads from, and the input it was for."""
    x = None
    parts = None


class FusedPart(nn.Module):
    """One projection of a fused group: q, k or v (or gate, up).

    `[OURS]` The first part called runs the fused matmul and caches its split; the others
    return their slice if called on the SAME tensor object, which is how Qwen2's attention
    and MLP call them. Called on anything else, a part recomputes rather than return a
    stale slice - slower, never wrong. Under a CUDA graph the check runs once, at capture,
    and the replay holds one matmul and zero-copy views.
    """

    def __init__(self, fused, shared, index, sizes):
        super().__init__()
        self.fused = fused if index == 0 else None     # registered once, on the leader
        self._fused = fused
        self.shared, self.index, self.sizes = shared, index, sizes
        self.out_features = sizes[index]

    def forward(self, x):
        sh = self.shared
        if self.index == 0 or sh.x is not x:
            sh.parts = self._fused(x).split(self.sizes, dim=-1)
            sh.x = x
        part = sh.parts[self.index]
        if self.index == len(self.sizes) - 1:
            # Release the group's input and output. Held until the next call, they kept
            # 24-28 layers' worth of a long prompt's activations allocated - enough to
            # push HumanEval past the 3 GB cap (loading.cap_gpu_memory).
            sh.x = sh.parts = None
        return part


@torch.no_grad()
def fuse_int4(linears, group_size=64, device=None):
    """Pack Linears that share an input into ONE Int4Linear; returns one FusedPart each."""
    device = device or linears[0].weight.device
    w = torch.cat([l.weight.detach().to(device) for l in linears], 0)
    has_bias = [l.bias is not None for l in linears]
    if any(has_bias) and not all(has_bias):
        raise ValueError("cannot fuse layers where only some have a bias")
    bias = (torch.cat([l.bias.detach().to(device) for l in linears], 0)
            if all(has_bias) else None)
    joint = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None,
                      device=device, dtype=w.dtype)
    joint.weight.copy_(w)
    if bias is not None:
        joint.bias.copy_(bias)
    fused = Int4Linear.from_linear(joint, group_size)
    fused._q = None
    shared = _Shared()
    sizes = [l.out_features for l in linears]
    return [FusedPart(fused, shared, i, sizes) for i in range(len(linears))]


_GROUPS = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))


class FastRMSNorm(nn.Module):
    """RMSNorm as ONE fused kernel (`F.rms_norm`) instead of HF's five.

    `[OURS]` Graphed, HF's Qwen2RMSNorm (cast, pow, mean, rsqrt, two muls) cost 11.6 us a
    call and `F.rms_norm` 2.0 us, with identical output on the test input; a decode step
    runs 2 per layer plus one, so 49 on the draft and 57 on the target.
    """

    def __init__(self, weight, eps):
        super().__init__()
        self.weight, self.eps = weight, eps

    def forward(self, x):
        return nn.functional.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def fuse_norms(model):
    """Swap every module with an RMSNorm-shaped (weight, variance_epsilon) for FastRMSNorm."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child).__name__.endswith("RMSNorm") and hasattr(child, "variance_epsilon"):
                setattr(parent, name, FastRMSNorm(child.weight, child.variance_epsilon))
    return model


@torch.no_grad()
def quantize_int4(model, group_size=64, device=None, fuse=True, head=True, norms=True):
    """Pack every nn.Linear to int4 in place; returns the model.

    Pass a model still on the CPU with `device="cuda"` to pack layer by layer straight
    onto the GPU: loading Qwen2.5-1.5B dense on a 4 GB card first peaked at 4.5 GB, and
    Windows silently spilled into shared system memory, which wrecked every timing.

    `fuse` packs q/k/v and gate/up into one matmul each (FusedPart). `head` packs the
    output head too. In Qwen2.5 the head is TIED to the input embedding; the embedding
    stays a dense table for the token lookup and the head gets its own packed copy, so
    the two are untied. The head is the single largest read of a decode step (151936 x
    hidden): dense it cost 1.44 ms on the draft and 2.46 ms on the target, packed 0.45
    and 0.74 ms (scratchpad microbenchmark).

    Groups of 64 by default: on Qwen2.5-0.5B, top-1 agreement with the bf16 model was
    0.871 / 0.874 / 0.883 at groups of 128 / 64 / 32, for 5.59 / 5.67 / 5.77 ms a step.
    """
    if model.dtype != torch.bfloat16:
        raise ValueError("tinygemm needs bfloat16 activations; load with dtype=bfloat16")

    def put(parent, child, module):
        setattr(parent, child, module)

    if fuse:
        for parent in list(model.modules()):
            for group in _GROUPS:
                if all(type(getattr(parent, n, None)) is nn.Linear for n in group):
                    parts = fuse_int4([getattr(parent, n) for n in group], group_size,
                                      device)
                    for n, part in zip(group, parts):
                        put(parent, n, part)
    targets = [(name, mod) for name, mod in model.named_modules()
               if type(mod) is nn.Linear and (head or name.split(".")[-1] != "lm_head")]
    for name, mod in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        q = Int4Linear.from_linear(mod, group_size, device=device)
        q._q = None
        put(parent, child, q)
    if head:
        # Untie for real: a later `tie_weights()` must not point the head back at the
        # embedding table it no longer shares.
        model.config.tie_word_embeddings = False
        if hasattr(model, "_tied_weights_keys"):
            model._tied_weights_keys = None
    if norms:
        fuse_norms(model)
    if device is not None:
        model = model.to(device)
    torch.cuda.empty_cache()
    return model
