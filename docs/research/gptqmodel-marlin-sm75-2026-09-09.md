# gptqmodel Marlin on sm_75 (T4) — 9 September 2026

OPEN — needs one live Kaggle probe to confirm a JIT compile succeeds in that image.
One-sentence answer: **upgrade to `gptqmodel>=7.0.0` and load with `backend=BACKEND.GPTQ_MARLIN`
(or `AUTO`) plus `dtype=torch.float16`** — Marlin gained explicit sm_75 (T4) support upstream in
April 2026, a year after the "2.3.0" build this project hit, so the cheapest real fix is neither of
options (i)/(ii)/(iii) as scoped but a version bump; `BACKEND.GPTQ_TORCH` is kept as the
zero-compile fallback in the same setup cell in case Kaggle's toolchain still can't JIT-compile.

## 1. What Marlin actually requires, and how to re-read the original failure

`[FACT]` Reading `gptqmodel/nn_modules/qlinear/marlin.py` directly (current `main`,
https://github.com/ModelCloud/GPTQModel/blob/main/gptqmodel/nn_modules/qlinear/marlin.py):

```python
# SM 7.5 is supported through the FP16-only Turing path.
_MARLIN_SM75_CAPABILITY = (7, 5)
_MARLIN_MIN_CAPABILITY = _MARLIN_SM75_CAPABILITY
```

and `gptqmodel/utils/marlin.py`:

```python
def _marlin_capability_supported(major: int, minor: int) -> bool:
    return major > 7 or (major == 7 and minor >= 5)
```

with `validate_device()` raising `NotImplementedError("Marlin kernel only supports compute
capability >= 7.5.")` and `post_init()` additionally raising `ValueError("GPTQ Marlin on compute
capability 7.5 requires dtype=torch.float16.")` when the model's compute dtype isn't fp16 on
exactly sm_75. So **today's Marlin explicitly supports Turing/T4 (sm_75), fp16 only, and refuses
everything below 7.5** — Ampere is not the floor, 7.5 is.

`[FACT]` This is new. Commit `e947c237` on the release commit history
(https://api.github.com/repos/ModelCloud/GPTQModel/commits?path=gptqmodel/utils/marlin.py),
dated **2026-04-13T03:37:34Z**, "Sync Marlin/Machete Kernel with upstream (#2717)", contains the
line `enable dense marlin sm75 turing support` in its body. The JIT-compile rework that made this
practical landed just before it: commit `e16463b25` "Kernels migrate to jit compile (#2670)",
2026-04-04, body includes `marlin move to jit compile`.

`[FACT]` The PyPI release ledger (https://pypi.org/pypi/gptqmodel/json, fetched directly) shows
**no `2.3.0` release exists** — versions jump `2.2.0` (2025-04-03) straight to `4.0.0`
(2025-08-22), then on to `6.0.3` (2026-04-03) and `7.0.0` (2026-04-28). `[OURS]` "gptqmodel OK
2.3.0" in the handoff log is therefore a dev-branch version string from the 2.2.0→4.0.0 gap
(mid-2025), roughly a year before the sm_75 commit above. **At that point Marlin had no Turing
path at all** — the current `_MARLIN_MIN_CAPABILITY` gate and the FP16-only sm_75 branch did not
exist yet, so a T4 forcing Marlin's build would have compiled generic (Ampere-targeted) templates
against an architecture the kernel didn't model, which is consistent with "65 nvcc errors" at
`marlin_template.h:1105` on a `__nv_bool` vs `__half2*` mismatch — a code-generation error, not a
toolchain/torch-version error.

`[OURS]` Re-reading the original failure: the diagnosis "an unsupported architecture being
force-compiled, not a version mismatch" is right for the *build the project actually ran*, but the
premise "Marlin requires Ampere+ full stop" is now **stale** — it requires Ampere+ only in
gptqmodel releases before the sm_75 patch (everything ≤ 6.0.3). The fix on the table that the
task's three options don't include — **update gptqmodel past that patch** — is cheaper than all
three and is not a workaround, it is upstream's own fix for this exact hardware.

## 2. Option (i): pin an older `gptqmodel`

**Not viable, and the wrong direction.** `[FACT]` Every release before `7.0.0` (2026-04-28)
predates the sm_75 Marlin commit (2026-04-13), so any older pin — including one nominally "safer"
than 2.3.0 — still hits the same Ampere-only Marlin. Pinning older cannot fix this; it can only
avoid it by accident if Marlin is never invoked.

`[FACT]` Older releases also shipped Marlin as a **prebuilt, AOT-compiled extension** — the
`v6.0.3` GitHub Release lists "60+ wheel file assets for various Python versions (3.10-3.14) and
CUDA/PyTorch combinations" (https://api.github.com/repos/ModelCloud/GPTQModel/releases/tags/v6.0.3)
— rather than the JIT-per-device build introduced by commit `e16463b25` (2026-04-04, first shipped
in `7.0.0`). `[OURS]` This is the "false economy" the task worried about: an old pin with no
matching prebuilt wheel for torch 2.10.0+cu128 falls back to building the *old* AOT extension
sources from scratch against a newer torch's C++/ABI surface, which is a second, independent way to
fail — not tested anywhere I found (no CI matrix runs old tags against new torch).

**Risk:** high. Wrong direction (doesn't fix sm_75), plus a real chance of a *different* build
failure (ABI mismatch) if forced to compile from source. Not recommended.

## 3. Option (ii): force a non-Marlin backend

**Viable today, and the correct fallback to keep in the setup cell regardless of what else is
tried.** `[FACT]` The real `BACKEND` enum, read directly from
`gptqmodel/utils/backend.py` (https://raw.githubusercontent.com/ModelCloud/GPTQModel/main/gptqmodel/utils/backend.py):

```python
class BACKEND(str, Enum):
    AUTO = "auto"
    AUTO_TRAINABLE = "auto_trainable"
    GPTQ_TORCH_FUSED = "gptq_torch_fused"
    GPTQ_TORCH_INT8 = "gptq_torch_int8"
    GPTQ_TORCH = "gptq_torch"
    GPTQ_TRITON = "gptq_triton"
    BITSANDBYTES = "bitsandbytes"
    GPTQ_EXLLAMA_V2 = "gptq_exllama_v2"
    GPTQ_MACHETE = "gptq_machete"
    GPTQ_SWORDFISH = "gptq_swordfish"
    GPTQ_MARLIN = "gptq_marlin"
    GPTQ_BITBLAS = "gptq_bitblas"
    GPTQ_TORCH_ATEN = "gptq_torch_aten"
    ...  # plus AWQ/QQQ/GGUF/EXL3/VLLM/SGLANG/MLX variants, not relevant to GPTQ+CUDA
```

`[FACT]` Backend is chosen with the constructor kwarg **`backend`**, e.g.
`GPTQModel.load(model_id, backend=BACKEND.GPTQ_TORCH)` — confirmed from `gptqmodel/models/auto.py`
line 539 (`def load(..., backend: Union[str, BACKEND] = BACKEND.AUTO, ...)`) and mirrored in
`from_pretrained`/`from_quantized` in the same file. It is also exposed through transformers:
`GPTQConfig(backend=...)` (see §4) is one of only two fields transformers treats as a
post-hoc-overridable "loading attribute" (`get_loading_attributes` returns
`["max_input_length", "backend"]`, `src/transformers/utils/quantization_config.py`).

`[FACT]` `BACKEND.GPTQ_TORCH` is a pure-PyTorch dequantize+matmul kernel with **no compiled CUDA
extension and no compute-capability gate** — grepping `gptqmodel/nn_modules/qlinear/marlin.py` and
`.../exllamav2.py` for `capability` only turns up the check in `marlin.py`; the torch and
exllama_v2 kernel files contain none. `gptqmodel/models/auto.py` uses `BACKEND.GPTQ_TORCH` as its
own generic fallback in several branches (lines 758, 814, 831), which is a strong signal it's
treated internally as the "always works" path. `BACKEND.GPTQ_EXLLAMA_V2` likewise has no capability
check in its kernel source, though I did not find an explicit lower-bound statement for it in
docs — treat "works on T4" for EXLLAMA_V2 as **unverified**, GPTQ_TORCH as **[FACT]**.

**Risk:** low. GPTQ_TORCH is slower (no fused/tensor-core kernel) but that's a speed cost for this
project's correctness probe, not a correctness risk. This is the right fallback to keep even if
option "upgrade + Marlin" is tried first.

## 4. Option (iii): drop GPTQ, load in INT8 via bitsandbytes

**Viable, but changes the artifact and the experiment.** `[FACT]` Transformers routes
`load_in_8bit=True` through `BitsAndBytesConfig` and a dedicated `Bnb8BitHfQuantizer`
(`src/transformers/quantizers/quantizer_bnb_8bit.py`), a completely separate class from
`GptqHfQuantizer`/`GPTQConfig` — different config object, different validation, different weight
path. `[FACT]` The transformers bitsandbytes doc
(`docs/source/en/quantization/bitsandbytes.md`, v5.16.1 tag) describes LLM.int8() as quantizing
the loaded model's own weights when `BitsAndBytesConfig(load_in_8bit=True)` is passed to
`from_pretrained` — i.e. it re-quantizes whatever weights `from_pretrained` loads (the ORIGINAL
fp16 checkpoint, e.g. `meta-llama/Llama-2-7b-chat-hf` or equivalent), not the GPTQ-packed 4-bit
tensors inside `TheBloke/Llama-2-7B-Chat-GPTQ`. There is no flag anywhere in either quantizer that
reinterprets a GPTQ safetensors artifact as INT8; `BitsAndBytesConfig` and `GPTQConfig` accept
different model repos by construction.

**Risk:** none technically (this is a well-trodden path, sm_75 has supported bitsandbytes INT8 for
years and nothing here is new), but see the confound flag below — the risk is to the experiment
design, not the code.

## 5. Recommendation

Primary: upgrade gptqmodel past the sm_75 patch and use Marlin (or let AUTO pick it); keep
`GPTQ_TORCH` as an explicit one-line fallback in case the JIT build still fails on Kaggle's
toolchain (missing `nvcc`/`ninja`/CUDA dev headers, none of which I can verify from a desk probe —
`gptqmodel/utils/marlin.py` lists `_MARLIN_REQUIRED_CUDA_HEADERS = (cuda_runtime_api.h,
cusparse.h, cublas_v2.h, cublasLt.h, cusolverDn.h)`, all of which must resolve at JIT-build time).

```bash
# Kaggle setup cell
pip install "gptqmodel>=7.0.0" --no-build-isolation
# optimum is still a hard dependency of transformers' GPTQ path (see §6) — keep it current
pip install --upgrade optimum
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig
from gptqmodel.utils.backend import BACKEND

MODEL_ID = "TheBloke/Llama-2-7B-Chat-GPTQ"

# Try 1: Marlin, now sm_75-supported upstream. dtype MUST be float16 at capability 7.5
# exactly (gptqmodel/nn_modules/qlinear/marlin.py post_init raises otherwise).
gptq_config = GPTQConfig(bits=4, backend="gptq_marlin")   # or BACKEND.GPTQ_MARLIN
target = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    dtype=torch.float16,
    quantization_config=gptq_config,
)

# Fallback if the above raises during JIT compile / capability check:
# gptq_config = GPTQConfig(bits=4, backend="gptq_torch")   # BACKEND.GPTQ_TORCH — no compile step
```

`[OURS]` Do not pass `--no-build-isolation` blindly if pip lacks network access to resolve build
deps under isolation off; this is the flag transformers' own GPTQ doc uses
(`pip install gptqmodel --no-build-isolation`, `docs/source/en/quantization/gptq.md`), kept here
for consistency with upstream's documented install path — verify it's still needed in whatever
gptqmodel patch version is actually pulled, since `pyproject.toml`'s build backend is plain
`setuptools.build_meta` with no unusual isolation requirement visible in the file itself.

`[FACT]` One real risk in the exact env: `pyproject.toml`'s `marlin-cuda12` extra pins
`nvidia-cuda-runtime-cu12==12.9.79`, `nvidia-cublas-cu12==12.9.1.4` (CUDA 12.9 point release),
while Kaggle's torch is `2.10.0+cu128` (CUDA 12.8). `[OURS]` Do **not** `pip install
"gptqmodel[marlin-cuda12]"` in this environment — it would pull CUDA 12.9 runtime libs alongside a
cu128 torch wheel, a second-order version clash the task didn't ask about but that source-reading
surfaced. Plain `pip install gptqmodel` (no extra) does not pull these.

## 6. The confound, restated for whoever reads this next

`[OURS]` If option (iii) is ultimately what ships — because the Marlin JIT probe below fails, or
because upgrading gptqmodel is out of scope for this pair — **the resulting pair is no longer "GPTQ
vs anything."** It becomes "bitsandbytes INT8 vs anything," a different quantisation method on a
different on-disk artifact than the fp16-draft/GPTQ-4bit-target pair the project's plan names. Per
`docs/audits/compression-nf4-int8-2026-09-07.md`, a quantisation change alone already moved alpha
by **+0.0596 [+0.0368, +0.0817], P=100%** on this project's own headline pair — larger than most
effects this project studies. Any report using an INT8 stand-in for "Acceptance-Dynamics" must say
so explicitly next to the number, everywhere it's cited (plan docs, HANDOFF, any cross-pair
comparison table), or it will silently be read as a GPTQ measurement when it measured something
this project has already shown moves the headline metric by more than most factors combined.

## 7. What would settle it

`[FACT]`-backed reasoning above is as far as desk research can go; the remaining question is
whether the sm_75 Marlin JIT path actually compiles inside Kaggle's specific container (nvcc
version, ninja availability, CUDA dev headers — none of which this repo's docs, gptqmodel's docs,
or GitHub Actions logs can confirm for a Kaggle T4 image specifically). One short Kaggle session
settles it:

1. `pip install "gptqmodel>=7.0.0" --no-build-isolation` (no extras).
2. Load `TheBloke/Llama-2-7B-Chat-GPTQ` with `GPTQConfig(bits=4, backend="gptq_marlin")` and
   `dtype=torch.float16`, on a single T4.
3. Print `torch.__version__`, `gptqmodel.__version__`, `torch.cuda.get_device_capability()`, and
   whether the load raised — if it raises, print the full traceback (a clean
   `NotImplementedError`/`ValueError` from `marlin.py`'s own gates means the *code* is fine and the
   *toolchain* isn't; a fresh nvcc template error at a different file/line than the original
   `marlin_template.h:1105` means something else changed).
4. On success, run one forward pass and record wall time against the same prompt used elsewhere in
   this project, so this pair's numbers are comparable from the first run.
5. Only if step 2 fails after a genuine retry: fall back to `backend="gptq_torch"` in the same
   script (no reinstall needed) and re-run step 4 — this becomes the option-(ii) result instead.

This is the single probe that converts this document's status from OPEN to CLOSED either way: a
successful Marlin load closes it on the upgrade path; a clean toolchain failure closes it on
GPTQ_TORCH; only an *unclean* failure (a new, unexplained crash) would leave it open a second time.
