# Kaggle Run Checklist — Tier C Headline Collection

This run produces the Tier C headline trace pair (Qwen2.5-0.5B fp16 draft / Qwen2.5-7B
**INT8** target, both decode seeds), the counterpart of the Tier L result — it extends the
compression finding (A5) to a 7B target for the first time.

## Notebook settings

- Accelerator: **GPU T4 x2** (dual T4; both decode seeds share one model load, not one card each)
- Internet: **ON** (required to download the models)
- HF_TOKEN: add it as a Kaggle **Secret** (Add-ons -> Secrets -> `HF_TOKEN`). Never paste a
  token value into a cell. The cell reads it from `os.environ.get("HF_TOKEN")` and, if unset,
  loads it via `UserSecretsClient().get_secret("HF_TOKEN")`.

## Steps

1. Rebuild the bundle locally: `python scripts/make_kaggle_bundle.py --session collect`
2. Output lands at repo root: `kaggle_cell.py` (18 files, ~128.8 KB, gitignored)
3. Paste the entire contents of `kaggle_cell.py` into **one** Kaggle notebook cell
4. Run that one cell — no file upload, no repo sync, no dataset attachment

## What the session refuses to do, and why

- **Refuses to start** unless a visible GPU has **>= 11.0 GB free** (`MIN_FREE_GB = 11.0` in
  `scripts/kaggle_collect_session.py`). The 7B INT8 target measures 9.71 GB resident / 9.91 GB
  allocator peak, so this fails in seconds instead of after a multi-GB download and an OOM.
- **Refuses to proceed** unless the GSM8K prompt digest equals the Tier L run's
  `55a1363cbf829750` (`TIER_L_PROMPT_DIGEST`). Recomputed locally and confirmed to match
  exactly, so the pair is the only variable that differs from the Tier L cell.
- The two decode-seed corpora (seeds 0 and 1) **cannot be merged** — `merge_corpora.py`
  rejects the overlapping prompt set by design; they are a comparison, not shards.

Run parameters (as pinned in the script): workload `gsm8k`, 80 prompts, k=4, 48 max new
tokens, temperature 0.7, decode seeds `[0, 1]`.

## What to bring back, and where it lands

- Download `/kaggle/working/corpora` **before the session ends** (ephemeral session).
- It contains `corpora/headline-n80-t07-d0/` and `corpora/headline-n80-t07-d1/`, each with
  `manifest.json`, `collection.json`, and `signal_audit.json`.
- Copy both directories into this repo's `corpora/` at the same relative paths.
- Copy the printed step-4 summary block (hashes, alpha, A5) into `HANDOFF.md`.

## If it fails

- **INT8 quantization silently no-ops** (seen before on `transformers` 5.0.0 — the model
  materializes in fp16 and OOMs near full load instead of quantizing). Check the printed
  `torch`/`transformers` versions against the Tier L reference (`2.13.0+cu126` /
  `5.16.1`) in the step-0 environment block.
- **Kaggle allocates the wrong GPU** (a P100 instead of a requested T4, or a card with less
  free VRAM than expected because another kernel shares it) — this is what the 11 GB guard
  exists to catch; if step 0 refuses, re-check the accelerator selection and restart the
  session rather than overriding the guard.
