# Adaptive Speculative Decoding for Efficient LLM Inference

B.Tech (AI&ML) major project, CMR College of Engineering & Technology.

A small model drafts words and a big model checks them in one pass. Our controller
chooses how many words to draft at each step, using only the small model's own
confidence, and the output stays the same as the big model's alone.

**To run the demo:** double-click `run_demo.bat`, then see [`DEMO.md`](DEMO.md).

## Folder map

| Folder / file | What is in it |
|---|---|
| `app/` | **The product.** Streamlit demo dashboard (`dashboard.py`) and its logic (`demo_core.py`) |
| `specaudit/` | Core library: speculative decoding engine, draft model, rejection sampler, controller, model loading, corpus, equivalence checks |
| `tests/` | Automated tests (`python -m unittest discover -s tests -t .`) |
| `scripts/` | Experiment and measurement scripts (gates, trace collection, signal audit, oracle-k, Kaggle runs) |
| `analysis/` | Offline analysis scripts for E0 |
| `tier_l_results/` | Results measured on the laptop GPU |
| `m2_results/`, `my results/` | Results measured on the Kaggle T4 GPU |
| `corpora/` | Collected trace corpora (gitignored) |
| `external/` | Third-party code and data from the papers we audit (gitignored) |
| `plan/` | Project plan, requirements, design, risks |
| `docs/` | Audits (`docs/audits/`), decisions (`docs/adr/`), results log, background proposal |
| `college/` | College submissions: abstract, PRC-1 and PRC-2 decks, UML diagrams |
| `HANDOFF.md` | Current state of the project, read this first |
| `CONTEXT.md` | Glossary of project terms |
| `DEMO.md` | How to run and present the demo |
| `KAGGLE_RUN_CHECKLIST.md` | Steps for a Kaggle T4 run |
| `kaggle_cell.py` | Generated Kaggle bundle (made by `scripts/make_kaggle_bundle.py`, gitignored) |
