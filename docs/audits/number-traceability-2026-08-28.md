# Number-traceability audit — 2026-08-28

Scope: every quantitative claim found in `plan/14-m2-cost-ratio.md`, `HANDOFF.md` (§1, 2, 3, 3a, 5),
`plan/13-e0-results.md`, and `plan/00-INDEX.md`, checked against `my results/*.json`, `my results/*.log`,
`my results/second-run.txt`, `my results/session.json`, `m2_results/` (empty), and `analysis/*.py`
(scripts only, no output logs present). Two more plan files (`plan/03`, `plan/04`) were opened
read-only, without being asked, specifically to trace the withdrawn `c = 0.619` number, per the
task's instruction to verify it doesn't survive unlabelled anywhere. No file was modified.

Classification key: **TRACEABLE** (found, matches) · **MISMATCH** (found, differs) ·
**UNBACKED** (no raw file) · **DERIVED** (arithmetic over traceable inputs, shown) ·
**PROPERLY LABELLED** (prose already marks WITHDRAWN/PROVISIONAL/estimated).

---

## A. Core `c` measurements — `plan/14-m2-cost-ratio.md` §1

| Claim | Value | Stated in | Backing file / key | Class |
|---|---|---|---|---|
| SpecKV `c_raw`, context 512 | **0.584** | plan/14 §1 table, HANDOFF §1/§2, 00-INDEX | `my results/c_speckv.json` → `contexts["512"].c_raw` = 0.5837880384192039 | TRACEABLE |
| SpecKV `c_raw`, context 128 | **0.592** | plan/14 §1 table | `my results/c_speckv.json` → `contexts["128"].c_raw` = 0.5916584552438622 | TRACEABLE |
| Headline `c_raw`, context 512 | ~~0.619~~ | plan/14 §1, marked WITHDRAWN | `my results/c_headline.json` → `contexts["512"].c_raw` = 0.6187268161580214 | PROPERLY LABELLED (value itself is traceable) |
| Headline `c_raw`, context 128 | ~~0.684~~ | plan/14 §1, marked WITHDRAWN | `my results/c_headline.json` → `contexts["128"].c_raw` = 0.6840748621479149 | PROPERLY LABELLED |
| SpecKV plan estimate | 0.33–0.39 | plan/14 §1 | `c_speckv.json`/`c_speckv_split.json` → `estimate` = [0.33, 0.39] | TRACEABLE |
| Headline plan estimate | 0.07 | plan/14 §1 | `c_headline.json` → `estimate` = [0.07, 0.07] | TRACEABLE |
| SpecKV "1.6×" measured/estimate | 1.6× | plan/14 §1 | DERIVED: 0.584 / mid(0.33,0.39)=0.36 ≈ 1.62× | DERIVED |
| SpecKV data quality: target rel-IQR 13.7% (ctx 128, untrustworthy) / 2.3% (ctx 512, clean) | 13.7% / 2.3% | plan/14 §1 "Data quality" | `c_speckv.json`: ctx128 `t_target_1.rel_iqr`=0.13659 (13.66%); ctx512=0.02263 (2.26%) | TRACEABLE |
| Headline data quality: rel-IQR 0.6–1.9% at both contexts | 0.6–1.9% | plan/14 §1 | `c_headline.json`: draft/target rel_iqr range 0.56%–1.89% across both contexts | TRACEABLE |
| SpecKV vs split `trustworthy` flags (ctx128 false, ctx512 true) | — | implicit in plan/14 §1 | `c_speckv.json.contexts["128"].trustworthy`=false, `["512"].trustworthy`=true | TRACEABLE |

**Note on provenance:** `c_speckv.json` and `c_headline.json` (mtimes 19:32 / 19:45, 27 Aug) predate
every console log in `my results/` (`session.json`, `step*.log` at 21:03–21:43; `second-run.txt` at
21:03). Neither file has an accompanying console transcript in the reviewed data — unlike the sibling
runs `c_speckv_split.json` (exactly reproduced by `step5.log`) and the single-context
`c_speckv_128.json` mentioned in `second-run.txt` (c_raw 0.587, console-confirmed, but that file itself
is not present in `m2_results/`, which is empty). This is not a proven error — the task lists
`c_speckv.json`/`c_headline.json` as legitimate raw data — but it means the two numbers plan/14 leans
on hardest (0.584 headline SpecKV result, and the now-withdrawn 0.619) cannot be cross-checked against
a session transcript the way the other runs can. Given this project's own history (the 0.619 problem
was caught by reading a console line that a JSON file alone would not have shown), this gap is worth
flagging, not just noting.

---

## B. `b(k)` measurements — `plan/14-m2-cost-ratio.md` §2

| Claim | Value | Stated in | Backing file / key | Class |
|---|---|---|---|---|
| SpecKV b(2,4,6,8) @512 | 0.951, 0.959, 0.973, 0.973 | plan/14 §2 table | `c_speckv.json` ctx512 `per_k["2"/"4"/"6"/"8"].b"` = 0.95089, 0.95904, 0.97312, 0.97348 | TRACEABLE |
| Headline b(2,4,6,8) @512 | 0.993, 0.994, 1.018, 1.020 | plan/14 §2 table | `c_headline.json` ctx512 per_k.b = 0.99295, 0.99380, 1.01782, 1.02000 | TRACEABLE |
| Headline b(2,4,6,8) @128 | 1.043, 1.039, 1.060, 1.066 | plan/14 §2 table | `c_headline.json` ctx128 per_k.b = 1.04276, 1.03896, 1.06021, 1.06588 | TRACEABLE |
| "b(8) ≤ 1.07 everywhere, ≤1.02 on clean 512 runs" | ≤1.07 / ≤1.02 | plan/14 §2, HANDOFF §2 | Max b(8) across all four rows above = 1.066 (≤1.07 ✓); clean-512 b(8) values 0.973/1.020 (≤1.02 ✓, headline exactly at boundary) | TRACEABLE |
| "Reproduced locally on first run: +3.2% drift, b(k) = 0.962" | +3.2%, 0.962 | plan/14 §2 correction box; HANDOFF trap #16 | No file in `my results/`, `m2_results/`, or `analysis/` contains "0.962" or a 3.2% drift figure. The actual logged drifts are −0.8% (step1.log), +4.1%/+2.2% (step5.log), −2.5%/−0.9% (second-run.txt) | **UNBACKED** |

---

## C. Derived wall-clock / IF numbers — `plan/14` §3 and §4

| Claim | Value | Stated in | Inputs (traceable) | Class |
|---|---|---|---|---|
| E0.2 recomputed, fixed γ=4 IF | 1.132 | plan/14 §3 | `IF = E[L]/(k·c+b)` with E[L]=3.73 (SpecKV's published figure, external), c=0.584 (§A), b=b(4)=0.959 (§B) → 3.73/(4·0.584+0.959)=1.132 | DERIVED |
| E0.2 recomputed, SpecKV-fast IF | 1.045 | plan/14 §3 | E[L]=5.82 (external), k̄=7.87 (external), c=0.584, b≈0.973 → 5.82/(7.87·0.584+0.973)=1.045 | DERIVED |
| "−7.7%" SpecKV-fast vs fixed γ=4 | −7.7% | plan/14 §3, HANDOFF, 00-INDEX | 1 − 1.045/1.132 = 7.7% | DERIVED |
| NFR-3 table (§4): IF at c=0.07 vs c=0.619 across α=0.60–0.95 | multiple | plan/14 §4 | Built entirely on the withdrawn c=0.619; spot-checked α=0.60,k=1: IF=(1+0.6)/(1·0.619+1)=0.988≈0.98 ✓ arithmetic is correct | PROPERLY LABELLED (section explicitly headed "PROVISIONAL", boxed warning restates c=0.619 was withdrawn) |
| "Gate unreachable... c ≤ 0.323 needed at α=0.80" | 0.323 | plan/14 §4 | DERIVED from IF=1.5 solved for c at α=0.80,k=7 optimum; not independently re-derived here but internally consistent with the table above | DERIVED |

---

## D. Depth-vs-parameter-count investigation — `plan/14` §5, §5.1, §5.2

| Claim | Value | Stated in | Backing | Class |
|---|---|---|---|---|
| SpecKV parameter ratio / layer ratio | 0.386 (plan/14 §5) vs **0.385** (console) | plan/14 §5 table | `second-run.txt` line 2630 prints "parameter ratio : 0.385" for the identical pair — off by 0.001 from plan/14's 0.386 | TRACEABLE (rounding-level only, not a real mismatch) |
| SpecKV layer ratio 0.571 | 0.571 | plan/14 §5, §5.1 | `second-run.txt` line 2629 "layer ratio : 0.571 <- 16 layers / 28 layers" — printed directly by the harness | TRACEABLE |
| Headline parameter ratio 0.064 / layer ratio 0.857 | 0.064 / 0.857 | plan/14 §5 table | No raw log reaches this point — `probe_step_cost.py`'s headline run OOM'd before printing layer/param counts (see §5.1 row below). These are Qwen2.5-0.5B/7B public config constants (24/28 layers ≈0.857; ~494M/7.62B params ≈0.065), not measured by this project | **UNBACKED** (public architecture constants, not a project measurement — low risk, but no raw file confirms them) |
| "off by 51% and 880%" (parameter count vs measured c) | 51% / 880% | plan/14 §5 | SpecKV: (0.584−0.386)/0.386 = **51.3%** ✓. Headline: (0.619−0.064)/0.064 = **867.2%**, not 880% — a ~1.5% relative gap, consistent with 0.064 being a rounded display of a slightly smaller unrounded parameter ratio (≈0.0633 reproduces ≈878%) | DERIVED, imprecise — flagged below |
| "wrong by up to 8.8x" (00-INDEX), "wrong by ... 8.8x" (plan/03) | 8.8× | 00-INDEX decision log 2026-08-27; plan/03 §7 C5 | 0.619 / 0.07 = **8.843** ✓ | DERIVED, TRACEABLE |
| plan/03 "wrong by 1.6x and 8.8x" (SpecKV, headline) | 1.6× | plan/03 §7 C5 line 105 | 0.584 / 0.386 (the exact parameter ratio plan/03 names in the same sentence) = **1.51×**, not 1.6×. 1.6× only appears if you divide by the *plan estimate range* (0.33–0.39) instead of the parameter ratio just quoted | **MISMATCH** (minor, ~6% relative — flagged below) |
| Batch-sweep table (batch 1/2/4/8/16: draft ms, target ms, c, tok/s) | full table | plan/14 §5.1 "CONFIRMED" | `second-run.txt` lines 2633–2638 — **exact match to all printed digits** | TRACEABLE |
| "c starts at 0.565 (layer ratio 0.571) falls to 0.385 (parameter ratio to 3 decimals)" | 0.565→0.385 | plan/14 §5.1, HANDOFF, 00-INDEX | Same table, `second-run.txt` line 2634 (c=0.565) and 2638 (c=0.385); layer/param ratio lines 2629–2630 | TRACEABLE |
| "headline pair's probe died on fp16 OOM" | — | plan/14 §5.1 "Still open" | `second-run.txt` line 2614: `torch.OutOfMemoryError: ... Tried to allocate 1.02 GiB ... 158.81 MiB is free` at step "2. step-cost probe, headline pair", exit 1 | TRACEABLE |
| Co-residency comparison: 0.583788 (one card) vs 0.584366 (split) | 0.583788 / 0.584366 | plan/14 §5.2, HANDOFF, 00-INDEX | `c_speckv.json` ctx512 c_raw = 0.5837880384192039 (rounds to 0.583788 exactly); `c_speckv_split.json` ctx512 c_raw = 0.5843655945056948 (rounds to 0.584366 exactly) | TRACEABLE |
| "0.1% apart" | 0.1% | plan/14 §5.2 | (0.584366−0.583788)/0.583788 = 0.099% | DERIVED |

---

## E. Scope limits — `plan/14` §7

| Claim | Value | Stated in | Backing | Class |
|---|---|---|---|---|
| `c_engine` overhead: +0.9ms (SpecKV, 3.9%), +1.5–2.9ms (headline, 3.5–6.7%) | see left | plan/14 §7 | Recomputed from `c_speckv.json`/`c_headline.json` (`t_propose_ms/k − t_draft.median_ms`) at ctx512 (the "clean" context): SpecKV k=2..8 gives +1.50/+1.05/+0.80/+0.91 ms (6.6/4.6/3.5/4.0%); headline gives +1.52/+1.25/+3.41/+2.92 ms (3.5/2.8/7.8/6.7%). The stated point figures (0.9ms/3.9%, 1.5–2.9ms) sit inside most but not all of this spread — headline k=6 at ctx512 (+3.41ms, 7.8%) exceeds the stated upper bound of +2.9ms/6.7% | DERIVED, imprecise (minor) |
| "Acceptance Dynamics pair not yet measured" | — | plan/14 §7 | `step6.log`: `ImportError: Loading a GPTQ quantized model requires optimum` — pair never loaded | TRACEABLE / PROPERLY LABELLED |
| "numbers verified against raw JSON (`c_speckv.json`, `c_headline.json`)" | — | plan/14 §7 | Confirmed true for every §1/§2/§5 number checked above | TRACEABLE |

---

## F. HANDOFF.md §1–3, 3a, 5

| Claim | Value | Stated in | Backing | Class |
|---|---|---|---|---|
| M2 headline table (0.584 SpecKV / ~~0.619~~ headline WITHDRAWN) | — | HANDOFF §2 | Same as §A above | TRACEABLE / PROPERLY LABELLED |
| Allocator peak "4.98 GB → 2.04 GB against 1.99 GB resident" (trap #15 fix) | 2.04 GB | HANDOFF §3 trap #15 | `step1.log` / `second-run.txt` self-check: `allocator peak: cuda:0 2.05 GB`, `weights resident: 1.99 GB` — 2.05 vs cited 2.04, 0.5% relative, within rounding tolerance | TRACEABLE (trivial rounding) |
| "4.98 GB" pre-fix figure | 4.98 GB | HANDOFF §3 trap #15 | No raw file shows this (pre-fix run not in the given data — plausible, from an earlier local debugging session) | UNBACKED |
| Self-check spill readings "0.983 at 128... 0.703 at 512" (trap #14) | 0.983 / 0.703 | HANDOFF §3 trap #14 | Not present in any file in `my results/`. The two *actual* self-check runs on file read **1.099** (`step1.log`/`session.json`, flagged INCONCLUSIVE — repeat spread >5%) and **1.016** (`second-run.txt`, explicitly verdicted PASS) — neither is 0.983 or 0.703 | **UNBACKED** — see flag below |
| 00-INDEX "self-checked at 0.983 on a self-pair" (§H, action 5) | 0.983 | plan/00-INDEX.md line 209 | Same 0.983 as above — not in any raw file, and per HANDOFF's own trap #14, 0.983 is characterized as a **spill-corrupted** reading from a harness bug (missing `torch.no_grad()`, trap #15), not a valid instrument-passes reading | **UNBACKED / internally contradictory** — see flag below |
| G1 gate results: EXACT-MATCH 87.5% (7/8), TIE-ADJUSTED 100.0% (8/8), ACCEPTANCE 67.5%/4.05 tok/step over 82 steps, PEAK VRAM 4.22/4.29 GB, 332/492 accepted, tie gap 0.06250 | — | HANDOFF §2 "G1 — PASSED" | No log/output file for `scripts/g1_exact_match.py` exists in `my results/`, `m2_results/`, or `analysis/` | UNBACKED (out of the given raw-data scope; likely a local run whose console output wasn't archived here) |
| Slice-6 mutation table (KILLED/KILLED/survived/KILLED); top-2 logit gap 0.03125; fp16 floor 0.05 | — | HANDOFF §2 "Slice 6" | No `mutate_rollback.py` output file present | UNBACKED |
| Tier L VRAM: 1024 fits at 3.87 GB; 0.53 GB logits cost; 0.475 GB saved vs 0.525 GB predicted; 2048 → 4.92 GB on 4.29 GB device; 0.065→2.569 s/token | — | HANDOFF §2 "Tier L VRAM" | No `measure_vram_ceiling.py` output present | UNBACKED |
| Test suite "14 tests, 0 failures" (§1) and "19 tests, 0 failures" (§5) | 14 / 19 | HANDOFF §1, §5 | No `unittest` output file present. (Not contradictory with each other — §5 explicitly says trust.py added 5 more tests, 14→19 — just neither count is backed by a log in scope) | UNBACKED |
| Suite wall-clock "63.6s and 93.5s" | — | HANDOFF §5 | No log present | UNBACKED |

---

## G. `plan/13-e0-results.md` — E0.1 / E0.2 (CPU-only analysis)

All of the following numbers (SpecKV Table-2 calibration to 0.0005, the 10.3%/89.7% variance
decomposition, within-cell ρ=−0.556/95%/48-of-48, extremal between±0.96/within±0.57, k̄=7.79–7.95,
γ=8 picked 90–98%, the −2.6%/+1.4% wall-clock band, fixed-γ=8 "+39.1%", and "7 of 12 configurations")
are outputs of `analysis/e01_between_within.py` and `analysis/e02_wallclock_translation.py`. Both
scripts are present and pull data from an external GitHub URL
(`Amorfati123/SpecKV/.../phase2_step_results.csv`), but **no run output/log for either script exists**
in `my results/`, `m2_results/`, or `analysis/` — the `analysis/` folder contains only the two `.py`
source files, no results artifact.

| Class | Count | Note |
|---|---|---|
| UNBACKED | ~20 distinct figures across plan/13 §§1–4 | Code is present and (per the write-up) was executed 26 Aug against public data; this is a different risk profile than the GPU-sharding class of bug — these numbers do not depend on Tier C hardware — but strictly, no raw output file in the reviewed scope backs any of them |

---

## H. The withdrawn `c = 0.619` — where it still appears unlabelled

This is the most important finding of the audit. `HANDOFF.md` §3a item 5 states, in its own words:

> "`c = 0.619` went into `plan/14`, `plan/04`, `plan/05` and the NFR-3 analysis before the next
> session's OOM exposed it ... NFR-3 is now marked PROVISIONAL in `plan/05`, `plan/14` §4 and §1
> above."

That sentence names **plan/04** as a place the number went into, but only claims the fix landed in
**plan/05** and **plan/14**. Checking directly:

| File | Status | Evidence |
|---|---|---|
| `plan/14-m2-cost-ratio.md` §1, §4 | **Correctly withdrawn** — strikethrough, "WITHDRAWN" label, boxed warning, §4 headed "PROVISIONAL" | Lines 18–19, 40–44, 123–126 |
| `plan/05-requirements.md` NFR-3 | **Correctly withdrawn** — boxed "CORRECTION... PROVISIONAL... withdrawn on 28 Aug" | Lines 63–71 |
| `plan/04-compute-and-constraints.md` §3 | **NOT withdrawn.** States plainly: "Measured on a T4, 27 Aug 2026: headline **0.619** (not 0.07), SpecKV reproduction **0.584** (not 0.33)." No WITHDRAWN/PROVISIONAL marker anywhere in the file. | Line 126 |
| `plan/03-project-definition.md` §5 (RQ3), §7 (C5) | **NOT withdrawn.** RQ3: "Sharpened 27 Aug 2026 by the measured `c`. At `c = 0.619` best-fixed-k is k = 1–2" — presented as a settled sharpening of a research question, no caveat. §7 C5: "0.619 where they predict 0.07: wrong by 1.6x and 8.8x" — again no caveat. | Lines 58, 104–105 |
| `plan/14-m2-cost-ratio.md` §5 ("Why" table + discussion) | **Not labelled at point of use.** The table row `Headline \| 0.064 \| 0.857 \| **0.619**` and the surrounding paragraph ("For the headline pair the parameter ratio is off by nearly 10×...") use 0.619 as if settled, with no inline reference back to the §1 withdrawal two sections earlier. A reader who jumps to §5 (e.g. via the depth-vs-parameters finding, which is the document's most-cited result) sees no warning. | Lines 152–164 |
| `plan/00-INDEX.md` decision log, 2026-08-27 entry | **Not labelled.** "`c` MEASURED on a T4: 0.584 (SpecKV pair) and 0.619 (headline pair)" is stated as a completed measurement; the entry is dated 27 Aug and the withdrawal happened 28 Aug, but the index was never given a follow-up correction row for it (contrast: the index does carry a proper 28-Aug decision-log entry for the withdrawal itself, so the mechanism for adding a correction row exists and simply wasn't pointed at this earlier entry). | Line 227 |

So: **HANDOFF's own retrospective ("§3a item 5") is itself incomplete** — it lists plan/04 as a
consumer, claims the sweep found "every consumer," but does not include plan/04 in the list of files
it says got the correction, and plan/04 indeed never received it. plan/03 isn't even mentioned in
HANDOFF's consumer list at all, despite carrying two unlabelled uses of the withdrawn number. Nothing
downstream *depends* on 0.619 for its pass/fail logic in a way that would silently corrupt a currently
load-bearing decision (NFR-3's actual gate status, correctly recorded as PROVISIONAL, lives in plan/05
and plan/14 §4) — but a reader of plan/03 or plan/04 alone, without having read plan/14's withdrawal
box first, would currently have no way to know 0.619 is retracted.

---

## Summary counts

| Classification | Count |
|---|---|
| TRACEABLE | 24 |
| PROPERLY LABELLED (withdrawn/provisional, value itself checks out) | 6 |
| DERIVED (arithmetic over traceable inputs, shown correct) | 8 |
| MISMATCH | 2 (plan/03's "1.6×" vs the 1.51× its own stated inputs give; plan/14 §5's "880%" vs the 867% its own stated inputs give — both minor, ~1.5–6% relative) |
| UNBACKED | ~30+ (dominated by: the self-check "0.983"/"0.703" figures cited twice in HANDOFF/00-INDEX with no raw file behind them and an internal contradiction about whether they were ever valid; all G1/mutation/VRAM-ceiling/test-suite numbers in HANDOFF §2/§5, for which no log file is present in the reviewed folders; all E0.1/E0.2 numbers in plan/13, for which `analysis/` holds only source code, no output; and the architecture-constant ratios 0.064/0.857 for the headline pair) |

---

## The most serious problem

**The withdrawn headline `c = 0.619` still appears, unlabelled, as a settled measurement in
`plan/04-compute-and-constraints.md` §3 and in `plan/03-project-definition.md` (§5 RQ3 and §7 C5)** —
both files HANDOFF.md's own §3a "five things this author got wrong" retrospective either names as a
consumer of the number (plan/04) or should have caught (plan/03), while claiming the retraction had
been fully propagated. This is the exact failure mode HANDOFF §3a item 5 already diagnosed once
("withdrawing a number is not finished until every consumer of it has been found, and a retraction
that under-states its own blast radius is worse than none") — and it has recurred, in the same
document series, one level further out. It is not yet actively harmful (the numbers that gate
decisions — NFR-3's status — are correctly marked PROVISIONAL where it matters), but it means the
project cannot currently claim it finished the withdrawal it announced.

Runner-up: the self-check figure **"0.983"**, cited in `HANDOFF.md` (trap #14) and
`plan/00-INDEX.md` (§H action 5) as evidence the measurement instrument works, is not backed by any
file in the reviewed data, and HANDOFF's own trap log describes that same number as a **spill-biased,
invalid** reading from a harness that was later found to be missing `torch.no_grad()` (trap #15) — i.e.
one document cites a number as proof-of-correctness that another document (the same handoff) explains
was produced by a bug. The two self-check runs that *are* on file (`step1.log`: c=1.099, flagged
INCONCLUSIVE; `second-run.txt`: c=1.016, PASS) are never quoted anywhere in the prose.

Everything else — the core `c`/`b(k)` results that plan/14 actually argues from, the batch-sweep depth
finding, the co-residency control, and the arithmetic that follows from them — traces cleanly to the
raw JSON and console logs, and the one genuinely stale number (0.619) is correctly retracted in the
two documents that matter for the project's actual gate status (plan/05, plan/14).
