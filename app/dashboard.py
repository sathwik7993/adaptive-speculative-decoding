"""Demo dashboard (FR-21): adaptive speculative decoding, live, on the laptop GPU.

Run from the repo root:

    streamlit run app/dashboard.py

`[OURS]` The live tab now shows REAL laptop speed. That became fair once every arm -
plain decoding included - ran on the same CUDA-graph engine (specaudit.fast_engine),
with graphs captured before anything is timed: the only difference between the arms is
the draft-length policy. It is labelled as this laptop, never as a benchmark machine;
the T4 tab keeps the measured Kaggle numbers. Binds to localhost only (NFR-27).
"""
import html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.demo_core import FastDemo, fast_segments        # noqa: E402
from specaudit.controller import ConfidenceStop, FixedK  # noqa: E402

PAIR = "laptop"
RESULTS = ROOT / "tier_l_results" / "fast_engine"
EXAMPLES = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?",
    "Write a Python function that checks whether a number is prime.",
    "Explain in two sentences why the sky is blue.",
    "Rewrite this sentence in formal English: hey guys, the meeting got moved to "
    "tomorrow so dont come today.",
]
SAME = {"identical": "yes, identical", "tie": "yes (near-tie, allowed)",
        "length": "same words, different stop", "defect": "NO - bug"}


def chosen():
    """The policy the held-out search picked (scripts/policy_search.py), or a default."""
    f = RESULTS / "chosen_policy.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"fixed_k": 3, "tau": 0.5, "k_max": 8, "copy_k": 8}


st.set_page_config(page_title="Adaptive Speculative Decoding", page_icon="⚡",
                   layout="wide")


@st.cache_resource(show_spinner="Loading both models onto the GPU and capturing CUDA "
                                "graphs (about 30 seconds, once)...")
def load_engine():
    from collect_traces import PAIRS
    from specaudit.loading import load_pair
    demo = FastDemo(load_pair(*PAIRS[PAIR]))
    demo.warm()
    return demo


def coloured(tok, segs):
    """Kept draft words green, copied words purple, the big model's own word blue,
    rejected proposals red."""
    def word(t):
        return html.escape(tok.decode([t])).replace("\n", "<br>")
    parts = []
    for s in segs:
        cls = "copy" if s.get("copy") else "kept"
        for t in s["kept"]:
            parts.append('<span class="%s">%s</span>' % (cls, word(t)))
        if s["discarded"]:
            parts.append('<span class="gone">%s</span>'
                         % "".join(word(t) for t in s["discarded"]))
        if s["target"] is not None:
            parts.append('<span class="big">%s</span>' % word(s["target"]))
        parts.append('<span class="sep">|</span>')
    return '<div class="out">%s</div>' % "".join(parts)


st.markdown("""
<style>
.out {font-family: ui-monospace, Consolas, monospace; font-size: 15px; line-height: 2.0;
      padding: 12px; border: 1px solid #ddd; border-radius: 8px; background: #fafafa;
      color: #111;}
.kept {background: #c8f0cf; border-radius: 3px;}
.copy {background: #e5d4ff; border-radius: 3px;}
.big  {background: #c9dcff; border-radius: 3px; font-weight: 600;}
.gone {color: #b3261e; text-decoration: line-through; font-size: 12px; opacity: .75;}
.sep  {color: #bbb; margin: 0 2px; font-size: 11px;}
</style>""", unsafe_allow_html=True)

st.title("⚡ Adaptive Speculative Decoding")
st.caption("A small model drafts words, the big model checks them all in one pass. Our "
           "controller decides **how many** words to draft at every step - using only "
           "the small model's own confidence - and the answer never changes.")

best = chosen()
with st.sidebar:
    st.header("Settings")
    st.markdown("**Model pair** (this laptop's GPU)  \nDraft: Qwen2.5-0.5B (int4)  \n"
                "Target: Qwen2.5-1.5B (int4)  \nEngine: CUDA graphs")
    max_new = st.slider("Words to generate (tokens)", 32, 256, 128, 32)
    fixed_k = st.slider("Fixed k (the usual method)", 1, 8, int(best["fixed_k"]),
                        help="Best fixed k found on training prompts, by default.")
    tau = st.slider("Our controller: confidence threshold", 0.1, 0.9, float(best["tau"]),
                    0.05, help="Keep drafting while the small model is at least this sure.")
    k_max = st.slider("Our controller: longest draft", 2, 12, int(best["k_max"]))
    use_copy = st.checkbox("Also copy from the context (prompt lookup)", value=True,
                           help="If the answer is repeating text it has already seen, "
                                "propose that text for free - no small-model call.")

live, unseen, measured, correct, how = st.tabs(
    ["🔴 Live demo", "🧪 30 unseen questions", "📊 Measured on T4 GPU", "✅ Correctness",
     "💡 How it works"])

# --------------------------------------------------------------------------------------
with live:
    choice = st.selectbox("Pick an example, or type any question below", EXAMPLES)
    question = st.text_area("Question", choice, height=90)
    go = st.button("Run: normal vs fixed k vs adaptive", type="primary")

    if go and question.strip():
        demo = load_engine()
        copy_k = int(best["copy_k"]) if use_copy else 0
        arms = {"Fixed k = %d" % fixed_k: (lambda: FixedK(fixed_k), 0),
                "Adaptive (ours)": (lambda: ConfidenceStop(tau, k_max), copy_k)}
        with st.spinner("Decoding three ways on the GPU..."):
            ids, runs = demo.run(question, arms, max_new_tokens=max_new)
        st.session_state["last"] = runs

    if "last" in st.session_state:
        runs = st.session_state["last"]
        demo = load_engine()
        tok = demo.tok
        plain, fixed, adapt = runs
        show = {"identical": st.success, "tie": st.info, "length": st.warning,
                "defect": st.error}
        show[adapt.level]("**Output check (adaptive vs big model alone):** "
                          + adapt.message)

        m = st.columns(4)
        m[0].metric("Normal decoding", "%.0f words/s" % plain.tokens_per_second)
        m[1].metric(fixed.name, "%.0f words/s" % fixed.tokens_per_second,
                    "%.2fx" % fixed.speedup)
        m[2].metric("Adaptive (ours)", "%.0f words/s" % adapt.tokens_per_second,
                    "%.2fx" % adapt.speedup)
        m[3].metric("Ours vs fixed k", "%+.1f%%" % (100 * (adapt.speedup / fixed.speedup - 1)))

        st.subheader("Adaptive output, step by step")
        st.markdown('<span class="kept">green</span> = drafted by the small model, kept '
                    '&nbsp; <span class="copy">purple</span> = copied from the context, '
                    'kept &nbsp; <span class="big">blue</span> = the big model\'s own word '
                    '&nbsp; <span class="gone">red</span> = proposed but rejected &nbsp; '
                    '<span class="sep">|</span> = one big-model call',
                    unsafe_allow_html=True)
        st.markdown(coloured(tok, fast_segments(adapt)), unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Draft length chosen at each step")
            st.bar_chart(pd.DataFrame({"proposed": [s.k for s in adapt.steps],
                                       "accepted": [s.accepted for s in adapt.steps]}),
                         stack=False, x_label="step", y_label="tokens")
        with right:
            st.subheader("The three runs")
            st.dataframe(pd.DataFrame({
                "method": [r.name for r in runs],
                "words/s (this laptop)": ["%.1f" % r.tokens_per_second for r in runs],
                "speed-up": ["%.2fx" % r.speedup for r in runs],
                "big-model calls": [r.target_calls for r in runs],
                "small-model calls": [r.draft_calls for r in runs],
                "same answer": ["-"] + [SAME[r.level] for r in runs[1:]],
            }), hide_index=True, width="stretch")
            st.caption("All three run on the same CUDA-graph engine on this laptop's "
                       "RTX 3050, one after another. Times include the prompt.")
        with st.expander("Big model alone (the reference answer)"):
            st.write(plain.text)

# --------------------------------------------------------------------------------------
with unseen:
    st.subheader("Thirty questions the controller was never tuned on")
    f = RESULTS / "unseen_bench.json"
    if f.exists():
        bench = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for r in bench["rows"]:
            row = {"type": r["kind"], "question": r["question"][:70]}
            for name, a in r["arms"].items():
                row[name] = "%.2fx%s" % (a["speedup"], "" if a["level"] in
                                         ("identical", "tie") else " (!)")
            rows.append(row)
        s = bench["summary"]
        cols = st.columns(len(s))
        for col, (name, v) in zip(cols, s.items()):
            col.metric(name, "%.2fx" % v["geo_mean_speedup"],
                       "same answer %d/%d" % (v["same"], len(bench["rows"])))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Source: %s (scripts/fast_bench.py). Speed-up is against normal "
                   "decoding on the same engine; geometric mean over questions."
                   % f.relative_to(ROOT))
    else:
        st.info("Run `python scripts/fast_bench.py --out "
                "tier_l_results/fast_engine/unseen_bench.json` to fill this tab.")

# --------------------------------------------------------------------------------------
with measured:
    st.subheader("Real speed-up, measured on a Kaggle T4 GPU")
    st.markdown("Qwen2.5-0.5B draft with Qwen2.5-7B (INT8) target, greedy, k = 4. "
                "Intervals are 95% cluster bootstrap over prompts.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Speed-up over normal decoding", "1.70x", "95% CI 1.61 - 1.78")
    k2.metric("Measured cost ratio c", "0.201")
    k3.metric("Output equivalence (G1)", "100%", "tie-adjusted, 8/8 prompts")
    st.dataframe(pd.DataFrame({
        "workload": ["HumanEval (code)", "MATH", "GSM8K", "MT-Bench (chat)"],
        "words per big call": [3.90, 3.68, 3.43, 2.80],
        "speed-up": [1.947, 1.835, 1.712, 1.398],
        "95% CI": ["1.83 - 2.06", "1.71 - 1.97", "1.62 - 1.81", "1.24 - 1.58"],
    }), hide_index=True, width="stretch")
    st.caption("Source: plan/06 section 6 and plan/05 NFR-3 (Kaggle run v14, 28 Aug 2026).")
    g = RESULTS / "graph_ms_laptop.json"
    if g.exists():
        ms = json.loads(g.read_text())
        st.subheader("This laptop: what one model call costs on our engine")
        st.markdown("Eager PyTorch spent most of each call launching kernels: 62 ms per "
                    "big-model token. On CUDA graphs with int4 weights it is **%.1f ms**; "
                    "the small model is %.1f ms." % (ms["target_ar_ms"],
                                                     ms["drafts"]["pair"]["draft_ms"]))

# --------------------------------------------------------------------------------------
with correct:
    st.subheader("The safety rule: speed may change, the answer may not")
    st.markdown(
        "- **Acceptance rule** is never changed: at greedy, a drafted word is kept only "
        "if it is exactly the big model's own choice.\n"
        "- The controller sees **only small-model signals** - it runs before the big "
        "model, so it cannot read the big model's answer.\n"
        "- **Same answer** is checked on every live run against the big model alone; a "
        "difference is allowed only at a near-tie below the measured noise floor "
        "(ADR-0005).\n"
        "- The fast engine has its own tests: graphed decoding equals `generate`, "
        "including rollback, bucket edges, rejected drafts and copied drafts.")
    st.markdown("**Run the fast tests now:**")
    if st.button("Run tests"):
        with st.spinner("Running..."):
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_sampling",
                 "tests.test_controller", "tests.test_policy_sim", "tests.test_ngram",
                 "tests.test_demo_core.TestFastSegments", "-v"],
                cwd=ROOT, capture_output=True, text=True)
        lines = [ln for ln in proc.stderr.splitlines()
                 if ln.endswith(("ok", "FAIL", "ERROR", "skipped")) or ln.startswith(
                     ("Ran ", "OK", "FAILED"))]
        (st.success if proc.returncode == 0 else st.error)(
            "All tests passed" if proc.returncode == 0 else "Some tests failed")
        st.code("\n".join(lines[-40:]))

# --------------------------------------------------------------------------------------
with how:
    st.subheader("How it works")
    st.markdown(
        "1. **Draft.** The small model writes the next few words and notes how sure it "
        "is about each. If the answer is repeating text already on the page, those "
        "words are **copied** instead - free.\n"
        "2. **Decide (our controller).** When the small model's confidence drops, it "
        "stops drafting early; sure stretches get long drafts.\n"
        "3. **Verify.** The big model checks all proposed words in **one** call, keeps "
        "the longest correct run and adds one word of its own.\n"
        "4. **Repeat.** Each big-model call now produces several words instead of one."
        "\n\n**Why adaptive?** A fixed draft length wastes work: too long and words are "
        "rejected, too short and easy stretches are slow.\n\n"
        "**Why so fast on a laptop?** A plain PyTorch decoder spends most of its time "
        "launching thousands of tiny GPU kernels. Our engine records each model call "
        "once as a CUDA graph and replays it, stores weights in 4-bit for the GPU's "
        "fast int4 kernel, and only reads the part of the memory cache in use.")
