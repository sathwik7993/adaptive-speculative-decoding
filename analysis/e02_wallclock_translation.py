"""E0.2 - Wall-clock translation of SpecKV's reported +56% expected-tokens gain.

SpecKV reports 5.82 vs 3.73 "expected tokens per speculation step" (+56.0%) against
fixed gamma=4. Wall-clock improvement over autoregressive decoding is

    IF = E[tokens per step] / (k_bar * c + 1)

where k_bar is the MEAN SPECULATION LENGTH ACTUALLY USED and c the draft/target cost
ratio. A gain in tokens per step bought by raising k_bar need not be a gain in time.

k_bar is not in any released CSV (phase3_policy_comparison.csv has no gamma column).
It is recovered here by re-running SpecKV's own Phase 3 policy, transcribed from
notebooks/Phase3_Adaptive_Controller.ipynb cells 12/13/16.

Run: python analysis/e02_wallclock_translation.py [path/to/phase2_step_results.csv]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split

URL = ("https://raw.githubusercontent.com/Amorfati123/SpecKV/main/"
       "results/phase2_step_results.csv")

# Transcribed verbatim from Phase3_Adaptive_Controller.ipynb.
GAMMA_OPTIONS = [2, 4, 6, 8]
FEATURES = ["mean_draft_entropy", "mean_draft_confidence",
            "max_draft_entropy", "min_draft_confidence", "comp_enc", "gamma"]
COMP_MAP = {"fp16": 0, "int8": 1, "nf4": 2}

# SpecKV's reported headline (README + paper_numbers.json).
PAPER_FIXED4 = 3.73
PAPER_SPECKV = 5.82
# Draft/target cost ratio for Llama-3.2-1B -> 3B, bytes-moved basis. Range, not measurement.
C_RANGE = (0.33, 0.39)


def select_gamma(feat_no_gamma, model):
    """SpecKV policy: argmax over candidate gamma of pred_acceptance * gamma + 1."""
    best_g, best_score = GAMMA_OPTIONS[0], 0.0
    for g in GAMMA_OPTIONS:
        x = np.append(feat_no_gamma, g).reshape(1, -1)
        pred = float(np.clip(model.predict(x)[0], 0, 1))
        score = pred * g + 1
        if score > best_score:
            best_score, best_g = score, g
    return best_g, best_score


def main(path=None):
    df = pd.read_csv(path or URL)
    df["comp_enc"] = df["compression"].map(COMP_MAP)
    X, y = df[FEATURES].values, df["acceptance_rate"].values

    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42)
    print("train %d / test %d (paper: 4089 / 1023)" % (len(tr), len(te)))

    for name, model in (("Ridge", Ridge(alpha=1.0)),
                        ("MLP-32", MLPRegressor(hidden_layer_sizes=(32,),
                                                max_iter=500, random_state=42))):
        model.fit(X[tr], y[tr])
        run(df.iloc[te], model, name)


def run(test_df, model, name):
    rows = []
    for _, r in test_df.iterrows():
        base = r[FEATURES[:-1]].values.astype(float)
        g, score = select_gamma(base, model)
        rows.append((g, score, r["gamma"], r["tokens_produced"]))
    sim = pd.DataFrame(rows, columns=["chosen", "predicted", "actual_g", "actual_tok"])

    k_bar = sim.chosen.mean()
    print("\n=== %s ===" % name)
    print("chosen-gamma distribution: %s"
          % {int(k): "%.1f%%" % (100.0 * v) for k, v in
             sim.chosen.value_counts(normalize=True).sort_index().items()})
    print("k_bar = %.2f   mean predicted tokens/step = %.2f" % (k_bar, sim.predicted.mean()))

    # Honest subset: steps where the policy's choice matches what actually ran, so the
    # realised token count is observed rather than counterfactual.
    m = sim[sim.chosen == sim.actual_g]
    if len(m):
        print("matched steps: %d/%d (%.1f%%)  predicted %.2f vs ACTUAL %.2f  -> bias %+.2f"
              % (len(m), len(sim), 100.0 * len(m) / len(sim),
                 m.predicted.mean(), m.actual_tok.mean(),
                 m.predicted.mean() - m.actual_tok.mean()))

    print("\n  wall-clock translation, IF = E[tokens] / (k_bar*c + 1)")
    print("  %-6s %10s %10s %10s" % ("c", "Fixed-4", "SpecKV", "delta"))
    for c in C_RANGE:
        f = PAPER_FIXED4 / (4 * c + 1)
        s = PAPER_SPECKV / (k_bar * c + 1)
        print("  %-6.2f %10.3f %10.3f %+9.1f%%" % (c, f, s, 100.0 * (s - f) / f))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
