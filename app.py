import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fetch_geo import GENES  # noqa: E402
from train import METRICS_PATH, MODEL_PATH, predict_with_explanation  # noqa: E402

st.set_page_config(page_title="SLE 4-Gene Classifier", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None


st.title("SLE Interferon-Signature Classifier")
st.caption(
    "4-gene Type I interferon classifier (IFIT3, IFIH1, CXCL10, STAT2). "
    "Built for ML research and learning — not validated for clinical diagnosis."
)

bundle = load_model()
report = load_metrics()

if bundle is None:
    st.error("Model file missing (`results/model.joblib`). Run `python scripts/train.py` first.")
    st.stop()

presets = {
    "Custom": (8.0, 8.0, 7.0, 8.3),
    "Typical Healthy": (6.7, 7.1, 5.8, 7.5),
    "IFN-High SLE": (9.4, 9.0, 8.3, 9.3),
    "Borderline": (7.7, 7.8, 6.8, 8.1),
    "Out-of-Range Input": (14.5, 4.2, 13.8, 4.5),
}

with st.sidebar:
    st.subheader("Sample Presets")
    choice = st.selectbox("Fill sliders with an example", list(presets.keys()))
    st.caption("Expression values are on a log2 microarray scale (~4 to 14).")

vals = presets[choice]
tab_explore, tab_eval = st.tabs(["Predict & Explain", "Evaluation & Plots"])

with tab_explore:
    c1, c2, c3, c4 = st.columns(4)
    sample = {
        "IFIT3": c1.slider("IFIT3", 2.0, 15.0, float(vals[0]), 0.1),
        "IFIH1": c2.slider("IFIH1", 2.0, 15.0, float(vals[1]), 0.1),
        "CXCL10": c3.slider("CXCL10", 2.0, 15.0, float(vals[2]), 0.1),
        "STAT2": c4.slider("STAT2", 2.0, 15.0, float(vals[3]), 0.1),
    }

    out = predict_with_explanation(sample, bundle)

    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction", out["prediction"])
    m2.metric("Model Score", f"{out['score']:.3f}")
    m3.metric("Input Status", "Out of Distribution" if out["is_ood"] else "In Range")

    if out["is_ood"]:
        st.warning(
            f"Out-of-range expression detected for: {', '.join(out['ood_genes'])} (|z| > {bundle['ood_z_limit']}). "
            "Treat this score as unreliable extrapolation."
        )

    left, right = st.columns([1.3, 1.0])

    with left:
        st.subheader("Per-Gene Contribution (Log-Odds)")
        rows = [
            {
                "Gene": g,
                "Contribution": out["contributions"][g]["log_odds_delta"],
                "Z-Score": out["contributions"][g]["z_score"],
            }
            for g in GENES
        ]
        cdf = pd.DataFrame(rows).sort_values("Contribution")
        fig, ax = plt.subplots(figsize=(6, 3.1))
        colors = ["#C85A32" if v >= 0 else "#3B6E8C" for v in cdf["Contribution"]]
        ax.barh(cdf["Gene"], cdf["Contribution"], color=colors, height=0.55)
        ax.axvline(0.0, color="#475569", lw=1.0)
        ax.set_xlabel("Log-odds shift (positive pushes toward SLE)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Feature Breakdown")
        table_df = pd.DataFrame([
            {
                "Gene": g,
                "Input": out["contributions"][g]["value"],
                "Z-Score": out["contributions"][g]["z_score"],
                "Log-Odds Delta": out["contributions"][g]["log_odds_delta"],
            }
            for g in GENES
        ])
        st.dataframe(table_df, hide_index=True, use_container_width=True)
        st.caption(
            f"Intercept = {out['base_log_odds']:.3f}, total log-odds = {out['log_odds']:.3f} "
            f"(sigmoid = {out['score']:.3f})."
        )

with tab_eval:
    if report:
        lr = report["models"]["logistic_regression"]
        tm = lr["test"]
        ci = report["bootstrap_95ci"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Nested 5-Fold CV AUC", f"{lr['nested_cv_auc_mean']:.3f} ± {lr['nested_cv_auc_std']:.3f}")
        k2.metric("Test ROC-AUC", f"{tm['roc_auc']:.3f}", f"95% CI [{ci['roc_auc']['ci_low']:.2f}, {ci['roc_auc']['ci_high']:.2f}]")
        k3.metric("Test F1", f"{tm['f1']:.3f}")
        k4.metric("Brier Score", f"{tm['brier']:.3f}")

        comp = []
        for name, info in report["models"].items():
            t = info["test"]
            comp.append({
                "Model": name,
                "Nested CV AUC": f"{info['nested_cv_auc_mean']:.3f} ± {info['nested_cv_auc_std']:.3f}",
                "Test AUC": t["roc_auc"],
                "PR-AUC": t["pr_auc"],
                "F1": t["f1"],
                "Sensitivity": t["sensitivity"],
                "Specificity": t["specificity"],
                "Brier": t["brier"],
            })
        st.dataframe(pd.DataFrame(comp), hide_index=True, use_container_width=True)

    fig_dir = ROOT / "figures"
    for fname, cap in [
        ("evaluation.png", "Held-out ROC, Precision-Recall, and calibration curves"),
        ("interpretability.png", "Standardized logistic weights (95% bootstrap CI) and permutation importance"),
        ("ablation.png", "All 15 gene-subset combinations ranked by 5-fold CV ROC-AUC"),
        ("distributions.png", "log2 expression distributions across Healthy and SLE samples"),
    ]:
        fpath = fig_dir / fname
        if fpath.exists():
            st.image(str(fpath), caption=cap, use_container_width=True)
