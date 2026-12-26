import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fetch_geo import DEFAULT_OUT, GENES, TARGET, load_cohort  # noqa: E402
from train import ABLATION_PATH, METRICS_PATH  # noqa: E402

FIG_DIR = ROOT / "figures"

LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "rbf_svm": "SVM (RBF)",
}

COLORS = {
    "logistic_regression": "#C85A32",
    "random_forest": "#3B6E8C",
    "hist_gradient_boosting": "#2F855A",
    "rbf_svm": "#6B46C1",
}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
    })


def plot_distributions(data_path: Path):
    df = load_cohort(data_path)
    df["Group"] = df[TARGET].map({0: "Healthy", 1: "SLE"})

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, gene in zip(axes, GENES):
        sns.violinplot(
            data=df,
            x="Group",
            y=gene,
            order=["Healthy", "SLE"],
            palette={"Healthy": "#3B6E8C", "SLE": "#C85A32"},
            inner="box",
            cut=0,
            linewidth=1.0,
            alpha=0.85,
            ax=ax,
        )
        ax.set_title(gene)
        ax.set_xlabel("")
        ax.set_ylabel("log2 Expression" if ax is axes[0] else "")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Gene Expression Distributions (Healthy vs. SLE)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_evaluation(report: dict):
    y_test = np.array(report["test_predictions"]["y_test"], dtype=int)
    probs_map = report["test_predictions"]["probs"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    for name, probs in probs_map.items():
        yp = np.array(probs, dtype=float)
        fpr, tpr, _ = roc_curve(y_test, yp)
        auc = roc_auc_score(y_test, yp)
        lw = 2.3 if name == report["primary_model"] else 1.5
        axes[0].plot(fpr, tpr, label=f"{LABELS[name]} ({auc:.3f})", color=COLORS[name], lw=lw)
    axes[0].plot([0, 1], [0, 1], ":", color="#94A3B8", lw=1.2)
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    for name, probs in probs_map.items():
        yp = np.array(probs, dtype=float)
        prec, rec, _ = precision_recall_curve(y_test, yp)
        ap = average_precision_score(y_test, yp)
        lw = 2.3 if name == report["primary_model"] else 1.5
        axes[1].plot(rec, prec, label=f"{LABELS[name]} ({ap:.3f})", color=COLORS[name], lw=lw)
    axes[1].set_title("Precision-Recall Curves (Test Set)")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    axes[2].plot([0, 1], [0, 1], ":", color="#94A3B8", lw=1.2, label="Perfect")
    for name in ("logistic_regression", "random_forest", "rbf_svm"):
        yp = np.array(probs_map[name], dtype=float)
        frac_pos, mean_pred = calibration_curve(y_test, yp, n_bins=8, strategy="quantile")
        brier = report["models"][name]["test"]["brier"]
        axes[2].plot(
            mean_pred,
            frac_pos,
            marker="o",
            markersize=4.5,
            lw=1.9,
            color=COLORS[name],
            label=f"{LABELS[name]} (Brier={brier:.3f})",
        )
    axes[2].set_title("Calibration (Reliability Diagram)")
    axes[2].set_xlabel("Mean Predicted Score")
    axes[2].set_ylabel("Observed SLE Fraction")
    axes[2].legend(loc="upper left", fontsize=8.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "evaluation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_interpretability(report: dict):
    coefs = report["coefficients_95ci"]
    perms = report["permutation_importance"]
    genes = sorted(GENES, key=lambda g: coefs[g]["mean"])
    y_pos = np.arange(len(genes))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    means = [coefs[g]["mean"] for g in genes]
    err_lo = [coefs[g]["mean"] - coefs[g]["ci_low"] for g in genes]
    err_hi = [coefs[g]["ci_high"] - coefs[g]["mean"] for g in genes]
    axes[0].barh(y_pos, means, color="#C85A32", alpha=0.88, height=0.55)
    axes[0].errorbar(means, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#1E293B", elinewidth=1.4, capsize=4)
    axes[0].axvline(0, color="#64748B", lw=1)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(genes)
    axes[0].set_xlabel("Standardized Coefficient (95% Bootstrap CI)")
    axes[0].set_title("Logistic Regression Weights")

    pm = [perms[g]["mean_drop"] for g in genes]
    ps = [perms[g]["std"] for g in genes]
    axes[1].barh(y_pos, pm, color="#3B6E8C", alpha=0.88, height=0.55)
    axes[1].errorbar(pm, y_pos, xerr=ps, fmt="none", ecolor="#1E293B", elinewidth=1.4, capsize=4)
    axes[1].axvline(0, color="#64748B", lw=1)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(genes)
    axes[1].set_xlabel("ROC-AUC Drop When Permuted (±1 SD)")
    axes[1].set_title("Test-Set Permutation Importance")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "interpretability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation():
    df = pd.read_csv(ABLATION_PATH).sort_values("cv_roc_auc_mean", ascending=True)
    palette = {1: "#94A3B8", 2: "#64748B", 3: "#3B6E8C", 4: "#C85A32"}
    colors = [palette[int(k)] for k in df["n_genes"]]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["cv_roc_auc_mean"], color=colors, alpha=0.9, height=0.68)
    ax.errorbar(
        df["cv_roc_auc_mean"],
        y_pos,
        xerr=df["cv_roc_auc_std"],
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.1,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["subset"])
    ax.set_xlim(max(0.5, df["cv_roc_auc_mean"].min() - 0.05), min(1.0, df["cv_roc_auc_mean"].max() + 0.03))
    ax.set_xlabel("5-Fold Stratified CV ROC-AUC (±1 SD)")
    ax.set_title("Gene Subset Ablation (All 15 Combinations)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evaluation and interpretability plots.")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    plot_distributions(args.data)
    plot_evaluation(report)
    plot_interpretability(report)
    plot_ablation()
    print(f"Saved 4 figures to {FIG_DIR}")
