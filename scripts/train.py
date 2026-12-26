import argparse
import itertools
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fetch_geo import DEFAULT_OUT, GENES, TARGET, load_cohort  # noqa: E402

RESULTS_DIR = ROOT / "results"
MODEL_PATH = RESULTS_DIR / "model.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.json"
ABLATION_PATH = RESULTS_DIR / "ablation.csv"

SEED = 42
OOD_Z_LIMIT = 3.0


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / max(tn + fp, 1)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
    }


def bootstrap_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 500) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    keys = ("roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier")
    collected = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = eval_metrics(yt, y_prob[idx])
        for k in keys:
            collected[k].append(m[k])

    return {
        k: {
            "ci_low": round(float(np.percentile(v, 2.5)), 4),
            "ci_high": round(float(np.percentile(v, 97.5)), 4),
        }
        for k, v in collected.items()
    }


def bootstrap_coefficients(pipe: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, n_boot: int = 500) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(X_train)
    X_arr = X_train.to_numpy()
    y_arr = y_train.to_numpy()
    coefs = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y_arr[idx]
        if len(np.unique(ys)) < 2:
            continue
        est = clone(pipe)
        est.fit(X_arr[idx], ys)
        coefs.append(est.named_steps["clf"].coef_[0])

    arr = np.vstack(coefs)
    return {
        g: {
            "mean": round(float(arr[:, i].mean()), 4),
            "ci_low": round(float(np.percentile(arr[:, i], 2.5)), 4),
            "ci_high": round(float(np.percentile(arr[:, i], 97.5)), 4),
        }
        for i, g in enumerate(X_train.columns)
    }


def run_ablation(X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold, best_c: float) -> pd.DataFrame:
    rows = []
    for k in range(1, len(GENES) + 1):
        for subset in itertools.combinations(GENES, k):
            cols = list(subset)
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=SEED)),
            ])
            scores = cross_val_score(pipe, X_train[cols], y_train, cv=cv, scoring="roc_auc")
            rows.append({
                "subset": " + ".join(cols),
                "n_genes": k,
                "cv_roc_auc_mean": round(float(scores.mean()), 4),
                "cv_roc_auc_std": round(float(scores.std()), 4),
            })
    return pd.DataFrame(rows).sort_values(["cv_roc_auc_mean", "n_genes"], ascending=[False, True]).reset_index(drop=True)


def predict_with_explanation(sample: dict, bundle: dict) -> dict:
    """Predict SLE score and return exact standardized linear log-odds contributions + Z-score OOD check."""
    pipe = bundle["pipeline"]
    features = bundle["features"]
    df_in = pd.DataFrame([[float(sample[g]) for g in features]], columns=features)

    score = float(pipe.predict_proba(df_in)[0, 1])
    pred = "SLE" if score >= 0.5 else "Healthy"

    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]
    x = df_in.to_numpy(dtype=float)[0]
    z = (x - scaler.mean_) / scaler.scale_
    weights = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    # Exact additive contribution in log-odds space: logit(p) = intercept + sum(w_j * z_j)
    contribs = weights * z
    log_odds = float(intercept + contribs.sum())

    flagged = [g for g, zj in zip(features, z) if abs(float(zj)) > OOD_Z_LIMIT]

    return {
        "prediction": pred,
        "score": round(score, 4),
        "log_odds": round(log_odds, 4),
        "base_log_odds": round(intercept, 4),
        "contributions": {
            g: {
                "value": round(float(v), 4),
                "z_score": round(float(zj), 4),
                "log_odds_delta": round(float(c), 4),
            }
            for g, v, zj, c in zip(features, x, z, contribs)
        },
        "is_ood": len(flagged) > 0,
        "ood_genes": flagged,
    }


def get_candidates() -> dict:
    return {
        "logistic_regression": (
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
            {"clf__C": [0.1, 0.5, 1.0, 5.0, 10.0]},
        ),
        "random_forest": (
            Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=100, random_state=SEED))]),
            {"clf__max_depth": [3, 5, None]},
        ),
        "hist_gradient_boosting": (
            Pipeline([("scaler", StandardScaler()), ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
            {"clf__max_depth": [2, 3], "clf__learning_rate": [0.05, 0.1]},
        ),
        "rbf_svm": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=SEED))]),
            {"clf__C": [0.5, 1.0, 5.0]},
        ),
    }


def train(
    data_path: Path = DEFAULT_OUT,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    ablation_path: Path = ABLATION_PATH,
    n_boot: int = 500,
) -> dict:
    df = load_cohort(data_path)
    X, y = df[GENES], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    models_summary = {}
    fitted = {}
    test_probs = {}

    for name, (pipe, grid) in get_candidates().items():
        # Nested CV prevents hyperparameter selection from leaking into CV score
        nested = GridSearchCV(pipe, grid, cv=inner_cv, scoring="roc_auc", n_jobs=1)
        nested_scores = cross_val_score(nested, X_train, y_train, cv=outer_cv, scoring="roc_auc", n_jobs=1)

        search = GridSearchCV(pipe, grid, cv=inner_cv, scoring="roc_auc", n_jobs=1)
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        probs = best_pipe.predict_proba(X_test)[:, 1]

        fitted[name] = best_pipe
        test_probs[name] = probs
        models_summary[name] = {
            "best_params": search.best_params_,
            "nested_cv_auc_mean": round(float(nested_scores.mean()), 4),
            "nested_cv_auc_std": round(float(nested_scores.std()), 4),
            "test": eval_metrics(y_test.to_numpy(), probs),
        }

    primary = "logistic_regression"
    lr_pipe = fitted[primary]
    lr_probs = test_probs[primary]
    best_c = float(models_summary[primary]["best_params"]["clf__C"])

    test_cis = bootstrap_metrics(y_test.to_numpy(), lr_probs, n_boot=n_boot)
    coef_cis = bootstrap_coefficients(lr_pipe, X_train, y_train, n_boot=n_boot)
    perm = permutation_importance(lr_pipe, X_test, y_test, scoring="roc_auc", n_repeats=50, random_state=SEED)
    perm_summary = {
        g: {"mean_drop": round(float(m), 4), "std": round(float(s), 4)}
        for g, m, s in zip(GENES, perm.importances_mean, perm.importances_std)
    }
    ablation_df = run_ablation(X_train, y_train, outer_cv, best_c)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": lr_pipe,
            "features": GENES,
            "best_params": models_summary[primary]["best_params"],
            "dataset": data_path.name,
            "ood_z_limit": OOD_Z_LIMIT,
        },
        model_path,
    )

    report = {
        "dataset": {
            "file": data_path.name,
            "n_total": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_sle": int((y == 1).sum()),
            "n_healthy": int((y == 0).sum()),
        },
        "primary_model": primary,
        "models": models_summary,
        "bootstrap_95ci": test_cis,
        "coefficients_95ci": coef_cis,
        "permutation_importance": perm_summary,
        "test_predictions": {
            "y_test": y_test.to_numpy().tolist(),
            "probs": {k: [round(float(p), 6) for p in v] for k, v in test_probs.items()},
        },
    }

    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ablation_df.to_csv(ablation_path, index=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate SLE ISG classifiers.")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    res = train(data_path=args.data)
    m = res["models"][res["primary_model"]]["test"]
    cv = res["models"][res["primary_model"]]
    print(
        f"Logistic Regression | Nested CV AUC={cv['nested_cv_auc_mean']:.4f} ± {cv['nested_cv_auc_std']:.4f} "
        f"| Test AUC={m['roc_auc']:.4f} | F1={m['f1']:.4f} | Brier={m['brier']:.4f}"
    )
