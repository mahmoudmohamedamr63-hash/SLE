import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fetch_geo import GENES, TARGET, clean_cohort, simulate_cohort  # noqa: E402
from train import predict_with_explanation, train  # noqa: E402


def test_cohort_generation_and_schema(tmp_path: Path):
    csv_path = tmp_path / "cohort.csv"
    df = simulate_cohort(n_samples=200, seed=7, out_path=csv_path)

    assert csv_path.exists()
    assert len(df) == 200
    assert (df[TARGET] == 1).sum() == 100
    assert set(GENES + [TARGET]).issubset(df.columns)
    assert "SLEDAI_Score" not in df.columns


def test_clean_cohort_normalizes_labels():
    raw = pd.DataFrame({
        "IFIT3": [6.5, 9.2, 6.8, 9.4],
        "IFIH1": [7.0, 8.8, 7.1, 9.0],
        "CXCL10": [5.6, 8.3, 5.9, 8.5],
        "STAT2": [7.4, 9.1, 7.5, 9.2],
        "Label": ["Healthy", "SLE", "healthy", "sle"],
    })
    cleaned = clean_cohort(raw)
    assert cleaned[TARGET].tolist() == [0, 1, 0, 1]


def test_clean_cohort_rejects_missing_gene():
    bad = pd.DataFrame({"IFIT3": [6.5, 9.0], "Label": [0, 1]})
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_cohort(bad)


def test_training_explanations_and_ood(tmp_path: Path):
    csv_path = tmp_path / "cohort.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    ablation_path = tmp_path / "ablation.csv"

    df = simulate_cohort(n_samples=240, seed=11, out_path=csv_path)
    report = train(
        data_path=csv_path,
        model_path=model_path,
        metrics_path=metrics_path,
        ablation_path=ablation_path,
        n_boot=100,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert len(pd.read_csv(ablation_path)) == 15

    auc = report["models"]["logistic_regression"]["test"]["roc_auc"]
    assert 0.80 <= auc < 1.0

    bundle = joblib.load(model_path)

    sample = {g: float(df[g].iloc[0]) for g in GENES}
    out = predict_with_explanation(sample, bundle)
    total = out["base_log_odds"] + sum(v["log_odds_delta"] for v in out["contributions"].values())
    assert abs(total - out["log_odds"]) < 1e-2

    ood_out = predict_with_explanation({g: 20.0 for g in GENES}, bundle)
    assert ood_out["is_ood"] is True
    assert len(ood_out["ood_genes"]) == 4
