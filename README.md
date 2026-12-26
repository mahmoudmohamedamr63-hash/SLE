# SLE 4-Gene Interferon Classifier

Binary classification of Systemic Lupus Erythematosus (SLE) using four Type I interferon-stimulated genes (`IFIT3`, `IFIH1`, `CXCL10`, `STAT2`), with leakage-free nested cross-validation, ablation testing across all gene subsets, per-sample log-odds explanations, and a Streamlit app.

*Not clinically validated. This is a research and ML portfolio project and should not be used for medical diagnosis.*

## Motivation and setup

Most SLE patients show an elevated Type I interferon gene signature, and `IFIT3`, `IFIH1`, `CXCL10`, and `STAT2` are four standard markers in that pathway.

A common mistake in clinical ML repos is mixing expression data with post-diagnosis clinical indices like `SLEDAI`, which leaks the target and inflates accuracy to ~100%. This repo intentionally trains only on the four gene expression values and keeps all preprocessing (`StandardScaler`) inside scikit-learn pipelines so validation folds never leak into scaling.

The repository includes a `GEOparse` script (`scripts/fetch_geo.py`) to pull and aggregate real microarray cohorts from NCBI GEO (such as `GSE61635`). To keep the repo reproducible offline and in CI without committing raw third-party patient data, the default `data/sle_cohort.csv` (600 samples: 300 SLE, 300 Healthy) is a simulated log2 benchmark that includes realistic biological overlap (an IFN-low SLE subgroup and mild IFN noise in healthy controls).

## Model comparison

Models were evaluated on a stratified 80/20 split (480 train, 120 test) with nested cross-validation (5 outer folds, 3 inner folds for hyperparameter search).

| Model | Nested 5-Fold CV AUC | Test ROC-AUC | Test PR-AUC | F1 | Sensitivity | Specificity | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8418 ± 0.0403** | **0.9181** | **0.9241** | **0.8480** | **0.8833** | **0.8000** | **0.1226** |
| SVM (RBF) | 0.8294 ± 0.0361 | 0.8914 | 0.8953 | 0.8475 | 0.8333 | 0.8667 | 0.1223 |
| Random Forest | 0.8275 ± 0.0338 | 0.8950 | 0.9103 | 0.7652 | 0.7333 | 0.8167 | 0.1325 |
| HistGradientBoosting | 0.8228 ± 0.0215 | 0.8858 | 0.9003 | 0.7928 | 0.7333 | 0.8833 | 0.1319 |

Logistic Regression (`C=1.0`) was selected as the final model. It leads on nested CV, stays well calibrated (Brier = 0.1226), and makes every prediction directly explainable as a sum of standardized feature weights (`w_j * z_j`).

95% bootstrap confidence intervals on the held-out test set (500 resamples): ROC-AUC `[0.866, 0.962]`, PR-AUC `[0.867, 0.967]`, F1 `[0.772, 0.911]`.

![Evaluation curves](figures/evaluation.png)

## Interpretability and ablation

All four standardized weights remain positive across bootstrap resamples, and shuffling any individual gene drops held-out ROC-AUC. Running 5-fold CV over all 15 non-empty gene subsets (`results/ablation.csv`) shows that the best single gene (`CXCL10`) reaches 0.7985 CV AUC, while combining the full panel brings it up to 0.8408.

![Interpretability](figures/interpretability.png)

![Ablation study](figures/ablation.png)

![Distributions](figures/distributions.png)

## Running locally

```bash
pip install -r requirements.txt

# 1. Generate the benchmark cohort (or pull a real GEO series below)
python scripts/fetch_geo.py --simulate

# 2. Train models, run nested CV + ablation, and save results
python scripts/train.py

# 3. Regenerate plots
python scripts/plot_results.py

# 4. Launch the interactive explorer
streamlit run app.py
```

To run the same pipeline on a real public NCBI GEO SLE cohort:

```bash
pip install GEOparse
python scripts/fetch_geo.py --geo GSE61635 --out data/gse61635.csv
python scripts/train.py --data data/gse61635.csv
python scripts/plot_results.py --data data/gse61635.csv
```

Run tests:

```bash
pytest -v
```

## Repo layout

```text
SLE/
├── scripts/
│   ├── fetch_geo.py       # NCBI GEO probe-to-gene extractor + offline benchmark generator
│   ├── train.py           # Nested CV, model comparison, bootstrap CIs, 15-subset ablation
│   └── plot_results.py    # Generates the 4 figures in figures/
├── app.py                 # Standalone Streamlit UI with per-gene log-odds chart and OOD check
├── data/sle_cohort.csv    # Default 600-sample cohort
├── results/               # Saved model pipeline, metrics.json, ablation.csv
├── figures/               # Evaluation, interpretability, ablation, and distribution plots
└── tests/test_pipeline.py # Unit tests for schema, training, additive explanations, and OOD
```

## Limitations

- The committed model is trained on the synthetic benchmark cohort until replaced with a downloaded GEO dataset and validated on an independent external cohort.
- Type I interferon genes also rise during viral infections and other autoimmune diseases, so a 4-gene panel alone cannot establish clinical specificity.
- Out-of-distribution checks flag inputs where any gene falls outside 3 standard deviations of the training distribution (`|z| > 3`), which catches extreme extrapolation but does not guarantee reliability on unseen platforms or normalization scales.
