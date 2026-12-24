# CardioPulse

[![PyPI](https://img.shields.io/pypi/v/cardiopulse)](https://pypi.org/project/cardiopulse/) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FardinAnnoy27/CardioPulse/blob/main/demo.ipynb) [![HF Space](https://img.shields.io/badge/Demo-HF%20Static%20Space-yellow)](https://huggingface.co/spaces/Fardinevneayub/CardioPulse) [![Streamlit](https://img.shields.io/badge/Demo-Streamlit%20App-red)](https://cardiopulse-ml.streamlit.app)

> **Try it live:** [Open in Colab](https://colab.research.google.com/github/FardinAnnoy27/CardioPulse/blob/main/demo.ipynb) · [HF Browser Demo](https://huggingface.co/spaces/Fardinevneayub/CardioPulse) · [Streamlit App](https://cardiopulse-ml.streamlit.app)

**Zero-dependency pure-NumPy tabular machine learning library** built from scratch — combining histogram-binned Random Forest, 2nd-order Gradient Boosting (with histogram subtraction), L2 Logistic Regression, monotonic Platt / Isotonic calibration, native `NaN` routing, automatic mixed-type preprocessing, safe zero-pickle `.npz` serialization, and **exact additive per-sample explanations**.

> **Core Dependency:** `numpy>=1.23` only (no scikit-learn, no XGBoost, no LightGBM, no pandas required; optional Pandas DataFrame input supported).

## Key Features (v1.1.0)

- **Fast Pure-NumPy Engine:** Dtype-preserving fast preprocessing, flat NumPy tree arrays, 2D histogram `.cumsum(axis=1)` with `total - left` subtraction, histogram subtraction in **both** `GradPulse` and `ForestPulse`, and multiplicity-weighted bootstrap deduplication.
- **Native Missing Values (`NaN`) & Audit:** Learns the optimal left/right branch direction for missing values at every split without median imputation, and reports `missing_impact_pct` (exact contribution from missing-value routing).
- **Automatic Preprocessing:** Handles mixed numeric/categorical inputs, dirty missing tokens (`"?"`, `"NA"`, `"null"`, `±Inf`), stray corrupt tokens during `transform()`, integer DataFrame columns, constant column drops, one-hot encoding, frequency encoding, and leak-free inner-OOF smoothed target encoding.
- **Imbalance, Weights & Calibration:** Automatic damped class weighting (`>= 5:1`), `sample_weight` support, internal OOF blending, pure-NumPy **Platt** (default) or **Isotonic (PAVA)** calibration, `ece_score`, and automatic Accuracy / F1 / Youden threshold selection.
- **Pure-NumPy CV & Metrics:** Built-in `StratifiedKFold`, `GroupKFold` (Leave-One-Group-Out), vectorized `roc_auc_score`, `pr_auc_score`, `brier_score`, `log_loss_score`, `ece_score`, and `classification_report`.
- **Safe Zero-Pickle I/O:** `save("model.npz")` and `load("model.npz")` serialize models using JSON metadata + NumPy arrays (`allow_pickle=False` by default). Legacy `.pkl` files require explicit `allow_pickle=True`.
- **Exact Explanations:** `explain()` and `explain_patient()` return exact additive probability contributions (`baseline + sum(impacts) == prediction`, numerical error approx. `2.2e-16` to `2.7e-16`).

## Quickstart

```bash
pip install -U cardiopulse

Pure-NumPy tabular ML ensemble (`numpy>=1.23` only) — faster engine, safe zero-pickle `.npz` I/O, optional Isotonic calibration, pure-NumPy CV splitters, and missingness routing audit.

Install: `pip install -U cardiopulse==1.1.0` · PyPI: https://pypi.org/project/cardiopulse/1.1.0/

### Highlights
- **Speedup (24k train / 6k test, `max_bins=128`):** `fit()` `27.79s → 12.68s` (2.19x), `predict_proba(6k)` `0.482s → 0.110s` (4.38x), `explain(6k)` `0.574s → 0.280s` (2.05x), Python calls `6.29M → 1.56M`. Exact parity: ROC-AUC `0.8034`, Accuracy `0.7343`, LogLoss `0.5271`, ECE `0.0112`, attr err `2.36e-16`.
- **Safe `.npz` Serialization:** `save()` / `load()` use JSON metadata + NumPy arrays (`allow_pickle=False` by default). Legacy `.pkl` requires explicit `allow_pickle=True`.
- **Missingness Attribution Audit:** `explain(..., return_missing=True)` and `explain_patient()["missing_impact_pct"]`.
- **Calibration & Metrics:** Added `IsotonicCalibrator` (`calibration_method="platt" | "isotonic" | "none"`), `ece_score`, vectorized `roc_auc_score`, `StratifiedKFold`, and `GroupKFold`.
- **UCI Heart 920 CV:** 5-Fold Stratified (`platt`) ROC-AUC `0.8963` / ECE `0.0279` (`14.41s`); `isotonic` ROC-AUC `0.8924` / ECE `0.0244` (`13.83s`); Leave-One-Hospital-Out `GroupKFold` (`platt`) ROC-AUC `0.8382` / ECE `0.0630` (`11.75s`).
- **API & Fixes:** `sample_weight`, `get_params()`, `set_params()`, `score()`, corrupt-token `transform()` safety, integer DataFrame columns, `int`/`float` category canonicalization, small `n_rounds < 10`, zero-sum `weights` validation, `AGPL-3.0-only` metadata sync, and 16/16 passing `pytest` tests.
