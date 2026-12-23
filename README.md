# CardioPulse

[![PyPI](https://img.shields.io/pypi/v/cardiopulse)](https://pypi.org/project/cardiopulse/) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FardinAnnoy27/CardioPulse/blob/main/demo.ipynb) [![HF Space](https://img.shields.io/badge/Demo-HF%20Static%20Space-yellow)](https://huggingface.co/spaces/Fardinevneayub/CardioPulse)

> **Try it live:** [Open in Colab](https://colab.research.google.com/github/FardinAnnoy27/CardioPulse/blob/main/demo.ipynb) · [HF Browser Demo](https://huggingface.co/spaces/Fardinevneayub/CardioPulse) · Streamlit Cloud: deploy `streamlit_app.py` and replace this link with your `*.streamlit.app` URL.

**Zero-dependency pure-NumPy tabular machine learning library** built from scratch — combining histogram-binned Random Forest, 2nd-order Gradient Boosting (with histogram subtraction), L2 Logistic Regression, monotonic Platt Calibration, native `NaN` routing, automatic mixed-type preprocessing, and **exact additive per-sample explanations**.

> **Dependency:** `numpy` only (no scikit-learn, no XGBoost, no LightGBM, no pandas required).

## Key Features

- **Fast Pure-NumPy Engine:** Pre-computed skew/zero-inflated aware `uint8` histogram bins (Fortran-contiguous), LightGBM-style **histogram subtraction**, and fast binned OOF scoring.
- **Native Missing Values (`NaN`):** Learns the optimal left/right branch direction for missing values at every split without median imputation.
- **Automatic Preprocessing:** Handles numeric/categorical mixes, dirty missing tokens (`"?"`, `"NA"`, `"null"`, `±Inf`), constant column drops, one-hot encoding, and leak-free inner-OOF smoothed target encoding for high-cardinality categories.
- **Imbalance & Calibration:** Automatic damped class weighting under severe imbalance (`>= 5:1`), internal OOF blending across the three sub-engines, pure-NumPy Platt logit calibration, and automatic Accuracy / F1 / Youden threshold selection.
- **Exact Explanations:** `explain()` and `explain_patient()` return exact additive probability contributions (`baseline + sum(impacts) == prediction`, max numerical error `2.67e-16` on UCI Heart and `2.22e-16` on OpenML Adult).

## Quickstart

```bash
pip install cardiopulse
```

```python
from cardiopulse import CardioPulse, classification_report

model = CardioPulse(zero_as_nan_cols=["trestbps", "chol", "thalach"])
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)
preds = model.predict(X_test)  # uses auto-tuned threshold
print(classification_report(y_test, preds, probs))

# Exact per-patient explanation (supports missing values directly)
info = model.explain_patient(X_test.iloc[0])
print(info["risk_percent"], info["top_factors"][:5])
```

## Benchmarks (Verified on This Release)

### 1. UCI Heart Disease (920 patients, 4 hospitals, 5-fold Stratified CV)

| Model | Time(s) | Thr | Acc | Rec | F1 | ROC-AUC | PR-AUC | LogLoss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CardioPulse (pure NumPy) | 20.12 | 0.5 | 0.8283 | 0.8527 | 0.846 | 0.9004 | 0.9022 | 0.3948 | 0.1228 |
| XGBoost (official) | 0.77 | 0.5 | 0.825 | 0.8468 | 0.8426 | 0.8938 | 0.8931 | 0.407 | 0.1259 |
| HistGB (sklearn) | 0.26 | 0.5 | 0.8207 | 0.8468 | 0.8393 | 0.8914 | 0.895 | 0.4117 | 0.1285 |

### 2. OpenML Adult (48,842 rows, mixed categorical + numeric, fair `TargetEnc` baselines)

| Model | Time(s) | Thr | Acc | Rec | F1 | ROC-AUC | PR-AUC | LogLoss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CardioPulse (thr=0.50) | 34.77 | 0.5 | 0.8742 | 0.6454 | 0.7106 | 0.9258 | 0.8251 | 0.2813 | 0.0892 |
| CardioPulse (F1*=0.37) | 34.77 | 0.37 | 0.8641 | 0.7399 | 0.7226 | 0.9258 | 0.8251 | 0.2813 | 0.0892 |
| XGBoost (TargetEnc) | 0.9 | 0.5 | 0.8771 | 0.6377 | 0.7129 | 0.927 | 0.8279 | 0.2806 | 0.0886 |
| HistGB (TargetEnc) | 0.71 | 0.5 | 0.8761 | 0.6399 | 0.712 | 0.9269 | 0.8281 | 0.2808 | 0.0888 |

### 3. Synthetic Imbalance Stress Test (10,000 rows, ~9.2% positive, 10% random `NaN`)

| Model | Time(s) | Thr | Acc | Rec | F1 | ROC-AUC | PR-AUC | LogLoss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CardioPulse (F1*=0.23) | 6.05 | 0.23 | 0.8904 | 0.3668 | 0.3801 | 0.8195 | 0.3482 | 0.2445 | 0.0708 |
| CardioPulse (thr=0.50) | 6.05 | 0.5 | 0.9108 | 0.0873 | 0.1521 | 0.8195 | 0.3482 | 0.2445 | 0.0708 |
| XGBoost (thr=0.50) | 0.13 | 0.5 | 0.9108 | 0.0742 | 0.1323 | 0.8301 | 0.3505 | 0.2428 | 0.0705 |
| HistGB (thr=0.50) | 0.09 | 0.5 | 0.9096 | 0.0611 | 0.1102 | 0.8234 | 0.3355 | 0.245 | 0.0711 |

## Honest Limitations & Data Audit

- **Pure NumPy vs C++ Speed:** CardioPulse is a transparent, readable Python/NumPy library — C++/CUDA libraries like `XGBoost` and `HistGradientBoosting` remain significantly faster on wall-clock training time.
- **UCI Missingness Shortcut Audit**: On the combined 920-patient UCI dataset, the four hospital cohorts have very different disease rates (`36.1%`–`93.5%`) and missing-test rates (`ca` 66.4%, `thal` 52.8%). A model using **only `NaN` flags (zero medical values)** achieves `~0.749` ROC-AUC on random CV, explaining why Leave-One-Hospital-Out AUC (`~0.80`) is lower than random 5-fold CV (`~0.90`).
- **Not a Medical Device:** Any included heart disease demo model is strictly for **research, education, and benchmarking** — never for clinical diagnosis or patient decisions.

## Run Tests

```bash
python tests/test_cardiopulse.py
```

## License

MIT

## Citation

If you use **CardioPulse** in your thesis, paper, or project, please cite:

```bibtex
@software{cardiopulse_2026,
  author  = {FardinAnnoy27},
  title   = {CardioPulse: Pure-NumPy Tabular ML Ensemble with Native NaN Routing and Exact Additive Explanations},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/FardinAnnoy27/CardioPulse},
  note    = {PyPI package: https://pypi.org/project/cardiopulse/1.0.0/}
}
```
