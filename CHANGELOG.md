# Changelog

## [1.1.0] - 2026-12-25

### Performance
- **Preprocess fast path:** Preserved numeric NumPy/Pandas dtypes instead of forcing `dtype=object`, removing row-by-row Python parsing loops.
- **Vectorized 2D histograms & flat tree arrays:** Replaced per-feature double `cumsum` and recursive dict traversal with 2D `.cumsum(axis=1)`, `total - left` subtraction, histogram subtraction in both `GradPulse` and `ForestPulse`, duplicate-folded bootstrap multiplicity weights, and stack-based flat NumPy array inference.
- **Verified speedup (24k train / 6k test, `max_bins=128`):** `fit()` `27.79s -> 12.68s` (2.19x faster), `predict_proba(6k)` `0.482s -> 0.110s` (4.38x faster), `explain(6k)` `0.574s -> 0.280s` (2.05x faster), Python calls `6.29M -> 1.56M`.

### Added
- **Safe zero-pickle `.npz` serialization:** `save()` / `load()` now write JSON metadata + NumPy arrays (`allow_pickle=False` by default). Legacy `.pkl` requires explicit `allow_pickle=True` and warns on save.
- **Missingness attribution audit:** `explain(..., return_missing=True)` and `explain_patient()["missing_impact_pct"]` isolate how much native `NaN` routing contributed to a prediction.
- **Optional Isotonic calibration (PAVA):** Added `IsotonicCalibrator` and `calibration_method="platt" | "isotonic" | "none"` with exact secant attribution pass-through.
- **Pure-NumPy CV & calibration metrics:** Added `StratifiedKFold`, `GroupKFold` (Leave-One-Group-Out), `ece_score`, and vectorized `roc_auc_score` with exact tie handling; added `"ece"` to `classification_report`.
- **API & weighting upgrades:** Added `sample_weight` support across ensemble/sub-engines, `get_params()`, `set_params()`, `score()`, and strict input validation.
- **Expanded tests & CI:** Grew `pytest` suite from 2 to 16 tests and added GitHub Actions CI.

### Fixed
- Single corrupt string in a numeric column during `transform()` now becomes `NaN` instead of wiping the entire column.
- Integer Pandas DataFrame column alignment (`KeyError`) fixed via `raw_col_keys_`.
- Canonicalized numeric category strings to eliminate `int` (`1`) vs `float` (`1.0`) drift.
- Respected small `n_rounds < 10` during early stopping and caught `ZeroDivisionError` on zero-sum manual `weights`.
- Synced `pyproject.toml`, `README.md`, and `CITATION.cff` to `AGPL-3.0-only` matching `LICENSE` and `NOTICE`.
- Fixed tilde strikethrough rendering and placeholder Streamlit URL in `README.md`.

## [1.0.0] - 2026-12-22
- Initial pure-NumPy PyPI release (`ForestPulse`, `GradPulse`, `LinearPulse`, `PlattCalibrator`, `PulsePreprocessor`, exact additive explanations).
