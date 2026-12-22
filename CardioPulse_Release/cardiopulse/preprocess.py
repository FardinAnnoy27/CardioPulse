import numpy as np

_MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "inf", "-inf"}


def _is_missing(v):
    if v is None or type(v).__name__ == "NAType":
        return True
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v) or np.isinf(v))
    if isinstance(v, (int, np.integer)):
        return False
    return str(v).strip().lower() in _MISSING_TOKENS


def _parse_float_array(values, zero_as_nan=False):
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    for i, v in enumerate(values):
        if _is_missing(v):
            continue
        if isinstance(v, (bool, np.bool_)):
            out[i] = 1.0 if v else 0.0
            continue
        try:
            fv = float(v)
            if not (np.isinf(fv) or np.isnan(fv)):
                out[i] = fv
        except (TypeError, ValueError):
            return None
    if zero_as_nan:
        out[out == 0.0] = np.nan
    return out


def _as_numeric_fast(raw_col, zero_as_nan=False):
    dt = getattr(raw_col, "dtype", None)
    kind = getattr(dt, "kind", None)
    if kind in ("i", "u", "f"):
        arr = np.asarray(raw_col, dtype=np.float64).copy()
        arr[np.isinf(arr)] = np.nan
        if zero_as_nan:
            arr[arr == 0.0] = np.nan
        return arr
    if kind == "b":
        arr = np.asarray(raw_col, dtype=np.float64).copy()
        if zero_as_nan:
            arr[arr == 0.0] = np.nan
        return arr
    return _parse_float_array(raw_col, zero_as_nan=zero_as_nan)


def _encode_cat_codes(values, cat_to_id=None):
    """Single-pass category -> int32 code mapper (-1 for missing or unseen)."""
    n = len(values)
    if cat_to_id is None:
        cleaned = [None if _is_missing(v) else str(v).strip() for v in values]
        valid = [c for c in cleaned if c is not None]
        if not valid:
            return np.full(n, -1, dtype=np.int32), [], np.empty(0, dtype=np.int64)
        cats, counts = np.unique(valid, return_counts=True)
        cats = [str(c) for c in cats]
        cmap = {c: i for i, c in enumerate(cats)}
        codes = np.fromiter((-1 if v is None else cmap[v] for v in cleaned), dtype=np.int32, count=n)
        return codes, cats, counts

    def _map_one(v):
        if _is_missing(v):
            return -1
        return cat_to_id.get(str(v).strip(), -1)

    codes = np.fromiter((_map_one(v) for v in values), dtype=np.int32, count=n)
    return codes


class PulsePreprocessor:
    """Fast pure-NumPy tabular preprocessor (missing tokens, Inf, zero-as-NaN, auto categorical encoding)."""

    def __init__(
        self,
        max_onehot=10,
        high_card_encoding="target",
        zero_as_nan_cols=None,
        categorical_cols=None,
        add_missing_indicators=False,
    ):
        self.max_onehot = int(max_onehot)
        self.high_card_encoding = high_card_encoding
        self.zero_as_nan_cols = set(zero_as_nan_cols) if zero_as_nan_cols else set()
        self.categorical_cols = set(categorical_cols) if categorical_cols else set()
        self.add_missing_indicators = bool(add_missing_indicators)
        self.raw_feature_names_ = None
        self.n_raw_features_ = 0
        self.feature_names_ = None
        self.specs_ = []
        self.te_specs_ = []
        self.fitted_ = False

    def _extract(self, X, allow_1d=False):
        if isinstance(X, dict):
            if not self.fitted_:
                names = list(X.keys())
                return [[X[k]] for k in names], names
            return [[X.get(n, np.nan)] for n in self.raw_feature_names_], list(self.raw_feature_names_)

        if hasattr(X, "columns") and hasattr(X, "iloc"):
            names = [str(c) for c in X.columns]
            if self.fitted_ and all(n in names for n in self.raw_feature_names_):
                return [X[n].to_numpy(dtype=object) for n in self.raw_feature_names_], list(self.raw_feature_names_)
            return [X.iloc[:, j].to_numpy(dtype=object) for j in range(len(names))], names

        if hasattr(X, "index") and hasattr(X, "to_numpy") and getattr(X, "ndim", 0) == 1:
            idx_names = [str(c) for c in X.index]
            if self.fitted_ and all(n in idx_names for n in self.raw_feature_names_):
                return [[X[n]] for n in self.raw_feature_names_], list(self.raw_feature_names_)
            arr = X.to_numpy(dtype=object).reshape(1, -1)
            return [arr[:, j] for j in range(arr.shape[1])], [f"feature_{j}" for j in range(arr.shape[1])]

        arr = np.asarray(X, dtype=object)
        if allow_1d and arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {arr.shape}.")
        n_cols = arr.shape[1]
        names = (
            list(self.raw_feature_names_)
            if self.fitted_ and n_cols == self.n_raw_features_
            else [f"feature_{j}" for j in range(n_cols)]
        )
        return [arr[:, j] for j in range(n_cols)], names

    def fit_transform(self, X):
        cols, names = self._extract(X)
        self.raw_feature_names_ = list(names)
        self.n_raw_features_ = len(cols)
        self.specs_ = []
        self.te_specs_ = []
        out_cols = []
        out_names = []

        for j, (raw_col, name) in enumerate(zip(cols, names)):
            forced_cat = (name in self.categorical_cols) or (j in self.categorical_cols)
            zero_nan = (name in self.zero_as_nan_cols) or (j in self.zero_as_nan_cols)

            num_arr = None if forced_cat else _as_numeric_fast(raw_col, zero_as_nan=zero_nan)
            if num_arr is not None:
                valid = num_arr[~np.isnan(num_arr)]
                if len(valid) == 0 or float(np.min(valid)) == float(np.max(valid)):
                    continue
                self.specs_.append({"idx": j, "name": name, "kind": "num", "zero_nan": zero_nan})
                out_cols.append(num_arr)
                out_names.append(name)
                if self.add_missing_indicators and np.isnan(num_arr).any():
                    self.specs_.append({"idx": j, "name": name, "kind": "isna", "zero_nan": zero_nan})
                    out_cols.append(np.isnan(num_arr).astype(np.float64))
                    out_names.append(f"{name}_isna")
            else:
                codes, cats, counts = _encode_cat_codes(raw_col)
                if len(cats) <= 1:
                    continue
                valid_m = codes >= 0
                cmap = {c: i for i, c in enumerate(cats)}

                if len(cats) == 2:
                    vec = np.where(valid_m, codes.astype(np.float64), np.nan)
                    self.specs_.append({"idx": j, "name": name, "kind": "bin", "cat_to_id": cmap})
                    out_cols.append(vec)
                    out_names.append(f"{name}={cats[1]}")
                elif len(cats) <= self.max_onehot:
                    for ci, c in enumerate(cats):
                        vec = np.where(valid_m, (codes == ci).astype(np.float64), np.nan)
                        out_cols.append(vec)
                        out_names.append(f"{name}={c}")
                    self.specs_.append({"idx": j, "name": name, "kind": "onehot", "cat_to_id": cmap, "n_cats": len(cats)})
                elif self.high_card_encoding == "target":
                    vec = np.where(valid_m, codes.astype(np.float64), np.nan)
                    self.specs_.append({"idx": j, "name": name, "kind": "te", "cat_to_id": cmap, "n_cats": len(cats)})
                    out_cols.append(vec)
                    out_names.append(f"{name}_te")
                    self.te_specs_.append((len(out_cols) - 1, len(cats)))
                else:
                    freq_lookup = counts.astype(np.float64) / float(np.sum(counts))
                    vec = np.where(valid_m, freq_lookup[np.maximum(codes, 0)], np.nan)
                    self.specs_.append({"idx": j, "name": name, "kind": "freq", "cat_to_id": cmap, "freq_lookup": freq_lookup})
                    out_cols.append(vec)
                    out_names.append(f"{name}_freq")

                if self.add_missing_indicators and (~valid_m).any():
                    self.specs_.append({"idx": j, "name": name, "kind": "isna_cat", "cat_to_id": cmap})
                    out_cols.append((~valid_m).astype(np.float64))
                    out_names.append(f"{name}_isna")

        if not out_cols:
            raise ValueError("All input columns were constant or completely missing.")

        self.feature_names_ = out_names
        self.fitted_ = True
        return np.column_stack(out_cols).astype(np.float64)

    def transform(self, X, allow_1d=False):
        if not self.fitted_:
            raise RuntimeError("PulsePreprocessor must be fitted before transform().")
        cols, _ = self._extract(X, allow_1d=allow_1d)
        if len(cols) != self.n_raw_features_:
            raise ValueError(f"Expected {self.n_raw_features_} raw features, got {len(cols)}.")

        out_cols = []
        num_cache = {}
        cat_cache = {}

        for sp in self.specs_:
            j = sp["idx"]
            kind = sp["kind"]
            if kind in ("num", "isna"):
                key = (j, sp.get("zero_nan", False))
                if key not in num_cache:
                    arr = _as_numeric_fast(cols[j], zero_as_nan=sp.get("zero_nan", False))
                    if arr is None:
                        arr = np.full(len(cols[j]), np.nan, dtype=np.float64)
                    num_cache[key] = arr
                arr = num_cache[key]
                out_cols.append(np.isnan(arr).astype(np.float64) if kind == "isna" else arr)
            else:
                if j not in cat_cache:
                    cat_cache[j] = _encode_cat_codes(cols[j], cat_to_id=sp["cat_to_id"])
                codes = cat_cache[j]
                valid_m = codes >= 0
                if kind == "bin" or kind == "te":
                    out_cols.append(np.where(valid_m, codes.astype(np.float64), np.nan))
                elif kind == "onehot":
                    for ci in range(sp["n_cats"]):
                        out_cols.append(np.where(valid_m, (codes == ci).astype(np.float64), np.nan))
                elif kind == "freq":
                    fl = sp["freq_lookup"]
                    out_cols.append(np.where(valid_m, fl[np.maximum(codes, 0)], np.nan))
                elif kind == "isna_cat":
                    out_cols.append((~valid_m).astype(np.float64))

        return np.column_stack(out_cols).astype(np.float64)
