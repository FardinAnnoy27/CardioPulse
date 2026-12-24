import math
import numpy as np

_MISSING_TOKENS = frozenset({"", "?", "na", "n/a", "nan", "none", "null", "inf", "-inf"})


def _is_missing(v):
    if v is None:
        return True
    t = type(v)
    if t is float:
        return not math.isfinite(v)
    if t is int or t is bool:
        return False
    if t is str:
        return v.strip().lower() in _MISSING_TOKENS
    if t.__name__ == "NAType":
        return True
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (float, np.floating)):
        return not math.isfinite(float(v))
    if isinstance(v, (int, np.integer)):
        return False
    return str(v).strip().lower() in _MISSING_TOKENS


def _canon_cat(v):
    """Canonicalize category value (None if missing); prevents int 1 vs float 1.0 drift."""
    if v is None:
        return None
    t = type(v)
    if t is str:
        s = v.strip()
        return None if s.lower() in _MISSING_TOKENS else s
    if t is bool:
        return "True" if v else "False"
    if t is int:
        return str(v)
    if t is float:
        if not math.isfinite(v):
            return None
        return str(int(v)) if v.is_integer() else str(v)
    if t.__name__ == "NAType":
        return None
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not math.isfinite(fv):
            return None
        return str(int(fv)) if fv.is_integer() else str(fv)
    s = str(v).strip()
    return None if s.lower() in _MISSING_TOKENS else s


def _series_to_1d(s):
    """Extract pandas Series without destroying numeric dtypes."""
    dt = getattr(s, "dtype", None)
    kind = getattr(dt, "kind", None)
    if kind in ("i", "u", "f", "b"):
        return s.to_numpy(copy=False)
    dt_name = str(dt).lower()
    if dt_name.startswith(("int", "uint", "float", "bool")):
        try:
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            pass
    try:
        return s.to_numpy(dtype=object, na_value=None)
    except TypeError:
        return s.to_numpy(dtype=object)


def _parse_float_array(values, zero_as_nan=False, strict=False):
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    missing_tokens = _MISSING_TOKENS
    isfinite = math.isfinite

    for i, v in enumerate(values):
        if v is None:
            continue
        t = type(v)
        if t is float:
            if isfinite(v):
                out[i] = v
            continue
        if t is int:
            out[i] = float(v)
            continue
        if t is bool:
            out[i] = 1.0 if v else 0.0
            continue
        if t is str:
            s = v.strip()
            if s.lower() in missing_tokens:
                continue
            try:
                fv = float(s)
                if isfinite(fv):
                    out[i] = fv
            except ValueError:
                if not strict:
                    return None
            continue
        if t.__name__ == "NAType":
            continue
        if isinstance(v, (bool, np.bool_)):
            out[i] = 1.0 if v else 0.0
            continue
        if isinstance(v, (int, np.integer)):
            out[i] = float(v)
            continue
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            if isfinite(fv):
                out[i] = fv
            continue
        if _is_missing(v):
            continue
        try:
            fv = float(v)
            if isfinite(fv):
                out[i] = fv
        except (TypeError, ValueError):
            if not strict:
                return None

    if zero_as_nan:
        out[out == 0.0] = np.nan
    return out


def _as_numeric_fast(raw_col, zero_as_nan=False, strict=False):
    dt = getattr(raw_col, "dtype", None)
    kind = getattr(dt, "kind", None)
    if kind in ("i", "u", "f"):
        arr = np.asarray(raw_col, dtype=np.float64)
        copied = False
        bad = np.isinf(arr)
        if bad.any():
            arr = arr.copy()
            copied = True
            arr[bad] = np.nan
        if zero_as_nan:
            zm = arr == 0.0
            if zm.any():
                if not copied:
                    arr = arr.copy()
                arr[zm] = np.nan
        return arr
    if kind == "b":
        arr = np.asarray(raw_col, dtype=np.float64)
        if zero_as_nan:
            zm = arr == 0.0
            if zm.any():
                arr = arr.copy()
                arr[zm] = np.nan
        return arr
    return _parse_float_array(raw_col, zero_as_nan=zero_as_nan, strict=strict)


def _encode_cat_codes(values, cat_to_id=None):
    """Fast single-pass category -> int32 code mapper (-1 for missing or unseen)."""
    n = len(values)
    is_str_arr = isinstance(values, np.ndarray) and values.dtype.kind in ("U", "S")

    if cat_to_id is None:
        if n == 0:
            return np.empty(0, dtype=np.int32), [], np.empty(0, dtype=np.int64)
        if is_str_arr:
            raw_vals = values.astype(str) if values.dtype.kind == "S" else values
            uniq, inv = np.unique(raw_vals, return_inverse=True)
            canon_u = [_canon_cat(str(u)) for u in uniq]
            valid_cats = sorted({c for c in canon_u if c is not None})
            if not valid_cats:
                return np.full(n, -1, dtype=np.int32), [], np.empty(0, dtype=np.int64)
            cmap = {c: i for i, c in enumerate(valid_cats)}
            remap = np.fromiter(
                (-1 if c is None else cmap[c] for c in canon_u),
                dtype=np.int32,
                count=len(canon_u),
            )
            codes = remap[inv]
            valid_codes = codes[codes >= 0]
            counts = np.bincount(valid_codes, minlength=len(valid_cats))
            return codes, valid_cats, counts

        seen = {}
        cleaned = [None] * n
        valid_set = set()
        for i, v in enumerate(values):
            try:
                c = seen[v]
            except KeyError:
                c = _canon_cat(v)
                seen[v] = c
            except TypeError:
                c = _canon_cat(v)
            if c is not None:
                cleaned[i] = c
                valid_set.add(c)
        if not valid_set:
            return np.full(n, -1, dtype=np.int32), [], np.empty(0, dtype=np.int64)
        cats = sorted(valid_set)
        cmap = {c: i for i, c in enumerate(cats)}
        codes = np.fromiter(
            (-1 if v is None else cmap[v] for v in cleaned),
            dtype=np.int32,
            count=n,
        )
        counts = np.bincount(codes[codes >= 0], minlength=len(cats))
        return codes, cats, counts

    if is_str_arr:
        raw_vals = values.astype(str) if values.dtype.kind == "S" else values
        uniq, inv = np.unique(raw_vals, return_inverse=True)
        remap = np.empty(len(uniq), dtype=np.int32)
        for idx_u, u in enumerate(uniq):
            c = _canon_cat(str(u))
            remap[idx_u] = -1 if c is None else cat_to_id.get(c, -1)
        return remap[inv]

    seen_id = {}
    out = np.empty(n, dtype=np.int32)
    for i, v in enumerate(values):
        try:
            cid = seen_id[v]
        except KeyError:
            c = _canon_cat(v)
            cid = -1 if c is None else cat_to_id.get(c, -1)
            seen_id[v] = cid
        except TypeError:
            c = _canon_cat(v)
            cid = -1 if c is None else cat_to_id.get(c, -1)
        out[i] = cid
    return out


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
        self.raw_col_keys_ = None
        self.raw_feature_names_ = None
        self.n_raw_features_ = 0
        self.feature_names_ = None
        self.specs_ = []
        self.te_specs_ = []
        self.fitted_ = False

    def _extract(self, X, allow_1d=False):
        if isinstance(X, dict):
            if not self.fitted_:
                keys = list(X.keys())
                return [[X[k]] for k in keys], [str(k) for k in keys], keys
            cols = []
            for key, name in zip(self.raw_col_keys_, self.raw_feature_names_):
                if key in X:
                    cols.append([X[key]])
                elif name in X:
                    cols.append([X[name]])
                else:
                    cols.append([np.nan])
            return cols, list(self.raw_feature_names_), list(self.raw_col_keys_)

        if hasattr(X, "columns") and hasattr(X, "iloc"):
            keys = list(X.columns)
            names = [str(c) for c in keys]
            if self.fitted_:
                key_set = set(keys)
                if all(k in key_set for k in self.raw_col_keys_):
                    return (
                        [_series_to_1d(X[k]) for k in self.raw_col_keys_],
                        list(self.raw_feature_names_),
                        list(self.raw_col_keys_),
                    )
                str_to_key = {str(k): k for k in keys}
                if all(n in str_to_key for n in self.raw_feature_names_):
                    return (
                        [_series_to_1d(X[str_to_key[n]]) for n in self.raw_feature_names_],
                        list(self.raw_feature_names_),
                        list(self.raw_col_keys_),
                    )
            return [_series_to_1d(X.iloc[:, j]) for j in range(len(keys))], names, keys

        if hasattr(X, "index") and hasattr(X, "to_numpy") and getattr(X, "ndim", 0) == 1:
            idx_keys = list(X.index)
            idx_names = [str(c) for c in idx_keys]
            if self.fitted_:
                key_set = set(idx_keys)
                if all(k in key_set for k in self.raw_col_keys_):
                    return [[X[k]] for k in self.raw_col_keys_], list(self.raw_feature_names_), list(self.raw_col_keys_)
                str_to_key = {str(k): k for k in idx_keys}
                if all(n in str_to_key for n in self.raw_feature_names_):
                    return (
                        [[X[str_to_key[n]]] for n in self.raw_feature_names_],
                        list(self.raw_feature_names_),
                        list(self.raw_col_keys_),
                    )
            arr = X.to_numpy(dtype=object).reshape(1, -1)
            n_cols = arr.shape[1]
            names = [f"feature_{j}" for j in range(n_cols)]
            return [arr[:, j] for j in range(n_cols)], names, names

        if isinstance(X, np.ndarray) and X.dtype.kind in ("i", "u", "f", "b", "U", "S"):
            arr = X
        else:
            arr = np.asarray(X)
            if arr.dtype.kind not in ("i", "u", "f", "b", "U", "S"):
                arr = np.asarray(X, dtype=object)

        if allow_1d and arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {arr.shape}.")
        n_cols = arr.shape[1]
        if self.fitted_ and n_cols == self.n_raw_features_:
            names = list(self.raw_feature_names_)
            keys = list(self.raw_col_keys_)
        else:
            names = [f"feature_{j}" for j in range(n_cols)]
            keys = list(names)
        return [arr[:, j] for j in range(n_cols)], names, keys

    def fit_transform(self, X):
        cols, names, keys = self._extract(X)
        self.raw_col_keys_ = list(keys)
        self.raw_feature_names_ = list(names)
        self.n_raw_features_ = len(cols)
        self.specs_ = []
        self.te_specs_ = []
        out_cols = []
        out_names = []

        for j, (raw_col, key, name) in enumerate(zip(cols, keys, names)):
            forced_cat = (name in self.categorical_cols) or (key in self.categorical_cols) or (j in self.categorical_cols)
            zero_nan = (name in self.zero_as_nan_cols) or (key in self.zero_as_nan_cols) or (j in self.zero_as_nan_cols)

            num_arr = None if forced_cat else _as_numeric_fast(raw_col, zero_as_nan=zero_nan, strict=False)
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
        return np.column_stack(out_cols).astype(np.float64, copy=False)

    def transform(self, X, allow_1d=False):
        if not self.fitted_:
            raise RuntimeError("PulsePreprocessor must be fitted before transform().")
        cols, _, _ = self._extract(X, allow_1d=allow_1d)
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
                    # strict=True: stray bad token in a numeric column becomes NaN (never wipes whole column)
                    num_cache[key] = _as_numeric_fast(cols[j], zero_as_nan=sp.get("zero_nan", False), strict=True)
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

        return np.column_stack(out_cols).astype(np.float64, copy=False)

    def to_dict(self):
        ser_specs = []
        for sp in self.specs_:
            d = dict(sp)
            if "freq_lookup" in d:
                d["freq_lookup"] = [float(x) for x in d["freq_lookup"]]
            ser_specs.append(d)
        return {
            "max_onehot": self.max_onehot,
            "high_card_encoding": self.high_card_encoding,
            "zero_as_nan_cols": list(self.zero_as_nan_cols),
            "categorical_cols": list(self.categorical_cols),
            "add_missing_indicators": self.add_missing_indicators,
            "raw_col_keys": list(self.raw_col_keys_) if self.raw_col_keys_ is not None else None,
            "raw_feature_names": list(self.raw_feature_names_) if self.raw_feature_names_ is not None else None,
            "n_raw_features": int(self.n_raw_features_),
            "feature_names": list(self.feature_names_) if self.feature_names_ is not None else None,
            "specs": ser_specs,
            "te_specs": [[int(a), int(b)] for a, b in self.te_specs_],
            "fitted": bool(self.fitted_),
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            max_onehot=data["max_onehot"],
            high_card_encoding=data["high_card_encoding"],
            zero_as_nan_cols=data.get("zero_as_nan_cols"),
            categorical_cols=data.get("categorical_cols"),
            add_missing_indicators=data.get("add_missing_indicators", False),
        )
        obj.raw_col_keys_ = list(data["raw_col_keys"]) if data.get("raw_col_keys") is not None else None
        obj.raw_feature_names_ = list(data["raw_feature_names"]) if data.get("raw_feature_names") is not None else None
        obj.n_raw_features_ = int(data["n_raw_features"])
        obj.feature_names_ = list(data["feature_names"]) if data.get("feature_names") is not None else None
        specs = []
        for sp in data.get("specs", []):
            d = dict(sp)
            if "freq_lookup" in d:
                d["freq_lookup"] = np.asarray(d["freq_lookup"], dtype=np.float64)
            specs.append(d)
        obj.specs_ = specs
        obj.te_specs_ = [(int(a), int(b)) for a, b in data.get("te_specs", [])]
        obj.fitted_ = bool(data.get("fitted", False))
        return obj
