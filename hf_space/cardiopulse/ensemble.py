import io
import json
import pickle
import warnings
import zipfile
from pathlib import Path
import numpy as np

from .preprocess import PulsePreprocessor
from .tree import HistTree, compute_bin_edges, bin_matrix
from .forest import ForestPulse
from .boost import GradPulse
from .linear import LinearPulse
from .calibration import PlattCalibrator, IsotonicCalibrator
from .metrics import StratifiedKFold

_PARAM_NAMES = (
    "weights", "auto_blend", "calibrate", "class_weight", "fn_weight",
    "optimize_for", "n_oof_folds", "n_trees", "forest_depth", "n_rounds",
    "lr", "boost_depth", "min_samples_leaf", "reg_lambda", "reg_alpha",
    "gamma", "min_child_weight", "subsample", "colsample", "max_bins",
    "linear_C", "early_stopping_rounds", "max_onehot", "high_card_encoding",
    "te_smooth", "zero_as_nan_cols", "categorical_cols",
    "add_missing_indicators", "random_state", "calibration_method",
)

_FORMAT_VERSION = 1


def _validate_y(y, n_rows):
    y_raw = np.asarray(y).ravel()
    if len(y_raw) != n_rows:
        raise ValueError(f"X has {n_rows} rows, but y has {len(y_raw)} elements.")
    if y_raw.dtype.kind == "b":
        y_arr = y_raw.astype(int)
    elif y_raw.dtype.kind in ("i", "u"):
        y_arr = y_raw.astype(int)
    else:
        y_float = np.empty(n_rows, dtype=np.float64)
        for i, v in enumerate(y_raw):
            if v is None:
                raise ValueError("Target y contains missing values (None/NaN).")
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Target y must contain numeric binary labels {{0, 1}}, got {v!r}.") from exc
            if not np.isfinite(fv):
                raise ValueError("Target y contains missing or infinite values (NaN/Inf).")
            y_float[i] = fv
        if not np.all(np.isin(y_float, (0.0, 1.0))):
            uniq = sorted(set(y_float.tolist()))
            raise ValueError(f"Binary target with classes {{0, 1}} required, got {uniq}.")
        y_arr = y_float.astype(int)

    uniq_y = np.unique(y_arr)
    if not np.array_equal(uniq_y, np.array([0, 1])):
        raise ValueError(f"Binary target with classes {{0, 1}} required, got {uniq_y.tolist()}.")
    return y_arr


def _validate_sample_weight(sample_weight, n_rows):
    if sample_weight is None:
        return None
    sw = np.asarray(sample_weight, dtype=np.float64).ravel()
    if len(sw) != n_rows:
        raise ValueError(f"sample_weight length {len(sw)} does not match n_samples {n_rows}.")
    if not np.all(np.isfinite(sw)) or np.any(sw < 0.0):
        raise ValueError("sample_weight must be finite and non-negative.")
    if float(np.sum(sw)) <= 0.0:
        raise ValueError("Sum of sample_weight must be positive.")
    return sw


def _stratified_kfold_indices(y, n_splits=3, seed=42):
    n_0 = int(np.sum(y == 0))
    n_1 = int(np.sum(y == 1))
    k = max(2, min(int(n_splits), n_0, n_1))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(y, y))


def _fit_oof_te(codes_col, y, n_cats, smooth=20.0, n_splits=5, seed=42, sample_weight=None):
    y_f = np.asarray(y, dtype=np.float64)
    sw = np.ones(len(y_f), dtype=np.float64) if sample_weight is None else sample_weight
    sw_sum = float(np.sum(sw))
    g_full = float(np.sum(sw * y_f) / sw_sum) if sw_sum > 0.0 else float(np.mean(y_f))

    valid = ~np.isnan(codes_col)
    if valid.any():
        ci = codes_col[valid].astype(np.int64)
        wv = sw[valid]
        cnt_f = np.bincount(ci, weights=wv, minlength=n_cats).astype(np.float64)
        pos_f = np.bincount(ci, weights=wv * y_f[valid], minlength=n_cats)
    else:
        cnt_f = np.zeros(n_cats, dtype=np.float64)
        pos_f = np.zeros(n_cats, dtype=np.float64)
    mapping = (pos_f + smooth * g_full) / (cnt_f + smooth)

    enc_tr = np.full(len(y_f), np.nan, dtype=np.float64)
    splits = _stratified_kfold_indices(y_f.astype(int), n_splits=n_splits, seed=seed)
    for tr, va in splits:
        c_tr = codes_col[tr]
        y_tr = y_f[tr]
        sw_tr = sw[tr]
        sw_tr_sum = float(np.sum(sw_tr))
        g_i = float(np.sum(sw_tr * y_tr) / sw_tr_sum) if sw_tr_sum > 0.0 else g_full
        v_tr = ~np.isnan(c_tr)
        if v_tr.any():
            ci_t = c_tr[v_tr].astype(np.int64)
            wt = sw_tr[v_tr]
            cnt_i = np.bincount(ci_t, weights=wt, minlength=n_cats).astype(np.float64)
            pos_i = np.bincount(ci_t, weights=wt * y_tr[v_tr], minlength=n_cats)
        else:
            cnt_i = np.zeros(n_cats, dtype=np.float64)
            pos_i = np.zeros(n_cats, dtype=np.float64)
        map_i = (pos_i + smooth * g_i) / (cnt_i + smooth)
        v_va = ~np.isnan(codes_col[va])
        if v_va.any():
            va_idx = va[v_va]
            enc_tr[va_idx] = map_i[codes_col[va_idx].astype(np.int64)]
    return enc_tr, mapping


def _apply_te(codes_col, mapping):
    out = np.full(len(codes_col), np.nan, dtype=np.float64)
    valid = ~np.isnan(codes_col)
    if valid.any():
        out[valid] = mapping[codes_col[valid].astype(np.int64)]
    return out


def _write_npy(zf, name, arr):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.asarray(arr), allow_pickle=False)
    zf.writestr(name, buf.getvalue())


def _read_npy(zf, name):
    return np.lib.format.read_array(io.BytesIO(zf.read(name)), allow_pickle=False)


def _pack_trees(zf, prefix, trees):
    if not trees:
        _write_npy(zf, f"{prefix}_offsets.npy", np.array([0], dtype=np.int32))
        _write_npy(zf, f"{prefix}_feature.npy", np.empty(0, dtype=np.int32))
        _write_npy(zf, f"{prefix}_bin.npy", np.empty(0, dtype=np.uint8))
        _write_npy(zf, f"{prefix}_threshold.npy", np.empty(0, dtype=np.float64))
        _write_npy(zf, f"{prefix}_default_left.npy", np.empty(0, dtype=bool))
        _write_npy(zf, f"{prefix}_left.npy", np.empty(0, dtype=np.int32))
        _write_npy(zf, f"{prefix}_right.npy", np.empty(0, dtype=np.int32))
        _write_npy(zf, f"{prefix}_value.npy", np.empty(0, dtype=np.float64))
        return []
    offsets = [0]
    meta = []
    for t in trees:
        offsets.append(offsets[-1] + int(t.n_nodes_))
        meta.append({
            "max_depth": int(t.max_depth),
            "min_samples_leaf": int(t.min_samples_leaf),
            "reg_lambda": float(t.reg_lambda),
            "reg_alpha": float(t.reg_alpha),
            "gamma": float(t.gamma),
            "min_child_weight": float(t.min_child_weight),
            "max_features": None if t.max_features is None else int(t.max_features),
            "max_bins": int(t.max_bins),
            "mode": str(t.mode),
            "nan_bin": int(t.nan_bin),
        })
    _write_npy(zf, f"{prefix}_offsets.npy", np.asarray(offsets, dtype=np.int32))
    _write_npy(zf, f"{prefix}_feature.npy", np.concatenate([t.feature_ for t in trees]))
    _write_npy(zf, f"{prefix}_bin.npy", np.concatenate([t.bin_ for t in trees]))
    _write_npy(zf, f"{prefix}_threshold.npy", np.concatenate([t.threshold_ for t in trees]))
    _write_npy(zf, f"{prefix}_default_left.npy", np.concatenate([t.default_left_ for t in trees]))
    _write_npy(zf, f"{prefix}_left.npy", np.concatenate([t.left_ for t in trees]))
    _write_npy(zf, f"{prefix}_right.npy", np.concatenate([t.right_ for t in trees]))
    _write_npy(zf, f"{prefix}_value.npy", np.concatenate([t.value_ for t in trees]))
    return meta


def _unpack_trees(zf, prefix, meta_list):
    if not meta_list:
        return []
    offsets = _read_npy(zf, f"{prefix}_offsets.npy")
    feat = _read_npy(zf, f"{prefix}_feature.npy")
    bins = _read_npy(zf, f"{prefix}_bin.npy")
    thr = _read_npy(zf, f"{prefix}_threshold.npy")
    dleft = _read_npy(zf, f"{prefix}_default_left.npy")
    left = _read_npy(zf, f"{prefix}_left.npy")
    right = _read_npy(zf, f"{prefix}_right.npy")
    val = _read_npy(zf, f"{prefix}_value.npy")
    trees = []
    for i, m in enumerate(meta_list):
        s, e = int(offsets[i]), int(offsets[i + 1])
        trees.append(HistTree.from_dict({
            **m,
            "feature": feat[s:e],
            "bin": bins[s:e],
            "threshold": thr[s:e],
            "default_left": dleft[s:e],
            "left": left[s:e],
            "right": right[s:e],
            "value": val[s:e],
        }))
    return trees


class CardioPulse:
    """Pure-NumPy tabular ML ensemble: histogram subtraction, native NaN routing, auto preprocessing, Platt/Isotonic calibration, safe .npz I/O, and exact additive attribution."""

    def __init__(
        self,
        weights=(0.20, 0.60, 0.20),
        auto_blend=True,
        calibrate=True,
        class_weight="auto",
        fn_weight=1.0,
        optimize_for="auto",
        n_oof_folds=3,
        n_trees=40,
        forest_depth=6,
        n_rounds=120,
        lr=0.07,
        boost_depth=3,
        min_samples_leaf=3,
        reg_lambda=2.0,
        reg_alpha=0.1,
        gamma=0.05,
        min_child_weight=2.0,
        subsample=0.8,
        colsample=0.8,
        max_bins="auto",
        linear_C=0.4,
        early_stopping_rounds=15,
        max_onehot=10,
        high_card_encoding="target",
        te_smooth=20.0,
        zero_as_nan_cols=None,
        categorical_cols=None,
        add_missing_indicators=False,
        random_state=42,
        calibration_method="platt",
    ):
        if calibration_method not in ("platt", "isotonic", "none"):
            raise ValueError("calibration_method must be 'platt', 'isotonic', or 'none'.")
        self.weights = weights
        self.auto_blend = bool(auto_blend)
        self.calibrate = bool(calibrate)
        self.calibration_method = calibration_method
        self.class_weight = class_weight
        self.fn_weight = float(fn_weight)
        self.optimize_for = optimize_for
        self.n_oof_folds = int(n_oof_folds)
        self.n_trees = int(n_trees)
        self.forest_depth = int(forest_depth)
        self.n_rounds = int(n_rounds)
        self.lr = float(lr)
        self.boost_depth = int(boost_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.max_bins = max_bins
        self.linear_C = float(linear_C)
        self.early_stopping_rounds = early_stopping_rounds
        self.max_onehot = int(max_onehot)
        self.high_card_encoding = high_card_encoding
        self.te_smooth = float(te_smooth)
        self.zero_as_nan_cols = zero_as_nan_cols
        self.categorical_cols = categorical_cols
        self.add_missing_indicators = bool(add_missing_indicators)
        self.random_state = random_state

        self.preprocessor_ = None
        self.te_maps_ = {}
        self.max_bins_ = 64
        self.forest = None
        self.booster = None
        self.linear = None
        self.calibrator_ = PlattCalibrator()
        self.weights_ = tuple(weights)
        self.class_weights_ = (1.0, 1.0)
        self.imbalance_ratio_ = 1.0
        self.best_rounds_ = int(n_rounds)
        self.best_threshold_acc_ = 0.5
        self.best_threshold_f1_ = 0.5
        self.best_threshold_youden_ = 0.5
        self.best_threshold_ = 0.5
        self.feature_names_ = None
        self.n_features_ = None
        self.feature_importances_ = None

    def get_params(self):
        return {name: getattr(self, name) for name in _PARAM_NAMES}

    def set_params(self, **params):
        for k, v in params.items():
            if k not in _PARAM_NAMES:
                raise ValueError(f"Invalid parameter {k!r} for CardioPulse.")
            if k == "calibration_method" and v not in ("platt", "isotonic", "none"):
                raise ValueError("calibration_method must be 'platt', 'isotonic', or 'none'.")
            setattr(self, k, v)
        return self

    def _normalize_weights(self):
        if len(self.weights) != 3:
            raise ValueError("weights must be a 3-tuple of (forest, boost, linear).")
        w = tuple(float(x) for x in self.weights)
        if any((not np.isfinite(x)) or x < 0.0 for x in w):
            raise ValueError("weights must be finite and non-negative.")
        s = sum(w)
        if s <= 0.0:
            raise ValueError("weights must sum to a positive value.")
        return (w[0] / s, w[1] / s, w[2] / s)

    def _make_calibrator(self):
        if (not self.calibrate) or self.calibration_method == "none":
            return PlattCalibrator()
        if self.calibration_method == "isotonic":
            return IsotonicCalibrator()
        return PlattCalibrator()

    def _resolve_bins(self, n_rows):
        if isinstance(self.max_bins, str) and self.max_bins == "auto":
            if n_rows < 2000:
                return 24
            if n_rows < 15000:
                return 64
            return 128
        return max(2, min(int(self.max_bins), 254))

    def _resolve_weights(self, y):
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        ratio = max(n_pos, n_neg) / max(1, min(n_pos, n_neg))
        pos_w, neg_w = 1.0, 1.0
        if self.class_weight == "balanced":
            if n_pos < n_neg:
                pos_w = n_neg / max(1, n_pos)
            else:
                neg_w = n_pos / max(1, n_neg)
        elif self.class_weight == "auto":
            if ratio >= 5.0:
                w = min(8.0, float(np.sqrt(ratio)))
                if n_pos < n_neg:
                    pos_w = w
                else:
                    neg_w = w
        elif isinstance(self.class_weight, (int, float)) and not isinstance(self.class_weight, bool):
            if self.class_weight <= 0.0 or not np.isfinite(self.class_weight):
                raise ValueError("Numeric class_weight must be finite and positive.")
            pos_w = float(self.class_weight)
        elif self.class_weight not in (None, "none"):
            raise ValueError("class_weight must be 'auto', 'balanced', 'none', None, or a positive number.")
        pos_w *= self.fn_weight
        return float(pos_w), float(neg_w), float(ratio)

    def _optimize_blend(self, p_f, p_b, p_l, y, pos_w=1.0, neg_w=1.0, sample_weight=None):
        sw = np.where(y == 1.0, pos_w, neg_w)
        if sample_weight is not None:
            sw = sw * sample_weight
        sw_norm = sw / float(len(y))
        reg_scale = 0.006 * float(np.mean(sw))
        grid = np.linspace(0.0, 1.0, 21)
        cands = []
        for wf in grid:
            for wb in grid:
                wl = 1.0 - wf - wb
                if wl < -1e-9:
                    continue
                cands.append((float(wf), float(wb), float(max(0.0, wl))))
        W = np.asarray(cands, dtype=np.float64)
        P = np.vstack([p_f, p_b, p_l])
        sw_y = sw_norm * y
        sw_ny = sw_norm * (1.0 - y)
        regs = reg_scale * np.sum((W - (1.0 / 3.0)) ** 2, axis=1)

        best_obj = float("inf")
        best_idx = 0
        chunk = 32
        for start in range(0, len(W), chunk):
            Wc = W[start:start + chunk]
            pc = np.clip(Wc @ P, 1e-7, 1.0 - 1e-7)
            lls = -(np.log(pc) @ sw_y + np.log(1.0 - pc) @ sw_ny)
            objs = lls + regs[start:start + chunk]
            j = int(np.argmin(objs))
            if float(objs[j]) < best_obj:
                best_obj = float(objs[j])
                best_idx = start + j
        return (float(W[best_idx, 0]), float(W[best_idx, 1]), float(W[best_idx, 2]))

    def _find_thresholds(self, y, probs):
        y = y.astype(int)
        n = len(y)
        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        best_acc = (-1.0, 1.0, 0.5)
        best_f1 = (-1.0, 1.0, 0.5)
        best_you = (-2.0, 1.0, 0.5)

        for thr in np.linspace(0.10, 0.90, 81):
            t = float(round(thr, 2))
            dist = abs(t - 0.5)
            pred = probs >= t
            tp = int(np.sum(pred & (y == 1)))
            tn = int(np.sum((~pred) & (y == 0)))
            fp = int(np.sum(pred & (y == 0)))
            acc = (tp + tn) / n
            rec = tp / n_pos
            spec = tn / n_neg
            prec = tp / max(1, tp + fp)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
            you = rec + spec - 1.0

            if acc > best_acc[0] + 1e-9 or (abs(acc - best_acc[0]) <= 1e-9 and dist < best_acc[1]):
                best_acc = (acc, dist, t)
            if f1 > best_f1[0] + 1e-9 or (abs(f1 - best_f1[0]) <= 1e-9 and dist < best_f1[1]):
                best_f1 = (f1, dist, t)
            if you > best_you[0] + 1e-9 or (abs(you - best_you[0]) <= 1e-9 and dist < best_you[1]):
                best_you = (you, dist, t)
        return best_acc[2], best_f1[2], best_you[2]

    def fit(self, X, y, sample_weight=None):
        if self.n_rounds < 1:
            raise ValueError("n_rounds must be >= 1.")
        if self.n_trees < 1:
            raise ValueError("n_trees must be >= 1.")

        self.preprocessor_ = PulsePreprocessor(
            max_onehot=self.max_onehot,
            high_card_encoding=self.high_card_encoding,
            zero_as_nan_cols=self.zero_as_nan_cols,
            categorical_cols=self.categorical_cols,
            add_missing_indicators=self.add_missing_indicators,
        )
        X_base = self.preprocessor_.fit_transform(X)
        y_arr = _validate_y(y, X_base.shape[0])
        ext_sw = _validate_sample_weight(sample_weight, X_base.shape[0])

        te_specs = list(self.preprocessor_.te_specs_)
        self.feature_names_ = list(self.preprocessor_.feature_names_)
        self.n_features_ = X_base.shape[1]
        self.max_bins_ = self._resolve_bins(len(y_arr))
        bins = self.max_bins_

        pos_w, neg_w, ratio = self._resolve_weights(y_arr)
        self.class_weights_ = (pos_w, neg_w)
        self.imbalance_ratio_ = ratio

        use_cal = self.calibrate and self.calibration_method != "none"
        min_cls = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
        need_oof = (self.auto_blend or use_cal or bool(self.early_stopping_rounds) or self.optimize_for not in (None, "none")) and min_cls >= 2

        if not self.auto_blend:
            fixed_weights = self._normalize_weights()

        if need_oof:
            splits = _stratified_kfold_indices(y_arr, n_splits=self.n_oof_folds, seed=self.random_state)
            oof_f = np.zeros(len(y_arr), dtype=np.float64)
            oof_b = np.zeros(len(y_arr), dtype=np.float64)
            oof_l = np.zeros(len(y_arr), dtype=np.float64)
            best_rounds = []

            for k, (tr, va) in enumerate(splits):
                X_tr_k = X_base[tr].copy()
                X_va_k = X_base[va].copy()
                sw_tr_k = None if ext_sw is None else ext_sw[tr]
                sw_va_k = None if ext_sw is None else ext_sw[va]

                for col_idx, n_cats in te_specs:
                    enc_tr, mapping = _fit_oof_te(
                        X_base[tr, col_idx], y_arr[tr], n_cats,
                        smooth=self.te_smooth, seed=self.random_state + k, sample_weight=sw_tr_k,
                    )
                    X_tr_k[:, col_idx] = enc_tr
                    X_va_k[:, col_idx] = _apply_te(X_base[va, col_idx], mapping)

                edges_tr, nan_bin_tr = compute_bin_edges(X_tr_k, max_bins=bins)
                Xb_tr = bin_matrix(X_tr_k, edges_tr, nan_bin_tr)
                Xb_va = bin_matrix(X_va_k, edges_tr, nan_bin_tr)

                f_tmp = ForestPulse(
                    n_trees=self.n_trees, max_depth=self.forest_depth,
                    min_samples_leaf=self.min_samples_leaf, max_bins=bins,
                    pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state + k,
                ).fit(X_tr_k, y_arr[tr], X_bins=Xb_tr, bin_edges=edges_tr, nan_bin=nan_bin_tr, sample_weight=sw_tr_k)
                oof_f[va] = f_tmp.predict_binned(Xb_va)

                l_tmp = LinearPulse(C=self.linear_C, pos_weight=pos_w, neg_weight=neg_w).fit(X_tr_k, y_arr[tr], sample_weight=sw_tr_k)
                oof_l[va] = l_tmp.predict_proba(X_va_k)

                b_tmp = GradPulse(
                    n_rounds=self.n_rounds, lr=self.lr, max_depth=self.boost_depth,
                    min_samples_leaf=self.min_samples_leaf, reg_lambda=self.reg_lambda,
                    reg_alpha=self.reg_alpha, gamma=self.gamma, min_child_weight=self.min_child_weight,
                    subsample=self.subsample, colsample=self.colsample, max_bins=bins,
                    pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state + k,
                )
                b_tmp.fit(
                    X_tr_k, y_arr[tr],
                    y_val=y_arr[va] if self.early_stopping_rounds else None,
                    early_stopping_rounds=self.early_stopping_rounds,
                    X_bins=Xb_tr, Xv_bins=Xb_va, bin_edges=edges_tr, nan_bin=nan_bin_tr,
                    sample_weight=sw_tr_k, sample_weight_val=sw_va_k,
                )
                oof_b[va] = b_tmp.predict_binned(Xb_va)
                best_rounds.append(b_tmp.best_round_)

            if self.early_stopping_rounds:
                floor_r = min(10, self.n_rounds)
                self.best_rounds_ = max(floor_r, min(self.n_rounds, int(round(np.median(best_rounds)))))
            else:
                self.best_rounds_ = self.n_rounds

            if self.auto_blend:
                self.weights_ = self._optimize_blend(oof_f, oof_b, oof_l, y_arr, pos_w=pos_w, neg_w=neg_w, sample_weight=ext_sw)
            else:
                self.weights_ = fixed_weights

            wf, wb, wl = self.weights_
            oof_raw = wf * oof_f + wb * oof_b + wl * oof_l

            self.calibrator_ = self._make_calibrator()
            if use_cal:
                self.calibrator_.fit(oof_raw, y_arr)
                oof_cal = self.calibrator_.predict_proba(oof_raw)
            else:
                oof_cal = oof_raw

            t_acc, t_f1, t_you = self._find_thresholds(y_arr, oof_cal)
            self.best_threshold_acc_ = t_acc
            self.best_threshold_f1_ = t_f1
            self.best_threshold_youden_ = t_you
            mode = self.optimize_for
            if mode == "auto":
                self.best_threshold_ = t_acc if ratio < 1.5 else t_f1
            elif mode == "acc":
                self.best_threshold_ = t_acc
            elif mode == "f1":
                self.best_threshold_ = t_f1
            elif mode == "youden":
                self.best_threshold_ = t_you
            else:
                self.best_threshold_ = 0.5
        else:
            self.weights_ = self._normalize_weights() if not self.auto_blend else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            self.best_rounds_ = self.n_rounds
            self.calibrator_ = self._make_calibrator()
            self.best_threshold_ = 0.5

        X_full = X_base.copy()
        self.te_maps_ = {}
        for col_idx, n_cats in te_specs:
            enc_full, mapping = _fit_oof_te(
                X_base[:, col_idx], y_arr, n_cats,
                smooth=self.te_smooth, seed=self.random_state, sample_weight=ext_sw,
            )
            X_full[:, col_idx] = enc_full
            self.te_maps_[col_idx] = mapping

        edges_full, nan_bin_full = compute_bin_edges(X_full, max_bins=bins)
        Xb_full = bin_matrix(X_full, edges_full, nan_bin_full)

        self.forest = ForestPulse(
            n_trees=self.n_trees, max_depth=self.forest_depth,
            min_samples_leaf=self.min_samples_leaf, max_bins=bins,
            pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state,
        ).fit(X_full, y_arr, X_bins=Xb_full, bin_edges=edges_full, nan_bin=nan_bin_full, sample_weight=ext_sw)

        self.booster = GradPulse(
            n_rounds=self.best_rounds_, lr=self.lr, max_depth=self.boost_depth,
            min_samples_leaf=self.min_samples_leaf, reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha, gamma=self.gamma, min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample=self.colsample, max_bins=bins,
            pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state,
        ).fit(X_full, y_arr, X_bins=Xb_full, bin_edges=edges_full, nan_bin=nan_bin_full, sample_weight=ext_sw)

        self.linear = LinearPulse(C=self.linear_C, pos_weight=pos_w, neg_weight=neg_w).fit(X_full, y_arr, sample_weight=ext_sw)

        imp_idx = np.arange(len(X_full))
        if len(X_full) > 1500:
            imp_idx = np.random.default_rng(self.random_state).choice(len(X_full), 1500, replace=False)
        _, _, c_imp = self._explain_array(X_full[imp_idx])
        mean_abs = np.mean(np.abs(c_imp), axis=0)
        tot = float(np.sum(mean_abs))
        self.feature_importances_ = (mean_abs / tot) * 100.0 if tot > 0 else np.zeros(self.n_features_)
        return self

    def _check_fitted(self):
        if self.forest is None or self.booster is None or self.linear is None or self.preprocessor_ is None:
            raise RuntimeError("CardioPulse model must be fitted before prediction or saving.")

    def _transform_with_te(self, X, allow_1d=False):
        self._check_fitted()
        X_arr = self.preprocessor_.transform(X, allow_1d=allow_1d)
        if self.te_maps_:
            for col_idx, mapping in self.te_maps_.items():
                X_arr[:, col_idx] = _apply_te(X_arr[:, col_idx], mapping)
        return X_arr

    def _predict_raw_array(self, X_arr):
        wf, wb, wl = self.weights_
        return (
            wf * self.forest.predict_proba(X_arr)
            + wb * self.booster.predict_proba(X_arr)
            + wl * self.linear.predict_proba(X_arr)
        )

    def _explain_details(self, X_arr, return_missing=False):
        wf, wb, wl = self.weights_
        if return_missing:
            p_f, b_f, c_f, m_f = self.forest.explain(X_arr, return_missing=True)
            p_b, b_b, c_b, m_b = self.booster.explain(X_arr, return_missing=True)
            p_l, b_l, c_l, m_l = self.linear.explain(X_arr, return_missing=True)
            m_raw = wf * m_f + wb * m_b + wl * m_l
        else:
            p_f, b_f, c_f = self.forest.explain(X_arr)
            p_b, b_b, c_b = self.booster.explain(X_arr)
            p_l, b_l, c_l = self.linear.explain(X_arr)
            m_raw = None

        p_raw = wf * p_f + wb * p_b + wl * p_l
        b_raw = float(wf * b_f + wb * b_b + wl * b_l)
        c_raw = wf * c_f + wb * c_b + wl * c_l
        if return_missing:
            p_cal, b_cal, c_cal, m_cal = self.calibrator_.transform_explain(p_raw, b_raw, c_raw, missing_raw=m_raw)
            return p_cal, b_cal, c_cal, m_cal, p_raw, p_f, p_b, p_l
        p_cal, b_cal, c_cal = self.calibrator_.transform_explain(p_raw, b_raw, c_raw)
        return p_cal, b_cal, c_cal, None, p_raw, p_f, p_b, p_l

    def _explain_array(self, X_arr, return_missing=False):
        p_cal, b_cal, c_cal, m_cal, *_ = self._explain_details(X_arr, return_missing=return_missing)
        if return_missing:
            return p_cal, b_cal, c_cal, m_cal
        return p_cal, b_cal, c_cal

    def predict_proba(self, X, calibrated=True):
        X_arr = self._transform_with_te(X)
        p_raw = self._predict_raw_array(X_arr)
        if calibrated and self.calibrator_.enabled_:
            return self.calibrator_.predict_proba(p_raw)
        return p_raw

    def predict(self, X, threshold=None):
        thr = self.best_threshold_ if threshold is None else float(threshold)
        return (self.predict_proba(X) >= thr).astype(int)

    def score(self, X, y, threshold=None):
        preds = self.predict(X, threshold=threshold)
        y_arr = _validate_y(y, len(preds))
        return float(np.mean(preds == y_arr))

    def explain(self, X, return_missing=False):
        """Return exact additive probability attributions (and optional native-NaN routing portion when return_missing=True)."""
        X_arr = self._transform_with_te(X)
        return self._explain_array(X_arr, return_missing=return_missing)

    def explain_patient(self, x_row, threshold=None, top_k=8):
        thr = self.best_threshold_ if threshold is None else float(threshold)
        X_arr = self._transform_with_te(x_row, allow_1d=True)
        if X_arr.shape[0] != 1:
            raise ValueError("explain_patient expects a single row.")
        probs, base_prob, contribs, miss_c, p_raw, p_f, p_b, p_l = self._explain_details(X_arr, return_missing=True)
        final_p = float(probs[0])
        raw_p = float(p_raw[0])
        missing_total_pct = float(np.sum(miss_c[0]) * 100.0)
        factors = []
        for i in range(self.n_features_):
            is_miss = bool(np.isnan(X_arr[0, i]))
            factors.append({
                "feature": self.feature_names_[i],
                "value": None if is_miss else float(X_arr[0, i]),
                "is_missing": is_miss,
                "impact_pct": float(contribs[0, i] * 100.0),
                "missing_impact_pct": float(miss_c[0, i] * 100.0),
            })
        factors.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)
        return {
            "risk_percent": round(final_p * 100.0, 2),
            "uncalibrated_percent": round(raw_p * 100.0, 2),
            "baseline_percent": round(base_prob * 100.0, 2),
            "missing_impact_pct": round(missing_total_pct, 2),
            "forest_percent": round(float(p_f[0]) * 100.0, 2),
            "boost_percent": round(float(p_b[0]) * 100.0, 2),
            "linear_percent": round(float(p_l[0]) * 100.0, 2),
            "weights": tuple(round(w, 2) for w in self.weights_),
            "threshold_used": round(thr, 3),
            "prediction": int(final_p >= thr),
            "top_factors": factors[:top_k],
        }

    def save(self, path="cardiopulse_model.npz"):
        """Save model safely as a single-file .npz (JSON + NumPy arrays, zero pickle). Legacy .pkl warns."""
        self._check_fitted()
        path = Path(path)
        if path.suffix.lower() == ".pkl":
            warnings.warn(
                "Saving CardioPulse models with pickle (.pkl) is deprecated due to security/portability risks. "
                "Use a .npz filename for safe zero-pickle serialization.",
                UserWarning,
                stacklevel=2,
            )
            with open(path, "wb") as f:
                pickle.dump(self, f)
            return str(path)

        meta = {
            "format_version": _FORMAT_VERSION,
            "params": self.get_params(),
            "state": {
                "max_bins_": int(self.max_bins_),
                "weights_": [float(w) for w in self.weights_],
                "class_weights_": [float(w) for w in self.class_weights_],
                "imbalance_ratio_": float(self.imbalance_ratio_),
                "best_rounds_": int(self.best_rounds_),
                "best_threshold_acc_": float(self.best_threshold_acc_),
                "best_threshold_f1_": float(self.best_threshold_f1_),
                "best_threshold_youden_": float(self.best_threshold_youden_),
                "best_threshold_": float(self.best_threshold_),
                "feature_names_": list(self.feature_names_),
                "n_features_": int(self.n_features_),
            },
            "preprocessor": self.preprocessor_.to_dict(),
            "te_keys": [int(k) for k in self.te_maps_.keys()],
            "calibrator": self.calibrator_.to_dict(),
            "forest": {
                "n_trees": int(self.forest.n_trees),
                "max_depth": int(self.forest.max_depth),
                "min_samples_leaf": int(self.forest.min_samples_leaf),
                "max_features": None if self.forest.max_features is None else int(self.forest.max_features),
                "max_bins": int(self.forest.max_bins),
                "pos_weight": float(self.forest.pos_weight),
                "neg_weight": float(self.forest.neg_weight),
                "random_state": self.forest.random_state,
            },
            "booster": {
                "n_rounds": int(self.booster.n_rounds),
                "lr": float(self.booster.lr),
                "max_depth": int(self.booster.max_depth),
                "min_samples_leaf": int(self.booster.min_samples_leaf),
                "reg_lambda": float(self.booster.reg_lambda),
                "reg_alpha": float(self.booster.reg_alpha),
                "gamma": float(self.booster.gamma),
                "min_child_weight": float(self.booster.min_child_weight),
                "subsample": float(self.booster.subsample),
                "colsample": float(self.booster.colsample),
                "max_bins": int(self.booster.max_bins),
                "pos_weight": float(self.booster.pos_weight),
                "neg_weight": float(self.booster.neg_weight),
                "random_state": self.booster.random_state,
                "base_score": float(self.booster.base_score),
                "best_round_": int(self.booster.best_round_),
            },
            "linear": self.linear.to_meta(),
        }

        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            meta["forest_trees"] = _pack_trees(zf, "forest", self.forest.trees)
            meta["booster_trees"] = _pack_trees(zf, "booster", self.booster.trees)
            for k, arr in self.linear.to_arrays().items():
                _write_npy(zf, f"linear_{k}.npy", arr)
            for col_idx, mapping in self.te_maps_.items():
                _write_npy(zf, f"te_{int(col_idx)}.npy", mapping)
            _write_npy(zf, "feature_importances.npy", self.feature_importances_)
            zf.writestr("metadata.json", json.dumps(meta, allow_nan=False))
        return str(path)

    @classmethod
    def load(cls, path="cardiopulse_model.npz", allow_pickle=False):
        """Load a CardioPulse model safely from .npz (zero pickle by default)."""
        path = Path(path)
        with open(path, "rb") as f:
            magic = f.read(4)

        if magic != b"PK\x03\x04":
            if not allow_pickle:
                raise ValueError(
                    f"{path} is not a safe .npz CardioPulse archive (likely a legacy .pkl file). "
                    "Re-save the model as .npz, or pass allow_pickle=True only if you completely trust the file."
                )
            with open(path, "rb") as f:
                return pickle.load(f)

        with zipfile.ZipFile(path, "r") as zf:
            meta = json.loads(zf.read("metadata.json").decode("utf-8"))
            if meta.get("format_version") != _FORMAT_VERSION:
                raise ValueError(f"Unsupported CardioPulse archive format_version: {meta.get('format_version')}")

            obj = cls(**meta["params"])
            st = meta["state"]
            obj.max_bins_ = int(st["max_bins_"])
            obj.weights_ = tuple(float(w) for w in st["weights_"])
            obj.class_weights_ = tuple(float(w) for w in st["class_weights_"])
            obj.imbalance_ratio_ = float(st["imbalance_ratio_"])
            obj.best_rounds_ = int(st["best_rounds_"])
            obj.best_threshold_acc_ = float(st["best_threshold_acc_"])
            obj.best_threshold_f1_ = float(st["best_threshold_f1_"])
            obj.best_threshold_youden_ = float(st["best_threshold_youden_"])
            obj.best_threshold_ = float(st["best_threshold_"])
            obj.feature_names_ = list(st["feature_names_"])
            obj.n_features_ = int(st["n_features_"])

            obj.preprocessor_ = PulsePreprocessor.from_dict(meta["preprocessor"])
            obj.te_maps_ = {int(k): _read_npy(zf, f"te_{int(k)}.npy") for k in meta.get("te_keys", [])}

            cal_meta = meta["calibrator"]
            if cal_meta.get("kind") == "isotonic":
                obj.calibrator_ = IsotonicCalibrator.from_dict(cal_meta)
            else:
                obj.calibrator_ = PlattCalibrator.from_dict(cal_meta)

            fm = meta["forest"]
            forest = ForestPulse(**fm)
            forest.trees = _unpack_trees(zf, "forest", meta["forest_trees"])
            obj.forest = forest

            bm = meta["booster"]
            b_init = {k: v for k, v in bm.items() if k not in ("base_score", "best_round_")}
            booster = GradPulse(**b_init)
            booster.base_score = float(bm["base_score"])
            booster.best_round_ = int(bm["best_round_"])
            booster.trees = _unpack_trees(zf, "booster", meta["booster_trees"])
            obj.booster = booster

            lin_arrays = {k: _read_npy(zf, f"linear_{k}.npy") for k in ("medians", "clip_lo", "clip_hi", "mean", "std", "coef")}
            obj.linear = LinearPulse.from_parts(meta["linear"], lin_arrays)
            obj.feature_importances_ = _read_npy(zf, "feature_importances.npy")
            return obj
