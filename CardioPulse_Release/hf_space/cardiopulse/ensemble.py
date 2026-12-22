import pickle
import numpy as np
from .preprocess import PulsePreprocessor
from .tree import compute_bin_edges, bin_matrix
from .forest import ForestPulse
from .boost import GradPulse
from .linear import LinearPulse
from .calibration import PlattCalibrator


def _stratified_kfold_indices(y, n_splits=3, seed=42):
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y == 0)
    idx1 = np.flatnonzero(y == 1)
    n_splits = max(2, min(int(n_splits), len(idx0), len(idx1)))
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    folds = [[] for _ in range(n_splits)]
    for i, idx in enumerate(idx0):
        folds[i % n_splits].append(idx)
    for i, idx in enumerate(idx1):
        folds[i % n_splits].append(idx)
    all_idx = np.arange(len(y), dtype=np.int32)
    splits = []
    for k in range(n_splits):
        va = np.array(folds[k], dtype=np.int32)
        mask = np.ones(len(y), dtype=bool)
        mask[va] = False
        splits.append((all_idx[mask], va))
    return splits


def _fit_oof_te(codes_col, y, n_cats, smooth=20.0, n_splits=5, seed=42):
    y_f = np.asarray(y, dtype=np.float64)
    g_full = float(np.mean(y_f))
    valid = ~np.isnan(codes_col)
    if valid.any():
        ci = codes_col[valid].astype(np.int64)
        cnt_f = np.bincount(ci, minlength=n_cats).astype(np.float64)
        pos_f = np.bincount(ci, weights=y_f[valid], minlength=n_cats)
    else:
        cnt_f = np.zeros(n_cats, dtype=np.float64)
        pos_f = np.zeros(n_cats, dtype=np.float64)
    mapping = (pos_f + smooth * g_full) / (cnt_f + smooth)

    enc_tr = np.full(len(y_f), np.nan, dtype=np.float64)
    splits = _stratified_kfold_indices(y_f.astype(int), n_splits=n_splits, seed=seed)
    for tr, va in splits:
        c_tr = codes_col[tr]
        y_tr = y_f[tr]
        g_i = float(np.mean(y_tr))
        v_tr = ~np.isnan(c_tr)
        if v_tr.any():
            ci_t = c_tr[v_tr].astype(np.int64)
            cnt_i = np.bincount(ci_t, minlength=n_cats).astype(np.float64)
            pos_i = np.bincount(ci_t, weights=y_tr[v_tr], minlength=n_cats)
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


class CardioPulse:
    """Pure-NumPy tabular ML ensemble: histogram subtraction, native NaN routing, auto preprocessing, Platt calibration, and exact additive attribution."""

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
    ):
        self.weights = weights
        self.auto_blend = bool(auto_blend)
        self.calibrate = bool(calibrate)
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
        elif isinstance(self.class_weight, (int, float)):
            pos_w = float(self.class_weight)
        pos_w *= self.fn_weight
        return float(pos_w), float(neg_w), float(ratio)

    def _optimize_blend(self, p_f, p_b, p_l, y, pos_w=1.0, neg_w=1.0):
        sw = np.where(y == 1.0, pos_w, neg_w)
        reg_scale = 0.006 * float(np.mean(sw))
        best_obj = float("inf")
        best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        grid = np.linspace(0.0, 1.0, 21)
        for wf in grid:
            for wb in grid:
                wl = 1.0 - wf - wb
                if wl < -1e-9:
                    continue
                wl = max(0.0, wl)
                p = np.clip(wf * p_f + wb * p_b + wl * p_l, 1e-7, 1.0 - 1e-7)
                ll = -np.mean(sw * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
                reg = reg_scale * ((wf - 1.0 / 3.0) ** 2 + (wb - 1.0 / 3.0) ** 2 + (wl - 1.0 / 3.0) ** 2)
                obj = ll + reg
                if obj < best_obj:
                    best_obj = obj
                    best_w = (float(wf), float(wb), float(wl))
        return best_w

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

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=int).ravel()
        uniq_y = np.unique(y_arr)
        if not np.array_equal(uniq_y, np.array([0, 1])):
            raise ValueError(f"Binary target with classes {{0, 1}} required, got {uniq_y.tolist()}.")

        self.preprocessor_ = PulsePreprocessor(
            max_onehot=self.max_onehot,
            high_card_encoding=self.high_card_encoding,
            zero_as_nan_cols=self.zero_as_nan_cols,
            categorical_cols=self.categorical_cols,
            add_missing_indicators=self.add_missing_indicators,
        )
        X_base = self.preprocessor_.fit_transform(X)
        te_specs = list(self.preprocessor_.te_specs_)
        self.feature_names_ = list(self.preprocessor_.feature_names_)
        self.n_features_ = X_base.shape[1]
        self.max_bins_ = self._resolve_bins(len(y_arr))
        bins = self.max_bins_

        pos_w, neg_w, ratio = self._resolve_weights(y_arr)
        self.class_weights_ = (pos_w, neg_w)
        self.imbalance_ratio_ = ratio

        min_cls = int(min(np.sum(y_arr == 0), np.sum(y_arr == 1)))
        need_oof = (self.auto_blend or self.calibrate or bool(self.early_stopping_rounds) or self.optimize_for not in (None, "none")) and min_cls >= 2

        if need_oof:
            splits = _stratified_kfold_indices(y_arr, n_splits=self.n_oof_folds, seed=self.random_state)
            oof_f = np.zeros(len(y_arr), dtype=np.float64)
            oof_b = np.zeros(len(y_arr), dtype=np.float64)
            oof_l = np.zeros(len(y_arr), dtype=np.float64)
            best_rounds = []

            for k, (tr, va) in enumerate(splits):
                X_tr_k = X_base[tr].copy()
                X_va_k = X_base[va].copy()
                for col_idx, n_cats in te_specs:
                    enc_tr, mapping = _fit_oof_te(X_base[tr, col_idx], y_arr[tr], n_cats, smooth=self.te_smooth, seed=self.random_state + k)
                    X_tr_k[:, col_idx] = enc_tr
                    X_va_k[:, col_idx] = _apply_te(X_base[va, col_idx], mapping)

                edges_tr, nan_bin_tr = compute_bin_edges(X_tr_k, max_bins=bins)
                Xb_tr = bin_matrix(X_tr_k, edges_tr, nan_bin_tr)
                Xb_va = bin_matrix(X_va_k, edges_tr, nan_bin_tr)

                f_tmp = ForestPulse(
                    n_trees=self.n_trees, max_depth=self.forest_depth,
                    min_samples_leaf=self.min_samples_leaf, max_bins=bins,
                    pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state + k,
                ).fit(X_tr_k, y_arr[tr], X_bins=Xb_tr, bin_edges=edges_tr, nan_bin=nan_bin_tr)
                oof_f[va] = f_tmp.predict_binned(Xb_va)

                l_tmp = LinearPulse(C=self.linear_C, pos_weight=pos_w, neg_weight=neg_w).fit(X_tr_k, y_arr[tr])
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
                )
                oof_b[va] = b_tmp.predict_binned(Xb_va)
                best_rounds.append(b_tmp.best_round_)

            self.best_rounds_ = max(10, int(round(np.median(best_rounds)))) if self.early_stopping_rounds else self.n_rounds
            if self.auto_blend:
                self.weights_ = self._optimize_blend(oof_f, oof_b, oof_l, y_arr, pos_w=pos_w, neg_w=neg_w)
            else:
                s = sum(self.weights)
                self.weights_ = tuple(float(w) / s for w in self.weights)

            wf, wb, wl = self.weights_
            oof_raw = wf * oof_f + wb * oof_b + wl * oof_l

            self.calibrator_ = PlattCalibrator()
            if self.calibrate:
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
            s = sum(self.weights)
            self.weights_ = tuple(float(w) / s for w in self.weights)
            self.best_rounds_ = self.n_rounds
            self.calibrator_ = PlattCalibrator()
            self.best_threshold_ = 0.5

        X_full = X_base.copy()
        self.te_maps_ = {}
        for col_idx, n_cats in te_specs:
            enc_full, mapping = _fit_oof_te(X_base[:, col_idx], y_arr, n_cats, smooth=self.te_smooth, seed=self.random_state)
            X_full[:, col_idx] = enc_full
            self.te_maps_[col_idx] = mapping

        edges_full, nan_bin_full = compute_bin_edges(X_full, max_bins=bins)
        Xb_full = bin_matrix(X_full, edges_full, nan_bin_full)

        self.forest = ForestPulse(
            n_trees=self.n_trees, max_depth=self.forest_depth,
            min_samples_leaf=self.min_samples_leaf, max_bins=bins,
            pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state,
        ).fit(X_full, y_arr, X_bins=Xb_full, bin_edges=edges_full, nan_bin=nan_bin_full)

        self.booster = GradPulse(
            n_rounds=self.best_rounds_, lr=self.lr, max_depth=self.boost_depth,
            min_samples_leaf=self.min_samples_leaf, reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha, gamma=self.gamma, min_child_weight=self.min_child_weight,
            subsample=self.subsample, colsample=self.colsample, max_bins=bins,
            pos_weight=pos_w, neg_weight=neg_w, random_state=self.random_state,
        ).fit(X_full, y_arr, X_bins=Xb_full, bin_edges=edges_full, nan_bin=nan_bin_full)

        self.linear = LinearPulse(C=self.linear_C, pos_weight=pos_w, neg_weight=neg_w).fit(X_full, y_arr)

        imp_idx = np.arange(len(X_full))
        if len(X_full) > 1500:
            imp_idx = np.random.default_rng(self.random_state).choice(len(X_full), 1500, replace=False)
        _, _, c_imp = self._explain_array(X_full[imp_idx])
        mean_abs = np.mean(np.abs(c_imp), axis=0)
        tot = float(np.sum(mean_abs))
        self.feature_importances_ = (mean_abs / tot) * 100.0 if tot > 0 else np.zeros(self.n_features_)
        return self

    def _transform_with_te(self, X, allow_1d=False):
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

    def _explain_array(self, X_arr):
        wf, wb, wl = self.weights_
        p_f, b_f, c_f = self.forest.explain(X_arr)
        p_b, b_b, c_b = self.booster.explain(X_arr)
        p_l, b_l, c_l = self.linear.explain(X_arr)
        p_raw = wf * p_f + wb * p_b + wl * p_l
        b_raw = float(wf * b_f + wb * b_b + wl * b_l)
        c_raw = wf * c_f + wb * c_b + wl * c_l
        return self.calibrator_.transform_explain(p_raw, b_raw, c_raw)

    def predict_proba(self, X, calibrated=True):
        X_arr = self._transform_with_te(X)
        p_raw = self._predict_raw_array(X_arr)
        if calibrated and self.calibrator_.enabled_:
            return self.calibrator_.predict_proba(p_raw)
        return p_raw

    def predict(self, X, threshold=None):
        thr = self.best_threshold_ if threshold is None else float(threshold)
        return (self.predict_proba(X) >= thr).astype(int)

    def explain(self, X):
        X_arr = self._transform_with_te(X)
        return self._explain_array(X_arr)

    def explain_patient(self, x_row, threshold=None, top_k=8):
        thr = self.best_threshold_ if threshold is None else float(threshold)
        X_arr = self._transform_with_te(x_row, allow_1d=True)
        if X_arr.shape[0] != 1:
            raise ValueError("explain_patient expects a single row.")
        probs, base_prob, contribs = self._explain_array(X_arr)
        final_p = float(probs[0])
        raw_p = float(self._predict_raw_array(X_arr)[0])
        factors = [
            {
                "feature": self.feature_names_[i],
                "value": None if np.isnan(X_arr[0, i]) else float(X_arr[0, i]),
                "impact_pct": float(contribs[0, i] * 100.0),
            }
            for i in range(self.n_features_)
        ]
        factors.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)
        return {
            "risk_percent": round(final_p * 100.0, 2),
            "uncalibrated_percent": round(raw_p * 100.0, 2),
            "baseline_percent": round(base_prob * 100.0, 2),
            "forest_percent": round(float(self.forest.predict_proba(X_arr)[0]) * 100.0, 2),
            "boost_percent": round(float(self.booster.predict_proba(X_arr)[0]) * 100.0, 2),
            "linear_percent": round(float(self.linear.predict_proba(X_arr)[0]) * 100.0, 2),
            "weights": tuple(round(w, 2) for w in self.weights_),
            "threshold_used": round(thr, 3),
            "prediction": int(final_p >= thr),
            "top_factors": factors[:top_k],
        }

    def save(self, path="cardiopulse_model.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path="cardiopulse_model.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)
