import numpy as np


class LinearPulse:
    """Outlier-safe pure-NumPy L2 Logistic Regression (IRLS) with exact attribution and missingness audit."""

    def __init__(self, C=0.4, max_iter=25, pos_weight=1.0, neg_weight=1.0, winsorize=True):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.pos_weight = float(pos_weight)
        self.neg_weight = float(neg_weight)
        self.winsorize = bool(winsorize)
        self.medians_ = None
        self.clip_lo_ = None
        self.clip_hi_ = None
        self.mean_ = None
        self.std_ = None
        self.intercept_ = 0.0
        self.coef_ = None

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def _transform(self, X, return_nan_mask=False):
        X = np.asarray(X, dtype=np.float64)
        nan_mask = ~np.isfinite(X)
        if nan_mask.any():
            X = X.copy()
            X[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        if self.clip_lo_ is not None and self.clip_hi_ is not None:
            X = np.clip(X, self.clip_lo_[None, :], self.clip_hi_[None, :])
        Z = (X - self.mean_) / self.std_
        if return_nan_mask:
            return Z, nan_mask
        return Z

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        medians = np.zeros(n_features, dtype=np.float64)
        clip_lo = np.full(n_features, -np.inf, dtype=np.float64)
        clip_hi = np.full(n_features, np.inf, dtype=np.float64)
        for j in range(n_features):
            col = X[:, j]
            valid = col[np.isfinite(col)]
            if len(valid) > 0:
                medians[j] = float(np.median(valid))
                if self.winsorize and len(np.unique(valid[:min(len(valid), 5000)])) > 5:
                    lo, hi = np.percentile(valid, [1.0, 99.0])
                    if hi > lo:
                        clip_lo[j] = float(lo)
                        clip_hi[j] = float(hi)

        self.medians_ = medians
        self.clip_lo_ = clip_lo
        self.clip_hi_ = clip_hi

        X_filled = X.copy()
        nan_mask = ~np.isfinite(X_filled)
        if nan_mask.any():
            X_filled[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        X_filled = np.clip(X_filled, self.clip_lo_[None, :], self.clip_hi_[None, :])

        self.mean_ = np.mean(X_filled, axis=0)
        std = np.std(X_filled, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        Z = (X_filled - self.mean_) / self.std_

        Xb = np.hstack([np.ones((n_samples, 1), dtype=np.float64), Z])
        sw = np.where(y == 1.0, self.pos_weight, self.neg_weight)
        if sample_weight is not None:
            ext_w = np.asarray(sample_weight, dtype=np.float64).ravel()
            if len(ext_w) != n_samples:
                raise ValueError(f"sample_weight length {len(ext_w)} does not match n_samples {n_samples}.")
            if np.any(ext_w < 0.0) or not np.all(np.isfinite(ext_w)):
                raise ValueError("sample_weight must be finite and non-negative.")
            sw = sw * ext_w

        sw_sum = float(np.sum(sw))
        if sw_sum <= 0.0:
            raise ValueError("Sum of sample weights must be positive.")
        p0 = float(np.clip(np.sum(sw * y) / sw_sum, 1e-5, 1.0 - 1e-5))

        theta = np.zeros(n_features + 1, dtype=np.float64)
        theta[0] = float(np.log(p0 / (1.0 - p0)))

        reg_vec = np.full(n_features + 1, 1.0 / max(self.C, 1e-6), dtype=np.float64)
        reg_vec[0] = 1e-6

        for _ in range(self.max_iter):
            probs = self._sigmoid(Xb @ theta)
            grad = Xb.T @ (sw * (probs - y)) + reg_vec * theta
            diag_h = np.maximum(sw * probs * (1.0 - probs), 1e-6)
            H = (Xb.T * diag_h) @ Xb + np.diag(reg_vec)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(H, grad, rcond=None)
            theta -= step
            if np.max(np.abs(step)) < 1e-7:
                break

        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:].copy()
        return self

    def predict_proba(self, X):
        Z = self._transform(X)
        return self._sigmoid(self.intercept_ + Z @ self.coef_)

    def explain(self, X, return_missing=False):
        if return_missing:
            Z, nan_mask = self._transform(X, return_nan_mask=True)
        else:
            Z = self._transform(X)
        n_samples = Z.shape[0]
        logit_contribs = Z * self.coef_[None, :]
        logits = self.intercept_ + np.sum(logit_contribs, axis=1)
        probs = self._sigmoid(logits)
        base_prob = float(self._sigmoid(np.array([self.intercept_]))[0])

        delta_z = logits - self.intercept_
        delta_p = probs - base_prob
        nonzero = np.abs(delta_z) > 1e-7
        scale = np.full(n_samples, base_prob * (1.0 - base_prob), dtype=np.float64)
        scale[nonzero] = delta_p[nonzero] / delta_z[nonzero]
        scaled_c = logit_contribs * scale[:, None]
        if return_missing:
            missing_c = np.where(nan_mask, scaled_c, 0.0)
            return probs, base_prob, scaled_c, missing_c
        return probs, base_prob, scaled_c

    def to_meta(self):
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "pos_weight": self.pos_weight,
            "neg_weight": self.neg_weight,
            "winsorize": self.winsorize,
            "intercept": float(self.intercept_),
        }

    def to_arrays(self):
        return {
            "medians": self.medians_,
            "clip_lo": self.clip_lo_,
            "clip_hi": self.clip_hi_,
            "mean": self.mean_,
            "std": self.std_,
            "coef": self.coef_,
        }

    @classmethod
    def from_parts(cls, meta, arrays):
        obj = cls(
            C=meta["C"],
            max_iter=meta["max_iter"],
            pos_weight=meta["pos_weight"],
            neg_weight=meta["neg_weight"],
            winsorize=meta["winsorize"],
        )
        obj.intercept_ = float(meta["intercept"])
        obj.medians_ = np.asarray(arrays["medians"], dtype=np.float64)
        obj.clip_lo_ = np.asarray(arrays["clip_lo"], dtype=np.float64)
        obj.clip_hi_ = np.asarray(arrays["clip_hi"], dtype=np.float64)
        obj.mean_ = np.asarray(arrays["mean"], dtype=np.float64)
        obj.std_ = np.asarray(arrays["std"], dtype=np.float64)
        obj.coef_ = np.asarray(arrays["coef"], dtype=np.float64)
        return obj
