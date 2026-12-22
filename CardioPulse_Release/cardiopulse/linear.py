import numpy as np


class LinearPulse:
    """Outlier-safe pure-NumPy L2 Logistic Regression (IRLS) with exact attribution."""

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

    def _transform(self, X):
        X = np.asarray(X, dtype=np.float64).copy()
        nan_mask = np.isnan(X)
        if nan_mask.any():
            X[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        if self.clip_lo_ is not None and self.clip_hi_ is not None:
            X = np.clip(X, self.clip_lo_[None, :], self.clip_hi_[None, :])
        return (X - self.mean_) / self.std_

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        medians = np.zeros(n_features, dtype=np.float64)
        clip_lo = np.full(n_features, -np.inf, dtype=np.float64)
        clip_hi = np.full(n_features, np.inf, dtype=np.float64)
        for j in range(n_features):
            valid = X[:, j]
            valid = valid[~np.isnan(valid)]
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
        nan_mask = np.isnan(X_filled)
        if nan_mask.any():
            X_filled[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        X_filled = np.clip(X_filled, self.clip_lo_[None, :], self.clip_hi_[None, :])

        self.mean_ = np.mean(X_filled, axis=0)
        std = np.std(X_filled, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        Z = (X_filled - self.mean_) / self.std_

        Xb = np.hstack([np.ones((n_samples, 1), dtype=np.float64), Z])
        sw = np.where(y == 1.0, self.pos_weight, self.neg_weight)
        p0 = float(np.clip(np.sum(sw * y) / np.sum(sw), 1e-5, 1.0 - 1e-5))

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

    def explain(self, X):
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
        return probs, base_prob, logit_contribs * scale[:, None]
