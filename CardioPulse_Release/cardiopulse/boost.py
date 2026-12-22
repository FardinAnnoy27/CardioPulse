import numpy as np
from .tree import HistTree, compute_bin_edges, bin_matrix


class GradPulse:
    """Fast 2nd-order gradient boosting with histogram subtraction, native NaNs, and early stopping."""

    def __init__(
        self,
        n_rounds=120,
        lr=0.07,
        max_depth=3,
        min_samples_leaf=3,
        reg_lambda=2.0,
        reg_alpha=0.1,
        gamma=0.05,
        min_child_weight=2.0,
        subsample=0.8,
        colsample=0.8,
        max_bins=64,
        pos_weight=1.0,
        neg_weight=1.0,
        random_state=42,
    ):
        self.n_rounds = int(n_rounds)
        self.lr = float(lr)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.max_bins = int(max_bins)
        self.pos_weight = float(pos_weight)
        self.neg_weight = float(neg_weight)
        self.random_state = random_state
        self.trees = []
        self.base_score = 0.0
        self.best_round_ = 0

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def fit(self, X, y, X_val=None, y_val=None, early_stopping_rounds=None, X_bins=None, Xv_bins=None, bin_edges=None, nan_bin=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        if X_bins is None or bin_edges is None or nan_bin is None:
            bin_edges, nan_bin = compute_bin_edges(X, max_bins=self.max_bins)
            X_bins = bin_matrix(X, bin_edges, nan_bin)

        sw = np.where(y == 1.0, self.pos_weight, self.neg_weight)
        p0 = float(np.clip(np.sum(sw * y) / np.sum(sw), 1e-5, 1.0 - 1e-5))
        self.base_score = float(np.log(p0 / (1.0 - p0)))

        raw_preds = np.full(n_samples, self.base_score, dtype=np.float64)
        max_feat = max(1, min(n_features, int(np.ceil(n_features * self.colsample))))
        row_count = max(self.min_samples_leaf * 2, int(n_samples * self.subsample))
        rng = np.random.default_rng(self.random_state)
        self.trees = []

        use_es = (Xv_bins is not None or X_val is not None) and y_val is not None and bool(early_stopping_rounds)
        if use_es:
            y_val = np.asarray(y_val, dtype=np.float64)
            if Xv_bins is None:
                Xv_bins = bin_matrix(np.asarray(X_val, dtype=np.float64), bin_edges, nan_bin)
            sw_val = np.where(y_val == 1.0, self.pos_weight, self.neg_weight)
            val_raw = np.full(len(y_val), self.base_score, dtype=np.float64)
            best_loss = float("inf")
            best_n = 1
            no_improve = 0

        all_idx = np.arange(n_samples, dtype=np.int32)
        all_feats = np.arange(n_features, dtype=np.int32)

        for r in range(self.n_rounds):
            probs = self._sigmoid(raw_preds)
            grad = sw * (probs - y)
            hess = np.maximum(sw * probs * (1.0 - probs), 1e-6)

            if self.subsample < 1.0 and row_count < n_samples:
                row_idx = rng.choice(n_samples, row_count, replace=False).astype(np.int32)
            else:
                row_idx = all_idx

            if max_feat < n_features:
                tree_feats = rng.choice(n_features, max_feat, replace=False).astype(np.int32)
            else:
                tree_feats = all_feats

            tree = HistTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha,
                gamma=self.gamma,
                min_child_weight=self.min_child_weight,
                max_features=max_feat,
                max_bins=self.max_bins,
                mode="boost",
            )
            tree.fit_binned(X_bins, bin_edges, nan_bin, y, grad=grad, hess=hess, idx=row_idx, rng=rng, feat_subset=tree_feats)
            raw_preds += self.lr * tree.predict_binned(X_bins)
            self.trees.append(tree)

            if use_es:
                val_raw += self.lr * tree.predict_binned(Xv_bins)
                p_v = np.clip(self._sigmoid(val_raw), 1e-7, 1.0 - 1e-7)
                v_loss = float(-np.mean(sw_val * (y_val * np.log(p_v) + (1.0 - y_val) * np.log(1.0 - p_v))))
                if v_loss < best_loss - 1e-5:
                    best_loss = v_loss
                    best_n = r + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= early_stopping_rounds:
                        break

        if use_es:
            self.trees = self.trees[:best_n]
        self.best_round_ = len(self.trees)
        return self

    def predict_binned(self, X_bins):
        raw = np.full(X_bins.shape[0], self.base_score, dtype=np.float64)
        for t in self.trees:
            raw += self.lr * t.predict_binned(X_bins)
        return self._sigmoid(raw)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        raw = np.full(X.shape[0], self.base_score, dtype=np.float64)
        for t in self.trees:
            raw += self.lr * t.predict(X)
        return self._sigmoid(raw)

    def explain(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        total_base_logit = self.base_score
        logit_contribs = np.zeros((n_samples, n_features), dtype=np.float64)
        for t in self.trees:
            _, b, c = t.predict_with_contrib(X)
            total_base_logit += self.lr * b
            logit_contribs += self.lr * c

        logits = total_base_logit + np.sum(logit_contribs, axis=1)
        probs = self._sigmoid(logits)
        base_prob = float(self._sigmoid(np.array([total_base_logit]))[0])

        delta_z = logits - total_base_logit
        delta_p = probs - base_prob
        nonzero = np.abs(delta_z) > 1e-7
        scale = np.full(n_samples, base_prob * (1.0 - base_prob), dtype=np.float64)
        scale[nonzero] = delta_p[nonzero] / delta_z[nonzero]
        return probs, base_prob, logit_contribs * scale[:, None]
