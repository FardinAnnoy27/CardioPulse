import numpy as np
from .tree import HistTree, compute_bin_edges, bin_matrix


class ForestPulse:
    """Pre-binned Random Forest bagging engine with histogram subtraction, native NaN routing, and sample weighting."""

    def __init__(
        self,
        n_trees=40,
        max_depth=6,
        min_samples_leaf=3,
        max_features=None,
        max_bins=64,
        pos_weight=1.0,
        neg_weight=1.0,
        random_state=42,
    ):
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_bins = int(max_bins)
        self.pos_weight = float(pos_weight)
        self.neg_weight = float(neg_weight)
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y, X_bins=None, bin_edges=None, nan_bin=None, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        if X_bins is None or bin_edges is None or nan_bin is None:
            bin_edges, nan_bin = compute_bin_edges(X, max_bins=self.max_bins)
            X_bins = bin_matrix(X, bin_edges, nan_bin)

        if self.max_features is None:
            max_feat = max(1, int(np.sqrt(n_features)))
        else:
            max_feat = max(1, min(n_features, int(self.max_features)))

        sw = np.where(y == 1.0, self.pos_weight, self.neg_weight)
        if sample_weight is not None:
            ext_w = np.asarray(sample_weight, dtype=np.float64).ravel()
            if len(ext_w) != n_samples:
                raise ValueError(f"sample_weight length {len(ext_w)} does not match n_samples {n_samples}.")
            if np.any(ext_w < 0.0) or not np.all(np.isfinite(ext_w)):
                raise ValueError("sample_weight must be finite and non-negative.")
            sw = sw * ext_w

        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_trees):
            # Fold bootstrap duplicates into sorted unique indices + multiplicity weights (~37% smaller, better cache locality)
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            boot_mult = np.bincount(boot_idx, minlength=n_samples).astype(np.float64)
            uniq_idx = np.flatnonzero(boot_mult > 0).astype(np.int32)
            w_tree = sw * boot_mult

            tree = HistTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                max_bins=self.max_bins,
                mode="bag",
            )
            tree.fit_binned(
                X_bins, bin_edges, nan_bin, y,
                sample_weight=w_tree, sample_count=boot_mult, idx=uniq_idx, rng=rng,
            )
            self.trees.append(tree)
        return self

    def predict_binned(self, X_bins):
        n = X_bins.shape[0]
        total = np.zeros(n, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        for t in self.trees:
            t.predict_binned(X_bins, out=buf)
            total += buf
        return np.clip(total / len(self.trees), 0.0, 1.0)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        total = np.zeros(n, dtype=np.float64)
        buf = np.empty(n, dtype=np.float64)
        for t in self.trees:
            t.predict(X, out=buf)
            total += buf
        return np.clip(total / len(self.trees), 0.0, 1.0)

    def explain(self, X, return_missing=False):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        total_preds = np.zeros(n_samples, dtype=np.float64)
        total_base = 0.0
        total_contribs = np.zeros((n_samples, n_features), dtype=np.float64)
        total_missing = np.zeros((n_samples, n_features), dtype=np.float64) if return_missing else None
        for t in self.trees:
            if return_missing:
                p, b, c, m = t.predict_with_contrib(X, return_missing=True)
                total_missing += m
            else:
                p, b, c = t.predict_with_contrib(X)
            total_preds += p
            total_base += b
            total_contribs += c
        inv_n = 1.0 / len(self.trees)
        if return_missing:
            return total_preds * inv_n, float(total_base * inv_n), total_contribs * inv_n, total_missing * inv_n
        return total_preds * inv_n, float(total_base * inv_n), total_contribs * inv_n
