import numpy as np
from .tree import HistTree, compute_bin_edges, bin_matrix


class ForestPulse:
    """Pre-binned Random Forest bagging engine with native NaN routing and class weighting."""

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

    def fit(self, X, y, X_bins=None, bin_edges=None, nan_bin=None):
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
        rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_trees):
            boot_idx = rng.integers(0, n_samples, size=n_samples).astype(np.int32)
            tree = HistTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                max_bins=self.max_bins,
                mode="bag",
            )
            tree.fit_binned(X_bins, bin_edges, nan_bin, y, sample_weight=sw, idx=boot_idx, rng=rng)
            self.trees.append(tree)
        return self

    def predict_binned(self, X_bins):
        total = np.zeros(X_bins.shape[0], dtype=np.float64)
        for t in self.trees:
            total += t.predict_binned(X_bins)
        return np.clip(total / len(self.trees), 0.0, 1.0)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        total = np.zeros(X.shape[0], dtype=np.float64)
        for t in self.trees:
            total += t.predict(X)
        return np.clip(total / len(self.trees), 0.0, 1.0)

    def explain(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        total_preds = np.zeros(n_samples, dtype=np.float64)
        total_base = 0.0
        total_contribs = np.zeros((n_samples, n_features), dtype=np.float64)
        for t in self.trees:
            p, b, c = t.predict_with_contrib(X)
            total_preds += p
            total_base += b
            total_contribs += c
        inv_n = 1.0 / len(self.trees)
        return total_preds * inv_n, float(total_base * inv_n), total_contribs * inv_n
