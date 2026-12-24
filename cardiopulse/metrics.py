import numpy as np


def confusion_matrix(y_true, y_pred):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_pred, dtype=int).ravel()
    return {
        "tn": int(np.sum((y == 0) & (p == 0))),
        "fp": int(np.sum((y == 0) & (p == 1))),
        "fn": int(np.sum((y == 1) & (p == 0))),
        "tp": int(np.sum((y == 1) & (p == 1))),
    }


def roc_auc_score(y_true, probs):
    """Vectorized Mann-Whitney U ROC-AUC with exact average-rank tie handling."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and probs must be non-empty arrays of equal length.")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    n = len(y)
    is_start = np.empty(n, dtype=bool)
    is_start[0] = True
    if n > 1:
        np.not_equal(sp[1:], sp[:-1], out=is_start[1:])
    starts = np.flatnonzero(is_start)
    ends = np.empty_like(starts)
    if len(starts) > 1:
        ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = 0.5 * (starts + ends - 1) + 1.0
    group_ids = np.cumsum(is_start) - 1
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = avg_ranks[group_ids]
    pos_ranks = float(np.sum(ranks[y == 1]))
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y_true, probs):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("y_true and probs must be non-empty arrays of equal length.")
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    ps = p[order]
    distinct = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ys) - 1]
    tp = np.cumsum(ys)[distinct].astype(np.float64)
    fp = (distinct + 1).astype(np.float64) - tp
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def brier_score(y_true, probs, sample_weight=None):
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    err = (y - p) ** 2
    if sample_weight is None:
        return float(np.mean(err))
    sw = np.asarray(sample_weight, dtype=np.float64).ravel()
    return float(np.sum(sw * err) / np.sum(sw))


def log_loss_score(y_true, probs, sample_weight=None):
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if sample_weight is None:
        return float(np.mean(ll))
    sw = np.asarray(sample_weight, dtype=np.float64).ravel()
    return float(np.sum(sw * ll) / np.sum(sw))


def ece_score(y_true, probs, n_bins=10, strategy="uniform"):
    """Expected Calibration Error (ECE) with uniform or quantile probability bins."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0 or n != len(p):
        raise ValueError("y_true and probs must be non-empty arrays of equal length.")
    n_bins = max(2, int(n_bins))
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) < 2:
            return float(abs(np.mean(y) - np.mean(p)))
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'.")

    ece = 0.0
    last = len(edges) - 2
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if b == last:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def classification_report(y_true, y_pred, probs=None):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    total = max(1, tn + fp + fn + tp)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    rep = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm,
    }
    if probs is not None:
        rep["roc_auc"] = round(roc_auc_score(y_true, probs), 4)
        rep["pr_auc"] = round(pr_auc_score(y_true, probs), 4)
        rep["brier"] = round(brier_score(y_true, probs), 4)
        rep["log_loss"] = round(log_loss_score(y_true, probs), 4)
        rep["ece"] = round(ece_score(y_true, probs), 4)
    return rep


class StratifiedKFold:
    """Pure-NumPy Stratified K-Fold splitter (balanced class proportions per fold)."""

    def __init__(self, n_splits=5, shuffle=True, random_state=42):
        if int(n_splits) < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, X, y):
        y_arr = np.asarray(y).ravel()
        n = len(y_arr)
        if hasattr(X, "__len__") and len(X) != n:
            raise ValueError(f"X length {len(X)} does not match y length {n}.")
        classes = np.unique(y_arr)
        k = self.n_splits
        rng = np.random.default_rng(self.random_state) if self.shuffle else None

        folds = [[] for _ in range(k)]
        for c in classes:
            idx_c = np.flatnonzero(y_arr == c)
            if self.shuffle:
                rng.shuffle(idx_c)
            for pos, i in enumerate(idx_c):
                folds[pos % k].append(int(i))

        all_idx = np.arange(n, dtype=np.int32)
        for fold in folds:
            va = np.asarray(sorted(fold), dtype=np.int32)
            mask = np.ones(n, dtype=bool)
            mask[va] = False
            yield all_idx[mask], va


class GroupKFold:
    """Pure-NumPy Group K-Fold splitter (Leave-One-Group-Out when n_splits=None)."""

    def __init__(self, n_splits=None):
        if n_splits is not None and int(n_splits) < 2:
            raise ValueError("n_splits must be None (Leave-One-Group-Out) or >= 2.")
        self.n_splits = None if n_splits is None else int(n_splits)

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("groups is required for GroupKFold.split().")
        g_arr = np.asarray(groups).ravel()
        n = len(g_arr)
        if hasattr(X, "__len__") and len(X) != n:
            raise ValueError(f"X length {len(X)} does not match groups length {n}.")

        uniq, inv = np.unique(g_arr, return_inverse=True)
        n_groups = len(uniq)
        if n_groups < 2:
            raise ValueError(f"At least 2 distinct groups are required, got {n_groups}.")
        k = n_groups if self.n_splits is None else self.n_splits
        if k > n_groups:
            raise ValueError(f"n_splits={k} cannot exceed number of distinct groups ({n_groups}).")

        counts = np.bincount(inv, minlength=n_groups)
        group_order = np.argsort(-counts, kind="mergesort")
        fold_sizes = np.zeros(k, dtype=np.int64)
        group_to_fold = np.empty(n_groups, dtype=np.int32)
        for g in group_order:
            target = int(np.argmin(fold_sizes))
            group_to_fold[g] = target
            fold_sizes[target] += counts[g]

        sample_folds = group_to_fold[inv]
        all_idx = np.arange(n, dtype=np.int32)
        for f in range(k):
            va_m = sample_folds == f
            yield all_idx[~va_m], all_idx[va_m]
