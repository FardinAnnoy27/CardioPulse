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
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p)
    sp = p[order]
    n = len(y)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sp[j] == sp[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    pos_ranks = float(np.sum(ranks[y == 1]))
    return float((pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y_true, probs):
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p)
    ys = y[order]
    ps = p[order]
    distinct = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ys) - 1]
    tp = np.cumsum(ys)[distinct].astype(float)
    fp = (distinct + 1).astype(float) - tp
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def brier_score(y_true, probs):
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 0.0, 1.0)
    return float(np.mean((y - p) ** 2))


def log_loss_score(y_true, probs):
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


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
    return rep
