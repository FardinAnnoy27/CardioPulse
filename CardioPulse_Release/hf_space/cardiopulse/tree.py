import numpy as np


def compute_bin_edges(X, max_bins=64):
    """Pre-compute exact/quantile split edges with zero-inflated mode handling (uint8 safe)."""
    X = np.asarray(X, dtype=np.float64)
    max_bins = max(2, min(int(max_bins), 254))
    nan_bin = max_bins
    max_edges = max_bins - 1
    edges_list = []

    for f in range(X.shape[1]):
        col = X[:, f]
        valid = col[~np.isnan(col)]
        if len(valid) < 2:
            edges_list.append(np.empty(0, dtype=np.float64))
            continue
        uniq, counts = np.unique(valid, return_counts=True)
        if len(uniq) <= 1:
            edges_list.append(np.empty(0, dtype=np.float64))
        elif len(uniq) <= max_bins:
            edges_list.append(0.5 * (uniq[:-1] + uniq[1:]))
        else:
            mode_i = int(np.argmax(counts))
            mode_val = uniq[mode_i]
            mode_frac = counts[mode_i] / float(len(valid))

            if mode_frac >= 0.20:
                low = valid[valid < mode_val]
                high = valid[valid > mode_val]
                total_non = len(low) + len(high)
                budget = max(2, max_bins - 3)
                cands = []
                n_low = max(1, int(round(budget * (len(low) / float(total_non))))) if len(low) > 0 else 0
                n_high = max(1, budget - n_low) if len(high) > 0 else 0

                if len(low) > 0:
                    cands.append(0.5 * (float(np.max(low)) + float(mode_val)))
                    if len(low) > 1:
                        qs = np.linspace(0.0, 100.0, n_low + 1)[1:-1]
                        if len(qs) > 0:
                            cands.extend(np.percentile(low, qs).tolist())
                if len(high) > 0:
                    cands.append(0.5 * (float(mode_val) + float(np.min(high))))
                    if len(high) > 1:
                        qs = np.linspace(0.0, 100.0, n_high + 1)[1:-1]
                        if len(qs) > 0:
                            cands.extend(np.percentile(high, qs).tolist())
                cand = np.unique(np.asarray(cands, dtype=np.float64))
            else:
                qs = np.linspace(0.0, 100.0, max_bins + 1)[1:-1]
                cand = np.unique(np.percentile(valid, qs))

            cand = cand[(cand >= uniq[0]) & (cand < uniq[-1])]
            if len(cand) > max_edges:
                pick = np.unique(np.linspace(0, len(cand) - 1, max_edges).astype(int))
                cand = cand[pick]
            if len(cand) == 0:
                cand = np.array([0.5 * (uniq[0] + uniq[-1])], dtype=np.float64)
            edges_list.append(cand.astype(np.float64))

    return edges_list, nan_bin


def bin_matrix(X, bin_edges, nan_bin):
    """Map float64 matrix to Fortran-contiguous uint8 histogram bins; NaN maps to nan_bin."""
    X = np.asarray(X, dtype=np.float64)
    n_samples, n_features = X.shape
    out = np.full((n_samples, n_features), nan_bin, dtype=np.uint8, order="F")
    for f, edges in enumerate(bin_edges):
        if len(edges) == 0:
            continue
        col = X[:, f]
        valid_m = ~np.isnan(col)
        if valid_m.any():
            out[valid_m, f] = np.searchsorted(edges, col[valid_m], side="left").astype(np.uint8)
    return out


class HistTree:
    """Fast vectorized histogram tree with histogram subtraction, native NaN routing, and exact attribution."""

    def __init__(
        self,
        max_depth=3,
        min_samples_leaf=3,
        reg_lambda=2.0,
        reg_alpha=0.1,
        gamma=0.0,
        min_child_weight=1.0,
        max_features=None,
        max_bins=64,
        mode="boost",
        random_state=None,
    ):
        if mode not in ("boost", "bag"):
            raise ValueError("mode must be 'boost' or 'bag'.")
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.max_features = max_features
        self.max_bins = int(max_bins)
        self.mode = mode
        self.random_state = random_state
        self.nan_bin = min(self.max_bins, 254)
        self.tree = None

    def _soft_scalar(self, g):
        a = self.reg_alpha
        if a <= 0.0:
            return g
        if g > a:
            return g - a
        if g < -a:
            return g + a
        return 0.0

    def _soft_vec(self, g):
        a = self.reg_alpha
        if a <= 0.0:
            return g
        return np.sign(g) * np.maximum(np.abs(g) - a, 0.0)

    def _compute_boost_hists(self, X_bins, bin_edges, feat_idxs, idx, grad, hess):
        minlength = self.nan_bin + 1
        g_node = grad[idx]
        h_node = hess[idx]
        hists = {}
        for f in feat_idxs:
            if len(bin_edges[f]) == 0:
                continue
            bcol = X_bins[idx, f]
            hists[int(f)] = (
                np.bincount(bcol, minlength=minlength),
                np.bincount(bcol, weights=g_node, minlength=minlength),
                np.bincount(bcol, weights=h_node, minlength=minlength),
            )
        return hists

    def _subtract_boost_hists(self, parent_hists, small_hists):
        out = {}
        for f, (sc, sg, sh) in small_hists.items():
            pc, pg, ph = parent_hists[f]
            out[f] = (pc - sc, pg - sg, np.maximum(ph - sh, 0.0))
        return out

    def _build(self, X_bins, bin_edges, idx, y, grad, hess, w, wy, depth, rng, feat_subset=None, node_hists=None):
        n_node = len(idx)
        n_features = X_bins.shape[1]
        nan_bin = self.nan_bin
        min_leaf = self.min_samples_leaf
        is_boost = self.mode == "boost"

        if is_boost:
            g_node = grad[idx]
            h_node = hess[idx]
            G_sum = float(np.sum(g_node))
            H_sum = float(np.sum(h_node))
            g_soft = self._soft_scalar(G_sum)
            node_val = -g_soft / (H_sum + self.reg_lambda)
            if node_val == 0.0:
                node_val = 0.0
            if depth >= self.max_depth or n_node < min_leaf * 2 or H_sum < self.min_child_weight:
                return {"leaf": node_val}
            parent_score = (g_soft * g_soft) / (H_sum + self.reg_lambda)
            best_score = 0.0
            if feat_subset is None:
                if self.max_features is not None and self.max_features < n_features:
                    feat_idxs = rng.choice(n_features, self.max_features, replace=False)
                else:
                    feat_idxs = np.arange(n_features, dtype=np.int32)
            else:
                feat_idxs = feat_subset
            if node_hists is None:
                node_hists = self._compute_boost_hists(X_bins, bin_edges, feat_idxs, idx, grad, hess)
            hist_iter = node_hists.items()
        else:
            w_node = w[idx]
            wy_node = wy[idx]
            w_sum = float(np.sum(w_node))
            wy_sum = float(np.sum(wy_node))
            node_val = float(wy_sum / w_sum) if w_sum > 0.0 else 0.0
            if depth >= self.max_depth or n_node < min_leaf * 2 or node_val <= 1e-12 or node_val >= 1.0 - 1e-12:
                return {"leaf": node_val}
            best_score = 2.0 * node_val * (1.0 - node_val)
            if self.max_features is not None and self.max_features < n_features:
                feat_idxs = rng.choice(n_features, self.max_features, replace=False)
            else:
                feat_idxs = np.arange(n_features, dtype=np.int32)
            minlength = nan_bin + 1
            hist_iter = (
                (
                    int(f),
                    (
                        bcol_cnt,
                        np.bincount(bcol, weights=w_node, minlength=minlength),
                        np.bincount(bcol, weights=wy_node, minlength=minlength),
                    ),
                )
                for f in feat_idxs
                if len(bin_edges[f]) > 0
                for bcol in (X_bins[idx, f],)
                for bcol_cnt in (np.bincount(bcol, minlength=minlength),)
            )

        best_split = None
        lam = self.reg_lambda
        gam = self.gamma
        min_cw = self.min_child_weight

        for f, (cnt_h, a_h, b_h) in hist_iter:
            edges = bin_edges[f]
            n_valid_bins = len(edges) + 1
            cnt_v = cnt_h[:n_valid_bins]
            cnt_nan = int(cnt_h[nan_bin])
            if (n_node - cnt_nan) < 2:
                continue

            cL_v = np.cumsum(cnt_v[:-1])
            cR_v = np.cumsum(cnt_v[:0:-1])[::-1]
            a_v = a_h[:n_valid_bins]
            b_v = b_h[:n_valid_bins]
            a_nan = float(a_h[nan_bin])
            b_nan = float(b_h[nan_bin])
            aL_v = np.cumsum(a_v[:-1])
            aR_v = np.cumsum(a_v[:0:-1])[::-1]
            bL_v = np.cumsum(b_v[:-1])
            bR_v = np.cumsum(b_v[:0:-1])[::-1]
            directions = (True, False) if cnt_nan > 0 else (True,)

            for go_left in directions:
                if cnt_nan > 0:
                    if go_left:
                        cL, cR = cL_v + cnt_nan, cR_v
                        aL, aR = aL_v + a_nan, aR_v
                        bL, bR = bL_v + b_nan, bR_v
                    else:
                        cL, cR = cL_v, cR_v + cnt_nan
                        aL, aR = aL_v, aR_v + a_nan
                        bL, bR = bL_v, bR_v + b_nan
                else:
                    cL, cR, aL, aR, bL, bR = cL_v, cR_v, aL_v, aR_v, bL_v, bR_v

                if is_boost:
                    valid_m = (cL >= min_leaf) & (cR >= min_leaf) & (bL >= min_cw) & (bR >= min_cw)
                    if not valid_m.any():
                        continue
                    sL = (self._soft_vec(aL[valid_m]) ** 2) / (bL[valid_m] + lam)
                    sR = (self._soft_vec(aR[valid_m]) ** 2) / (bR[valid_m] + lam)
                    gains = 0.5 * (sL + sR - parent_score) - gam
                    j_rel = int(np.argmax(gains))
                    g_val = float(gains[j_rel])
                    if g_val > best_score:
                        best_score = g_val
                        b_idx = int(np.flatnonzero(valid_m)[j_rel])
                        dl = bool(go_left) if cnt_nan > 0 else bool(cL[b_idx] >= cR[b_idx])
                        best_split = (f, float(edges[b_idx]), b_idx, dl)
                else:
                    valid_m = (cL >= min_leaf) & (cR >= min_leaf) & (aL > 0.0) & (aR > 0.0)
                    if not valid_m.any():
                        continue
                    wLm, wRm = aL[valid_m], aR[valid_m]
                    pL = bL[valid_m] / wLm
                    pR = bR[valid_m] / wRm
                    gini_s = (wLm * 2.0 * pL * (1.0 - pL) + wRm * 2.0 * pR * (1.0 - pR)) / (wLm + wRm)
                    j_rel = int(np.argmin(gini_s))
                    gs_val = float(gini_s[j_rel])
                    if gs_val < best_score - 1e-12:
                        best_score = gs_val
                        b_idx = int(np.flatnonzero(valid_m)[j_rel])
                        dl = bool(go_left) if cnt_nan > 0 else bool(cL[b_idx] >= cR[b_idx])
                        best_split = (f, float(edges[b_idx]), b_idx, dl)

        if best_split is None:
            return {"leaf": node_val}

        f, thr, b_idx, default_left = best_split
        bcol_best = X_bins[idx, f]
        left_m = (bcol_best <= b_idx) | ((bcol_best == nan_bin) & default_left)
        l_idx = idx[left_m]
        r_idx = idx[~left_m]
        if len(l_idx) < min_leaf or len(r_idx) < min_leaf:
            return {"leaf": node_val}

        l_hists = r_hists = None
        if is_boost and feat_subset is not None:
            can_l = (depth + 1 < self.max_depth) and (len(l_idx) >= min_leaf * 2)
            can_r = (depth + 1 < self.max_depth) and (len(r_idx) >= min_leaf * 2)
            if can_l or can_r:
                if len(l_idx) <= len(r_idx):
                    small_h = self._compute_boost_hists(X_bins, bin_edges, feat_subset, l_idx, grad, hess)
                    if can_l:
                        l_hists = small_h
                    if can_r:
                        r_hists = self._subtract_boost_hists(node_hists, small_h)
                else:
                    small_h = self._compute_boost_hists(X_bins, bin_edges, feat_subset, r_idx, grad, hess)
                    if can_r:
                        r_hists = small_h
                    if can_l:
                        l_hists = self._subtract_boost_hists(node_hists, small_h)

        return {
            "feature": f,
            "threshold": thr,
            "bin": b_idx,
            "default_left": default_left,
            "value": node_val,
            "left": self._build(X_bins, bin_edges, l_idx, y, grad, hess, w, wy, depth + 1, rng, feat_subset, l_hists),
            "right": self._build(X_bins, bin_edges, r_idx, y, grad, hess, w, wy, depth + 1, rng, feat_subset, r_hists),
        }

    def fit_binned(self, X_bins, bin_edges, nan_bin, y, grad=None, hess=None, sample_weight=None, idx=None, rng=None, feat_subset=None):
        self.nan_bin = int(nan_bin)
        if rng is None:
            rng = np.random.default_rng(self.random_state)
        if idx is None:
            idx = np.arange(X_bins.shape[0], dtype=np.int32)
        if self.mode == "boost":
            if grad is None or hess is None:
                raise ValueError("grad and hess are required for mode='boost'.")
            w = wy = None
        else:
            w = np.ones(len(y), dtype=np.float64) if sample_weight is None else sample_weight
            wy = w * y
        self.tree = self._build(X_bins, bin_edges, idx, y, grad, hess, w, wy, 0, rng, feat_subset=feat_subset)
        return self

    def fit(self, X, y, grad=None, hess=None, sample_weight=None, rng=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        edges, nan_bin = compute_bin_edges(X, max_bins=self.max_bins)
        X_bins = bin_matrix(X, edges, nan_bin)
        g = None if grad is None else np.asarray(grad, dtype=np.float64)
        h = None if hess is None else np.asarray(hess, dtype=np.float64)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        return self.fit_binned(X_bins, edges, nan_bin, y, grad=g, hess=h, sample_weight=w, rng=rng)

    def _pred_bins_arr(self, X_bins, idx, node, out):
        if len(idx) == 0:
            return
        if "leaf" in node:
            out[idx] = node["leaf"]
            return
        bcol = X_bins[idx, node["feature"]]
        go_l = (bcol <= node["bin"]) | ((bcol == self.nan_bin) & node["default_left"])
        self._pred_bins_arr(X_bins, idx[go_l], node["left"], out)
        self._pred_bins_arr(X_bins, idx[~go_l], node["right"], out)

    def _pred_raw_arr(self, X, idx, node, out):
        if len(idx) == 0:
            return
        if "leaf" in node:
            out[idx] = node["leaf"]
            return
        col = X[idx, node["feature"]]
        nan_m = np.isnan(col)
        go_l = (~nan_m & (col <= node["threshold"])) | (nan_m & node["default_left"])
        self._pred_raw_arr(X, idx[go_l], node["left"], out)
        self._pred_raw_arr(X, idx[~go_l], node["right"], out)

    def _pred_contrib_arr(self, X, idx, node, out_p, out_c):
        if len(idx) == 0:
            return
        if "leaf" in node:
            out_p[idx] = node["leaf"]
            return
        f = node["feature"]
        col = X[idx, f]
        nan_m = np.isnan(col)
        go_l = (~nan_m & (col <= node["threshold"])) | (nan_m & node["default_left"])
        l_idx = idx[go_l]
        r_idx = idx[~go_l]
        pval = node["value"]
        if len(l_idx):
            ln = node["left"]
            lval = ln["leaf"] if "leaf" in ln else ln["value"]
            out_c[l_idx, f] += lval - pval
            self._pred_contrib_arr(X, l_idx, ln, out_p, out_c)
        if len(r_idx):
            rn = node["right"]
            rval = rn["leaf"] if "leaf" in rn else rn["value"]
            out_c[r_idx, f] += rval - pval
            self._pred_contrib_arr(X, r_idx, rn, out_p, out_c)

    def predict_binned(self, X_bins):
        out = np.empty(X_bins.shape[0], dtype=np.float64)
        self._pred_bins_arr(X_bins, np.arange(X_bins.shape[0], dtype=np.int32), self.tree, out)
        return out

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(X.shape[0], dtype=np.float64)
        self._pred_raw_arr(X, np.arange(X.shape[0], dtype=np.int32), self.tree, out)
        return out

    def predict_with_contrib(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        root_val = float(self.tree["leaf"] if "leaf" in self.tree else self.tree["value"])
        out_p = np.empty(n_samples, dtype=np.float64)
        out_c = np.zeros((n_samples, n_features), dtype=np.float64)
        self._pred_contrib_arr(X, np.arange(n_samples, dtype=np.int32), self.tree, out_p, out_c)
        return out_p, root_val, out_c
