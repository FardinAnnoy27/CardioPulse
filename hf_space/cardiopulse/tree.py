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
        nan_m = np.isnan(col)
        if not nan_m.any():
            out[:, f] = np.searchsorted(edges, col, side="left").astype(np.uint8)
        else:
            valid_m = ~nan_m
            if valid_m.any():
                out[valid_m, f] = np.searchsorted(edges, col[valid_m], side="left").astype(np.uint8)
    return out


class HistTree:
    """Vectorized 2D-histogram tree with flat array storage, subtraction (boost & bag), native NaN routing, and exact attribution."""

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

        self.feature_ = None
        self.bin_ = None
        self.threshold_ = None
        self.default_left_ = None
        self.left_ = None
        self.right_ = None
        self.value_ = None
        self.n_nodes_ = 0

    def _node_to_dict(self, nid):
        f = int(self.feature_[nid])
        if f < 0:
            return {"leaf": float(self.value_[nid])}
        return {
            "feature": f,
            "threshold": float(self.threshold_[nid]),
            "bin": int(self.bin_[nid]),
            "default_left": bool(self.default_left_[nid]),
            "value": float(self.value_[nid]),
            "left": self._node_to_dict(int(self.left_[nid])),
            "right": self._node_to_dict(int(self.right_[nid])),
        }

    @property
    def tree(self):
        if self.feature_ is None or self.n_nodes_ == 0:
            return None
        return self._node_to_dict(0)

    def _soft_scalar(self, g):
        a = self.reg_alpha
        if a <= 0.0:
            return g
        if g > a:
            return g - a
        if g < -a:
            return g + a
        return 0.0

    def _compute_hists_2d(self, X_cols, feats, idx, c_vec, a_vec, b_vec, width):
        k = len(feats)
        a_node = a_vec[idx]
        b_node = b_vec[idx]
        bincount = np.bincount
        a_H = np.empty((k, width), dtype=np.float64)
        b_H = np.empty((k, width), dtype=np.float64)

        if c_vec is None:
            cnt_H = np.empty((k, width), dtype=np.int64)
            for i in range(k):
                bcol = X_cols[int(feats[i])][idx]
                cnt_H[i] = bincount(bcol, minlength=width)
                a_H[i] = bincount(bcol, weights=a_node, minlength=width)
                b_H[i] = bincount(bcol, weights=b_node, minlength=width)
        else:
            c_node = c_vec[idx]
            cnt_H = np.empty((k, width), dtype=np.float64)
            for i in range(k):
                bcol = X_cols[int(feats[i])][idx]
                cnt_H[i] = bincount(bcol, weights=c_node, minlength=width)
                a_H[i] = bincount(bcol, weights=a_node, minlength=width)
                b_H[i] = bincount(bcol, weights=b_node, minlength=width)
        return cnt_H, a_H, b_H

    def _subtract_hists_2d(self, parent_h, small_h, is_boost):
        pc, pa, pb = parent_h
        sc, sa, sb = small_h
        if is_boost:
            return pc - sc, pa - sa, np.maximum(pb - sb, 0.0)
        return np.maximum(pc - sc, 0.0), np.maximum(pa - sa, 0.0), np.maximum(pb - sb, 0.0)

    def _score_direction(
        self, cL, cR, aL, aR, bL, bR, vm_base, best_pair,
        is_boost, lam, alpha, min_leaf, min_cw,
    ):
        if is_boost:
            vm = vm_base & (cL >= min_leaf) & (cR >= min_leaf) & (bL >= min_cw) & (bR >= min_cw)
            if not vm.any():
                return None
            if alpha > 0.0:
                aLs = np.maximum(np.abs(aL) - alpha, 0.0)
                aRs = np.maximum(np.abs(aR) - alpha, 0.0)
            else:
                aLs = aL
                aRs = aR
            dL = bL + lam
            dR = bR + lam
            vm = vm & (dL > 0.0) & (dR > 0.0)
            if not vm.any():
                return None
            dLs = np.where(vm, dL, 1.0)
            dRs = np.where(vm, dR, 1.0)
            scores = np.where(vm, (aLs * aLs) / dLs + (aRs * aRs) / dRs, -np.inf)
        else:
            vm = vm_base & (cL >= min_leaf) & (cR >= min_leaf) & (aL > 0.0) & (aR > 0.0)
            if not vm.any():
                return None
            dLs = np.where(vm, aL, 1.0)
            dRs = np.where(vm, aR, 1.0)
            scores = np.where(vm, (bL * bL) / dLs + (bR * bR) / dRs, -np.inf)

        flat_i = int(np.argmax(scores))
        n_cols = vm.shape[1]
        k_i = flat_i // n_cols
        b_idx = flat_i % n_cols
        val = float(scores[k_i, b_idx])
        if val > best_pair:
            return (
                val, k_i, b_idx,
                float(cL[k_i, b_idx]), float(cR[k_i, b_idx]),
                float(aL[k_i, b_idx]), float(aR[k_i, b_idx]),
                float(bL[k_i, b_idx]), float(bR[k_i, b_idx]),
            )
        return None

    def _find_best_split_vec(
        self, cnt_H, a_H, b_H, sub_feats, valid_mask, bin_edges,
        c_total, a_sum, b_sum, max_edges, nan_bin,
        is_boost, best_pair,
    ):
        lam = self.reg_lambda
        alpha = self.reg_alpha
        min_leaf = self.min_samples_leaf
        min_cw = self.min_child_weight

        c_nan = cnt_H[:, nan_bin]
        a_nan = a_H[:, nan_bin]
        b_nan = b_H[:, nan_bin]

        c_tot_v = c_total - c_nan
        a_tot_v = a_sum - a_nan
        b_tot_v = np.maximum(b_sum - b_nan, 0.0)
        vm_base = valid_mask & (c_tot_v >= 2.0)[:, None]
        if not vm_base.any():
            return None

        cL_v = cnt_H[:, :max_edges].cumsum(axis=1)
        cR_v = c_tot_v[:, None] - cL_v
        aL_v = a_H[:, :max_edges].cumsum(axis=1)
        aR_v = a_tot_v[:, None] - aL_v
        bL_v = b_H[:, :max_edges].cumsum(axis=1)
        bR_v = np.maximum(b_tot_v[:, None] - bL_v, 0.0)

        best = None
        nan_rows = c_nan > 0
        if not nan_rows.any():
            cand = self._score_direction(
                cL_v, cR_v, aL_v, aR_v, bL_v, bR_v, vm_base, best_pair,
                is_boost, lam, alpha, min_leaf, min_cw,
            )
            if cand is not None:
                _, k_i, b_idx, cl, cr, al, ar, bl, br = cand
                f = int(sub_feats[k_i])
                dl = bool(cL_v[k_i, b_idx] >= cR_v[k_i, b_idx])
                best = (f, float(bin_edges[f][b_idx]), b_idx, dl, cl, cr, al, ar, bl, br)
            return best

        # Direction 1: NaNs go left
        cL_1 = cL_v + c_nan[:, None]
        aL_1 = aL_v + a_nan[:, None]
        bL_1 = bL_v + b_nan[:, None]
        cand1 = self._score_direction(
            cL_1, cR_v, aL_1, aR_v, bL_1, bR_v, vm_base, best_pair,
            is_boost, lam, alpha, min_leaf, min_cw,
        )
        if cand1 is not None:
            best_pair, k_i, b_idx, cl, cr, al, ar, bl, br = cand1
            f = int(sub_feats[k_i])
            dl = True if nan_rows[k_i] else bool(cL_v[k_i, b_idx] >= cR_v[k_i, b_idx])
            best = (f, float(bin_edges[f][b_idx]), b_idx, dl, cl, cr, al, ar, bl, br)

        # Direction 2: NaNs go right (features with NaNs only)
        cRn = cR_v[nan_rows] + c_nan[nan_rows, None]
        aRn = aR_v[nan_rows] + a_nan[nan_rows, None]
        bRn = bR_v[nan_rows] + b_nan[nan_rows, None]
        cand2 = self._score_direction(
            cL_v[nan_rows], cRn, aL_v[nan_rows], aRn, bL_v[nan_rows], bRn,
            vm_base[nan_rows], best_pair,
            is_boost, lam, alpha, min_leaf, min_cw,
        )
        if cand2 is not None:
            _, k_rel, b_idx, cl, cr, al, ar, bl, br = cand2
            k_full = int(np.flatnonzero(nan_rows)[k_rel])
            f = int(sub_feats[k_full])
            best = (f, float(bin_edges[f][b_idx]), b_idx, False, cl, cr, al, ar, bl, br)

        return best

    def _build_node(
        self, X_cols, bin_edges, idx, depth, rng,
        is_boost, c_vec, a_vec, b_vec,
        c_total, a_sum, b_sum,
        hist_feats, feat_to_pos, full_valid_mask, max_edges, width, use_sub,
        n_features, feat_subset, node_hists,
        out_feat, out_bin, out_thr, out_dleft, out_left, out_right, out_val,
    ):
        nan_b_u8 = np.uint8(self.nan_bin)
        min_leaf = self.min_samples_leaf

        if is_boost:
            denom = b_sum + self.reg_lambda
            g_soft = self._soft_scalar(a_sum)
            node_val = (-g_soft / denom) if denom > 0.0 else 0.0
            if node_val == 0.0:
                node_val = 0.0
        else:
            node_val = float(b_sum / a_sum) if a_sum > 0.0 else 0.0

        nid = len(out_feat)
        out_feat.append(-1)
        out_bin.append(0)
        out_thr.append(0.0)
        out_dleft.append(False)
        out_left.append(-1)
        out_right.append(-1)
        out_val.append(node_val)

        if is_boost:
            denom = b_sum + self.reg_lambda
            if depth >= self.max_depth or c_total < min_leaf * 2 or b_sum < self.min_child_weight or denom <= 0.0:
                return nid
            best_pair = (g_soft * g_soft) / denom + 2.0 * self.gamma
        else:
            if (
                depth >= self.max_depth
                or c_total < min_leaf * 2
                or a_sum <= 0.0
                or node_val <= 1e-12
                or node_val >= 1.0 - 1e-12
            ):
                return nid
            best_pair = (b_sum * b_sum) / a_sum + 0.5 * a_sum * 1e-12

        if feat_subset is not None:
            sub_feats = feat_subset
        elif self.max_features is not None and self.max_features < n_features:
            sub_feats = rng.choice(n_features, self.max_features, replace=False).astype(np.int32)
        else:
            sub_feats = hist_feats

        if use_sub:
            if node_hists is None:
                node_hists = self._compute_hists_2d(X_cols, hist_feats, idx, c_vec, a_vec, b_vec, width)
            if feat_subset is not None and is_boost:
                best_split = self._find_best_split_vec(
                    node_hists[0], node_hists[1], node_hists[2],
                    hist_feats, full_valid_mask, bin_edges,
                    c_total, a_sum, b_sum, max_edges, self.nan_bin,
                    is_boost, best_pair,
                )
            else:
                pos = feat_to_pos[sub_feats]
                sel = pos[pos >= 0]
                if len(sel) == 0:
                    return nid
                best_split = self._find_best_split_vec(
                    node_hists[0][sel], node_hists[1][sel], node_hists[2][sel],
                    hist_feats[sel], full_valid_mask[sel], bin_edges,
                    c_total, a_sum, b_sum, max_edges, self.nan_bin,
                    is_boost, best_pair,
                )
        else:
            pos = feat_to_pos[sub_feats]
            sel = pos[pos >= 0]
            if len(sel) == 0:
                return nid
            act_sub = hist_feats[sel]
            h_sub = self._compute_hists_2d(X_cols, act_sub, idx, c_vec, a_vec, b_vec, width)
            best_split = self._find_best_split_vec(
                h_sub[0], h_sub[1], h_sub[2],
                act_sub, full_valid_mask[sel], bin_edges,
                c_total, a_sum, b_sum, max_edges, self.nan_bin,
                is_boost, best_pair,
            )

        if best_split is None:
            return nid

        f, thr, b_idx, default_left, c_l, c_r, a_l, a_r, b_l, b_r = best_split
        bcol_best = X_cols[f][idx]
        b_u8 = np.uint8(b_idx)
        left_m = (bcol_best <= b_u8) | (bcol_best == nan_b_u8) if default_left else (bcol_best <= b_u8)
        l_idx = idx[left_m]
        r_idx = idx[~left_m]
        if len(l_idx) == 0 or len(r_idx) == 0:
            return nid

        if c_vec is None:
            c_l, c_r = len(l_idx), len(r_idx)
        if c_l < min_leaf or c_r < min_leaf:
            return nid

        if is_boost:
            b_l = max(0.0, b_l)
            b_r = max(0.0, b_r)
        else:
            a_l = max(0.0, a_l)
            a_r = max(0.0, a_r)
            b_l = max(0.0, b_l)
            b_r = max(0.0, b_r)

        l_hists = r_hists = None
        if use_sub:
            can_l = (depth + 1 < self.max_depth) and (c_l >= min_leaf * 2)
            can_r = (depth + 1 < self.max_depth) and (c_r >= min_leaf * 2)
            if can_l or can_r:
                if len(l_idx) <= len(r_idx):
                    small_h = self._compute_hists_2d(X_cols, hist_feats, l_idx, c_vec, a_vec, b_vec, width)
                    if can_l:
                        l_hists = small_h
                    if can_r:
                        r_hists = self._subtract_hists_2d(node_hists, small_h, is_boost)
                else:
                    small_h = self._compute_hists_2d(X_cols, hist_feats, r_idx, c_vec, a_vec, b_vec, width)
                    if can_r:
                        r_hists = small_h
                    if can_l:
                        l_hists = self._subtract_hists_2d(node_hists, small_h, is_boost)

        l_id = self._build_node(
            X_cols, bin_edges, l_idx, depth + 1, rng,
            is_boost, c_vec, a_vec, b_vec,
            c_l, a_l, b_l,
            hist_feats, feat_to_pos, full_valid_mask, max_edges, width, use_sub,
            n_features, feat_subset, l_hists,
            out_feat, out_bin, out_thr, out_dleft, out_left, out_right, out_val,
        )
        r_id = self._build_node(
            X_cols, bin_edges, r_idx, depth + 1, rng,
            is_boost, c_vec, a_vec, b_vec,
            c_r, a_r, b_r,
            hist_feats, feat_to_pos, full_valid_mask, max_edges, width, use_sub,
            n_features, feat_subset, r_hists,
            out_feat, out_bin, out_thr, out_dleft, out_left, out_right, out_val,
        )

        out_feat[nid] = f
        out_bin[nid] = b_idx
        out_thr[nid] = thr
        out_dleft[nid] = default_left
        out_left[nid] = l_id
        out_right[nid] = r_id
        return nid

    def fit_binned(
        self, X_bins, bin_edges, nan_bin, y,
        grad=None, hess=None, sample_weight=None, sample_count=None,
        idx=None, rng=None, feat_subset=None,
    ):
        self.nan_bin = int(nan_bin)
        if rng is None:
            rng = np.random.default_rng(self.random_state)
        n_rows, n_features = X_bins.shape
        if idx is None:
            idx = np.arange(n_rows, dtype=np.int32)
        else:
            idx = np.asarray(idx, dtype=np.int32)

        is_boost = self.mode == "boost"
        if is_boost:
            if grad is None or hess is None:
                raise ValueError("grad and hess are required for mode='boost'.")
            c_vec = None
            a_vec = grad
            b_vec = hess
        else:
            y_f = np.asarray(y, dtype=np.float64)
            a_vec = np.ones(n_rows, dtype=np.float64) if sample_weight is None else sample_weight
            b_vec = a_vec * y_f
            c_vec = None if sample_count is None else sample_count

        root_a = float(a_vec[idx].sum())
        root_b = float(b_vec[idx].sum())
        root_c = len(idx) if c_vec is None else float(c_vec[idx].sum())

        cand_feats = np.asarray(feat_subset, dtype=np.int32) if feat_subset is not None else np.arange(n_features, dtype=np.int32)
        active_list = [int(f) for f in cand_feats if len(bin_edges[int(f)]) > 0]
        if not active_list:
            if is_boost:
                denom = root_b + self.reg_lambda
                val = (-self._soft_scalar(root_a) / denom) if denom > 0.0 else 0.0
                if val == 0.0:
                    val = 0.0
            else:
                val = float(root_b / root_a) if root_a > 0.0 else 0.0
            self.feature_ = np.array([-1], dtype=np.int32)
            self.bin_ = np.array([0], dtype=np.uint8)
            self.threshold_ = np.array([0.0], dtype=np.float64)
            self.default_left_ = np.array([False], dtype=bool)
            self.left_ = np.array([-1], dtype=np.int32)
            self.right_ = np.array([-1], dtype=np.int32)
            self.value_ = np.array([val], dtype=np.float64)
            self.n_nodes_ = 1
            return self

        X_cols = tuple(X_bins[:, f] for f in range(n_features))
        hist_feats = np.asarray(active_list, dtype=np.int32)
        feat_to_pos = np.full(n_features, -1, dtype=np.int32)
        feat_to_pos[hist_feats] = np.arange(len(hist_feats), dtype=np.int32)

        max_edges = max(len(bin_edges[f]) for f in active_list)
        valid_mask = np.zeros((len(active_list), max_edges), dtype=bool)
        for i, f in enumerate(active_list):
            valid_mask[i, :len(bin_edges[f])] = True

        if is_boost:
            use_sub = True
        else:
            mf = len(active_list) if self.max_features is None else max(1, int(self.max_features))
            use_sub = len(active_list) <= mf * 3

        width = self.nan_bin + 1
        out_feat, out_bin, out_thr, out_dleft, out_left, out_right, out_val = [], [], [], [], [], [], []
        self._build_node(
            X_cols, bin_edges, idx, 0, rng,
            is_boost, c_vec, a_vec, b_vec,
            root_c, root_a, root_b,
            hist_feats, feat_to_pos, valid_mask, max_edges, width, use_sub,
            n_features, hist_feats if is_boost else None, None,
            out_feat, out_bin, out_thr, out_dleft, out_left, out_right, out_val,
        )

        self.feature_ = np.asarray(out_feat, dtype=np.int32)
        self.bin_ = np.asarray(out_bin, dtype=np.uint8)
        self.threshold_ = np.asarray(out_thr, dtype=np.float64)
        self.default_left_ = np.asarray(out_dleft, dtype=bool)
        self.left_ = np.asarray(out_left, dtype=np.int32)
        self.right_ = np.asarray(out_right, dtype=np.int32)
        self.value_ = np.asarray(out_val, dtype=np.float64)
        self.n_nodes_ = len(out_feat)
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

    def predict_binned(self, X_bins, out=None):
        n = X_bins.shape[0]
        if out is None:
            out = np.empty(n, dtype=np.float64)
        feat = self.feature_
        bins = self.bin_
        dleft = self.default_left_
        left = self.left_
        right = self.right_
        val = self.value_
        nan_b = np.uint8(self.nan_bin)

        f0 = int(feat[0])
        if f0 < 0 or n == 0:
            if n > 0:
                out.fill(val[0])
            return out

        b0 = X_bins[:, f0]
        bt0 = bins[0]
        go_l = (b0 <= bt0) | (b0 == nan_b) if dleft[0] else (b0 <= bt0)
        stack = []
        li = np.flatnonzero(go_l)
        ri = np.flatnonzero(~go_l)
        if len(li):
            ln = int(left[0])
            if int(feat[ln]) < 0:
                out[li] = val[ln]
            else:
                stack.append((ln, li))
        if len(ri):
            rn = int(right[0])
            if int(feat[rn]) < 0:
                out[ri] = val[rn]
            else:
                stack.append((rn, ri))

        while stack:
            nid, idx = stack.pop()
            f = int(feat[nid])
            bc = X_bins[idx, f]
            bt = bins[nid]
            gl = (bc <= bt) | (bc == nan_b) if dleft[nid] else (bc <= bt)
            li = idx[gl]
            ri = idx[~gl]
            if len(li):
                ln = int(left[nid])
                if int(feat[ln]) < 0:
                    out[li] = val[ln]
                else:
                    stack.append((ln, li))
            if len(ri):
                rn = int(right[nid])
                if int(feat[rn]) < 0:
                    out[ri] = val[rn]
                else:
                    stack.append((rn, ri))
        return out

    def predict(self, X, out=None):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        if out is None:
            out = np.empty(n, dtype=np.float64)
        feat = self.feature_
        thr = self.threshold_
        dleft = self.default_left_
        left = self.left_
        right = self.right_
        val = self.value_

        f0 = int(feat[0])
        if f0 < 0 or n == 0:
            if n > 0:
                out.fill(val[0])
            return out

        col0 = X[:, f0]
        nan0 = np.isnan(col0)
        go_l = (~nan0 & (col0 <= thr[0])) | (nan0 & dleft[0]) if nan0.any() else (col0 <= thr[0])
        stack = []
        li = np.flatnonzero(go_l)
        ri = np.flatnonzero(~go_l)
        if len(li):
            ln = int(left[0])
            if int(feat[ln]) < 0:
                out[li] = val[ln]
            else:
                stack.append((ln, li))
        if len(ri):
            rn = int(right[0])
            if int(feat[rn]) < 0:
                out[ri] = val[rn]
            else:
                stack.append((rn, ri))

        while stack:
            nid, idx = stack.pop()
            f = int(feat[nid])
            col = X[idx, f]
            nan_m = np.isnan(col)
            gl = (~nan_m & (col <= thr[nid])) | (nan_m & dleft[nid]) if nan_m.any() else (col <= thr[nid])
            li = idx[gl]
            ri = idx[~gl]
            if len(li):
                ln = int(left[nid])
                if int(feat[ln]) < 0:
                    out[li] = val[ln]
                else:
                    stack.append((ln, li))
            if len(ri):
                rn = int(right[nid])
                if int(feat[rn]) < 0:
                    out[ri] = val[rn]
                else:
                    stack.append((rn, ri))
        return out

    def predict_with_contrib(self, X, return_missing=False):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        out_p = np.empty(n_samples, dtype=np.float64)
        out_c = np.zeros((n_samples, n_features), dtype=np.float64)
        out_m = np.zeros((n_samples, n_features), dtype=np.float64) if return_missing else None

        feat = self.feature_
        thr = self.threshold_
        dleft = self.default_left_
        left = self.left_
        right = self.right_
        val = self.value_
        root_val = float(val[0])

        f0 = int(feat[0])
        if f0 < 0 or n_samples == 0:
            if n_samples > 0:
                out_p.fill(root_val)
            return (out_p, root_val, out_c, out_m) if return_missing else (out_p, root_val, out_c)

        col0 = X[:, f0]
        nan0 = np.isnan(col0)
        has_nan0 = bool(nan0.any())
        go_l = (~nan0 & (col0 <= thr[0])) | (nan0 & dleft[0]) if has_nan0 else (col0 <= thr[0])
        l_idx = np.flatnonzero(go_l)
        r_idx = np.flatnonzero(~go_l)
        stack = []
        if len(l_idx):
            ln = int(left[0])
            d = val[ln] - root_val
            out_c[l_idx, f0] += d
            if return_missing and has_nan0:
                nl = l_idx[nan0[l_idx]]
                if len(nl):
                    out_m[nl, f0] += d
            if int(feat[ln]) < 0:
                out_p[l_idx] = val[ln]
            else:
                stack.append((ln, l_idx))
        if len(r_idx):
            rn = int(right[0])
            d = val[rn] - root_val
            out_c[r_idx, f0] += d
            if return_missing and has_nan0:
                nr = r_idx[nan0[r_idx]]
                if len(nr):
                    out_m[nr, f0] += d
            if int(feat[rn]) < 0:
                out_p[r_idx] = val[rn]
            else:
                stack.append((rn, r_idx))

        while stack:
            nid, idx = stack.pop()
            f = int(feat[nid])
            col = X[idx, f]
            nan_m = np.isnan(col)
            has_nan = bool(nan_m.any())
            gl = (~nan_m & (col <= thr[nid])) | (nan_m & dleft[nid]) if has_nan else (col <= thr[nid])
            li = idx[gl]
            ri = idx[~gl]
            pv = val[nid]
            if len(li):
                ln = int(left[nid])
                d = val[ln] - pv
                out_c[li, f] += d
                if return_missing and has_nan:
                    nl = li[nan_m[gl]]
                    if len(nl):
                        out_m[nl, f] += d
                if int(feat[ln]) < 0:
                    out_p[li] = val[ln]
                else:
                    stack.append((ln, li))
            if len(ri):
                rn = int(right[nid])
                d = val[rn] - pv
                out_c[ri, f] += d
                if return_missing and has_nan:
                    nr = ri[nan_m[~gl]]
                    if len(nr):
                        out_m[nr, f] += d
                if int(feat[rn]) < 0:
                    out_p[ri] = val[rn]
                else:
                    stack.append((rn, ri))

        return (out_p, root_val, out_c, out_m) if return_missing else (out_p, root_val, out_c)

    def to_dict(self):
        return {
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
            "min_child_weight": self.min_child_weight,
            "max_features": self.max_features,
            "max_bins": self.max_bins,
            "mode": self.mode,
            "nan_bin": int(self.nan_bin),
            "feature": self.feature_,
            "bin": self.bin_,
            "threshold": self.threshold_,
            "default_left": self.default_left_,
            "left": self.left_,
            "right": self.right_,
            "value": self.value_,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(
            max_depth=int(d["max_depth"]),
            min_samples_leaf=int(d["min_samples_leaf"]),
            reg_lambda=float(d["reg_lambda"]),
            reg_alpha=float(d["reg_alpha"]),
            gamma=float(d["gamma"]),
            min_child_weight=float(d["min_child_weight"]),
            max_features=d["max_features"],
            max_bins=int(d["max_bins"]),
            mode=str(d["mode"]),
        )
        obj.nan_bin = int(d["nan_bin"])
        obj.feature_ = np.asarray(d["feature"], dtype=np.int32)
        obj.bin_ = np.asarray(d["bin"], dtype=np.uint8)
        obj.threshold_ = np.asarray(d["threshold"], dtype=np.float64)
        obj.default_left_ = np.asarray(d["default_left"], dtype=bool)
        obj.left_ = np.asarray(d["left"], dtype=np.int32)
        obj.right_ = np.asarray(d["right"], dtype=np.int32)
        obj.value_ = np.asarray(d["value"], dtype=np.float64)
        obj.n_nodes_ = int(len(obj.feature_))
        return obj
