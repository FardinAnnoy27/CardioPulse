import numpy as np


class PlattCalibrator:
    """Monotonic pure-NumPy Platt logit calibrator with exact secant attribution pass-through."""

    def __init__(self, reg_a=1.0, reg_b=0.5, eps=1e-6, max_iter=30):
        self.reg_a = float(reg_a)
        self.reg_b = float(reg_b)
        self.eps = float(eps)
        self.max_iter = int(max_iter)
        self.a = 1.0
        self.b = 0.0
        self.enabled_ = False

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def _logit(self, p):
        pc = np.clip(p, self.eps, 1.0 - self.eps)
        return np.log(pc / (1.0 - pc))

    def fit(self, probs, y, sample_weight=None):
        y = np.asarray(y, dtype=np.float64).ravel()
        p = np.asarray(probs, dtype=np.float64).ravel()
        if len(y) < 30 or np.sum(y == 1.0) < 5 or np.sum(y == 0.0) < 5:
            self.a, self.b, self.enabled_ = 1.0, 0.0, False
            return self

        if sample_weight is None:
            sw = np.ones(len(y), dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64).ravel()
            if len(sw) != len(y):
                raise ValueError(f"sample_weight length {len(sw)} does not match y length {len(y)}.")

        z = self._logit(p)
        a, b = 1.0, 0.0

        def _loss(ca, cb):
            u = np.clip(ca * z + cb, -30.0, 30.0)
            ll = np.sum(sw * (np.maximum(u, 0.0) - u * y + np.log1p(np.exp(-np.abs(u)))))
            return float(ll + 0.5 * self.reg_a * (ca - 1.0) ** 2 + 0.5 * self.reg_b * cb * cb)

        cur_loss = _loss(a, b)
        for _ in range(self.max_iter):
            u = np.clip(a * z + b, -30.0, 30.0)
            q = 1.0 / (1.0 + np.exp(-u))
            w = sw * np.maximum(q * (1.0 - q), 1e-8)
            g0 = float(np.sum(sw * (q - y) * z) + self.reg_a * (a - 1.0))
            g1 = float(np.sum(sw * (q - y)) + self.reg_b * b)
            h00 = float(np.sum(w * z * z) + self.reg_a)
            h01 = float(np.sum(w * z))
            h11 = float(np.sum(w) + self.reg_b)
            det = h00 * h11 - h01 * h01
            if det <= 1e-12:
                break
            da = (h11 * g0 - h01 * g1) / det
            db = (-h01 * g0 + h00 * g1) / det

            step = 1.0
            moved = False
            while step >= 1e-3:
                na = float(np.clip(a - step * da, 0.05, 5.0))
                nb = float(b - step * db)
                nl = _loss(na, nb)
                if nl <= cur_loss + 1e-12:
                    if abs(na - a) < 1e-7 and abs(nb - b) < 1e-7:
                        a, b, cur_loss = na, nb, nl
                        moved = False
                        break
                    a, b, cur_loss = na, nb, nl
                    moved = True
                    break
                step *= 0.5
            if not moved:
                break

        self.a = float(a)
        self.b = float(b)
        self.enabled_ = True
        return self

    def predict_proba(self, probs):
        p = np.asarray(probs, dtype=np.float64)
        if not self.enabled_:
            return np.clip(p, 0.0, 1.0)
        return self._sigmoid(self.a * self._logit(p) + self.b)

    def transform_explain(self, probs_raw, base_raw, contribs_raw, missing_raw=None):
        if not self.enabled_:
            if missing_raw is not None:
                return probs_raw, float(base_raw), contribs_raw, missing_raw
            return probs_raw, float(base_raw), contribs_raw
        p_raw_sum = base_raw + np.sum(contribs_raw, axis=1)
        p_cal = self.predict_proba(p_raw_sum)
        b_cal = float(self.predict_proba(np.array([base_raw]))[0])
        denom = p_raw_sum - base_raw
        big = np.abs(denom) > 1e-9
        b_clip = float(np.clip(base_raw, self.eps, 1.0 - self.eps))
        lim_scale = self.a * (b_cal * (1.0 - b_cal)) / (b_clip * (1.0 - b_clip))
        scale = np.full(len(p_raw_sum), lim_scale, dtype=np.float64)
        scale[big] = (p_cal[big] - b_cal) / denom[big]
        c_cal = contribs_raw * scale[:, None]
        if missing_raw is not None:
            return p_cal, b_cal, c_cal, missing_raw * scale[:, None]
        return p_cal, b_cal, c_cal

    def to_dict(self):
        return {
            "kind": "platt",
            "reg_a": self.reg_a,
            "reg_b": self.reg_b,
            "eps": self.eps,
            "max_iter": self.max_iter,
            "a": float(self.a),
            "b": float(self.b),
            "enabled": bool(self.enabled_),
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(reg_a=d["reg_a"], reg_b=d["reg_b"], eps=d["eps"], max_iter=d["max_iter"])
        obj.a = float(d["a"])
        obj.b = float(d["b"])
        obj.enabled_ = bool(d["enabled"])
        return obj


class IsotonicCalibrator:
    """Monotonic pure-NumPy Isotonic (PAVA) calibrator with exact secant attribution pass-through."""

    def __init__(self, eps=1e-6):
        self.eps = float(eps)
        self.x_ = np.empty(0, dtype=np.float64)
        self.y_ = np.empty(0, dtype=np.float64)
        self.enabled_ = False

    def fit(self, probs, y, sample_weight=None):
        p = np.asarray(probs, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        if len(y) < 30 or np.sum(y == 1.0) < 5 or np.sum(y == 0.0) < 5:
            self.x_ = np.empty(0, dtype=np.float64)
            self.y_ = np.empty(0, dtype=np.float64)
            self.enabled_ = False
            return self

        if sample_weight is None:
            w = np.ones(len(y), dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64).ravel()
            if len(w) != len(y):
                raise ValueError(f"sample_weight length {len(w)} does not match y length {len(y)}.")

        order = np.argsort(p, kind="mergesort")
        ps = p[order]
        ys = y[order]
        ws = w[order]

        is_start = np.empty(len(ps), dtype=bool)
        is_start[0] = True
        np.not_equal(ps[1:], ps[:-1], out=is_start[1:])
        starts = np.flatnonzero(is_start)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(ps)

        bx_min, bx_max, b_wy, b_w = [], [], [], []
        for s, e in zip(starts, ends):
            gw = float(ws[s:e].sum())
            if gw <= 0.0:
                continue
            gwy = float((ws[s:e] * ys[s:e]).sum())
            gx = float(ps[s])
            bx_min.append(gx)
            bx_max.append(gx)
            b_wy.append(gwy)
            b_w.append(gw)
            while len(b_w) >= 2 and (b_wy[-2] / b_w[-2]) > (b_wy[-1] / b_w[-1]):
                b_w[-2] += b_w[-1]
                b_wy[-2] += b_wy[-1]
                bx_max[-2] = bx_max[-1]
                bx_min.pop()
                bx_max.pop()
                b_wy.pop()
                b_w.pop()

        xs, ys_out = [], []
        lo, hi = self.eps, 1.0 - self.eps
        for xmin, xmax, wy, bw in zip(bx_min, bx_max, b_wy, b_w):
            val = float(np.clip(wy / bw, lo, hi))
            xs.append(xmin)
            ys_out.append(val)
            if xmax > xmin:
                xs.append(xmax)
                ys_out.append(val)

        self.x_ = np.asarray(xs, dtype=np.float64)
        self.y_ = np.asarray(ys_out, dtype=np.float64)
        self.enabled_ = len(self.x_) >= 2
        return self

    def predict_proba(self, probs):
        p = np.asarray(probs, dtype=np.float64)
        if not self.enabled_:
            return np.clip(p, 0.0, 1.0)
        return np.interp(p, self.x_, self.y_)

    def transform_explain(self, probs_raw, base_raw, contribs_raw, missing_raw=None):
        if not self.enabled_:
            if missing_raw is not None:
                return probs_raw, float(base_raw), contribs_raw, missing_raw
            return probs_raw, float(base_raw), contribs_raw
        p_raw_sum = base_raw + np.sum(contribs_raw, axis=1)
        p_cal = self.predict_proba(p_raw_sum)
        b_cal = float(self.predict_proba(np.array([base_raw]))[0])
        denom = p_raw_sum - base_raw
        big = np.abs(denom) > 1e-9
        scale = np.zeros(len(p_raw_sum), dtype=np.float64)
        scale[big] = (p_cal[big] - b_cal) / denom[big]
        c_cal = contribs_raw * scale[:, None]
        if missing_raw is not None:
            return p_cal, b_cal, c_cal, missing_raw * scale[:, None]
        return p_cal, b_cal, c_cal

    def to_dict(self):
        return {
            "kind": "isotonic",
            "eps": self.eps,
            "x": [float(v) for v in self.x_],
            "y": [float(v) for v in self.y_],
            "enabled": bool(self.enabled_),
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(eps=d["eps"])
        obj.x_ = np.asarray(d.get("x", []), dtype=np.float64)
        obj.y_ = np.asarray(d.get("y", []), dtype=np.float64)
        obj.enabled_ = bool(d.get("enabled", False))
        return obj
