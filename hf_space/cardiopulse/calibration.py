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

    def fit(self, probs, y):
        y = np.asarray(y, dtype=np.float64).ravel()
        p = np.asarray(probs, dtype=np.float64).ravel()
        if len(y) < 30 or np.sum(y == 1.0) < 5 or np.sum(y == 0.0) < 5:
            self.a, self.b, self.enabled_ = 1.0, 0.0, False
            return self

        z = self._logit(p)
        a, b = 1.0, 0.0

        def _loss(ca, cb):
            u = np.clip(ca * z + cb, -30.0, 30.0)
            ll = np.sum(np.maximum(u, 0.0) - u * y + np.log1p(np.exp(-np.abs(u))))
            return float(ll + 0.5 * self.reg_a * (ca - 1.0) ** 2 + 0.5 * self.reg_b * cb * cb)

        cur_loss = _loss(a, b)
        for _ in range(self.max_iter):
            u = np.clip(a * z + b, -30.0, 30.0)
            q = 1.0 / (1.0 + np.exp(-u))
            w = np.maximum(q * (1.0 - q), 1e-8)
            g0 = float(np.sum((q - y) * z) + self.reg_a * (a - 1.0))
            g1 = float(np.sum(q - y) + self.reg_b * b)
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

    def transform_explain(self, probs_raw, base_raw, contribs_raw):
        if not self.enabled_:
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
        return p_cal, b_cal, contribs_raw * scale[:, None]
