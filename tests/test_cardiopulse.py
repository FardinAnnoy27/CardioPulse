import tempfile
import os
import numpy as np
from cardiopulse import CardioPulse, classification_report


def test_mixed_dirty_data_and_exact_attribution():
    rng = np.random.default_rng(42)
    n = 300
    age = rng.integers(25, 75, size=n).astype(object)
    bp = rng.normal(130, 18, size=n).astype(object)
    city = rng.choice(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"], size=n)
    sex = rng.choice(["M", "F"], size=n)
    const_col = np.ones(n)

    age[0] = "?"
    bp[1] = "NA"
    bp[2] = np.inf
    bp[3] = 0.0

    y = ((rng.normal(0, 1, size=n) + np.isin(city, ["A", "B", "C"]) * 1.4 + (sex == "M") * 0.6) > 0.6).astype(int)
    X = np.column_stack([age, bp, city, sex, const_col])

    model = CardioPulse(zero_as_nan_cols=[1], n_trees=15, n_rounds=30, max_onehot=5, random_state=42)
    model.fit(X, y)

    X_test = np.array([
        ["?", 0.0, "Z", "F", 99.0],
        [62, 160, "A", "M", 1.0],
        [30, "null", "K", "?", 1.0],
    ], dtype=object)

    probs = model.predict_proba(X_test)
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    p_exp, base_p, contribs = model.explain(X_test)
    err = float(np.max(np.abs((base_p + np.sum(contribs, axis=1)) - p_exp)))
    assert err < 1e-12, f"Attribution error too high: {err}"

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        path = tmp.name
    try:
        model.save(path)
        loaded = CardioPulse.load(path)
        assert np.allclose(loaded.predict_proba(X_test), probs)
    finally:
        os.remove(path)


def test_imbalance_and_dict_explain():
    rng = np.random.default_rng(7)
    n = 1000
    X = rng.normal(size=(n, 6))
    logits = -3.8 + 1.5 * X[:, 0] - 1.2 * X[:, 1]
    y = (rng.random(n) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    X[rng.random(X.shape) < 0.08] = np.nan

    model = CardioPulse(class_weight="auto", optimize_for="f1", n_trees=15, n_rounds=35, random_state=7).fit(X, y)
    assert model.imbalance_ratio_ >= 5.0, f"Expected >=5:1 imbalance, got {model.imbalance_ratio_:.2f}"
    assert model.class_weights_[0] > 1.0, f"Expected auto pos_weight > 1.0, got {model.class_weights_}"
    assert 0.10 <= model.best_threshold_f1_ <= 0.90

    row = {f"feature_{i}": (None if i == 2 else float(X[0, i])) for i in range(6)}
    res = model.explain_patient(row)
    assert "risk_percent" in res and "top_factors" in res

    rep = classification_report(y, model.predict(X), model.predict_proba(X))
    assert rep["roc_auc"] > 0.70
    print(f"Imbalance check: pos_rate={y.mean():.3f} | ratio={model.imbalance_ratio_:.2f}:1 | class_w={tuple(round(w,2) for w in model.class_weights_)}")


if __name__ == "__main__":
    test_mixed_dirty_data_and_exact_attribution()
    test_imbalance_and_dict_explain()
    print("ALL CARDIOPULSE UNIT TESTS PASSED!")
