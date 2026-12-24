import os
import tempfile
import warnings
import numpy as np
import pytest

from cardiopulse import (
    CardioPulse,
    StratifiedKFold,
    GroupKFold,
    classification_report,
    roc_auc_score,
    ece_score,
)


def _make_toy(n=320, seed=42, missing_rate=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    logits = 1.2 * X[:, 0] - 1.0 * X[:, 1] + 0.7 * X[:, 2] * X[:, 3]
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    if missing_rate > 0.0:
        X[rng.random(X.shape) < missing_rate] = np.nan
    return X, y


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

    model = CardioPulse(zero_as_nan_cols=[1], n_trees=15, n_rounds=30, max_onehot=5, random_state=42).fit(X, y)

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

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = tmp.name
    try:
        model.save(path)
        loaded = CardioPulse.load(path)
        assert np.allclose(loaded.predict_proba(X_test), probs, atol=1e-15)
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
    assert model.imbalance_ratio_ >= 5.0
    assert model.class_weights_[0] > 1.0
    assert 0.10 <= model.best_threshold_f1_ <= 0.90

    row = {f"feature_{i}": (None if i == 2 else float(X[0, i])) for i in range(6)}
    res = model.explain_patient(row)
    assert "risk_percent" in res and "top_factors" in res and "missing_impact_pct" in res

    rep = classification_report(y, model.predict(X), model.predict_proba(X))
    assert rep["roc_auc"] > 0.70
    assert 0.0 <= rep["ece"] <= 1.0


def test_integer_dataframe_columns():
    pd = pytest.importorskip("pandas")
    X, y = _make_toy(240, seed=1)
    df_tr = pd.DataFrame(X[:180], columns=[0, 1, 2, 3, 4])
    df_te = pd.DataFrame(X[180:], columns=[0, 1, 2, 3, 4])
    model = CardioPulse(n_trees=10, n_rounds=20, random_state=1).fit(df_tr, y[:180])
    probs = model.predict_proba(df_te)
    assert probs.shape == (60,)
    # Reordered integer columns should still align correctly
    df_te_rev = df_te[[4, 3, 2, 1, 0]]
    assert np.allclose(model.predict_proba(df_te_rev), probs, atol=1e-15)


def test_transform_stray_bad_string_does_not_wipe_column():
    pd = pytest.importorskip("pandas")
    X, y = _make_toy(200, seed=2)
    df_tr = pd.DataFrame(X, columns=["a", "b", "c", "d", "e"])
    model = CardioPulse(n_trees=10, n_rounds=20, random_state=2).fit(df_tr, y)

    df_te = pd.DataFrame(
        [[1.5, 2.0, -0.5, 0.2, 0.1], ["corrupt_token", 2.0, -0.5, 0.2, 0.1]],
        columns=["a", "b", "c", "d", "e"],
        dtype=object,
    )
    X_out = model.preprocessor_.transform(df_te)
    assert np.isclose(X_out[0, 0], 1.5), "Valid row in column 'a' was wiped!"
    assert np.isnan(X_out[1, 0]), "Corrupt token should become NaN!"


def test_int_float_category_drift():
    rng = np.random.default_rng(3)
    n = 200
    c_int = rng.choice([1, 2, 3], size=n)
    num = rng.normal(size=n)
    y = ((num + (c_int == 3) * 1.2) > 0.3).astype(int)
    X_tr = np.column_stack([num.astype(object), c_int.astype(object)])
    model = CardioPulse(categorical_cols=[1], n_trees=10, n_rounds=20, random_state=3).fit(X_tr, y)

    X_te = np.array([[0.5, 3.0], [0.5, 1.0], [0.5, np.nan]], dtype=object)
    out = model.preprocessor_.transform(X_te)
    assert not np.isnan(out[0, 1]), "3.0 failed to match category '3'!"
    assert np.isnan(out[2, 1])


def test_safe_npz_save_load_exact_match_and_no_pickle():
    X, y = _make_toy(300, seed=5, missing_rate=0.1)
    model = CardioPulse(n_trees=12, n_rounds=25, random_state=5).fit(X, y)
    p0, b0, c0, m0 = model.explain(X[:20], return_missing=True)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = tmp.name
    try:
        model.save(path)
        with open(path, "rb") as f:
            assert f.read(4) == b"PK\x03\x04", "Saved .npz should be a zip archive"
        loaded = CardioPulse.load(path, allow_pickle=False)
        p1, b1, c1, m1 = loaded.explain(X[:20], return_missing=True)
        assert np.allclose(p0, p1, atol=1e-15)
        assert abs(b0 - b1) < 1e-15
        assert np.allclose(c0, c1, atol=1e-15)
        assert np.allclose(m0, m1, atol=1e-15)
    finally:
        os.remove(path)


def test_legacy_pkl_explicit_opt_in():
    X, y = _make_toy(200, seed=6)
    model = CardioPulse(n_trees=8, n_rounds=15, random_state=6).fit(X, y)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
        path = tmp.name
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.save(path)
            assert any("deprecated" in str(w.message).lower() for w in caught)
        with pytest.raises(ValueError, match="allow_pickle=True"):
            CardioPulse.load(path, allow_pickle=False)
        loaded = CardioPulse.load(path, allow_pickle=True)
        assert np.allclose(loaded.predict_proba(X[:5]), model.predict_proba(X[:5]))
    finally:
        os.remove(path)


def test_missingness_attribution_audit():
    X, y = _make_toy(400, seed=8, missing_rate=0.2)
    model = CardioPulse(n_trees=15, n_rounds=30, random_state=8).fit(X, y)
    X_test = np.array([
        [0.5, -0.4, 0.2, 0.1, 0.0],
        [np.nan, -0.4, np.nan, 0.1, np.nan],
    ])
    p, b, c, m = model.explain(X_test, return_missing=True)
    assert float(np.max(np.abs((b + np.sum(c, axis=1)) - p))) < 1e-12
    assert np.all(m[0] == 0.0), "Complete row should have 0 missing attribution"
    for j in (0, 2, 4):
        assert abs(m[1, j] - c[1, j]) < 1e-15
    for j in (1, 3):
        assert m[1, j] == 0.0

    info = model.explain_patient(X_test[1])
    sum_miss = sum(f["missing_impact_pct"] for f in model.explain_patient(X_test[1], top_k=5)["top_factors"])
    assert abs(info["missing_impact_pct"] - round(sum_miss, 2)) <= 0.02


def test_isotonic_calibrator_and_exact_attribution():
    X, y = _make_toy(400, seed=9, missing_rate=0.1)
    model = CardioPulse(calibration_method="isotonic", n_trees=15, n_rounds=30, random_state=9).fit(X, y)
    assert model.calibrator_.enabled_
    p, b, c = model.explain(X[:25])
    assert float(np.max(np.abs((b + np.sum(c, axis=1)) - p))) < 1e-12

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = tmp.name
    try:
        model.save(path)
        loaded = CardioPulse.load(path)
        assert np.allclose(loaded.predict_proba(X[:25]), p, atol=1e-15)
    finally:
        os.remove(path)


def test_sample_weight_support():
    X, y = _make_toy(300, seed=10)
    m_uni = CardioPulse(n_trees=12, n_rounds=25, calibrate=False, random_state=10).fit(X, y)
    sw = np.where(y == 1, 5.0, 1.0)
    m_w = CardioPulse(n_trees=12, n_rounds=25, calibrate=False, random_state=10).fit(X, y, sample_weight=sw)
    assert float(np.mean(m_w.predict_proba(X))) > float(np.mean(m_uni.predict_proba(X))) + 0.05

    with pytest.raises(ValueError):
        CardioPulse(n_trees=5, n_rounds=5).fit(X, y, sample_weight=np.ones(10))
    with pytest.raises(ValueError):
        CardioPulse(n_trees=5, n_rounds=5).fit(X, y, sample_weight=-np.ones(len(y)))


def test_input_validation_errors():
    X, y = _make_toy(120, seed=11)
    with pytest.raises(ValueError):
        CardioPulse(calibration_method="invalid")
    with pytest.raises(ValueError):
        CardioPulse(auto_blend=False, weights=(0.0, 0.0, 0.0)).fit(X, y)
    with pytest.raises(ValueError):
        y_nan = y.astype(float)
        y_nan[0] = np.nan
        CardioPulse(n_trees=5, n_rounds=5).fit(X, y_nan)
    with pytest.raises(ValueError):
        CardioPulse(n_trees=5, n_rounds=5).fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(ValueError):
        CardioPulse(n_trees=5, n_rounds=5).fit(X, y[:-1])
    with pytest.raises(ValueError):
        CardioPulse(n_trees=5, n_rounds=5).fit(np.full((50, 3), np.nan), np.r_[np.zeros(25), np.ones(25)])


def test_small_n_rounds_respected():
    X, y = _make_toy(150, seed=12)
    m = CardioPulse(n_trees=5, n_rounds=4, early_stopping_rounds=2, random_state=12).fit(X, y)
    assert 1 <= m.best_rounds_ <= 4
    assert len(m.booster.trees) <= 4


def test_vectorized_roc_auc_tie_parity():
    rng = np.random.default_rng(13)
    y = rng.integers(0, 2, size=80)
    p = rng.choice([0.1, 0.3, 0.3, 0.7, 0.9], size=80)

    pos = p[y == 1]
    neg = p[y == 0]
    wins = sum((pv > nv) + 0.5 * (pv == nv) for pv in pos for nv in neg)
    expected = wins / (len(pos) * len(neg))
    assert np.isclose(roc_auc_score(y, p), expected, atol=1e-12)


def test_ece_score_and_cv_splitters():
    rng = np.random.default_rng(14)
    y = np.r_[np.zeros(50), np.ones(50)]
    p = np.r_[np.full(50, 0.1), np.full(50, 0.9)]
    assert np.isclose(ece_score(y, p, n_bins=10), 0.1, atol=1e-12)
    assert 0.0 <= ece_score(y, p, n_bins=4, strategy="quantile") <= 1.0

    X = rng.normal(size=(100, 3))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=14)
    seen = []
    for tr, va in skf.split(X, y):
        assert len(set(tr).intersection(set(va))) == 0
        assert abs(float(np.mean(y[va])) - 0.5) <= 0.05
        seen.extend(va.tolist())
    assert sorted(seen) == list(range(100))

    groups = np.repeat(["H1", "H2", "H3", "H4"], 25)
    gkf = GroupKFold()
    splits = list(gkf.split(X, y, groups=groups))
    assert len(splits) == 4
    for tr, va in splits:
        assert len(set(groups[tr]).intersection(set(groups[va]))) == 0


def test_get_set_params_and_score():
    X, y = _make_toy(200, seed=15)
    m = CardioPulse(n_trees=8, n_rounds=15, lr=0.1)
    assert m.get_params()["lr"] == 0.1
    m.set_params(lr=0.05)
    assert m.lr == 0.05
    with pytest.raises(ValueError):
        m.set_params(not_a_param=123)
    m.fit(X, y)
    s = m.score(X, y)
    assert 0.6 <= s <= 1.0


def test_add_missing_indicators_and_freq_encoding_roundtrip():
    rng = np.random.default_rng(16)
    n = 300
    num = rng.normal(size=n)
    num[rng.random(n) < 0.2] = np.nan
    cats = rng.choice([f"C{i}" for i in range(15)], size=n)
    y = ((np.nan_to_num(num, nan=-1.0) + np.isin(cats, ["C0", "C1"]) * 1.0) > 0.2).astype(int)
    X = np.column_stack([num.astype(object), cats.astype(object)])
    m = CardioPulse(
        high_card_encoding="freq",
        add_missing_indicators=True,
        max_onehot=5,
        n_trees=10,
        n_rounds=20,
        random_state=16,
    ).fit(X, y)
    assert any(name.endswith("_freq") for name in m.feature_names_)
    assert any(name.endswith("_isna") for name in m.feature_names_)

    p, b, c = m.explain(X[:15])
    assert float(np.max(np.abs((b + np.sum(c, axis=1)) - p))) < 1e-12

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
        path = tmp.name
    try:
        m.save(path)
        m2 = CardioPulse.load(path)
        assert np.allclose(m2.predict_proba(X[:15]), p, atol=1e-15)
    finally:
        os.remove(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
