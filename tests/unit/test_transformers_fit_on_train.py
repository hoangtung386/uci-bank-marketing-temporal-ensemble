"""Fit-on-train-only guarantees for the v2 transformers (pytest -m leakage)."""

import numpy as np
import pytest
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from bank_sota.data.splitter import temporal_stages
from bank_sota.features.domain import FLAG_COLUMNS, add_domain_features, model_feature_columns
from bank_sota.features.pipeline_factory import spline_logreg_pipeline
from bank_sota.features.transformers import MacroPCA, Winsorizer

pytestmark = pytest.mark.leakage


@pytest.fixture(scope="module")
def t2_frames(bank_additional):
    spec, raw = bank_additional
    stage = temporal_stages(raw)["T2"]
    return spec, raw, stage


def test_winsorizer_bounds_come_from_training_rows_only():
    rng = np.random.default_rng(0)
    train = rng.lognormal(size=(5000, 2))
    test = train * 0 + 1e6  # extreme held-out values must not move the bounds
    w = Winsorizer(0.005, 0.995).fit(train)
    np.testing.assert_allclose(w.lower_, np.quantile(train, 0.005, axis=0))
    np.testing.assert_allclose(w.upper_, np.quantile(train, 0.995, axis=0))
    clipped = w.transform(test)
    np.testing.assert_allclose(clipped, np.tile(w.upper_, (len(test), 1)))
    # transform is pure: it does not change the fitted bounds
    np.testing.assert_allclose(w.upper_, np.quantile(train, 0.995, axis=0))


def test_winsorizer_keeps_nan_as_nan():
    X = np.array([[1.0], [np.nan], [100.0]])
    out = Winsorizer(0.0, 1.0).fit(X[[0, 2]]).transform(X)
    assert np.isnan(out[1, 0])


def test_macro_pca_uses_training_scaler_and_pca_only():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(2000, 1))
    train = np.hstack([base + 0.1 * rng.normal(size=(2000, 1)) for _ in range(3)])
    test = train[:100] + 5.0  # shifted batch
    pc = MacroPCA(n_components=1).fit(train)
    np.testing.assert_allclose(pc.scaler_.mean_, train.mean(axis=0))
    np.testing.assert_allclose(pc.scaler_.scale_, train.std(axis=0, ddof=0))
    scores_test = pc.transform(test)
    manual = pc.pca_.transform(StandardScaler().fit(train).transform(test)) * pc.sign_
    np.testing.assert_allclose(scores_test, manual)
    assert pc.pca_.components_[0, 0] * pc.sign_[0] >= 0


def test_quantile_transformer_quantiles_are_train_only(t2_frames):
    spec, raw, stage = t2_frames
    df = add_domain_features(raw, spec)
    x_train = df["campaign"].to_numpy()[stage.train].reshape(-1, 1).astype(float)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)
    qt.fit(x_train)
    before = qt.quantiles_.copy()
    qt.transform(df["campaign"].to_numpy()[stage.test].reshape(-1, 1).astype(float))
    np.testing.assert_array_equal(qt.quantiles_, before)


def test_v2_linear_pipeline_fitted_state_matches_train_rows(t2_frames):
    spec, raw, stage = t2_frames
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, "A", "v2")
    y = raw["y"].to_numpy()
    pipe = spline_logreg_pipeline(cols).fit(df.iloc[stage.train][list(cols.all)], y[stage.train])

    cont = pipe.named_steps["pre"].named_transformers_["continuous"].named_steps["winsor"]
    continuous = [c for c in cols.numeric if c not in FLAG_COLUMNS and c not in cols.macro]
    k = continuous.index("campaign")
    train_campaign = df.iloc[stage.train]["campaign"].to_numpy(float)
    assert cont.upper_[k] == pytest.approx(np.quantile(train_campaign, 0.995))
    assert cont.lower_[k] == pytest.approx(np.quantile(train_campaign, 0.005))


def test_v2_pipeline_is_unchanged_by_scoring_rows(t2_frames):
    spec, raw, stage = t2_frames
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, "A", "v2")
    y = raw["y"].to_numpy()
    pipe = spline_logreg_pipeline(cols).fit(df.iloc[stage.train][list(cols.all)], y[stage.train])
    pre = pipe.named_steps["pre"]
    te = pre.named_transformers_["target_enc"]
    before = [e.copy() for e in te.encodings_]
    pipe.predict_proba(df.iloc[stage.val][list(cols.all)])
    pipe.predict_proba(df.iloc[stage.test][list(cols.all)])
    for a, b in zip(before, te.encodings_, strict=True):
        np.testing.assert_array_equal(a, b)
