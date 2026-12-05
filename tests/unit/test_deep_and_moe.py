"""Unit tests for deep tabular experts, context-gated MoE stacker, Platt OOT calibration, and TFM helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bank_sota.config import get_dataset
from bank_sota.data.loader import load_raw
from bank_sota.ensemble.calibration import fit_platt
from bank_sota.ensemble.meta_features import build_regime_context
from bank_sota.ensemble.stacker import ContextGatedMoEStacker
from bank_sota.features.domain import add_domain_features, model_feature_columns
from bank_sota.models.deep_tabular import FTTransformerExpert, RealMLPExpert, TabMExpert
from bank_sota.models.foundation import _stratified_context_indices


@pytest.fixture(scope="module")
def small_sample():
    spec = get_dataset("bank_additional_full")
    raw = load_raw(spec).iloc[:1200].copy()
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, "A", "drift_robust")
    return cols, df[list(cols.all)], raw["y"].to_numpy()


def test_platt_oot_recovers_base_rate_shift():
    rng = np.random.default_rng(7)
    z = rng.normal(loc=0.0, scale=1.2, size=4000)
    # Shifted positive base rate (e.g., ~45%) compared to train logits centered near -2
    p_true = 1.0 / (1.0 + np.exp(-(1.1 * (z + 1.8))))
    y = rng.binomial(1, p_true)
    a, b = fit_platt(z, y)
    p_cal = 1.0 / (1.0 + np.exp(-(a * z + b)))
    assert a > 0.5
    assert b > 1.0
    assert abs(p_cal.mean() - y.mean()) < 0.03


def test_context_gated_moe_stacker_gates_sum_to_one():
    rng = np.random.default_rng(11)
    n, m = 800, 4
    Z = rng.normal(size=(n, m))
    X = pd.DataFrame(
        {
            "was_previously_contacted": rng.integers(0, 2, n),
            "poutcome": rng.choice(["success", "failure", "nonexistent"], n),
            "euribor3m": rng.uniform(0.6, 5.0, n),
            "campaign": rng.integers(1, 6, n),
        }
    )
    C = build_regime_context(X, Z)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.8 * Z[:, 0] + 0.4 * Z[:, 2]))))
    moe = ContextGatedMoEStacker().fit(Z, C, y)
    gates = moe.predict_gates(C)
    np.testing.assert_allclose(gates.sum(axis=1), np.ones(n), atol=1e-6)
    assert np.all(np.isfinite(moe.predict_logit(Z, C)))


def test_stratified_context_indices_preserves_class_balance():
    y = np.array([0] * 900 + [1] * 100)
    bags = _stratified_context_indices(y, max_rows=200, n_bags=4, seed=42)
    assert len(bags) == 4
    for bag in bags:
        assert len(bag) == 200
        assert y[bag].mean() == pytest.approx(0.10, abs=0.01)


@pytest.mark.slow
@pytest.mark.parametrize("cls", [TabMExpert, RealMLPExpert, FTTransformerExpert])
def test_deep_tabular_experts_fit_and_handle_unseen_categories(small_sample, cls):
    cols, X, y = small_sample
    X_tr, y_tr = X.iloc[:900], y[:900]
    X_te = X.iloc[900:].copy()
    X_te.iloc[0, X_te.columns.get_loc("job")] = "unseen_job_level"

    kwargs = {"max_epochs": 4} if cls is not RealMLPExpert else {"n_epochs": 4}
    model = cls(cols, seed=42, **kwargs).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)
    assert p.shape == (len(X_te), 2)
    assert np.all(np.isfinite(p))
    assert np.all((p >= 0.0) & (p <= 1.0))
    if isinstance(model, TabMExpert):
        std = model.predict_head_std(X_te)
        assert std.shape == (len(X_te),)
        assert np.all(std >= 0.0)
