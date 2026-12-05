"""DeLong AUC, bootstrap p-values, ECE and GES/temperature sanity checks."""

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from bank_sota.ensemble.calibration import fit_temperature
from bank_sota.ensemble.ges import caruana_ges
from bank_sota.ensemble.stacker import NonNegLogitStacker
from bank_sota.evaluation.business_roi import expected_profit_curve
from bank_sota.evaluation.metrics import expected_calibration_error
from bank_sota.evaluation.stat_tests import delong_test, paired_bootstrap


def _scores(seed: int, n: int = 2000, signal: float = 1.0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.3, n)
    z = signal * y + rng.normal(size=n)
    return y, expit(z)


def test_delong_auc_matches_sklearn_and_identical_models_are_not_different():
    y, p = _scores(0)
    res = delong_test(y, p, p)
    assert res["auc_1"] == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert res["p_value"] == 1.0


def test_delong_detects_a_clearly_better_model():
    y, strong = _scores(1, signal=2.0)
    _, weak = _scores(1, signal=0.2)
    res = delong_test(y, strong, weak)
    assert res["auc_1"] > res["auc_2"]
    assert res["p_value"] < 0.05


def test_bootstrap_pvalue_flags_a_real_difference():
    y, strong = _scores(2, signal=2.0)
    _, weak = _scores(2, signal=0.1)
    out = paired_bootstrap(y, strong, weak, average_precision_score, n_boot=300, seed=0)
    assert out["diff"] > 0
    assert out["p_value"] < 0.05


def test_ece_is_zero_for_perfect_labels_and_small_for_calibrated_constant():
    y = np.array([0, 1, 1, 0, 1])
    assert expected_calibration_error(y, y.astype(float)) == 0.0
    rng = np.random.default_rng(3)
    yy = rng.binomial(1, 0.3, 50_000)
    assert expected_calibration_error(yy, np.full(len(yy), 0.3)) < 0.02


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(4)
    z_true = rng.normal(0, 2, 60_000)
    y = rng.binomial(1, expit(z_true))
    T = fit_temperature(3.0 * z_true, y)
    assert abs(T - 3.0) < 0.3


def test_ges_weights_are_a_distribution_over_members():
    y, p_good = _scores(5, signal=2.0)
    _, p_bad = _scores(6, signal=0.0)
    P = np.column_stack([p_good, p_bad])
    w = caruana_ges(P, y, n_iter=20, lam=0.5)
    assert np.all(w >= 0)
    assert np.isclose(w.sum(), 1.0)
    assert w[0] > w[1]


def test_stacker_weights_are_non_negative():
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.4, 5000)
    Z = np.column_stack([y + rng.normal(size=5000), -y + rng.normal(size=5000)])
    stacker = NonNegLogitStacker().fit(Z, y)
    assert np.all(stacker.w >= 0)
    assert stacker.w[0] > stacker.w[1]


def test_profit_curve_peaks_at_positive_count_for_perfect_ranking():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    p = y + 0.01 * np.arange(len(y))
    profit, best_k = expected_profit_curve(y, p, revenue=5.0, cost=1.0)
    assert best_k == 3
    assert profit[best_k - 1] == 3 * 4.0
