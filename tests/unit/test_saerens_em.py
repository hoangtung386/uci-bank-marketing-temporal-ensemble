"""EM prior shift must recover the target prior when the posteriors are calibrated."""

import numpy as np
import pytest
from scipy.stats import norm

from bank_sota.ensemble.calibration import em_prior_shift


def _posterior(x: np.ndarray, pi: float) -> np.ndarray:
    """Exact p(y=1|x) under prior pi for x | y=0 ~ N(0,1) and x | y=1 ~ N(1.5,1)."""
    g1 = norm.pdf(x, loc=1.5)
    g0 = norm.pdf(x, loc=0.0)
    return pi * g1 / (pi * g1 + (1 - pi) * g0)


@pytest.mark.leakage
def test_em_recovers_target_prior():
    rng = np.random.default_rng(0)
    pi_train, pi_target, n = 0.2, 0.5, 200_000
    y = rng.binomial(1, pi_target, n)
    x = rng.normal(loc=1.5 * y, scale=1.0)
    p_train_calibrated = _posterior(x, pi_train)

    adjusted, pi_hat = em_prior_shift(p_train_calibrated, pi_train)
    assert pi_hat == pytest.approx(pi_target, abs=0.01)
    assert adjusted.mean() == pytest.approx(pi_target, abs=0.01)


def test_em_keeps_prior_when_batch_matches_training():
    rng = np.random.default_rng(1)
    pi_train, n = 0.3, 100_000
    y = rng.binomial(1, pi_train, n)
    x = rng.normal(loc=1.5 * y, scale=1.0)
    _, pi_hat = em_prior_shift(_posterior(x, pi_train), pi_train)
    assert pi_hat == pytest.approx(pi_train, abs=0.01)


def test_damped_clipped_em_does_not_collapse_to_one_under_covariate_shift():
    """Under-predicted posteriors used to drive pi to 1.0. The odds clip must hold it."""
    from bank_sota.ensemble.calibration import em_prior_shift_detailed

    rng = np.random.default_rng(2)
    n = 20_000
    p = np.clip(rng.beta(0.5, 8.0, n), 1e-4, 1 - 1e-4)  # almost all probabilities near 0
    res = em_prior_shift_detailed(p, pi_train=0.08)
    odds_train = 0.08 / 0.92
    odds_hat = res.pi / (1 - res.pi)
    assert odds_hat <= 20.0 * odds_train * (1 + 1e-9)
    assert res.pi < 0.99
    assert res.hit_odds_bound


def test_damped_em_converges_on_well_specified_shift():
    from bank_sota.ensemble.calibration import em_prior_shift_detailed

    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.5, 100_000)
    x = rng.normal(loc=1.5 * y, scale=1.0)
    res = em_prior_shift_detailed(_posterior(x, 0.2), pi_train=0.2)
    assert res.converged
    assert res.pi == pytest.approx(0.5, abs=0.01)
    assert not res.hit_odds_bound
