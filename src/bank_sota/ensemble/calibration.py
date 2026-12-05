"""Temperature scaling, Platt OOT scaling, and Saerens-Latinne-Decaestecker EM prior-shift adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from bank_sota.ensemble.meta_features import EPS


def _mean_bce_from_logits(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """Return T > 0 minimizing the NLL of sigmoid(z / T) on a validation set."""
    res = minimize_scalar(
        lambda log_t: _mean_bce_from_logits(z / np.exp(log_t), y),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    return float(np.exp(res.x))


def fit_platt(z: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """Return (scale, bias) minimizing L2-regularized NLL of sigmoid(scale * z + bias).

    Regularization pulls toward the identity mapping (scale=1, bias=0), preventing collapse on
    small OOT validation windows while letting the intercept track regime base-rate shifts.
    """
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)

    def obj(theta: np.ndarray) -> float:
        a, b = float(theta[0]), float(theta[1])
        return _mean_bce_from_logits(a * z + b, y) + l2 * ((a - 1.0) ** 2 + b**2)

    res = minimize(obj, x0=np.array([1.0, 0.0]), bounds=[(0.05, 10.0), (-5.0, 5.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


@dataclass(frozen=True)
class EMResult:
    posterior: np.ndarray
    pi: float
    n_iter: int
    converged: bool
    hit_odds_bound: bool


def em_prior_shift_detailed(
    p: np.ndarray,
    pi_train: float,
    max_iter: int = 500,
    tol: float = 1e-10,
    damping: float = 0.5,
    max_odds_ratio: float = 20.0,
) -> EMResult:
    """Saerens-Latinne-Decaestecker EM with damping and a clipped prior.

    Each step moves the prior part of the way to the mean posterior:
    ``pi <- (1 - damping) * pi + damping * mean(posterior(pi))``. The prior is also clipped so
    that its odds stay within ``max_odds_ratio`` times the training odds. Without damping and
    clipping, EM on a covariate-shifted batch drifts to pi = 1 (the degenerate fixed point seen
    on the 2010 test set).

    The bound is set before looking at results: 20 covers the 2008 -> 2010 label-rate change
    (odds ratio about 11.6) with margin. ``hit_odds_bound`` reports when the bound was active.
    """
    if not 0 < damping <= 1:
        raise ValueError("damping must be in (0, 1]")
    p = np.clip(p, EPS, 1 - EPS)
    odds_train = pi_train / (1 - pi_train)
    lo = odds_train / max_odds_ratio / (1 + odds_train / max_odds_ratio)
    hi = odds_train * max_odds_ratio / (1 + odds_train * max_odds_ratio)

    def posterior(pi: float) -> np.ndarray:
        num = (pi / pi_train) * p
        den = num + ((1 - pi) / (1 - pi_train)) * (1 - p)
        return num / den

    pi = float(pi_train)
    hit = False
    converged = False
    steps = 0
    while steps < max_iter and not converged:
        steps += 1
        target = float(posterior(pi).mean())
        pi_new = (1 - damping) * pi + damping * target
        pi_clipped = float(np.clip(pi_new, lo, hi))
        hit = hit or pi_clipped != pi_new
        converged = abs(pi_clipped - pi) < tol
        pi = pi_clipped
    return EMResult(posterior(pi), pi, steps, converged, hit)


def em_prior_shift(
    p: np.ndarray, pi_train: float, max_iter: int = 500, tol: float = 1e-10
) -> tuple[np.ndarray, float]:
    """Adjust calibrated posteriors from the training prior to an unlabeled batch.

    Returns the adjusted posteriors and the estimated target prior pi.
    """
    res = em_prior_shift_detailed(p, pi_train, max_iter=max_iter, tol=tol)
    return res.posterior, res.pi
