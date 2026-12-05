"""DeLong test for paired ROC-AUC and paired bootstrap for any metric."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm


def _psi(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Pairwise kernel: 1 if pos > neg, 0.5 on ties, else 0. Shape (n_pos, n_neg)."""
    diff = pos[:, None] - neg[None, :]
    return (diff > 0).astype(float) + 0.5 * (diff == 0)


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, float]:
    """Two-sided DeLong test that two correlated models have equal AUC (Sun & Xu 2014)."""
    pos_mask = y == 1
    n_pos, n_neg = int(pos_mask.sum()), int((~pos_mask).sum())
    v10 = []
    v01 = []
    for p in (p1, p2):
        psi = _psi(p[pos_mask], p[~pos_mask])
        v10.append(psi.mean(axis=1))
        v01.append(psi.mean(axis=0))
    V10 = np.column_stack(v10)
    V01 = np.column_stack(v01)
    auc = V10.mean(axis=0)
    S = np.cov(V10, rowvar=False) / n_pos + np.cov(V01, rowvar=False) / n_neg
    contrast = np.array([1.0, -1.0])
    var = float(contrast @ S @ contrast)
    diff = float(auc[0] - auc[1])
    if var <= 1e-18:
        return {"auc_1": float(auc[0]), "auc_2": float(auc[1]), "z": 0.0, "p_value": 1.0}
    z = diff / np.sqrt(var)
    return {
        "auc_1": float(auc[0]),
        "auc_2": float(auc[1]),
        "z": float(z),
        "p_value": float(2 * norm.sf(abs(z))),
    }


def paired_bootstrap(
    y: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Resample rows jointly for both models and summarize metric(p1) - metric(p2)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        diffs.append(metric(yy, p1[idx]) - metric(yy, p2[idx]))
    d = np.asarray(diffs)
    if d.size == 0:
        raise ValueError("no bootstrap sample contained both classes")
    p_value = min(1.0, 2 * min(float((d <= 0).mean()), float((d >= 0).mean())))
    return {
        "diff": float(metric(y, p1) - metric(y, p2)),
        "ci_low": float(np.percentile(d, 2.5)),
        "ci_high": float(np.percentile(d, 97.5)),
        "p_value": p_value,
        "n_valid": int(d.size),
    }
