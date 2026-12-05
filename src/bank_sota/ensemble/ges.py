"""Multi-objective Caruana greedy ensemble selection.

Minimizes -(1 - lam) * PR-AUC + lam * Brier on out-of-fold predictions. Members are picked
with replacement, and the ensemble probability is the mean of the picked members.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def ges_objective(y: np.ndarray, p: np.ndarray, lam: float) -> float:
    return -(1 - lam) * average_precision_score(y, p) + lam * brier_score_loss(y, p)


def caruana_ges(P: np.ndarray, y: np.ndarray, n_iter: int = 30, lam: float = 0.5) -> np.ndarray:
    """Return normalized member weights (length M) from OOF probabilities P of shape (n, M)."""
    n_models = P.shape[1]
    counts = np.zeros(n_models)
    running_sum = np.zeros(P.shape[0])
    for step in range(1, n_iter + 1):
        best_j, best_val = 0, np.inf
        for j in range(n_models):
            candidate = (running_sum + P[:, j]) / step
            val = ges_objective(y, candidate, lam)
            if val < best_val:
                best_j, best_val = j, val
        counts[best_j] += 1
        running_sum += P[:, best_j]
    return counts / counts.sum()
