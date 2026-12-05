"""Business policy metrics: top-k% lift and the expected net profit curve."""

from __future__ import annotations

import numpy as np


def top_k_lift(y: np.ndarray, p: np.ndarray, fraction: float) -> dict[str, float]:
    """Positive rate in the top ``fraction`` of scores, relative to the base rate."""
    k = max(1, int(round(len(y) * fraction)))
    order = np.argsort(-p, kind="stable")
    captured = float(y[order[:k]].sum())
    base_rate = float(y.mean())
    return {
        "lift": (captured / k) / base_rate,
        "capture_rate": captured / float(y.sum()),
    }


def expected_profit_curve(
    y: np.ndarray, p: np.ndarray, revenue: float, cost: float
) -> tuple[np.ndarray, int]:
    """Net_Profit(k) = TP(k) * (R - c) - FP(k) * c for calling the top k customers.

    Returns the curve (index k-1 holds the profit at k calls) and the best k.
    """
    order = np.argsort(-p, kind="stable")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    fp = k - tp
    profit = tp * (revenue - cost) - fp * cost
    return profit, int(np.argmax(profit)) + 1
