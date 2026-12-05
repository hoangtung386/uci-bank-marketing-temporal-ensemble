"""Logit transform, cross-paradigm disagreement, and regime context features."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds of probabilities clipped to [EPS, 1 - EPS]."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def cross_paradigm_std(Z: np.ndarray) -> np.ndarray:
    """Per-row standard deviation of the M expert logits, shape (n, M) -> (n,)."""
    return Z.std(axis=1)


def tree_vs_neural_delta(Z: np.ndarray, tree_idx: list[int], other_idx: list[int]) -> np.ndarray:
    """|mean tree logit - mean non-tree logit| per row."""
    return np.abs(Z[:, tree_idx].mean(axis=1) - Z[:, other_idx].mean(axis=1))


def build_regime_context(X: pd.DataFrame, Z: np.ndarray) -> np.ndarray:
    """Compact context matrix c(x) for ContextGatedMoEStacker (epistemic std + regime signals)."""
    feats = [cross_paradigm_std(Z)]
    if "was_previously_contacted" in X.columns:
        feats.append(X["was_previously_contacted"].to_numpy(dtype=float))
    if "poutcome" in X.columns:
        feats.append((X["poutcome"].astype(str) == "success").to_numpy(dtype=float))
    if "euribor3m" in X.columns:
        feats.append(X["euribor3m"].to_numpy(dtype=float))
    if "campaign" in X.columns:
        feats.append(np.log1p(X["campaign"].to_numpy(dtype=float)))
    return np.column_stack(feats)
