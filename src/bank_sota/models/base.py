"""Uniform expert contract shared by every model family."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

PROB_CLIP = 1e-7


class BaseTabularExpert(ABC):
    """Wraps a framework model. ``predict_proba`` returns an (n, 2) array like sklearn."""

    name: str = "base"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> BaseTabularExpert:
        """Fit on training rows only."""

    @abstractmethod
    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(y=1) with shape (n,)."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self._positive_proba(X), PROB_CLIP, 1 - PROB_CLIP)
        return np.column_stack([1 - p, p])

    def predict_logit(self, X: pd.DataFrame) -> np.ndarray:
        p = np.clip(self._positive_proba(X), PROB_CLIP, 1 - PROB_CLIP)
        return np.log(p / (1 - p))
