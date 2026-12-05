"""Branch D: smooth spline logistic regression (glassbox baseline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from bank_sota.features.domain import FeatureColumns
from bank_sota.features.pipeline_factory import spline_logreg_pipeline
from bank_sota.models.base import BaseTabularExpert


class SplineLogRegExpert(BaseTabularExpert):
    name = "spline_logreg"

    def __init__(self, columns: FeatureColumns, seed: int = 42, c: float | None = None) -> None:
        super().__init__(seed)
        self.columns = columns
        # Decoupled from regime so v1, v2, and drift_robust compete at the same regularization
        # strength by default (c=0.1 balances Protocol 1 drift stability and Protocol 2 fit).
        self.c = c if c is not None else 0.1
        self._pipeline: Pipeline | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SplineLogRegExpert:
        self._pipeline = spline_logreg_pipeline(self.columns, c=self.c)
        self._pipeline.fit(X[list(self.columns.all)], y)
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return self._pipeline.predict_proba(X[list(self.columns.all)])[:, 1]
