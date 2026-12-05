"""Branch A: gradient-boosted trees with native categoricals and NaN handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from bank_sota.features.domain import FeatureColumns
from bank_sota.models.base import BaseTabularExpert


class _TreeExpert(BaseTabularExpert):
    """Shared handling of categorical vocabularies, learned from the training rows only."""

    def __init__(self, columns: FeatureColumns, seed: int = 42) -> None:
        super().__init__(seed)
        self.columns = columns
        self._categories: dict[str, list[str]] = {}
        self._model: object | None = None

    def _encode(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[list(self.columns.all)].copy()
        for c in self.columns.categorical:
            Z[c] = pd.Categorical(Z[c], categories=self._categories[c])
        return Z

    def _make_model(self) -> object:
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> _TreeExpert:
        self._categories = {c: sorted(X[c].unique().tolist()) for c in self.columns.categorical}
        self._model = self._make_model()
        self._model.fit(self._encode(X), y)  # type: ignore[attr-defined]
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return self._model.predict_proba(self._encode(X))[:, 1]  # type: ignore[attr-defined]


class LightGBMExpert(_TreeExpert):
    name = "lightgbm"

    def _make_model(self) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=1.0,
            random_state=self.seed,
            verbose=-1,
        )


class XGBoostExpert(_TreeExpert):
    name = "xgboost"

    def _make_model(self) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_lambda=1.0,
            tree_method="hist",
            enable_categorical=True,
            random_state=self.seed,
            n_jobs=4,
        )
