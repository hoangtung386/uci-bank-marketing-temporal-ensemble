"""Fold-safe transformers. Each learns its parameters in ``fit`` from the rows it receives.

Pipelines pass only training rows to ``fit``. Validation and test rows reach ``transform``
alone, so the stored bounds, components and encodings never see held-out data.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training quantiles ``[lower, upper]``. NaN stays NaN."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):  # noqa: N803
        A = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(A, self.lower, axis=0)
        self.upper_ = np.nanquantile(A, self.upper, axis=0)
        return self

    def transform(self, X):  # noqa: N803
        A = np.asarray(X, dtype=float)
        return np.clip(A, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class MacroPCA(BaseEstimator, TransformerMixin):
    """First principal component of standardized macro indicators, fit on training rows.

    The sign is fixed so that the loading on the first column is positive. Without this,
    the component orientation would flip between fits and make coefficients incomparable.
    """

    def __init__(self, n_components: int = 1) -> None:
        self.n_components = n_components

    def fit(self, X, y=None):  # noqa: N803
        A = np.asarray(X, dtype=float)
        self.scaler_ = StandardScaler().fit(A)
        self.pca_ = PCA(n_components=self.n_components, random_state=0).fit(
            self.scaler_.transform(A)
        )
        sign = np.sign(self.pca_.components_[:, 0])
        sign[sign == 0] = 1.0
        self.sign_ = sign
        return self

    def transform(self, X):  # noqa: N803
        Z = self.pca_.transform(self.scaler_.transform(np.asarray(X, dtype=float)))
        return Z * self.sign_

    def get_feature_names_out(self, input_features=None):
        return np.array([f"macro_pc{i + 1}" for i in range(self.n_components)], dtype=object)
