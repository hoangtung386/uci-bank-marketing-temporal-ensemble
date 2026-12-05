"""Branch C: tabular foundation models (TabPFN v2 & TabICL) with retrieval/bagged context.

Because ``bank_additional_full`` exceeds TabPFN v2's standard 10k-row context window,
``TabPFNExpert`` builds B stratified context bags (or kNN-retrieved local regime contexts)
and averages predicted logits across bags. When pretrained HuggingFace weights are not cached
offline, ``fit`` raises a clear ``RuntimeError`` explaining how to pre-fetch checkpoints.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from bank_sota.features.domain import FeatureColumns
from bank_sota.models.base import BaseTabularExpert


def _ensure_writable_skrub_env() -> None:
    if "SKRUB_DATA_DIRECTORY" not in os.environ:
        tmp_skrub = Path("/tmp/skrub_data")
        tmp_skrub.mkdir(parents=True, exist_ok=True)
        os.environ["SKRUB_DATA_DIRECTORY"] = str(tmp_skrub)


def _stratified_context_indices(
    y: np.ndarray, max_rows: int, n_bags: int, seed: int
) -> list[np.ndarray]:
    """Sample B stratified context subsets of size <= max_rows without touching held-out data."""
    if len(y) <= max_rows:
        return [np.arange(len(y))]
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = max(1, min(len(pos), int(round(max_rows * y.mean()))))
    n_neg = max(1, min(len(neg), max_rows - n_pos))
    bags: list[np.ndarray] = []
    for _ in range(n_bags):
        p_idx = rng.choice(pos, size=n_pos, replace=False)
        n_idx = rng.choice(neg, size=n_neg, replace=False)
        idx = np.concatenate([p_idx, n_idx])
        rng.shuffle(idx)
        bags.append(idx)
    return bags


class TabPFNExpert(BaseTabularExpert):
    """Stratified-Bagged + Optional Local kNN-Retrieval TabPFN v2 adapter."""

    name = "tabpfn"

    def __init__(
        self,
        columns: FeatureColumns,
        seed: int = 42,
        context_size: int = 8192,
        n_bags: int = 8,
        use_knn_retrieval: bool = True,
        knn_context_size: int = 4096,
    ) -> None:
        super().__init__(seed)
        self.columns = columns
        self.context_size = context_size
        self.n_bags = n_bags
        self.use_knn_retrieval = use_knn_retrieval
        self.knn_context_size = knn_context_size
        self._enc: OrdinalEncoder | None = None
        self._imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._models: list[Any] = []
        self._nn: NearestNeighbors | None = None

    def _encode_df(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        num = X[list(self.columns.numeric)].to_numpy(dtype=float)
        if self.columns.categorical:
            cats = X[list(self.columns.categorical)].astype(str)
            if fit:
                self._enc = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                ).fit(cats)
            assert self._enc is not None
            cat_arr = self._enc.transform(cats)
            arr = np.hstack([num, cat_arr])
        else:
            arr = num
        if fit:
            self._imputer = SimpleImputer(strategy="median").fit(arr)
            self._scaler = StandardScaler().fit(self._imputer.transform(arr))
        return arr

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> TabPFNExpert:
        _ensure_writable_skrub_env()
        import torch
        from tabpfn import TabPFNClassifier

        arr = self._encode_df(X, fit=True)
        y_arr = np.asarray(y, dtype=int)
        self._X_train = arr
        self._y_train = y_arr

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cat_idx = list(
            range(len(self.columns.numeric), len(self.columns.numeric) + len(self.columns.categorical))
        )
        bags = _stratified_context_indices(y_arr, self.context_size, self.n_bags, self.seed)
        self._models = []
        try:
            for b, idx in enumerate(bags):
                clf = TabPFNClassifier(
                    device=device,
                    categorical_features_indices=cat_idx or None,
                    random_state=self.seed + b,
                    n_estimators=4,
                )
                clf.fit(arr[idx], y_arr[idx])
                self._models.append(clf)
        except Exception as exc:  # pragma: no cover - triggered only when weights are missing offline
            raise RuntimeError(
                "TabPFNExpert requires cached TabPFN v2 weights (download once with network "
                "access via TabPFNClassifier before offline runs)."
            ) from exc

        if self.use_knn_retrieval and len(arr) > self.knn_context_size:
            assert self._imputer is not None
            assert self._scaler is not None
            scaled = self._scaler.transform(self._imputer.transform(arr))
            self._nn = NearestNeighbors(n_neighbors=self.knn_context_size).fit(scaled)
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._models or self._X_train is None or self._y_train is None:
            raise RuntimeError(f"{self.name} is not fitted")
        arr = self._encode_df(X, fit=False)
        bag_probs = np.mean([m.predict_proba(arr)[:, 1] for m in self._models], axis=0)
        if self._nn is None or self._imputer is None or self._scaler is None:
            return np.asarray(bag_probs, dtype=float)

        import torch
        from tabpfn import TabPFNClassifier

        scaled = self._scaler.transform(self._imputer.transform(arr))
        # Retrieve union of nearest context points for the query batch to preserve regime alignment
        nbrs = self._nn.kneighbors(scaled, n_neighbors=min(64, len(self._X_train)), return_distance=False)
        ctx_idx = np.unique(nbrs.ravel())[: self.knn_context_size]
        if len(np.unique(self._y_train[ctx_idx])) < 2:
            return np.asarray(bag_probs, dtype=float)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        cat_idx = list(
            range(len(self.columns.numeric), len(self.columns.numeric) + len(self.columns.categorical))
        )
        local_clf = TabPFNClassifier(
            device=device,
            categorical_features_indices=cat_idx or None,
            random_state=self.seed,
            n_estimators=4,
        )
        local_clf.fit(self._X_train[ctx_idx], self._y_train[ctx_idx])
        local_probs = local_clf.predict_proba(arr)[:, 1]
        return np.asarray(0.5 * bag_probs + 0.5 * local_probs, dtype=float)


class TabICLExpert(BaseTabularExpert):
    """TabICL (Large-Context In-Context Tabular Foundation Model) adapter."""

    name = "tabicl"

    def __init__(self, columns: FeatureColumns, seed: int = 42, n_estimators: int = 8) -> None:
        super().__init__(seed)
        self.columns = columns
        self.n_estimators = n_estimators
        self._categories: dict[str, list[str]] = {}
        self._model: Any = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[list(self.columns.all)].copy()
        for c in self.columns.categorical:
            Z[c] = pd.Categorical(Z[c].astype(str), categories=self._categories[c])
        return Z

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> TabICLExpert:
        import torch
        from tabicl import TabICLClassifier

        self._categories = {
            c: sorted(X[c].astype(str).unique().tolist()) for c in self.columns.categorical
        }
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self._model = TabICLClassifier(
                n_estimators=self.n_estimators,
                device=device,
                random_state=self.seed,
                allow_auto_download=True,
            )
            self._model.fit(self._prepare(X), np.asarray(y, dtype=int))
        except Exception as exc:  # pragma: no cover - triggered only when weights are missing offline
            raise RuntimeError(
                "TabICLExpert requires cached TabICL checkpoint weights before offline runs."
            ) from exc
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.asarray(self._model.predict_proba(self._prepare(X))[:, 1], dtype=float)
