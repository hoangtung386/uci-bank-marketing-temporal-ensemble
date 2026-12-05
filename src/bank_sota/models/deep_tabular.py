"""Branch B: modern deep tabular experts (TabM, RealMLP, FT-Transformer) on CUDA/CPU.

Every preprocessing statistic (imputer medians, winsorizer bounds, scaler stats, PLE bin
edges, categorical vocabularies) is fit strictly on the training rows passed to ``fit``.
Early stopping uses an internal stratified split carved solely out of those training rows.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import rtdl_num_embeddings as rtdl
import tabm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from bank_sota.features.domain import FeatureColumns
from bank_sota.features.transformers import Winsorizer
from bank_sota.models.base import BaseTabularExpert


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _NeuralPreprocessor:
    """Fold-safe numeric scaling + constant-column pruning + unknown-safe categorical encoding."""

    def __init__(self, columns: FeatureColumns) -> None:
        self.columns = columns
        self.imputer = SimpleImputer(strategy="median")
        self.winsor = Winsorizer(0.005, 0.995)
        self.scaler = StandardScaler()
        self.keep_num_mask: np.ndarray | None = None
        self.vocabs: dict[str, dict[str, int]] = {}
        self.cat_cardinalities: list[int] = []

    def fit(self, X: pd.DataFrame) -> _NeuralPreprocessor:
        num = X[list(self.columns.numeric)].to_numpy(dtype=float)
        num = self.imputer.fit_transform(num)
        num = self.winsor.fit_transform(num)
        # Drop constant columns in training fold so PLE/Periodic embeddings never fail (e.g. T1 2008)
        self.keep_num_mask = np.ptp(num, axis=0) > 0
        num = num[:, self.keep_num_mask]
        if num.shape[1] > 0:
            self.scaler.fit(num)

        self.vocabs = {}
        self.cat_cardinalities = []
        for c in self.columns.categorical:
            cats = sorted(X[c].astype(str).unique().tolist())
            # 0 is reserved for unseen categories at inference time
            self.vocabs[c] = {v: i + 1 for i, v in enumerate(cats)}
            self.cat_cardinalities.append(len(cats) + 1)
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.keep_num_mask is not None
        num = X[list(self.columns.numeric)].to_numpy(dtype=float)
        num = self.imputer.transform(num)
        num = self.winsor.transform(num)
        num = num[:, self.keep_num_mask]
        if num.shape[1] > 0:
            num = self.scaler.transform(num).astype(np.float32)
        else:
            num = np.zeros((len(X), 0), dtype=np.float32)

        if self.columns.categorical:
            cat_cols = [
                X[c].astype(str).map(self.vocabs[c]).fillna(0).to_numpy(dtype=np.int64)
                for c in self.columns.categorical
            ]
            cat = np.column_stack(cat_cols)
        else:
            cat = np.zeros((len(X), 0), dtype=np.int64)
        return num, cat


def _internal_train_val_split(
    y: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(y) < 40 or np.bincount(y.astype(int)).min() < 2:
        n_val = max(1, int(round(len(y) * val_fraction)))
        idx = np.arange(len(y))
        return idx[:-n_val], idx[-n_val:]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr, va = next(sss.split(np.zeros(len(y)), y))
    return tr, va


class TabMExpert(BaseTabularExpert):
    """TabM (Gorishniy et al., ICLR 2025): k-head BatchEnsemble MLP + PLE embeddings."""

    name = "tabm"

    def __init__(
        self,
        columns: FeatureColumns,
        seed: int = 42,
        k: int = 16,
        d_block: int = 192,
        n_blocks: int = 2,
        d_embedding: int = 16,
        n_bins: int = 32,
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        batch_size: int = 1024,
        max_epochs: int = 35,
        patience: int = 6,
    ) -> None:
        super().__init__(seed)
        self.columns = columns
        self.k = k
        self.d_block = d_block
        self.n_blocks = n_blocks
        self.d_embedding = d_embedding
        self.n_bins = n_bins
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self._prep: _NeuralPreprocessor | None = None
        self._model: nn.Module | None = None
        self._device = _device()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> TabMExpert:
        _seed_everything(self.seed)
        y_arr = np.asarray(y, dtype=np.float32)
        self._prep = _NeuralPreprocessor(self.columns).fit(X)
        x_num, x_cat = self._prep.transform(X)

        tr_idx, va_idx = _internal_train_val_split(y_arr.astype(int), 0.15, self.seed)
        xn_tr = torch.from_numpy(x_num[tr_idx])
        xc_tr = torch.from_numpy(x_cat[tr_idx])
        y_tr = torch.from_numpy(y_arr[tr_idx])
        xn_va = torch.from_numpy(x_num[va_idx]).to(self._device)
        xc_va = torch.from_numpy(x_cat[va_idx]).to(self._device)
        y_va = y_arr[va_idx]

        n_num = x_num.shape[1]
        num_emb = None
        if n_num > 0:
            n_bins_eff = max(2, min(self.n_bins, len(tr_idx) // 10))
            if len(tr_idx) >= 200 and len(np.unique(y_arr[tr_idx])) == 2:
                bins = rtdl.compute_bins(
                    xn_tr,
                    n_bins=n_bins_eff,
                    tree_kwargs={"min_samples_leaf": 64},
                    y=y_tr,
                    regression=False,
                )
            else:
                bins = rtdl.compute_bins(xn_tr, n_bins=n_bins_eff)
            num_emb = rtdl.PiecewiseLinearEmbeddings(
                bins, d_embedding=self.d_embedding, activation=False, version="B"
            )

        model = tabm.TabM.make(
            n_num_features=n_num,
            cat_cardinalities=self._prep.cat_cardinalities or None,
            d_out=1,
            k=self.k,
            d_block=self.d_block,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
            num_embeddings=num_emb,
        ).to(self._device)

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        loader = DataLoader(
            TensorDataset(xn_tr, xc_tr, y_tr),
            batch_size=min(self.batch_size, max(32, len(tr_idx))),
            shuffle=True,
        )

        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0

        for _ in range(self.max_epochs):
            model.train()
            for bxn, bxc, by in loader:
                bxn = bxn.to(self._device)
                bxc = bxc.to(self._device) if bxc.shape[1] > 0 else None
                by = by.to(self._device)
                opt.zero_grad(set_to_none=True)
                logits = model(bxn, bxc).squeeze(-1)  # (B, k)
                target = by.unsqueeze(1).expand_as(logits)
                loss = F.binary_cross_entropy_with_logits(logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_logits = model(xn_va, xc_va if xc_va.shape[1] > 0 else None).squeeze(-1)
                va_probs = torch.sigmoid(va_logits).mean(dim=1).cpu().numpy()
                va_probs = np.clip(va_probs, 1e-6, 1 - 1e-6)
                va_bce = float(
                    -np.mean(y_va * np.log(va_probs) + (1 - y_va) * np.log(1 - va_probs))
                )
            if va_bce < best_loss - 1e-5:
                best_loss = va_bce
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        model.load_state_dict(best_state)
        self._model = model
        return self

    def _forward_heads(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None or self._prep is None:
            raise RuntimeError(f"{self.name} is not fitted")
        x_num, x_cat = self._prep.transform(X)
        self._model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(x_num), 2048):
                bxn = torch.from_numpy(x_num[start : start + 2048]).to(self._device)
                bxc = (
                    torch.from_numpy(x_cat[start : start + 2048]).to(self._device)
                    if x_cat.shape[1] > 0
                    else None
                )
                logits = self._model(bxn, bxc).squeeze(-1)  # (B, k)
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.vstack(probs)

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._forward_heads(X).mean(axis=1)

    def predict_head_std(self, X: pd.DataFrame) -> np.ndarray:
        """Internal k-head epistemic probability standard deviation per row."""
        return self._forward_heads(X).std(axis=1)


class RealMLPExpert(BaseTabularExpert):
    """RealMLP (Holzmuller et al., NeurIPS 2024) via pytabkit."""

    name = "realmlp"

    def __init__(
        self,
        columns: FeatureColumns,
        seed: int = 42,
        n_epochs: int = 40,
        batch_size: int = 512,
        val_fraction: float = 0.15,
    ) -> None:
        super().__init__(seed)
        self.columns = columns
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self._categories: dict[str, list[str]] = {}
        self._model: Any = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[list(self.columns.all)].copy()
        for c in self.columns.numeric:
            Z[c] = Z[c].astype(float)
        for c in self.columns.categorical:
            s = Z[c].astype(str)
            Z[c] = pd.Categorical(
                s.where(s.isin(self._categories[c])), categories=self._categories[c]
            )
        return Z

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RealMLPExpert:
        from pytabkit import RealMLP_TD_Classifier

        self._categories = {
            c: sorted(X[c].astype(str).unique().tolist()) for c in self.columns.categorical
        }
        Z = self._prepare(X)
        self._model = RealMLP_TD_Classifier(
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=self.seed,
            n_epochs=self.n_epochs,
            batch_size=self.batch_size,
            val_fraction=self.val_fraction,
            verbosity=0,
        )
        self._model.fit(Z, np.asarray(y, dtype=int), cat_col_names=list(self.columns.categorical))
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.name} is not fitted")
        return np.asarray(self._model.predict_proba(self._prepare(X))[:, 1], dtype=float)


class _FTTransformerNet(nn.Module):
    """Feature Tokenizer + Pre-Norm Transformer Encoder (Gorishniy et al., NeurIPS 2021)."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        d_token: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_emb = (
            rtdl.PeriodicEmbeddings(
                n_num, d_embedding=d_token, n_frequencies=24, activation=True, lite=True
            )
            if n_num > 0
            else None
        )
        self.cat_embs = nn.ModuleList(
            [nn.Embedding(card, d_token) for card in cat_cardinalities]
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = [self.cls_token.expand(x_num.shape[0], -1, -1)]
        if self.num_emb is not None and x_num.shape[1] > 0:
            tokens.append(self.num_emb(x_num))
        if self.cat_embs and x_cat.shape[1] > 0:
            cat_toks = torch.stack(
                [emb(x_cat[:, j]) for j, emb in enumerate(self.cat_embs)], dim=1
            )
            tokens.append(cat_toks)
        h = torch.cat(tokens, dim=1)
        h = self.encoder(h)
        return self.head(h[:, 0, :]).squeeze(-1)


class FTTransformerExpert(BaseTabularExpert):
    """Native PyTorch FT-Transformer with Periodic numerical embeddings."""

    name = "ft_transformer"

    def __init__(
        self,
        columns: FeatureColumns,
        seed: int = 42,
        d_token: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        max_epochs: int = 30,
        patience: int = 5,
    ) -> None:
        super().__init__(seed)
        self.columns = columns
        self.d_token = d_token
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self._prep: _NeuralPreprocessor | None = None
        self._model: _FTTransformerNet | None = None
        self._device = _device()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> FTTransformerExpert:
        _seed_everything(self.seed)
        y_arr = np.asarray(y, dtype=np.float32)
        self._prep = _NeuralPreprocessor(self.columns).fit(X)
        x_num, x_cat = self._prep.transform(X)

        tr_idx, va_idx = _internal_train_val_split(y_arr.astype(int), 0.15, self.seed)
        xn_tr = torch.from_numpy(x_num[tr_idx])
        xc_tr = torch.from_numpy(x_cat[tr_idx])
        y_tr = torch.from_numpy(y_arr[tr_idx])
        xn_va = torch.from_numpy(x_num[va_idx]).to(self._device)
        xc_va = torch.from_numpy(x_cat[va_idx]).to(self._device)
        y_va = y_arr[va_idx]

        model = _FTTransformerNet(
            n_num=x_num.shape[1],
            cat_cardinalities=self._prep.cat_cardinalities,
            d_token=self.d_token,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
        ).to(self._device)

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        loader = DataLoader(
            TensorDataset(xn_tr, xc_tr, y_tr),
            batch_size=min(self.batch_size, max(32, len(tr_idx))),
            shuffle=True,
        )

        best_score = -1.0
        best_state = copy.deepcopy(model.state_dict())
        bad_epochs = 0

        for _ in range(self.max_epochs):
            model.train()
            for bxn, bxc, by in loader:
                bxn, bxc, by = bxn.to(self._device), bxc.to(self._device), by.to(self._device)
                opt.zero_grad(set_to_none=True)
                logits = model(bxn, bxc)
                loss = F.binary_cross_entropy_with_logits(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_probs = torch.sigmoid(model(xn_va, xc_va)).cpu().numpy()
                score = float(average_precision_score(y_va, va_probs)) if y_va.max() > y_va.min() else 0.0
            if score > best_score + 1e-5:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        model.load_state_dict(best_state)
        self._model = model
        return self

    def _positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None or self._prep is None:
            raise RuntimeError(f"{self.name} is not fitted")
        x_num, x_cat = self._prep.transform(X)
        self._model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(x_num), 2048):
                bxn = torch.from_numpy(x_num[start : start + 2048]).to(self._device)
                bxc = torch.from_numpy(x_cat[start : start + 2048]).to(self._device)
                probs.append(torch.sigmoid(self._model(bxn, bxc)).cpu().numpy())
        return np.concatenate(probs)
