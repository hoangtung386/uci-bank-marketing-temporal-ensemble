"""Factory that builds an expert from its config name."""

from __future__ import annotations

from bank_sota.features.domain import FeatureColumns
from bank_sota.models.base import BaseTabularExpert
from bank_sota.models.deep_tabular import FTTransformerExpert, RealMLPExpert, TabMExpert
from bank_sota.models.foundation import TabICLExpert, TabPFNExpert
from bank_sota.models.gbdt import LightGBMExpert, XGBoostExpert
from bank_sota.models.glassbox import SplineLogRegExpert

EXPERT_NAMES = ("lightgbm", "xgboost", "spline_logreg")
DEEP_EXPERT_NAMES = ("tabm", "realmlp", "ft_transformer")
SOTA_EXPERT_NAMES = EXPERT_NAMES + DEEP_EXPERT_NAMES
FOUNDATION_EXPERT_NAMES = ("tabpfn", "tabicl")
ALL_EXPERT_NAMES = SOTA_EXPERT_NAMES + FOUNDATION_EXPERT_NAMES


def build_expert(name: str, columns: FeatureColumns, seed: int = 42) -> BaseTabularExpert:
    if name == "lightgbm":
        return LightGBMExpert(columns, seed=seed)
    if name == "xgboost":
        return XGBoostExpert(columns, seed=seed)
    if name == "spline_logreg":
        return SplineLogRegExpert(columns, seed=seed)
    if name == "tabm":
        return TabMExpert(columns, seed=seed)
    if name == "realmlp":
        return RealMLPExpert(columns, seed=seed)
    if name == "ft_transformer":
        return FTTransformerExpert(columns, seed=seed)
    if name == "tabpfn":
        return TabPFNExpert(columns, seed=seed)
    if name == "tabicl":
        return TabICLExpert(columns, seed=seed)
    raise KeyError(f"Unknown expert {name!r}; expected one of {ALL_EXPERT_NAMES}")
