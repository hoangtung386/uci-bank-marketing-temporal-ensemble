"""Stateless domain features and the per-regime feature list.

Nothing here learns parameters from the data, so applying it to the full frame before a
split does not leak. Anything that does learn (imputers, scalers, PCA, encoders, winsorizer
bounds) lives in the model pipelines and is fit on the training fold only.

Feature regimes (decided from the EDA report in artifacts/eda/):
- ``v1``: the original feature list. Kept as the baseline for the before/after comparison.
- ``v2``: EDA-driven. Adds log/signed-log transforms, first-call and balance flags, a
  pdays bucket plus inverse recency (replacing the median-filled ``pdays_valid`` for splines),
  age U-shape features and behavioural interactions.
- ``drift_robust``: v2 without the consumer price and confidence indices. Their 2010 values
  return to the 2008 range, so they act as timestamp proxies. Adds drift-stable interactions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bank_sota.config import DatasetSpec
from bank_sota.data.loader import WEEKDAYS

SETTINGS = ("A", "B")  # A = precall_strict (no duration); B = postcall, reference only
REGIMES = ("v1", "v2", "drift_robust")
TIMESTAMP_PROXY_MACRO = ("cons.price.idx", "cons.conf.idx")
MACRO_PC_SOURCE = ("emp.var.rate", "euribor3m", "nr.employed")

# Binary or indicator inputs. Spline and quantile transforms skip these columns.
FLAG_COLUMNS = frozenset(
    {
        "was_previously_contacted",
        "has_previous_contact",
        "is_first_campaign_call",
        "is_poutcome_success",
        "is_loan_profile_unknown",
        "is_default_unknown",
        "is_negative_balance",
        "is_zero_balance",
        "age_is_young",
        "age_is_senior",
        "euribor_low_regime",
        "cellular_and_prev_success",
    }
)


@dataclass(frozen=True)
class FeatureColumns:
    """Names of the model inputs, split by type.

    ``macro`` lists the raw macro inputs present in the regime. ``pc_source`` lists the raw
    macro columns that the linear/spline pipeline compresses into ``macro_pc1``.
    """

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    regime: str = "v1"
    macro: tuple[str, ...] = ()
    pc_source: tuple[str, ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        return self.numeric + self.categorical


def add_domain_features(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Add sentinel, missingness, campaign-dynamics, transform and cyclic-time features."""
    out = df.copy()
    contacted = out["pdays"] != spec.pdays_sentinel
    out["was_previously_contacted"] = contacted.astype(int)
    out["pdays_valid"] = out["pdays"].astype(float).where(contacted, np.nan)
    out["total_contacts"] = out["campaign"] + out["previous"]
    out["campaign_to_prev_ratio"] = out["campaign"] / (out["previous"] + 1)
    out["prev_success_intensity"] = (out["poutcome"] == "success") * np.log1p(out["previous"])

    angle = 2 * np.pi * (out["month_num"] - 1) / 12
    out["month_sin"] = np.sin(angle)
    out["month_cos"] = np.cos(angle)
    if "day_of_week" in out.columns:
        dow = out["day_of_week"].map(WEEKDAYS).astype(float)
        dow_angle = 2 * np.pi * dow / len(WEEKDAYS)
        out["dow_sin"] = np.sin(dow_angle)
        out["dow_cos"] = np.cos(dow_angle)
    if {"housing", "loan"} <= set(out.columns):
        out["is_loan_profile_unknown"] = (
            (out["housing"] == "unknown") & (out["loan"] == "unknown")
        ).astype(int)
    if "default" in out.columns:
        out["is_default_unknown"] = (out["default"] == "unknown").astype(int)

    # EDA v2: tails, first call, balance sign, recency and age shape.
    out["log1p_campaign"] = np.log1p(out["campaign"])
    out["log1p_previous"] = np.log1p(out["previous"])
    out["is_first_campaign_call"] = (out["campaign"] == 1).astype(int)
    out["has_previous_contact"] = (out["previous"] > 0).astype(int)
    out["inv_pdays"] = np.where(contacted, 1.0 / (1.0 + out["pdays"].astype(float)), 0.0)
    out["pdays_bucket"] = _pdays_bucket(out["pdays"], contacted)
    out["age_dist_from_40"] = (out["age"] - 40).abs()
    out["age_is_young"] = (out["age"] <= 25).astype(int)
    out["age_is_senior"] = (out["age"] >= 60).astype(int)
    out["is_poutcome_success"] = (out["poutcome"] == "success").astype(int)
    out["cellular_and_prev_success"] = (
        (out["contact"] == "cellular") & (out["poutcome"] == "success")
    ).astype(int)
    out["campaign_fatigue"] = out["log1p_campaign"] / (1.0 + out["log1p_previous"])
    if "balance" in out.columns:
        b = out["balance"].astype(float)
        out["signed_log1p_balance"] = np.sign(b) * np.log1p(np.abs(b))
        out["is_negative_balance"] = (b < 0).astype(int)
        out["is_zero_balance"] = (b == 0).astype(int)
    if "euribor3m" in out.columns:
        out["euribor_low_regime"] = (out["euribor3m"] < 2.0).astype(int)
    return out


def _pdays_bucket(pdays: pd.Series, contacted: pd.Series) -> pd.Series:
    """Recency buckets for previously contacted clients; ``never`` for the sentinel."""
    labels = pd.Series("never", index=pdays.index, dtype=object)
    valid = pdays.astype(float)
    labels[contacted & (valid <= 3)] = "d0_3"
    labels[contacted & (valid > 3) & (valid <= 7)] = "d4_7"
    labels[contacted & (valid > 7) & (valid <= 14)] = "d8_14"
    labels[contacted & (valid > 14)] = "d15_plus"
    return labels


def model_feature_columns(
    spec: DatasetSpec, setting: str, regime: str = "v1"
) -> FeatureColumns:
    """Return the model inputs for setting A (pre-call) or B (adds duration) and a regime."""
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {setting!r}")
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")

    numeric = [c for c in spec.numeric_cols if c not in ("pdays", "duration")]
    numeric += [
        "pdays_valid",
        "was_previously_contacted",
        "total_contacts",
        "campaign_to_prev_ratio",
        "prev_success_intensity",
        "month_sin",
        "month_cos",
    ]
    if "day_of_week" in spec.categorical_cols:
        numeric += ["dow_sin", "dow_cos"]
    if {"housing", "loan"} <= set(spec.categorical_cols):
        numeric.append("is_loan_profile_unknown")
    if "default" in spec.categorical_cols:
        numeric.append("is_default_unknown")
    categorical = list(spec.categorical_cols)

    if regime != "v1":
        numeric = [c for c in numeric if c != "pdays_valid"]
        numeric += [
            "log1p_campaign",
            "log1p_previous",
            "is_first_campaign_call",
            "has_previous_contact",
            "inv_pdays",
            "age_dist_from_40",
            "age_is_young",
            "age_is_senior",
            "is_poutcome_success",
        ]
        if "balance" in spec.numeric_cols:
            numeric += ["signed_log1p_balance", "is_negative_balance", "is_zero_balance"]
        if "euribor3m" in spec.numeric_cols:
            numeric.append("euribor_low_regime")
        categorical.append("pdays_bucket")
    if regime == "drift_robust":
        numeric += ["cellular_and_prev_success", "campaign_fatigue"]

    macro_present = tuple(c for c in spec.macro_cols if c in numeric)
    if regime == "drift_robust":
        numeric = [c for c in numeric if c not in TIMESTAMP_PROXY_MACRO]
        macro_present = tuple(c for c in macro_present if c not in TIMESTAMP_PROXY_MACRO)
    if setting == "B":
        numeric.append("duration")

    pc_source = tuple(c for c in MACRO_PC_SOURCE if c in macro_present) if regime != "v1" else ()
    return FeatureColumns(
        numeric=tuple(numeric),
        categorical=tuple(categorical),
        regime=regime,
        macro=macro_present,
        pc_source=pc_source,
    )
