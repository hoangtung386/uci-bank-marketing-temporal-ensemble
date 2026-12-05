"""Dataset audit: class balance, drift, duplicate groups, leakage and missingness."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from bank_sota.config import DatasetSpec


def input_columns(spec: DatasetSpec) -> list[str]:
    """Pre-call input columns: every raw feature except ``duration``."""
    return [c for c in spec.numeric_cols + spec.categorical_cols if c != "duration"]


def feature_signature_groups(df: pd.DataFrame, spec: DatasetSpec) -> np.ndarray:
    """Assign one group id per SHA-256 digest of the pre-call feature vector.

    Rows with identical inputs share a group, whatever their label. The time columns and the
    target are not part of the key.
    """
    keys = df[input_columns(spec)].astype(str).agg("|".join, axis=1)
    digests = keys.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    return pd.factorize(digests, sort=True)[0]


def audit_dataset(df: pd.DataFrame, spec: DatasetSpec) -> dict[str, Any]:
    """Compute the statistics that the research design cites (counts, drift, leakage)."""
    y = df["y"].to_numpy()
    groups = feature_signature_groups(df, spec)
    sizes = np.bincount(groups)
    dup_mask = sizes > 1
    conflicts = df.assign(_g=groups).groupby("_g")["y"].nunique()

    report: dict[str, Any] = {
        "dataset": spec.name,
        "n_rows": int(len(df)),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "n_time_clusters": int(df["time_id"].nunique()),
        "per_year": {
            int(year): {"n": int(len(g)), "positive_rate": float(g["y"].mean())}
            for year, g in df.groupby("year")
        },
        "exact_duplicate_rows_all_columns": int(df.duplicated().sum()),
        "duplicate_rows_excl_duration_incl_y": int(
            df.drop(columns=["duration"]).duplicated(subset=input_columns(spec) + ["y"]).sum()
        )
        if "duration" in df.columns
        else None,
        "feature_groups_excl_duration_y": {
            "n_duplicate_groups": int(dup_mask.sum()),
            "redundant_rows": int((sizes[dup_mask] - 1).sum()),
            "conflicting_label_groups": int((conflicts > 1).sum()),
        },
        "pdays_sentinel_share": float((df["pdays"] == spec.pdays_sentinel).mean()),
        "unknown_counts": {
            c: int((df[c] == "unknown").sum())
            for c in spec.categorical_cols
            if c in df.columns and (df[c] == "unknown").any()
        },
    }
    if "duration" in df.columns:
        report["duration_y_pearson"] = float(np.corrcoef(df["duration"], y)[0, 1])
        report["duration_zero_rows"] = int((df["duration"] == 0).sum())
    if spec.macro_cols:
        report["macro_corr_with_y"] = {
            c: float(np.corrcoef(df[c], y)[0, 1]) for c in spec.macro_cols
        }
    return report
