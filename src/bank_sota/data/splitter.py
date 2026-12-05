"""Leakage-safe splits: temporal stages, expanding window and group-deduplicated K-fold."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from bank_sota.types import SplitIndices


def assert_temporal_order(split: SplitIndices, time_id: np.ndarray) -> None:
    """Require max(train) < min(val) < min(test) on ``time_id``."""
    t_train = time_id[split.train]
    t_test = time_id[split.test]
    if len(t_train) == 0 or len(t_test) == 0:
        raise ValueError(f"{split.name}: empty train or test set")
    if split.val is not None and len(split.val):
        t_val = time_id[split.val]
        if not t_train.max() < t_val.min():
            raise ValueError(f"{split.name}: train overlaps validation in time")
        if not t_val.max() < t_test.min():
            raise ValueError(f"{split.name}: validation overlaps test in time")
    elif not t_train.max() < t_test.min():
        raise ValueError(f"{split.name}: train overlaps test in time")


def temporal_stages(df: pd.DataFrame) -> dict[str, SplitIndices]:
    """Build Protocol 1 stages T1 and T2 from the reconstructed calendar.

    T1: train 2008, validate 2009 Mar-Jun, test 2009 Jul-Dec.
    T2: train 2008 and 2009 before the last three 2009 months, validate those last three
        months (Oct-Dec 2009), test 2010. The validation months are the out-of-time
        calibration set. The brief said "train 2008-2009"; this split keeps the calibration
        months out of the Level-1 fit set, which is the assumption I chose.
    """
    year = df["year"].to_numpy()
    month = df["month_num"].to_numpy()
    time_id = df["time_id"].to_numpy()
    idx = np.arange(len(df))

    t1 = SplitIndices(
        name="T1",
        train=idx[year == 2008],
        val=idx[(year == 2009) & (month <= 6)],
        test=idx[(year == 2009) & (month > 6)],
    )

    clusters_2009 = sorted(set(time_id[year == 2009]))
    oot_clusters = clusters_2009[-3:]
    oot_mask = np.isin(time_id, oot_clusters)
    t2 = SplitIndices(
        name="T2",
        train=idx[((year <= 2009) & ~oot_mask)],
        val=idx[oot_mask],
        test=idx[year == 2010],
    )
    stages = {"T1": t1, "T2": t2}
    for stage in stages.values():
        assert_temporal_order(stage, time_id)
    return stages


def expanding_window(df: pd.DataFrame, min_train_clusters: int) -> Iterator[SplitIndices]:
    """Yield one split per time cluster k >= min_train_clusters: train on clusters < k."""
    time_id = df["time_id"].to_numpy()
    idx = np.arange(len(df))
    n_clusters = int(time_id.max()) + 1
    for k in range(min_train_clusters, n_clusters):
        split = SplitIndices(
            name=f"expanding_{k}",
            train=idx[time_id < k],
            val=None,
            test=idx[time_id == k],
        )
        assert_temporal_order(split, time_id)
        yield split


def group_dedup_kfold(
    groups: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Protocol 2: StratifiedGroupKFold so identical feature vectors never cross folds."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy_x = np.zeros((len(y), 1))
    return [(tr, te) for tr, te in splitter.split(dummy_x, y, groups)]
