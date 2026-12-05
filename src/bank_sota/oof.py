"""Out-of-fold prediction bus: trains one expert and writes the typed prediction artifact."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bank_sota.data.splitter import group_dedup_kfold
from bank_sota.ensemble.meta_features import logit
from bank_sota.features.domain import FeatureColumns
from bank_sota.models.registry import build_expert

OOF_COLUMNS = [
    "row_id",
    "fold_id",
    "split_role",
    "y_true",
    "prob_raw",
    "logit_raw",
    "fit_time_sec",
    "infer_time_ms",
]


@dataclass
class ExpertRun:
    name: str
    seed: int
    oof: pd.DataFrame  # one row per fit-set row, sorted by row_id
    val_prob: np.ndarray
    test_prob: np.ndarray

    def write_parquet(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.name}_seed{self.seed}.parquet"
        self.oof.to_parquet(path, index=False)
        return path


def run_expert(
    name: str,
    columns: FeatureColumns,
    seed: int,
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    row_fit: np.ndarray,
    groups_fit: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    n_splits: int = 5,
) -> ExpertRun:
    """Produce OOF probabilities on the fit set and full-fit probabilities on val and test.

    Folds are group-deduplicated, so identical feature vectors never span a fold boundary.
    """
    X_fit = X_fit.reset_index(drop=True)
    records = []
    for fold_id, (tr, te) in enumerate(group_dedup_kfold(groups_fit, y_fit, n_splits, seed)):
        model = build_expert(name, columns, seed)
        t0 = perf_counter()
        model.fit(X_fit.iloc[tr], y_fit[tr])
        fit_sec = perf_counter() - t0
        t1 = perf_counter()
        p = model.predict_proba(X_fit.iloc[te])[:, 1]
        infer_ms = (perf_counter() - t1) * 1000 / max(len(te), 1)
        records.append(
            pd.DataFrame(
                {
                    "row_id": row_fit[te],
                    "fold_id": fold_id,
                    "split_role": "oof",
                    "y_true": y_fit[te],
                    "prob_raw": p,
                    "logit_raw": logit(p),
                    "fit_time_sec": fit_sec,
                    "infer_time_ms": infer_ms,
                }
            )
        )

    full = build_expert(name, columns, seed)
    t0 = perf_counter()
    full.fit(X_fit, y_fit)
    full_fit_sec = perf_counter() - t0
    val_prob = full.predict_proba(X_val)[:, 1]
    test_prob = full.predict_proba(X_test)[:, 1]
    records.append(
        pd.DataFrame(
            {
                "row_id": np.full(len(y_val), -1),
                "fold_id": -1,
                "split_role": "val",
                "y_true": y_val,
                "prob_raw": val_prob,
                "logit_raw": logit(val_prob),
                "fit_time_sec": full_fit_sec,
                "infer_time_ms": np.nan,
            }
        )
    )

    all_rows = pd.concat(records, ignore_index=True)
    oof = all_rows[all_rows["split_role"] == "oof"].sort_values("row_id").reset_index(drop=True)
    extra = all_rows[all_rows["split_role"] != "oof"]
    oof = pd.concat([oof, extra], ignore_index=True)[OOF_COLUMNS]
    return ExpertRun(name=name, seed=seed, oof=oof, val_prob=val_prob, test_prob=test_prob)
