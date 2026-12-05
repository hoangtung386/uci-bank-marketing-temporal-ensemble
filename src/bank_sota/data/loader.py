"""Read the UCI CSV files, validate the schema and rebuild the year."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bank_sota.config import PROJECT_ROOT, DatasetSpec

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}


def load_raw(spec: DatasetSpec, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Load a dataset file and add ``row_id``, ``year``, ``month_num``, ``time_id`` and ``y``.

    ``y`` becomes an integer label (yes=1, no=0). ``duration`` stays in the frame so the
    caller can choose the feature setting.
    """
    df = pd.read_csv(root / spec.relative_path, sep=";")
    validate_schema(df, spec)
    return add_time_and_target(df, spec)


def validate_schema(df: pd.DataFrame, spec: DatasetSpec) -> None:
    """Raise ValueError when columns, categories or the duration invariant do not hold."""
    expected = set(spec.numeric_cols) | set(spec.categorical_cols) | {spec.target}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{spec.name}: missing columns {sorted(missing)}")

    bad_months = set(df["month"].unique()) - set(MONTHS)
    if bad_months:
        raise ValueError(f"{spec.name}: unexpected month values {sorted(bad_months)}")
    if "day_of_week" in df.columns:
        bad_days = set(df["day_of_week"].unique()) - set(WEEKDAYS)
        if bad_days:
            raise ValueError(f"{spec.name}: unexpected day_of_week values {sorted(bad_days)}")

    labels = set(df[spec.target].unique())
    if not labels <= {"yes", "no"}:
        raise ValueError(f"{spec.name}: target labels must be yes/no, got {sorted(labels)}")
    if "duration" in df.columns and ((df["duration"] == 0) & (df[spec.target] == "yes")).any():
        raise ValueError(f"{spec.name}: duration == 0 must imply y == no")


def add_time_and_target(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Rebuild the calendar year from the month column.

    The files are sorted in time. The year increases each time the month number drops.
    """
    out = df.copy()
    out["row_id"] = np.arange(len(out))
    out["month_num"] = out["month"].map(MONTHS).astype(int)
    month_drop = out["month_num"].diff().fillna(0) < 0
    out["year"] = spec.start_year + month_drop.cumsum().astype(int)
    time_key = out["year"] * 100 + out["month_num"]
    out["time_id"] = pd.factorize(time_key, sort=True)[0]
    if not out["time_id"].is_monotonic_increasing:
        raise ValueError(f"{spec.name}: rows are not sorted in time after year reconstruction")
    out["y"] = (out[spec.target] == "yes").astype(int)
    return out
