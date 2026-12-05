"""Dataset specifications and project paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


@dataclass(frozen=True)
class DatasetSpec:
    """Column contract for one UCI Bank Marketing file version."""

    name: str
    relative_path: str
    pdays_sentinel: int
    numeric_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    macro_cols: tuple[str, ...]
    target: str = "y"
    start_year: int = 2008  # first row of both files is May 2008


DATASETS: dict[str, DatasetSpec] = {
    "bank_additional_full": DatasetSpec(
        name="bank_additional_full",
        relative_path="dataset/bank-additional/bank-additional/bank-additional-full.csv",
        pdays_sentinel=999,
        numeric_cols=(
            "age",
            "duration",
            "campaign",
            "pdays",
            "previous",
            "emp.var.rate",
            "cons.price.idx",
            "cons.conf.idx",
            "euribor3m",
            "nr.employed",
        ),
        categorical_cols=(
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "contact",
            "month",
            "day_of_week",
            "poutcome",
        ),
        macro_cols=(
            "emp.var.rate",
            "cons.price.idx",
            "cons.conf.idx",
            "euribor3m",
            "nr.employed",
        ),
    ),
    "bank_full": DatasetSpec(
        name="bank_full",
        relative_path="dataset/bank/bank-full.csv",
        pdays_sentinel=-1,
        numeric_cols=("age", "balance", "day", "duration", "campaign", "pdays", "previous"),
        categorical_cols=(
            "job",
            "marital",
            "education",
            "default",
            "housing",
            "loan",
            "contact",
            "month",
            "poutcome",
        ),
        macro_cols=(),
    ),
}


def get_dataset(name: str) -> DatasetSpec:
    """Return the spec for ``name`` or raise a KeyError listing valid names."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}; expected one of {sorted(DATASETS)}")
    return DATASETS[name]
