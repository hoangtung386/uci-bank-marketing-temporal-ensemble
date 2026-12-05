"""Shared dataclasses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    """Positional row indices for one evaluation stage."""

    name: str
    train: np.ndarray
    val: np.ndarray | None
    test: np.ndarray
