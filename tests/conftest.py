"""Shared fixtures: the full bank-additional dataset loaded once per test session."""

from __future__ import annotations

import pytest

from bank_sota.config import get_dataset
from bank_sota.data.loader import load_raw


@pytest.fixture(scope="session")
def bank_additional():
    spec = get_dataset("bank_additional_full")
    return spec, load_raw(spec)
