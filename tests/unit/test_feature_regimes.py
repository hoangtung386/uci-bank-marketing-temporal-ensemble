"""Regime definitions: v1 baseline is unchanged; v2 and drift_robust obey the EDA decisions."""

import pandas as pd
import pytest

from bank_sota.config import get_dataset
from bank_sota.data.loader import load_raw
from bank_sota.features.domain import (
    FLAG_COLUMNS,
    TIMESTAMP_PROXY_MACRO,
    add_domain_features,
    model_feature_columns,
)


@pytest.fixture(scope="module")
def frame():
    spec = get_dataset("bank_additional_full")
    return spec, add_domain_features(load_raw(spec), spec)


def test_v1_is_the_original_feature_list(frame):
    spec, _ = frame
    cols = model_feature_columns(spec, "A", "v1")
    assert "pdays_valid" in cols.numeric
    assert "log1p_campaign" not in cols.numeric
    assert cols.pc_source == ()


@pytest.mark.parametrize("regime", ["v2", "drift_robust"])
def test_v2_regimes_replace_median_filled_pdays_with_recency(frame, regime):
    spec, _ = frame
    cols = model_feature_columns(spec, "A", regime)
    assert "pdays_valid" not in cols.numeric
    assert "inv_pdays" in cols.numeric
    assert "pdays_bucket" in cols.categorical
    assert "pdays" not in cols.all


def test_drift_robust_drops_timestamp_proxies(frame):
    spec, _ = frame
    cols = model_feature_columns(spec, "A", "drift_robust")
    assert set(TIMESTAMP_PROXY_MACRO).isdisjoint(cols.all)
    assert {"euribor3m", "emp.var.rate", "nr.employed"} <= set(cols.macro)


def test_v2_keeps_all_macro_for_trees_but_pc_source_for_linear(frame):
    spec, _ = frame
    cols = model_feature_columns(spec, "A", "v2")
    assert set(TIMESTAMP_PROXY_MACRO) <= set(cols.macro)
    assert cols.pc_source == ("emp.var.rate", "euribor3m", "nr.employed")


@pytest.mark.parametrize("regime", ["v1", "v2", "drift_robust"])
def test_regime_features_do_not_read_labels(frame, regime):
    spec, df = frame
    cols = list(model_feature_columns(spec, "A", regime).all)
    flipped = df.copy()
    flipped["y"] = 1 - flipped["y"]
    flipped = add_domain_features(flipped, spec)
    pd.testing.assert_frame_equal(df[cols], flipped[cols])


def test_flag_columns_present_in_v2_are_declared_as_flags(frame):
    spec, _ = frame
    cols = model_feature_columns(spec, "A", "v2")
    assert set(cols.numeric) & FLAG_COLUMNS


def test_unknown_regime_is_rejected(frame):
    spec, _ = frame
    with pytest.raises(ValueError, match="regime must be one of"):
        model_feature_columns(spec, "A", "v9")
