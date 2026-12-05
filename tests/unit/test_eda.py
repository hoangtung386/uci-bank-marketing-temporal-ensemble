"""EDA module: flag rules, label scope and the output contract."""

import json

import numpy as np
import pandas as pd
import pytest

from bank_sota.config import get_dataset
from bank_sota.data.eda import (
    _range_overlap,
    _smoothed_woe_iv,
    numeric_audit,
    profile_nonlinearity,
    run_eda,
)


def test_positive_skewed_numeric_is_flagged_for_log_or_quantile():
    rng = np.random.default_rng(0)
    num = pd.DataFrame({"campaign": rng.lognormal(0, 1.2, 5000)})
    rep = numeric_audit(num, {})
    assert "NEEDS_LOG1P_OR_QUANTILE" in rep["campaign"]["flags"]


def test_negative_values_switch_flag_to_signed_transform():
    rng = np.random.default_rng(1)
    x = rng.lognormal(0, 1.2, 5000) - 3.0
    rep = numeric_audit(pd.DataFrame({"balance": x}), {})
    assert "NEEDS_SIGNED_LOG_OR_YEOJOHNSON" in rep["balance"]["flags"]


def test_mostly_sentinel_variable_is_not_median_filled():
    rep = numeric_audit(pd.DataFrame({"pdays_valid": [np.nan] * 97 + [6.0, 4.0, 9.0]}), {"pdays_valid": 0.96})
    assert "CATEGORIZE_OR_QUANTILE_SEPARATE_INDICATOR" in rep["pdays_valid"]["flags"]


def test_range_overlap_detects_return_to_earlier_range():
    ref = {"p05": 93.2, "p95": 94.5}
    returns = {"p05": 93.4, "p95": 94.8}
    apart = {"p05": 92.2, "p95": 93.1}
    assert _range_overlap(returns, ref) > 0.5
    assert _range_overlap(apart, ref) == 0.0


def test_smoothed_iv_is_finite_for_levels_with_no_positives():
    s = pd.Series(["a"] * 50 + ["rare"] * 2)
    y = np.r_[np.zeros(50), np.array([0, 0])].astype(int)
    iv, woe = _smoothed_woe_iv(s, y)
    assert np.isfinite(iv)
    assert np.isfinite(woe["rare"])


def test_u_shape_is_detected_from_bin_rates():
    rng = np.random.default_rng(2)
    age = rng.uniform(18, 95, 20000)
    rate = np.where((age < 30) | (age > 60), 0.3, 0.05)
    y = (rng.uniform(size=len(age)) < rate).astype(int)
    num = pd.DataFrame({"age": age})
    prof = profile_nonlinearity(num, pd.DataFrame(index=num.index), y)
    assert prof["age"]["shape"] == "U_SHAPE"


@pytest.mark.slow
def test_eda_uses_t2_train_rows_and_writes_contract(tmp_path):
    summary = run_eda("bank_additional_full", out_root=tmp_path)
    assert summary["fit_scope"].startswith("T2 train rows")
    assert summary["n_train"] == 38154
    # 2010 labels (52% positive) must not enter the label-based statistics.
    assert summary["positive_rate_train"] < 0.2
    out = tmp_path / "bank_additional_full"
    assert json.loads((out / "eda_summary.json").read_text())["setting"] == "A"
    assert "duration" not in summary["numeric"]
    assert "duration" not in summary["categorical"]
    recs = json.loads((out / "feature_recommendations.json").read_text())
    assert set(recs) >= {"numeric", "categorical", "interactions", "drift"}
    for name in (
        "01_numeric_distributions_skew.png",
        "02_nonlinear_conversion_profiles.png",
        "03_macro_correlation_and_year_trajectories.png",
        "04_temporal_drift_ks_tvd_adversarial.png",
    ):
        assert (out / name).stat().st_size > 1000


def test_bank_full_has_no_macro_block_in_drift():
    assert get_dataset("bank_full").macro_cols == ()
