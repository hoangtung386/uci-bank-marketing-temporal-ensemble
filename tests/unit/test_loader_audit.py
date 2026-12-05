"""Loader and audit must reproduce the counts reported in the design docs."""

import numpy as np
import pytest

from bank_sota.data.audit import audit_dataset, feature_signature_groups


def test_time_reconstruction_gives_26_clusters(bank_additional):
    _, df = bank_additional
    assert df["time_id"].nunique() == 26
    assert df["time_id"].is_monotonic_increasing


def test_year_counts_match_design(bank_additional):
    _, df = bank_additional
    counts = df.groupby("year").size().to_dict()
    assert counts == {2008: 27690, 2009: 11440, 2010: 2058}


def test_positive_rate_by_year(bank_additional):
    _, df = bank_additional
    rates = df.groupby("year")["y"].mean()
    assert rates[2008] == pytest.approx(0.0484, abs=1e-4)
    assert rates[2009] == pytest.approx(0.1948, abs=1e-4)
    assert rates[2010] == pytest.approx(0.5214, abs=1e-4)


def test_duplicate_and_conflict_counts(bank_additional):
    spec, df = bank_additional
    groups = feature_signature_groups(df, spec)
    sizes = np.bincount(groups)
    assert int((sizes > 1).sum()) == 1710
    assert int((sizes[sizes > 1] - 1).sum()) == 2021
    conflicts = df.assign(g=groups).groupby("g")["y"].nunique()
    assert int((conflicts > 1).sum()) == 237


def test_audit_report_fields(bank_additional):
    spec, df = bank_additional
    report = audit_dataset(df, spec)
    assert report["n_rows"] == 41188
    assert report["duplicate_rows_excl_duration_incl_y"] == 1784
    assert report["feature_groups_excl_duration_y"]["conflicting_label_groups"] == 237
    assert report["pdays_sentinel_share"] == pytest.approx(0.9632, abs=1e-4)
