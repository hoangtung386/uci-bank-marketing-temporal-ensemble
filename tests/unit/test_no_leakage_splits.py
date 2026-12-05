"""Leakage guards for the split and feature layers (pytest -m leakage)."""

import numpy as np
import pandas as pd
import pytest

from bank_sota.config import get_dataset
from bank_sota.data.audit import feature_signature_groups
from bank_sota.data.loader import load_raw
from bank_sota.data.splitter import group_dedup_kfold, temporal_stages
from bank_sota.features.domain import add_domain_features, model_feature_columns

pytestmark = pytest.mark.leakage


@pytest.mark.parametrize("stage_name", ["T1", "T2"])
def test_temporal_stage_indices_are_disjoint(bank_additional, stage_name):
    _, df = bank_additional
    stage = temporal_stages(df)[stage_name]
    sets = [stage.train, stage.test] + ([stage.val] if stage.val is not None else [])
    combined = np.concatenate(sets)
    assert len(np.unique(combined)) == len(combined)


def test_group_kfold_has_no_duplicate_feature_vectors_across_folds(bank_additional):
    spec, df = bank_additional
    groups = feature_signature_groups(df, spec)
    y = df["y"].to_numpy()
    for tr, te in group_dedup_kfold(groups, y, n_splits=5, seed=42):
        assert set(groups[tr]).isdisjoint(set(groups[te]))


def test_model_inputs_exclude_target_and_duration_in_setting_a(bank_additional):
    spec, _ = bank_additional
    cols = model_feature_columns(spec, "A")
    assert "y" not in cols.all
    assert "duration" not in cols.all
    assert "pdays" not in cols.all  # replaced by pdays_valid + was_previously_contacted


def test_domain_features_do_not_depend_on_labels(bank_additional):
    spec, df = bank_additional
    base = add_domain_features(df, spec)
    flipped = df.copy()
    flipped["y"] = 1 - flipped["y"]
    flipped_feats = add_domain_features(flipped, spec)
    cols = list(model_feature_columns(spec, "A").all)
    pd.testing.assert_frame_equal(base[cols], flipped_feats[cols])


def test_bank_full_file_loads_with_its_own_contract():
    spec = get_dataset("bank_full")
    df = load_raw(spec)
    assert len(df) == 45211
    assert df["time_id"].nunique() == 30
