"""Protocol 1 ordering: max(train time) < min(val time) < min(test time)."""

import numpy as np
import pytest

from bank_sota.data.splitter import assert_temporal_order, expanding_window, temporal_stages
from bank_sota.types import SplitIndices


@pytest.mark.leakage
@pytest.mark.parametrize("stage_name", ["T1", "T2"])
def test_stage_respects_time_order(bank_additional, stage_name):
    _, df = bank_additional
    stage = temporal_stages(df)[stage_name]
    assert_temporal_order(stage, df["time_id"].to_numpy())


def test_t2_test_is_entirely_2010(bank_additional):
    _, df = bank_additional
    stage = temporal_stages(df)["T2"]
    assert set(df["year"].to_numpy()[stage.test]) == {2010}
    assert set(df["year"].to_numpy()[stage.train]) <= {2008, 2009}


def test_expanding_window_is_strictly_forward(bank_additional):
    _, df = bank_additional
    splits = list(expanding_window(df, min_train_clusters=1))
    assert len(splits) == 25  # clusters 1..25 each serve once as the test cluster
    time_id = df["time_id"].to_numpy()
    for split in splits:
        assert time_id[split.train].max() < time_id[split.test].min()


def test_order_check_rejects_overlap():
    time_id = np.array([0, 1, 2, 1])
    bad = SplitIndices(name="bad", train=np.array([0, 1]), val=None, test=np.array([2, 3]))
    with pytest.raises(ValueError, match="overlaps"):
        assert_temporal_order(bad, time_id)
