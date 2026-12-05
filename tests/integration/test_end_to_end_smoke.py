"""Smoke test of the full T2 pipeline on the real bank-additional file."""

import json
import math

import pytest

from bank_sota.models.registry import EXPERT_NAMES
from bank_sota.pipeline import RunConfig, run_temporal_t2


@pytest.mark.slow
def test_t2_pipeline_runs_and_writes_artifacts(tmp_path):
    cfg = RunConfig(n_splits=3, n_boot=50, experts=EXPERT_NAMES)
    result = run_temporal_t2(cfg, out_dir=tmp_path)

    assert set(EXPERT_NAMES) <= set(result.test)
    for variant in ("ges", "stack", "blend", "blend_tscaled", "blend_tscaled_em"):
        assert 0.0 < result.test[variant]["pr_auc"] <= 1.0
        assert math.isfinite(result.test[variant]["ece"])
    assert result.best_single in EXPERT_NAMES
    assert 0.0 < result.temperature < 20.0
    assert 0.0 < result.pi_hat_test < 1.0

    run_dir = tmp_path / "bank_additional_full_A_v1_T2"
    payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert payload["pi_train"] == pytest.approx(result.pi_train)
    assert (run_dir / "test_table.tex").read_text(encoding="utf-8").count("\\toprule") == 1
    assert len(list(run_dir.glob("*_seed42.parquet"))) == len(EXPERT_NAMES)
