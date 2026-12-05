"""Fitted state of the linear branch must depend only on the training rows."""

import numpy as np
import pytest

from bank_sota.data.splitter import temporal_stages
from bank_sota.features.domain import add_domain_features, model_feature_columns
from bank_sota.features.pipeline_factory import spline_logreg_pipeline


@pytest.mark.leakage
def test_imputer_and_scaler_are_fit_on_train_rows_only(bank_additional):
    spec, raw = bank_additional
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, "A")
    stage = temporal_stages(raw)["T2"]
    X_train = df.iloc[stage.train][list(cols.all)]

    pipe = spline_logreg_pipeline(cols).fit(X_train, raw["y"].to_numpy()[stage.train])
    num = pipe.named_steps["pre"].named_transformers_["num"]

    col = "pdays_valid"
    j = list(cols.numeric).index(col)
    expected_median = np.nanmedian(X_train[col].to_numpy())
    assert num.named_steps["impute"].statistics_[j] == pytest.approx(expected_median)

    expected_mean = X_train[list(cols.numeric)].fillna(X_train[list(cols.numeric)].median())
    np.testing.assert_allclose(
        num.named_steps["scale"].mean_, expected_mean.to_numpy().mean(axis=0), rtol=1e-6
    )
