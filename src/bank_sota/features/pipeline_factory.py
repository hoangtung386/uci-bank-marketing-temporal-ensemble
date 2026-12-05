"""Fold-safe sklearn pipelines for the linear / glassbox branch.

Every learned step (median imputer, winsorizer bounds, quantile maps, scaler, PCA, spline
knots, one-hot vocabulary, target encodings) is fit by ``Pipeline.fit`` on the training rows
it receives. Validation and test rows only pass through ``transform``.

``v1`` keeps the original pipeline unchanged as the baseline. ``v2`` and ``drift_robust``
apply the EDA decisions: winsorize and quantile-normalize continuous inputs before splines,
keep binary flags out of the spline, compress the macro block into one PCA component, and use
one-hot with ``min_frequency`` plus a smoothed target encoding for categoricals.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from bank_sota.features.domain import FLAG_COLUMNS, FeatureColumns
from bank_sota.features.transformers import MacroPCA, Winsorizer

ONEHOT_MIN_FREQUENCY = 30


def spline_logreg_pipeline(columns: FeatureColumns, c: float = 1.0) -> Pipeline:
    if columns.regime == "v1":
        return _legacy_spline_logreg(columns, c)
    return _eda_spline_logreg(columns, c)


def _legacy_spline_logreg(columns: FeatureColumns, c: float) -> Pipeline:
    """Baseline v1: median impute, standardize, uniform B-splines (linear extrapolation), one-hot.

    The uniform knots and linear extrapolation keep the model smooth when macro indicators
    move outside the training range, as they do in 2010.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "spline",
                SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="linear"),
            ),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", numeric, list(columns.numeric)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(columns.categorical),
            ),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(C=c, max_iter=5000)),
        ]
    )


def _eda_spline_logreg(columns: FeatureColumns, c: float) -> Pipeline:
    """v2 and drift_robust linear branch.

    - Smooth continuous inputs (and non-collinear macro like cons.price.idx in v2): median
      impute, winsorize at training 0.5/99.5%, standardize, then uniform B-splines with
      linear extrapolation.
    - Cyclic or sparse/bounded numeric inputs (sin/cos, inv_pdays, log1p_previous, ratios):
      median impute, winsorize, standardize (without quantile cliffs or spline blowup).
    - Binary flags pass through unchanged.
    - Collinear macro block (``pc_source``): compressed via MacroPCA(n_components=2) before
      splines, keeping both primary regime level and secondary macro contrast.
    - Categoricals: one-hot with rare levels merged (min_frequency) plus a smoothed target
      encoding fit with internal cross-fitting on the training rows.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import TargetEncoder

    pc_src = set(columns.pc_source)
    flags = [c_ for c_ in columns.numeric if c_ in FLAG_COLUMNS]
    sparse_or_cyclic = {
        "inv_pdays",
        "log1p_previous",
        "month_sin",
        "month_cos",
        "dow_sin",
        "dow_cos",
        "campaign_fatigue",
        "total_contacts",
        "campaign_to_prev_ratio",
        "prev_success_intensity",
    }
    continuous = [
        c_
        for c_ in columns.numeric
        if c_ not in FLAG_COLUMNS and c_ not in pc_src and c_ not in sparse_or_cyclic
    ]
    linear_num = [
        c_
        for c_ in columns.numeric
        if c_ in sparse_or_cyclic and c_ not in FLAG_COLUMNS and c_ not in pc_src
    ]

    spline = SplineTransformer(n_knots=5, degree=3, knots="uniform", extrapolation="linear")
    continuous_branch = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("winsor", Winsorizer(0.005, 0.995)),
            ("scale", StandardScaler()),
            ("spline", spline),
        ]
    )
    branches: list[tuple] = [("continuous", continuous_branch, continuous)]
    if linear_num:
        branches.append(
            (
                "linear_num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("winsor", Winsorizer(0.005, 0.995)),
                        ("scale", StandardScaler()),
                    ]
                ),
                linear_num,
            )
        )
    if columns.pc_source:
        n_comp = min(2, len(columns.pc_source))
        branches.append(
            (
                "macro",
                Pipeline(
                    [
                        ("pc", MacroPCA(n_components=n_comp)),
                        ("scale", StandardScaler()),
                        (
                            "spline",
                            SplineTransformer(
                                n_knots=5, degree=3, knots="uniform", extrapolation="linear"
                            ),
                        ),
                    ]
                ),
                list(columns.pc_source),
            )
        )
    if flags:
        branches.append(("flags", "passthrough", flags))
    cats = list(columns.categorical)
    branches.append(
        (
            "ohe",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=ONEHOT_MIN_FREQUENCY,
                sparse_output=False,
            ),
            cats,
        )
    )
    branches.append(
        (
            "target_enc",
            TargetEncoder(
                target_type="binary",
                smooth="auto",
                cv=StratifiedKFold(5, shuffle=True, random_state=0),
            ),
            cats,
        )
    )
    return Pipeline(
        [
            ("pre", ColumnTransformer(branches)),
            ("clf", LogisticRegression(C=c, max_iter=5000)),
        ]
    )
