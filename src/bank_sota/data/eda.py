"""Systematic EDA (playbook Sections 2-3): univariate, categorical, non-linear, collinearity,
temporal drift and label-noise audits on pre-call inputs (Setting A, no ``duration``).

Label-based statistics (Cramer's V, IV, MI, profiles, interactions, noise floor) are computed
on the Protocol 1 T2 fit rows only, so the 2010 out-of-time rows and the validation months
never influence feature choices. Drift statistics use inputs only, so they may compare the
2010 batch with earlier years without reading its labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bank_sota.config import ARTIFACTS_DIR, DatasetSpec, get_dataset
from bank_sota.data.audit import feature_signature_groups, input_columns
from bank_sota.data.loader import load_raw
from bank_sota.data.splitter import temporal_stages

SKEW_THRESHOLD = 1.0
SENTINEL_SHARE_THRESHOLD = 0.5
RARE_SHARE = 0.01
RARE_COUNT_NOISE = 30
RARE_COUNT_SIGNAL = 100
PSI_BINS = 10
ADV_MAX_PER_SIDE = 15000
INTERACTION_MIN_GAIN = 0.001

PROFILE_BINS: dict[str, list[float]] = {
    "age": [0, 25, 35, 45, 55, 65, 120],
    "campaign": [0, 1, 2, 3, 5, 10, np.inf],
    "balance": [-np.inf, -0.5, 0.5, 500, 2000, 10000, np.inf],
}
PROFILE_QUANTILE_VARS = ("euribor3m", "pdays_valid")
DRIFT_PAIRS = (("2008", "2009"), ("2008", "2010"), ("2009", "2010"), ("<=2009", "2010"))


def _numeric_frame(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Numeric inputs with ``pdays`` replaced by its valid part (NaN where sentinel)."""
    out = pd.DataFrame(index=df.index)
    for c in spec.numeric_cols:
        if c == "duration":
            continue
        if c == "pdays":
            out["pdays_valid"] = df[c].astype(float).where(df[c] != spec.pdays_sentinel)
        else:
            out[c] = df[c].astype(float)
    return out


def _tabular_inputs(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Pre-call raw inputs (categoricals as strings) with pdays_valid added."""
    out = df[input_columns(spec)].copy()
    out["pdays_valid"] = df["pdays"].astype(float).where(df["pdays"] != spec.pdays_sentinel)
    return out.drop(columns=["pdays"], errors="ignore")


def _select_years(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if label == "<=2009":
        return df[df["year"] <= 2009]
    return df[df["year"] == int(label)]


# ---------- Step 1: univariate numeric audit ----------


def numeric_audit(num: pd.DataFrame, sentinel_share: dict[str, float]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for c in num.columns:
        x = num[c].dropna().to_numpy()
        if len(x) == 0:
            continue
        q = np.percentile(x, [0, 1, 25, 50, 75, 95, 99, 100])
        iqr = q[4] - q[2]
        lo, hi = q[2] - 1.5 * iqr, q[4] + 1.5 * iqr
        skew = float(stats.skew(x))
        flags: list[str] = []
        if abs(skew) > SKEW_THRESHOLD:
            flags.append(
                "NEEDS_SIGNED_LOG_OR_YEOJOHNSON" if (x < 0).any() else "NEEDS_LOG1P_OR_QUANTILE"
            )
        if sentinel_share.get(c, 0.0) > SENTINEL_SHARE_THRESHOLD:
            flags.append("CATEGORIZE_OR_QUANTILE_SEPARATE_INDICATOR")
        report[c] = {
            "n": int(len(x)),
            "min": q[0],
            "p01": q[1],
            "p25": q[2],
            "p50": q[3],
            "p75": q[4],
            "p95": q[5],
            "p99": q[6],
            "max": q[7],
            "mean": float(x.mean()),
            "std": float(x.std(ddof=1)),
            "skew": skew,
            "excess_kurtosis": float(stats.kurtosis(x)),
            "pct_zero": float((x == 0).mean()),
            "pct_negative": float((x < 0).mean()),
            "pct_iqr_outlier": float(((x < lo) | (x > hi)).mean()),
            "sentinel_share": sentinel_share.get(c, 0.0),
            "flags": flags,
        }
    return report


# ---------- Step 2: categorical audit ----------


def _cramers_v(s: pd.Series, y: np.ndarray) -> float:
    table = pd.crosstab(s.to_numpy(), y).to_numpy()
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def _smoothed_woe_iv(s: pd.Series, y: np.ndarray) -> tuple[float, dict[str, float]]:
    """Information value with 0.5 Laplace smoothing on both classes, one WoE per level."""
    levels = s.astype(str).to_numpy()
    k = len(np.unique(levels))
    n_pos, n_neg = y.sum(), (1 - y).sum()
    woe: dict[str, float] = {}
    iv = 0.0
    for lv in np.unique(levels):
        m = levels == lv
        pos = y[m].sum()
        neg = m.sum() - pos
        d_pos = (pos + 0.5) / (n_pos + 0.5 * k)
        d_neg = (neg + 0.5) / (n_neg + 0.5 * k)
        w = float(np.log(d_neg / d_pos))
        woe[str(lv)] = w
        iv += (d_neg - d_pos) * w
    return float(iv), woe


def categorical_audit(df: pd.DataFrame, spec: DatasetSpec, y: np.ndarray) -> dict[str, Any]:
    report: dict[str, Any] = {}
    n = len(df)
    for c in spec.categorical_cols:
        s = df[c].astype(str)
        counts = s.value_counts()
        share = counts / n
        rare = share[(share < RARE_SHARE)]
        rare_noise = [lv for lv in rare.index if counts[lv] < RARE_COUNT_NOISE]
        rare_signal = [lv for lv in rare.index if counts[lv] >= RARE_COUNT_SIGNAL]
        iv, woe = _smoothed_woe_iv(s, y)
        flags: list[str] = []
        if rare_noise:
            flags.append("NEEDS_SMOOTHED_TE_OR_RARE_BIN")
        if rare_signal:
            flags.append("KEEP_RARE_LEVEL_DO_NOT_MERGE")
        if "unknown" in counts.index:
            flags.append("KEEP_UNKNOWN_LEVEL_AND_FLAG")
        report[c] = {
            "cardinality": int(counts.size),
            "rare_levels_noise": {lv: int(counts[lv]) for lv in rare_noise},
            "rare_levels_signal": {lv: int(counts[lv]) for lv in rare_signal},
            "unknown_share": float(counts.get("unknown", 0) / n),
            "cramers_v": _cramers_v(s, y),
            "information_value": iv,
            "woe": woe,
            "flags": flags,
        }
    return report


# ---------- Step 3: non-linear profiles and 2-way interactions ----------


def _bin_series(name: str, num: pd.DataFrame, cat: pd.DataFrame) -> pd.Series | None:
    """Ordered categorical bins: edge order is kept so profiles can be read left to right."""
    if name in PROFILE_BINS and name in num:
        return pd.cut(num[name], bins=PROFILE_BINS[name], include_lowest=True)
    if name in PROFILE_QUANTILE_VARS and name in num:
        valid = num[name].notna()
        edges = pd.qcut(num.loc[valid, name], 10, duplicates="drop")
        labels = [str(c) for c in edges.cat.categories] + ["missing"]
        out = pd.Series(pd.Categorical(["missing"] * len(num), categories=labels), index=num.index)
        out[valid] = pd.Categorical(edges.astype(str), categories=labels)
        return out
    return None


def profile_nonlinearity(
    num: pd.DataFrame, cat: pd.DataFrame, y: np.ndarray
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name in list(PROFILE_BINS) + list(PROFILE_QUANTILE_VARS):
        b = _bin_series(name, num, cat)
        if b is None:
            continue
        frame = pd.DataFrame({"bin": b.astype(str).to_numpy(), "y": y})
        order = [str(c) for c in b.cat.categories]
        g = frame.groupby("bin")["y"].agg(["size", "mean"]).reindex(order).dropna()
        rates = g["mean"].to_numpy()
        shape = "monotone_or_flat"
        if len(rates) >= 3:
            argmin = int(np.argmin(rates))
            ends_higher = rates[0] > rates[argmin] and rates[-1] > rates[argmin]
            if 0 < argmin < len(rates) - 1 and ends_higher:
                shape = "U_SHAPE"
            elif stats.spearmanr(np.arange(len(rates)), rates)[0] < -0.8:
                shape = "MONOTONE_DECREASING"
            elif stats.spearmanr(np.arange(len(rates)), rates)[0] > 0.8:
                shape = "MONOTONE_INCREASING"
        report[name] = {
            "bins": [
                {"bin": str(k), "n": int(r["size"]), "rate": float(r["mean"])}
                for k, r in g.iterrows()
            ],
            "shape": shape,
        }
    return report


def _mi_discrete(a: np.ndarray, y: np.ndarray) -> float:
    return float(mutual_info_score(y, a))


def interaction_scan(
    num: pd.DataFrame, cat: pd.DataFrame, y: np.ndarray
) -> dict[str, Any]:
    """MI gain of a joint cell over the best single factor (plug-in MI, nats)."""
    factors: dict[str, pd.Series | None] = {
        "poutcome": cat["poutcome"].astype(str),
        "contact": cat["contact"].astype(str),
        "job": cat["job"].astype(str),
        "age_group": _bin_series("age", num, cat),
        "campaign_bin": _bin_series("campaign", num, cat),
        "previous_bin": pd.cut(
            num["previous"], [-0.5, 0.5, 1.5, 3.5, np.inf], labels=["0", "1", "2-3", ">3"]
        ).astype(str),
        "euribor_regime": _bin_series("euribor3m", num, cat),
    }
    pairs = [
        ("poutcome", "contact"),
        ("job", "age_group"),
        ("campaign_bin", "previous_bin"),
        ("euribor_regime", "poutcome"),
    ]
    out = []
    for a, b in pairs:
        if factors[a] is None or factors[b] is None:
            continue
        fa, fb = factors[a].to_numpy(), factors[b].to_numpy()  # type: ignore[union-attr]
        cell = np.char.add(np.char.add(fa.astype(str), "|"), fb.astype(str))
        best_single = max(_mi_discrete(fa, y), _mi_discrete(fb, y))
        joint = _mi_discrete(cell, y)
        gain = joint - best_single
        out.append(
            {
                "pair": [a, b],
                "mi_joint": joint,
                "mi_best_single": best_single,
                "mi_gain": gain,
                "flag": "ADD_INTERACTION" if gain > INTERACTION_MIN_GAIN else "NO_GAIN",
            }
        )
    return {"pairs": out}


# ---------- Step 4: correlation, VIF, mutual information ----------


def collinearity_report(num: pd.DataFrame, y: np.ndarray, cat: pd.DataFrame, seed: int) -> dict[str, Any]:
    filled = num.apply(lambda s: s.fillna(s.median()))
    corr_p = num.corr(method="pearson")
    corr_s = num.corr(method="spearman")
    vif: dict[str, float] = {}
    X = filled.to_numpy()
    for j, c in enumerate(filled.columns):
        others = np.delete(X, j, axis=1)
        A = np.column_stack([np.ones(len(others)), others])
        coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        resid = X[:, j] - A @ coef
        ss_tot = ((X[:, j] - X[:, j].mean()) ** 2).sum()
        r2 = 1 - (resid**2).sum() / ss_tot if ss_tot > 0 else 0.0
        vif[c] = float(1 / (1 - r2)) if r2 < 1 else float("inf")

    # Mutual information with y on numerics and ordinal-coded categoricals.
    mat = [filled.to_numpy()]
    discrete = [False] * filled.shape[1]
    for c in cat.columns:
        mat.append(pd.Categorical(cat[c].astype(str)).codes.reshape(-1, 1))
        discrete.append(True)
    M = np.hstack([m.reshape(len(filled), -1) for m in mat])
    names = list(filled.columns) + list(cat.columns)
    mi = mutual_info_classif(M, y, discrete_features=np.array(discrete), random_state=seed)
    return {
        "pearson": corr_p.round(4).to_dict(),
        "spearman": corr_s.round(4).to_dict(),
        "vif": vif,
        "mutual_info_with_y": dict(sorted(zip(names, map(float, mi), strict=True), key=lambda t: -t[1])),
    }


# ---------- Step 5: temporal covariate drift ----------


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, PSI_BINS + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, bins=edges)[0] / len(ref)
    b = np.histogram(cur, bins=edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((a - b) * np.log(a / b)))


def _adversarial_auc(
    A: pd.DataFrame, B: pd.DataFrame, cat_cols: list[str], seed: int
) -> tuple[float, dict[str, float]]:
    rng = np.random.default_rng(seed)
    a = A.iloc[rng.permutation(len(A))[:ADV_MAX_PER_SIDE]]
    b = B.iloc[rng.permutation(len(B))[:ADV_MAX_PER_SIDE]]
    X = pd.concat([a, b], ignore_index=True)
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(str))
    t = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
    params = dict(
        n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=seed
    )
    oof = np.zeros(len(t))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, t):
        m = lgb.LGBMClassifier(**params).fit(X.iloc[tr], t[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    auc = float(roc_auc_score(t, oof))
    full = lgb.LGBMClassifier(importance_type="gain", **params).fit(X, t)
    imp = dict(zip(X.columns, map(float, full.feature_importances_), strict=True))
    top = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:10])
    return auc, top


def _range_overlap(a: dict[str, float], ref: dict[str, float]) -> float:
    """Share of the 5-95% range of year ``a`` that lies inside the 5-95% range of ``ref``."""
    width = a["p95"] - a["p05"]
    if width <= 0:
        return 0.0
    inter = max(0.0, min(a["p95"], ref["p95"]) - max(a["p05"], ref["p05"]))
    return inter / width


def temporal_drift(df: pd.DataFrame, spec: DatasetSpec, seed: int) -> dict[str, Any]:
    """Drift between year groups, on inputs only (2010 labels are never read here)."""
    inputs = _tabular_inputs(df, spec)
    inputs["year"] = df["year"].to_numpy()
    num_cols = [c for c in inputs.columns if c not in spec.categorical_cols and c != "year"]
    cat_cols = list(spec.categorical_cols)

    def group(label: str) -> pd.DataFrame:
        return _select_years(inputs, label)

    report: dict[str, Any] = {"pairs": {}, "year_trajectories": {}}
    pre_2010 = group("<=2009")
    for c in num_cols:
        traj = {}
        for y in (2008, 2009, 2010):
            x = group(str(y))[c].dropna()
            traj[str(y)] = {
                "median": float(x.median()),
                "p25": float(x.quantile(0.25)),
                "p75": float(x.quantile(0.75)),
                "p05": float(x.quantile(0.05)),
                "p95": float(x.quantile(0.95)),
            }
        t08, t09 = traj["2008"], traj["2009"]
        t10 = traj["2010"]
        flags = []
        # The 2010 value range returns to the 2008 range while the 2009 range does not.
        if _range_overlap(t10, t08) > 0.5 and _range_overlap(t09, t08) < 0.1:
            flags.append("timestamp_proxy_suspect")
        pre_p05, pre_p95 = pre_2010[c].quantile(0.05), pre_2010[c].quantile(0.95)
        if t10["p95"] < pre_p05 or t10["p05"] > pre_p95:
            flags.append("zero_overlap_drift")
        report["year_trajectories"][c] = {"by_year": traj, "flags": flags}

    for lab_a, lab_b in DRIFT_PAIRS:
        A, B = group(lab_a), group(lab_b)
        pair: dict[str, Any] = {"numeric": {}, "categorical": {}}
        for c in num_cols:
            a, b = A[c].dropna(), B[c].dropna()
            pair["numeric"][c] = {
                "ks": float(stats.ks_2samp(a, b).statistic),
                "psi": _psi(a.to_numpy(), b.to_numpy()),
            }
        for c in cat_cols:
            pa = A[c].astype(str).value_counts(normalize=True)
            pb = B[c].astype(str).value_counts(normalize=True)
            idx = pa.index.union(pb.index)
            diff = pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)
            pair["categorical"][c] = {"tvd": 0.5 * float(np.abs(diff).sum())}

        feats = num_cols + cat_cols
        auc, top = _adversarial_auc(A[feats], B[feats], cat_cols, seed)
        pair["adversarial_auc_full"] = auc
        pair["adversarial_top_features_full"] = top
        if spec.macro_cols:
            keep = [c for c in feats if c not in spec.macro_cols]
            auc_nm, top_nm = _adversarial_auc(A[keep], B[keep], cat_cols, seed)
            pair["adversarial_auc_no_macro"] = auc_nm
            pair["adversarial_top_features_no_macro"] = top_nm
        report["pairs"][f"{lab_a}_vs_{lab_b}"] = pair
    return report


# ---------- Step 6: conflicting labels and empirical Bayes noise floor ----------


def noise_floor(train: pd.DataFrame, spec: DatasetSpec) -> dict[str, Any]:
    groups = feature_signature_groups(train, spec)
    y = train["y"].to_numpy()
    counts = pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"].agg(["size", "sum"])
    counts["neg"] = counts["size"] - counts["sum"]
    conflict = (counts["sum"] > 0) & (counts["neg"] > 0)
    ceiling = float(np.maximum(counts["sum"], counts["neg"]).sum() / counts["size"].sum())
    conflict_rows = counts.loc[conflict, "size"].sum()
    same_month = (
        train.assign(g=groups).loc[lambda d: d["g"].isin(counts.index[conflict]), ["g", "time_id"]]
        .groupby("g")["time_id"].nunique()
    )
    return {
        "n_groups": int(len(counts)),
        "n_conflicting_groups": int(conflict.sum()),
        "rows_in_conflicting_groups": int(conflict_rows),
        "share_conflicting_groups_within_one_month": float((same_month == 1).mean()) if len(same_month) else None,
        "empirical_bayes_accuracy_ceiling": ceiling,
    }


# ---------- Recommendations and outputs ----------


def build_recommendations(summary: dict[str, Any]) -> dict[str, Any]:
    recs: dict[str, Any] = {"numeric": {}, "categorical": {}, "interactions": [], "drift": {}}
    for c, rep in summary["numeric"].items():
        recs["numeric"][c] = rep["flags"]
    for c, rep in summary["categorical"].items():
        recs["categorical"][c] = rep["flags"]
    for pair in summary["interaction_scan"]["pairs"]:
        if pair["flag"] == "ADD_INTERACTION":
            recs["interactions"].append(pair["pair"])
    traj = summary["drift"]["year_trajectories"]
    recs["drift"] = {c: v["flags"] for c, v in traj.items() if v["flags"]}
    return recs


def run_eda(dataset: str, out_root: Path = ARTIFACTS_DIR / "eda", seed: int = 42) -> dict[str, Any]:
    spec = get_dataset(dataset)
    raw = load_raw(spec)
    st = temporal_stages(raw)["T2"]
    train = raw.iloc[st.train].reset_index(drop=True)
    y = train["y"].to_numpy()

    _tabular_inputs(train, spec)
    num = _numeric_frame(train, spec)
    cat = train[list(spec.categorical_cols)]
    sentinel_share = {"pdays_valid": float((train["pdays"] == spec.pdays_sentinel).mean())}

    summary: dict[str, Any] = {
        "dataset": dataset,
        "setting": "A",
        "fit_scope": "T2 train rows (years <= 2009 excluding last three 2009 months)",
        "n_train": int(len(train)),
        "positive_rate_train": float(y.mean()),
        "numeric": numeric_audit(num, sentinel_share),
        "categorical": categorical_audit(train, spec, y),
        "nonlinearity": profile_nonlinearity(num, cat, y),
        "interaction_scan": interaction_scan(num, cat, y),
        "collinearity": collinearity_report(num, y, cat, seed),
        "drift": temporal_drift(raw, spec, seed),
        "noise": noise_floor(train, spec),
    }
    recs = build_recommendations(summary)

    out = out_root / dataset
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out / "feature_recommendations.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")
    from bank_sota.data.eda_plots import write_diagnostic_plots

    write_diagnostic_plots(summary, train, raw, spec, out)
    return summary
