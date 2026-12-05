"""Before/after benchmark over feature regimes: Protocol 1 (T2 out-of-time) and Protocol 2.

Protocol 2 uses the 5-fold group-deduplicated CV on the full dataset. Each fold trains every
expert on the other four folds and scores the held-out fold. Identical pre-call feature vectors
never cross a fold boundary. Metrics are reported as mean and standard deviation over folds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bank_sota.config import ARTIFACTS_DIR, get_dataset
from bank_sota.data.audit import feature_signature_groups
from bank_sota.data.loader import load_raw
from bank_sota.data.splitter import group_dedup_kfold
from bank_sota.evaluation.metrics import classification_metrics
from bank_sota.features.domain import add_domain_features, model_feature_columns
from bank_sota.models.glassbox import SplineLogRegExpert
from bank_sota.models.registry import build_expert

REGIMES = ("v1", "v2", "drift_robust")


def _variants(columns, expert_names: tuple[str, ...], seed: int):
    out = {name: (lambda n=name: build_expert(n, columns, seed)) for name in expert_names}
    if "spline_logreg" in expert_names and columns.regime == "v1":
        # Separates the effect of the v2 regularization (C=0.01) from the v2 features.
        out["spline_logreg_C0.01"] = lambda: SplineLogRegExpert(columns, seed=seed, c=0.01)
    return out


def run_protocol2(
    dataset: str,
    regime: str,
    expert_names: tuple[str, ...],
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    spec = get_dataset(dataset)
    raw = load_raw(spec)
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, "A", regime)
    X = df[list(cols.all)].reset_index(drop=True)
    y = raw["y"].to_numpy()
    groups = feature_signature_groups(raw, spec)

    rows: list[dict[str, Any]] = []
    for fold, (tr, te) in enumerate(group_dedup_kfold(groups, y, n_splits, seed)):
        for name, make in _variants(cols, expert_names, seed).items():
            model = make().fit(X.iloc[tr], y[tr])
            p = model.predict_proba(X.iloc[te])[:, 1]
            m = classification_metrics(y[te], p)
            rows.append(
                {
                    "regime": regime,
                    "expert": name,
                    "fold": fold,
                    "pr_auc": float(average_precision_score(y[te], p)),
                    "roc_auc": float(roc_auc_score(y[te], p)),
                    "brier": m["brier"],
                    "ece": m["ece"],
                }
            )
    return pd.DataFrame(rows)


def summarize_protocol2(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = ["pr_auc", "roc_auc", "brier", "ece"]
    g = frame.groupby(["regime", "expert"])[metrics]
    mean = g.mean().add_suffix("_mean")
    std = g.std(ddof=1).add_suffix("_sd")
    return pd.concat([mean, std], axis=1).reset_index()


def protocol1_rows(runs_dir: Path, regime: str, dataset: str = "bank_additional_full") -> list[dict]:
    path = runs_dir / f"{dataset}_A_{regime}_T2" / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "regime": regime,
            "variant": name,
            "pr_auc": v["pr_auc"],
            "roc_auc": v["roc_auc"],
            "brier": v["brier"],
            "ece": v["ece"],
            "logloss": v["logloss"],
            "spline_val_roc": m["expert_val"]["spline_logreg"]["roc_auc"],
        }
        for name, v in m["test"].items()
    ]


def t2_spline_c_ablation(dataset: str = "bank_additional_full") -> list[dict]:
    """Protocol 1 spline with v1 features at C=1 (baseline) and C=0.01 (v2 regularization)."""
    from bank_sota.data.splitter import temporal_stages

    spec = get_dataset(dataset)
    raw = load_raw(spec)
    df = add_domain_features(raw, spec)
    stage = temporal_stages(raw)["T2"]
    y = raw["y"].to_numpy()
    cols = model_feature_columns(spec, "A", "v1")
    X = df[list(cols.all)]
    rows = []
    for c in (1.0, 0.01):
        model = SplineLogRegExpert(cols, c=c).fit(X.iloc[stage.train], y[stage.train])
        pv = model.predict_proba(X.iloc[stage.val])[:, 1]
        pt = model.predict_proba(X.iloc[stage.test])[:, 1]
        m = classification_metrics(y[stage.test], pt)
        rows.append(
            {
                "regime": "v1",
                "variant": f"spline_logreg C={c}",
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "brier": m["brier"],
                "ece": m["ece"],
                "logloss": m["logloss"],
                "spline_val_roc": float(roc_auc_score(y[stage.val], pv)),
            }
        )
    return rows


def _md_table(rows: list[dict], columns: list[str], floatfmt: str = ".4f") -> str:
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = []
    for r in rows:
        cells = []
        for c in columns:
            v = r.get(c, "")
            cells.append(format(v, floatfmt) if isinstance(v, float) else str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *body])


def write_comparison(
    proto2_summary: pd.DataFrame,
    proto1: list[dict],
    out_dir: Path = ARTIFACTS_DIR / "benchmarks",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Before/after feature regimes", "", "## Protocol 1: T2 out-of-time 2010 (test)", ""]
    cols1 = ["regime", "variant", "pr_auc", "roc_auc", "brier", "ece", "logloss", "spline_val_roc"]
    lines.append(_md_table(proto1, cols1))
    lines += ["", "## Protocol 2: 5-fold group-deduplicated CV (mean ± sd over folds)", ""]
    rows2 = []
    for _, r in proto2_summary.iterrows():
        row = {"regime": r["regime"], "expert": r["expert"]}
        for m in ("pr_auc", "roc_auc", "brier", "ece"):
            row[m] = f"{r[m + '_mean']:.4f} ± {r[m + '_sd']:.4f}"
        rows2.append(row)
    lines.append(_md_table(rows2, ["regime", "expert", "pr_auc", "roc_auc", "brier", "ece"]))
    path = out_dir / "comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_benchmark(
    dataset: str = "bank_additional_full",
    expert_names: tuple[str, ...] = ("lightgbm", "xgboost", "spline_logreg"),
    runs_dir: Path = ARTIFACTS_DIR / "runs",
    seed: int = 42,
) -> Path:
    frames = [run_protocol2(dataset, r, expert_names, seed=seed) for r in REGIMES]
    frame = pd.concat(frames, ignore_index=True)
    out = ARTIFACTS_DIR / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "protocol2_folds.csv", index=False)
    summary = summarize_protocol2(frame)
    proto1 = [row for r in REGIMES for row in protocol1_rows(runs_dir, r, dataset)]
    proto1 += t2_spline_c_ablation(dataset)
    return write_comparison(summary, proto1, out)
