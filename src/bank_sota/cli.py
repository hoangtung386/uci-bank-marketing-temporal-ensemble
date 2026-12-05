"""Typer CLI: ``bank-sota audit`` and ``bank-sota run``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from bank_sota.config import ARTIFACTS_DIR, get_dataset
from bank_sota.data.audit import audit_dataset
from bank_sota.data.eda import run_eda
from bank_sota.data.loader import load_raw
from bank_sota.evaluation.benchmark import run_benchmark
from bank_sota.features.domain import SETTINGS
from bank_sota.models.registry import EXPERT_NAMES, SOTA_EXPERT_NAMES
from bank_sota.pipeline import RunConfig, run_temporal_t2

app = typer.Typer(help="UCI Bank Marketing calibrated heterogeneous ensemble study.")


@app.command()
def audit(
    dataset: str = typer.Option("bank_additional_full", help="Dataset key in config.DATASETS."),
    out: Path = typer.Option(ARTIFACTS_DIR / "audit", help="Output directory."),
) -> None:
    """Write the dataset audit JSON (class balance, drift, duplicates, leakage)."""
    spec = get_dataset(dataset)
    report = audit_dataset(load_raw(spec), spec)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dataset}_audit.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(f"wrote {path}")


@app.command()
def eda(
    dataset: str = typer.Option("bank_additional_full", help="Dataset key in config.DATASETS."),
    out: Path = typer.Option(ARTIFACTS_DIR / "eda"),
    seed: int = typer.Option(42),
) -> None:
    """Run the 6-step EDA (Setting A) and write summary, recommendations and 4 figures."""
    summary = run_eda(dataset, out_root=out, seed=seed)
    typer.echo(f"wrote EDA for {dataset} to {out / dataset} (n_train={summary['n_train']})")


@app.command()
def benchmark(
    dataset: str = typer.Option("bank_additional_full"),
    runs: Path = typer.Option(ARTIFACTS_DIR / "runs", help="Directory with the T2 run folders."),
    experts: str = typer.Option(
        ",".join(EXPERT_NAMES),
        help="Comma-separated expert names, or 'sota' for GBDT + Spline + Deep.",
    ),
    seed: int = typer.Option(42),
) -> None:
    """Build the before/after table: Protocol 1 (T2) and Protocol 2 (group CV) per regime."""
    expert_tuple = (
        SOTA_EXPERT_NAMES
        if experts.strip().lower() == "sota"
        else tuple(e.strip() for e in experts.split(",") if e.strip())
    )
    path = run_benchmark(dataset=dataset, expert_names=expert_tuple, runs_dir=runs, seed=seed)
    typer.echo(f"wrote {path}")


@app.command()
def run(
    dataset: str = typer.Option("bank_additional_full"),
    setting: str = typer.Option("A", help="A = pre-call (no duration), B = with duration."),
    regime: str = typer.Option("v1", help="Feature regime: v1, v2 or drift_robust."),
    seed: int = typer.Option(42),
    n_splits: int = typer.Option(5, help="Group-deduplicated folds for OOF generation."),
    experts: str = typer.Option(
        ",".join(EXPERT_NAMES),
        help="Comma-separated expert names, or 'sota' for GBDT + Spline + TabM + RealMLP + FT-Transformer.",
    ),
    n_boot: int = typer.Option(10000, help="Paired bootstrap resamples."),
    out: Path = typer.Option(ARTIFACTS_DIR / "runs"),
) -> None:
    """Run Protocol 1 stage T2: experts, ensemble, calibration, drift adaptation, metrics."""
    if setting not in SETTINGS:
        raise typer.BadParameter(f"setting must be one of {SETTINGS}")
    expert_tuple = (
        SOTA_EXPERT_NAMES
        if experts.strip().lower() == "sota"
        else tuple(e.strip() for e in experts.split(",") if e.strip())
    )
    cfg = RunConfig(
        dataset=dataset,
        setting=setting,
        regime=regime,
        seed=seed,
        n_splits=n_splits,
        experts=expert_tuple,
        n_boot=n_boot,
    )
    result = run_temporal_t2(cfg, out_dir=out)
    summary = {
        "best_single": result.best_single,
        "eta": result.eta,
        "temperature": result.temperature,
        "pi_train": result.pi_train,
        "pi_hat_test": result.pi_hat_test,
        "em_info": result.em_info,
        "test_pr_auc": {k: round(v["pr_auc"], 4) for k, v in result.test.items()},
    }
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
