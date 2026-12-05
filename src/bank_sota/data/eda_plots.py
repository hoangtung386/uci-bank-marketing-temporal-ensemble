"""Four diagnostic figures for the EDA report (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bank_sota.config import DatasetSpec  # noqa: E402

DPI = 150


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def plot_skew(summary: dict[str, Any], train: pd.DataFrame, spec: DatasetSpec, out: Path) -> None:
    cols = [c for c, r in summary["numeric"].items() if abs(r["skew"]) > 1.0 and c != "pdays_valid"]
    cols = cols[:4] or list(summary["numeric"])[:2]
    fig, axes = plt.subplots(len(cols), 2, figsize=(10, 3 * len(cols)))
    axes = np.atleast_2d(axes)
    for i, c in enumerate(cols):
        x = train[c].astype(float).to_numpy() if c in train else train["pdays"].to_numpy()
        x = x[~np.isnan(x)]
        t = _signed_log1p(x) if (x < 0).any() else np.log1p(x)
        axes[i, 0].hist(x, bins=60, color="steelblue")
        axes[i, 0].set_title(f"{c} raw (skew {summary['numeric'][c]['skew']:.2f})")
        axes[i, 1].hist(t, bins=60, color="darkorange")
        axes[i, 1].set_title(f"{c} signed/log1p transform")
    fig.tight_layout()
    fig.savefig(out / "01_numeric_distributions_skew.png", dpi=DPI)
    plt.close(fig)


def plot_profiles(summary: dict[str, Any], out: Path) -> None:
    prof = summary["nonlinearity"]
    names = list(prof)[:6]
    if not names:
        return
    ncols = 3
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows))
    for ax in np.ravel(axes):
        ax.set_visible(False)
    for ax, name in zip(np.ravel(axes), names, strict=False):
        ax.set_visible(True)
        bins = prof[name]["bins"]
        ax.bar(range(len(bins)), [b["rate"] for b in bins], color="teal")
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels([b["bin"] for b in bins], rotation=60, ha="right", fontsize=7)
        ax.axhline(summary["positive_rate_train"], color="grey", ls="--", lw=1)
        ax.set_title(f"{name}: {prof[name]['shape']}")
        ax.set_ylabel("P(y=1)")
    fig.tight_layout()
    fig.savefig(out / "02_nonlinear_conversion_profiles.png", dpi=DPI)
    plt.close(fig)


def plot_macro(summary: dict[str, Any], raw: pd.DataFrame, spec: DatasetSpec, out: Path) -> None:
    spear = pd.DataFrame(summary["collinearity"]["spearman"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    im = ax1.imshow(spear.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax1.set_xticks(range(len(spear)))
    ax1.set_xticklabels(spear.columns, rotation=90, fontsize=7)
    ax1.set_yticks(range(len(spear)))
    ax1.set_yticklabels(spear.index, fontsize=7)
    ax1.set_title("Spearman correlation (train rows)")
    fig.colorbar(im, ax=ax1, fraction=0.046)

    by_t = raw.groupby("time_id").agg(rate=("y", "mean"), year=("year", "first"), month=("month_num", "first"))
    ax2.plot(by_t.index, by_t["rate"], marker="o", color="crimson", label="P(y=1)")
    ax2.set_xlabel("time_id (calendar month order)")
    ax2.set_ylabel("P(y=1)", color="crimson")
    ax2.set_title("Positive rate by month")
    for yr in sorted(by_t["year"].unique())[1:]:
        ax2.axvline(by_t.index[by_t["year"] == yr][0], color="grey", ls=":")
    if spec.macro_cols:
        ax3 = ax2.twinx()
        macro = spec.macro_cols[0]
        mm = raw.groupby("time_id")[macro].mean()
        ax3.plot(mm.index, mm.to_numpy(), color="navy", alpha=0.6, label=macro)
        ax3.set_ylabel(macro, color="navy")
    fig.tight_layout()
    fig.savefig(out / "03_macro_correlation_and_year_trajectories.png", dpi=DPI)
    plt.close(fig)


def plot_drift(summary: dict[str, Any], out: Path) -> None:
    pair = summary["drift"]["pairs"]["<=2009_vs_2010"]
    ks = pd.Series({c: v["ks"] for c, v in pair["numeric"].items()}).sort_values()
    tvd = pd.Series({c: v["tvd"] for c, v in pair["categorical"].items()}).sort_values()
    adv_key = "adversarial_top_features_full"
    adv = pd.Series(pair[adv_key]).sort_values()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].barh(ks.index, ks.to_numpy(), color="steelblue")
    axes[0].set_title("KS: <=2009 vs 2010 (numeric)")
    axes[1].barh(tvd.index, tvd.to_numpy(), color="darkorange")
    axes[1].set_title("TVD: <=2009 vs 2010 (categorical)")
    axes[2].barh(adv.index, adv.to_numpy(), color="seagreen")
    axes[2].set_title(f"Adversarial AUC {pair['adversarial_auc_full']:.3f}: top gain")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "04_temporal_drift_ks_tvd_adversarial.png", dpi=DPI)
    plt.close(fig)


def write_diagnostic_plots(
    summary: dict[str, Any], train: pd.DataFrame, raw: pd.DataFrame, spec: DatasetSpec, out: Path
) -> None:
    plot_skew(summary, train, spec, out)
    plot_profiles(summary, out)
    plot_macro(summary, raw, spec, out)
    plot_drift(summary, out)
