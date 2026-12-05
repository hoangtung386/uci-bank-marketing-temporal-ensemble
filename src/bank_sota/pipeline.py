"""End-to-end run of Protocol 1, stage T2 (out-of-time 2010).

Level 1: each expert gives group-deduplicated OOF probabilities on the fit set and full-fit
probabilities on the OOT validation set and the 2010 test set.
Level 2: Caruana GES and a non-negative logit stacker are fit on the OOF probabilities.
Calibration: the blend weight eta and the temperature T are chosen on the validation set.
Drift: EM prior-shift runs once on the unlabeled test batch. The test labels are used only
for the final metrics.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

from bank_sota.config import ARTIFACTS_DIR, PROJECT_ROOT, get_dataset
from bank_sota.data.audit import feature_signature_groups
from bank_sota.data.loader import load_raw
from bank_sota.data.splitter import temporal_stages
from bank_sota.ensemble.calibration import em_prior_shift_detailed, fit_platt, fit_temperature
from bank_sota.ensemble.ges import caruana_ges
from bank_sota.ensemble.meta_features import build_regime_context, cross_paradigm_std, logit
from bank_sota.ensemble.stacker import ContextGatedMoEStacker, NonNegLogitStacker
from bank_sota.evaluation.business_roi import expected_profit_curve, top_k_lift
from bank_sota.evaluation.metrics import classification_metrics
from bank_sota.evaluation.stat_tests import delong_test, paired_bootstrap
from bank_sota.features.domain import add_domain_features, model_feature_columns
from bank_sota.models.registry import EXPERT_NAMES
from bank_sota.oof import ExpertRun, run_expert
from bank_sota.reporting.latex_tables import booktabs_table

ETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "bank_additional_full"
    setting: str = "A"
    regime: str = "v1"
    seed: int = 42
    n_splits: int = 5
    experts: tuple[str, ...] = EXPERT_NAMES
    ges_iter: int = 30
    ges_lambda: float = 0.5
    stacker_l2: float = 1e-3
    n_boot: int = 10000
    # Business values are assumptions, not from the docs: profit per success and cost per call.
    revenue: float = 5.0
    cost: float = 1.0


@dataclass
class RunResult:
    config: dict[str, Any]
    pi_train: float
    pi_hat_test: float
    em_info: dict[str, Any]
    best_single: str
    eta: float
    temperature: float
    ges_weights: dict[str, float]
    stacker_weights: dict[str, float]
    stacker_bias: float
    expert_val: dict[str, dict[str, float]] = field(default_factory=dict)
    test: dict[str, dict[str, float]] = field(default_factory=dict)
    tests_vs_best_single: dict[str, dict[str, Any]] = field(default_factory=dict)
    mean_cross_paradigm_std_test: float = 0.0


def _oof_probs(run: ExpertRun, rows_expected: np.ndarray) -> np.ndarray:
    oof = run.oof[run.oof["split_role"] == "oof"]
    if not np.array_equal(oof["row_id"].to_numpy(), rows_expected):
        raise ValueError(f"{run.name}: OOF rows do not align with the fit set")
    return oof["prob_raw"].to_numpy()


def _business_summary(y: np.ndarray, p: np.ndarray, cfg: RunConfig) -> dict[str, float]:
    profit, best_k = expected_profit_curve(y, p, cfg.revenue, cfg.cost)
    return {
        "lift_top10": top_k_lift(y, p, 0.10)["lift"],
        "lift_top20": top_k_lift(y, p, 0.20)["lift"],
        "max_net_profit": float(profit[best_k - 1]),
        "best_k_calls_frac": best_k / len(y),
    }


def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_temporal_t2(
    cfg: RunConfig,
    root: Path = PROJECT_ROOT,
    out_dir: Path = ARTIFACTS_DIR / "runs",
) -> RunResult:
    spec = get_dataset(cfg.dataset)
    raw = load_raw(spec, root)
    df = add_domain_features(raw, spec)
    cols = model_feature_columns(spec, cfg.setting, cfg.regime)
    groups = feature_signature_groups(raw, spec)
    st = temporal_stages(raw)["T2"]

    y = raw["y"].to_numpy()
    rows = raw["row_id"].to_numpy()
    X = df[list(cols.all)]
    fit, val, test = st.train, st.val, st.test
    y_fit, y_val, y_test = y[fit], y[val], y[test]
    pi_train = float(y_fit.mean())

    runs: dict[str, ExpertRun] = {}
    for name in cfg.experts:
        run = run_expert(
            name,
            cols,
            cfg.seed,
            X.iloc[fit],
            y_fit,
            rows[fit],
            groups[fit],
            X.iloc[val],
            y_val,
            X.iloc[test],
            n_splits=cfg.n_splits,
        )
        run.write_parquet(out_dir / f"{cfg.dataset}_{cfg.setting}_{cfg.regime}_T2")
        runs[name] = run

    names = list(cfg.experts)
    P_oof = np.column_stack([_oof_probs(runs[n], rows[fit]) for n in names])
    P_val = np.column_stack([runs[n].val_prob for n in names])
    P_test = np.column_stack([runs[n].test_prob for n in names])

    # Level 2 is fit on OOF only. Validation and test are never used for fitting here.
    Z_oof = logit(P_oof)
    Z_val = logit(P_val)
    Z_test = logit(P_test)
    weights = caruana_ges(P_oof, y_fit, n_iter=cfg.ges_iter, lam=cfg.ges_lambda)
    stacker = NonNegLogitStacker(l2=cfg.stacker_l2).fit(Z_oof, y_fit)
    C_oof = build_regime_context(X.iloc[fit], Z_oof)
    C_val = build_regime_context(X.iloc[val], Z_val)
    C_test = build_regime_context(X.iloc[test], Z_test)
    moe_stacker = ContextGatedMoEStacker().fit(Z_oof, C_oof, y_fit)

    z_stack_val = stacker.predict_logit(Z_val)
    z_stack_test = stacker.predict_logit(Z_test)
    z_moe_val = moe_stacker.predict_logit(Z_val, C_val)
    z_moe_test = moe_stacker.predict_logit(Z_test, C_test)
    z_ges_val = logit(P_val @ weights)
    z_ges_test = logit(P_test @ weights)

    # eta, T, and Platt (scale, bias) are chosen on the OOT validation months only.
    eta = min(
        ETA_GRID,
        key=lambda e: classification_metrics(y_val, expit(e * z_stack_val + (1 - e) * z_ges_val))[
            "logloss"
        ],
    )
    z_blend_val = eta * z_stack_val + (1 - eta) * z_ges_val
    z_blend_test = eta * z_stack_test + (1 - eta) * z_ges_test
    temperature = fit_temperature(z_blend_val, y_val)
    p_cal_test = expit(z_blend_test / temperature)
    platt_a, platt_b = fit_platt(z_blend_val, y_val)
    p_platt_test = expit(platt_a * z_blend_test + platt_b)
    moe_a, moe_b = fit_platt(z_moe_val, y_val)
    p_moe_platt_test = expit(moe_a * z_moe_test + moe_b)
    em = em_prior_shift_detailed(p_cal_test, pi_train)
    p_em_test, pi_hat = em.posterior, em.pi

    # The best single expert is chosen on validation PR-AUC, never on test.
    best_single = max(names, key=lambda n: average_precision_score(y_val, runs[n].val_prob))

    variants_test: dict[str, np.ndarray] = {n: P_test[:, i] for i, n in enumerate(names)}
    variants_test.update(
        {
            "ges": P_test @ weights,
            "stack": expit(z_stack_test),
            "context_moe": expit(z_moe_test),
            "blend": expit(z_blend_test),
            "blend_tscaled": p_cal_test,
            "blend_platt": p_platt_test,
            "context_moe_platt": p_moe_platt_test,
            "blend_tscaled_em": p_em_test,
        }
    )

    result = RunResult(
        config=asdict(cfg),
        pi_train=pi_train,
        pi_hat_test=pi_hat,
        em_info={
            "n_iter": em.n_iter,
            "converged": em.converged,
            "hit_odds_bound": em.hit_odds_bound,
            "mean_calibrated_test": float(p_cal_test.mean()),
        },
        best_single=best_single,
        eta=float(eta),
        temperature=temperature,
        ges_weights={n: float(w) for n, w in zip(names, weights, strict=True)},
        stacker_weights={n: float(w) for n, w in zip(names, stacker.w, strict=True)},  # type: ignore[arg-type]
        stacker_bias=float(stacker.b),
        mean_cross_paradigm_std_test=float(cross_paradigm_std(logit(P_test)).mean()),
    )
    for n in names:
        result.expert_val[n] = classification_metrics(y_val, runs[n].val_prob)
    for variant, p in variants_test.items():
        result.test[variant] = {
            **classification_metrics(y_test, p),
            **_business_summary(y_test, p, cfg),
        }

    best_p = variants_test[best_single]
    for variant in ("blend_tscaled", "blend_platt", "context_moe_platt", "blend_tscaled_em"):
        p = variants_test[variant]
        result.tests_vs_best_single[variant] = {
            "delong": delong_test(y_test, p, best_p),
            "bootstrap_pr_auc": paired_bootstrap(
                y_test,
                p,
                best_p,
                lambda a, b: float(average_precision_score(a, b)),
                n_boot=cfg.n_boot,
                seed=cfg.seed,
            ),
        }
    _write_outputs(result, out_dir / f"{cfg.dataset}_{cfg.setting}_{cfg.regime}_T2")
    return result


def _write_outputs(result: RunResult, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = _to_builtin(asdict(result))
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [{"name": name, **metrics} for name, metrics in result.test.items()]
    table = booktabs_table(
        rows,
        columns=[
            ("pr_auc", "PR-AUC", True),
            ("roc_auc", "ROC-AUC", True),
            ("brier", "Brier", False),
            ("ece", "ECE", False),
            ("lift_top10", "Lift@10\\%", True),
        ],
        caption="Out-of-time 2010 test results (Protocol 1, stage T2, Setting A).",
        label="tab:t2_test",
    )
    (out / "test_table.tex").write_text(table, encoding="utf-8")
