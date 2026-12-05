# UCI Bank Marketing: calibrated heterogeneous ensemble

Pre-call term-deposit propensity models on the UCI Bank Marketing data, evaluated under
temporal drift. The design documents are in `docs/`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -p .venv/bin/python -e ".[gbdt]" pytest ruff
```

## Commands

```bash
bank-sota audit                  # data audit JSON in artifacts/audit/
bank-sota run                    # Protocol 1, stage T2 (2010 out-of-time test), artifacts/runs/
make test                        # all tests
make leakage                     # leakage guards only
```

`bank-sota run` trains LightGBM, XGBoost and the spline logistic regression. It then fits
Caruana GES and a non-negative logit stacker on out-of-fold probabilities. Blend weight,
temperature and the final metrics are computed on the 2009 Oct-Dec validation months and on
the 2010 test set. The EM prior shift uses the unlabeled 2010 test batch.

## Layout

- `src/bank_sota/data`: loader (year rebuilt from month order), audit, splitters
- `src/bank_sota/features`: stateless domain features and fold-safe pipelines
- `src/bank_sota/models`: `BaseTabularExpert` contract and expert adapters
- `src/bank_sota/ensemble`: meta features, GES, stacker, temperature and EM prior shift
- `src/bank_sota/evaluation`: metrics, DeLong and bootstrap tests, profit curve
- `src/bank_sota/pipeline.py`: end-to-end T2 run
- `tests/`: leakage guards, split ordering, metric checks and a smoke run

Not implemented yet: TabM, RealMLP, FT-Transformer, TabPFN v2, TabICL, EBM, Optuna HPO,
Protocol 2 end-to-end runs, SHAP and paper figures.
