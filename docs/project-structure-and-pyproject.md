# Thiết kế Thư mục Dự án & Cấu hình `pyproject.toml` (Research-Grade Reproducible ML)

> **Mục tiêu tài liệu:** Định nghĩa cấu trúc mã nguồn chuẩn công bố khoa học (*reproducible research repository*) cho bài toán **UCI Bank Marketing SOTA Ensemble Study** (Python `3.12`, quản lý môi trường bằng `uv`, đóng gói theo chuẩn **PEP 621 / PEP 735** và `src/` layout). Thiết kế này tách bạch hoàn toàn *data gốc bất biến*, *pipeline xử lý chống rò rỉ*, *thư viện mô hình đa hệ quy chiếu*, *thực nghiệm cấu hình hóa (Hydra)* và *xuất bảng/hình LaTeX tự động cho bài báo*.

---

## 1. Kiến trúc Cây Thư mục Toàn Dự án (`src/` Layout)

```text
uci-bank-marketing-ensemble-study/
├── pyproject.toml                       # Trung tâm cấu hình package, dependencies, toolchains (ruff, mypy, pytest)
├── uv.lock                              # Lockfile khóa phiên bản tuyệt đối để tái lập 100% môi trường paper
├── Makefile                             # Lối tắt CLI: make audit, make train-all, make eval, make paper-tables
├── .python-version                      # Ghim Python 3.12.3
├── .gitignore                           # Bỏ qua artifacts nặng, mlruns, checkpoints, dữ liệu trung gian
├── README.md                            # Hướng dẫn tái lập toàn bộ thí nghiệm cho reviewer (Artifact Evaluation)
│
├── dataset/                             # [IMMUTABLE - READ ONLY] Dữ liệu gốc từ UCI (không bao giờ ghi đè)
│   ├── bank/
│   │   ├── bank-full.csv                # 45,211 x 17 (Moro et al., 2011)
│   │   ├── bank.csv                     # 4,521 x 17 (10% sample)
│   │   └── bank-names.txt
│   └── bank-additional/bank-additional/
│       ├── bank-additional-full.csv     # 41,188 x 21 (Moro et al., 2014 - Benchmark chính)
│       ├── bank-additional.csv          # 4,119 x 21 (10% sample)
│       └── bank-additional-names.txt
│
├── docs/                                # Tài liệu thiết kế, lý thuyết & nháp bài báo
│   ├── sota-ensemble-research-proposal.md
│   ├── project-structure-and-pyproject.md
│   ├── system-architecture-design.md
│   └── ultra-sota-model-architecture.md
│
├── configs/                             # Cấu hình phân tầng (Hydra / OmegaConf) - 0 hardcode trong code
│   ├── config.yaml                      # Root config ghép data, split, features, model, ensemble, eval
│   ├── data/
│   │   ├── bank_additional_full.yaml    # Setting A (no duration) & Setting B (with duration)
│   │   └── bank_full.yaml               # Cross-version validation
│   ├── split/
│   │   ├── temporal_walk_forward.yaml   # Protocol 1: 2008 -> 2009 -> 2010 & Expanding Window (26 tháng)
│   │   └── group_dedup_kfold.yaml       # Protocol 2: StratifiedGroupKFold khử 1,710 nhóm trùng lặp
│   ├── features/
│   │   ├── domain_v1.yaml               # Sentinel split, co-missingness, campaign dynamics, cyclic time
│   │   └── no_macro_proxy_ablation.yaml # Ablation bỏ cons.price.idx & cons.conf.idx (26-month proxy)
│   ├── models/
│   │   ├── gbdt/
│   │   │   ├── catboost.yaml
│   │   │   ├── lightgbm.yaml
│   │   │   └── xgboost.yaml
│   │   ├── deep_tabular/
│   │   │   ├── tabm.yaml                # TabM (ICLR 2025) + PLE/Periodic embeddings
│   │   │   ├── realmlp.yaml             # RealMLP (NeurIPS 2024) + PBLD
│   │   │   └── ft_transformer.yaml      # Baseline DL đối chiếu
│   │   ├── foundation/
│   │   │   ├── tabpfn_v2.yaml           # Bagged/Retrieval-Context TabPFN v2 (Nature 2025)
│   │   │   └── tabicl.yaml              # TabICL / Large-context TFM
│   │   └── glassbox/
│   │       ├── ebm.yaml                 # Explainable Boosting Machine
│   │       └── spline_elasticnet.yaml   # Smooth linear-spline baseline
│   ├── ensemble/
│   │   ├── ct_hse.yaml                  # Kiến trúc Meta-Stacking đề xuất (Logit + Disagreement + Context Gate)
│   │   ├── multi_obj_ges.yaml           # Caruana Greedy Ensemble Selection (PR-AUC + Brier)
│   │   └── prior_shift_em.yaml          # Temperature Scaling + Saerens EM Prior Adjustment
│   └── hpo/
│       └── optuna_search_spaces.yaml    # Không gian tìm kiếm siêu tham số trên OOF
│
├── src/
│   └── bank_sota/                       # Core Python Package (được cài editable qua pyproject.toml)
│       ├── __init__.py
│       ├── cli.py                       # Typer CLI entrypoints: bank-sota audit|split|train|stack|eval|export
│       ├── types.py                     # Dataclasses / Protocols: FoldBundle, PredictionArtifact, ModelSpec
│       │
│       ├── data/                        # Tầng nạp, kiểm định & phân chia dữ liệu chống rò rỉ
│       │   ├── __init__.py
│       │   ├── loader.py                # Đọc CSV (;), ép schema Pandera/Pydantic, khôi phục (year, month)
│       │   ├── audit.py                 # Sinh báo cáo thống kê, kiểm tra duplicate groups & conflicting labels
│       │   └── splitter.py              # TemporalWalkForwardSplitter & StratifiedGroupDedupSplitter
│       │
│       ├── features/                    # Tầng biến đổi đặc trưng Fit-on-Train-Only (scikit-learn BaseEstimator)
│       │   ├── __init__.py
│       │   ├── domain_transformers.py   # Sentinel pdays, co-missing flags, campaign ratios, cyclic encoding
│       │   ├── macro_regime.py          # Macro PCA orthogonalization, regime deltas, proxy-ablation mask
│       │   ├── tabular_encoders.py      # Fold-safe TargetEncoder, QuantileTransformer, PLE/Periodic preprocessors
│       │   └── pipeline_factory.py      # Lắp ghép pipeline riêng biệt cho từng họ (GBDT vs DL vs TFM vs Linear)
│       │
│       ├── models/                      # Adapter thống nhất (BaseTabularExpert) cho mọi họ mô hình
│       │   ├── __init__.py
│       │   ├── base.py                  # Interface chuẩn: fit(), predict_proba(), get_oof(), save(), load()
│       │   ├── registry.py              # Factory đăng ký model theo tên config
│       │   ├── gbdt/
│       │   │   ├── catboost_expert.py
│       │   │   ├── lightgbm_expert.py
│       │   │   └── xgboost_expert.py
│       │   ├── deep_tabular/
│       │   │   ├── tabm_expert.py       # PyTorch wrapper + BatchEnsemble + PLE + Focal/BCE loss
│       │   │   ├── realmlp_expert.py    # PBLD + learnable scaling + cosine annealing
│       │   │   └── ft_transformer_expert.py
│       │   ├── foundation/
│       │   │   ├── tabpfn_expert.py     # Stratified Bagging / kNN-Retrieval Context cho >10k dòng
│       │   │   └── tabicl_expert.py
│       │   └── glassbox/
│       │       ├── ebm_expert.py
│       │       └── spline_logreg_expert.py
│       │
│       ├── ensemble/                    # Lõi đóng góp phương pháp luận cho bài báo
│       │   ├── __init__.py
│       │   ├── meta_features.py         # Logit transform, Cross-Paradigm Variance σ(x), Δ_tree_dl, Context Gate
│       │   ├── context_moe_stacker.py   # Constrained / Context-Gated Meta-Learner (Level-2)
│       │   ├── greedy_selection.py      # Multi-Objective Caruana GES (tối ưu -(1-λ)PR-AUC + λ*Brier)
│       │   ├── distillation.py          # Leakage-guarded OOF Teacher -> Student refinement (tùy chọn)
│       │   └── calibration_drift.py     # Temperature Scaling + Saerens-Latinne-Decaestecker EM Prior Shift
│       │
│       ├── evaluation/                  # Đo lường, kiểm định thống kê & diễn giải kinh tế
│       │   ├── __init__.py
│       │   ├── metrics.py               # PR-AUC, ROC-AUC, Brier, ECE, MCC, F1/F2, LogLoss
│       │   ├── business_roi.py          # Top-k% Decile Lift, Cumulative Gains, Expected Net Profit Curve
│       │   ├── stat_tests.py            # DeLong test (AUC), Paired Bootstrap & Wilcoxon signed-rank
│       │   └── explainability.py        # SHAP global/local, phân tích phân khúc & disagreement error analysis
│       │
│       ├── hpo/                         # Tối ưu siêu tham số có kiểm soát
│       │   ├── __init__.py
│       │   └── optuna_runner.py         # Multi-seed / nested OOF tuning tránh overfit validation
│       │
│       └── reporting/                   # Tự động xuất tài sản đưa thẳng vào LaTeX paper
│           ├── __init__.py
│           ├── latex_tables.py          # Sinh bảng Main Benchmark & Ablations dạng booktabs (.tex)
│           └── paper_figures.py         # Sinh biểu đồ PR Curve, Calibration Reliability, Profit Lift (300 DPI PDF/SVG)
│
├── scripts/                             # Script điều phối thực nghiệm theo batch
│   ├── run_audit.py
│   ├── run_benchmark_suite.py           # Chạy full Exp 1 -> Exp 5
│   └── export_paper_artifacts.py
│
├── tests/                               # Bộ test đảm bảo 0% Data Leakage & tính đúng toán học
│   ├── unit/
│   │   ├── test_no_leakage_splits.py    # Khẳng định 0 trùng lặp feature vector giữa train & val/test
│   │   ├── test_temporal_order.py       # Khẳng định max(train_time) < min(test_time) ở Protocol 1
│   │   ├── test_fit_on_train_only.py    # Khẳng định encoder/scaler không chạm tập validation
│   │   ├── test_saerens_em.py           # Kiểm chứng EM Prior Shift hội tụ đúng tỷ lệ mục tiêu
│   │   └── test_delong_and_ece.py
│   └── integration/
│       └── test_end_to_end_smoke.py     # Smoke test toàn pipeline trên mẫu nhỏ bank-additional.csv
│
└── artifacts/                           # [GIT-IGNORED] Kết quả chạy thực nghiệm được đánh phiên bản theo run_id
    ├── splits/                          # Chỉ số fold đã đóng băng (parquet/json) để mọi model chạy cùng split
    ├── oof_predictions/                 # Ma trận xác suất OOF chuẩn hóa của từng expert
    ├── checkpoints/                     # Trọng số PyTorch, model GBDT, Optuna studies (.db)
    ├── mlruns/                          # Log MLflow (params, metrics, artifacts)
    └── paper_outputs/                   # Bảng .tex và hình .pdf/.png sẵn sàng chèn vào Overleaf/LaTeX
```

---

## 2. Nguyên tắc Thiết kế Cốt lõi của Cấu trúc Thư mục

| Nguyên tắc | Cách hiện thực trong cấu trúc | Lý do quan trọng với Reviewer |
|---|---|---|
| **Immutability của dữ liệu gốc** | `dataset/` chỉ đọc; mọi kết quả split đóng băng lưu ở `artifacts/splits/` | Đảm bảo tất cả 10+ mô hình đơn và các biến thể ensemble chạy trên **cùng một bộ chia fold chính xác đến từng dòng**. |
| **Leakage-by-Design Prevention** | Tách `data/splitter.py` khỏi `features/` và có `tests/unit/test_no_leakage_splits.py` | Tự động chặn lỗi phổ biến như fit `StandardScaler`/`TargetEncoder`/SMOTE trước khi chia fold, hoặc để lọt 1,710 nhóm trùng lặp sang tập test. |
| **Uniform Expert Contract** | Mọi họ mô hình (GBDT, TabM, RealMLP, TabPFN v2, EBM) đều bọc dưới `BaseTabularExpert` | Cho phép `ensemble/` tiêu thụ **OOF Prediction Artifacts** đồng nhất về schema, seed và calibration mà không phụ thuộc framework bên dưới. |
| **Paper-as-Code Reproducibility** | `reporting/latex_tables.py` & `paper_figures.py` đọc trực tiếp từ `artifacts/` | Loại bỏ lỗi gõ nhầm số liệu khi chép tay từ notebook sang LaTeX (`\pm std`, dấu sao ý nghĩa thống kê `$p < 0.05$`). |

---

## 3. Đặc tả Đầy đủ File `pyproject.toml`

Cấu hình dưới đây tuân thủ chuẩn **PEP 621** (metadata & optional-dependencies), **PEP 735** (`[dependency-groups]` cho dev/research tooling của `uv >= 0.5`), và tích hợp đồng bộ **Hatchling**, **Ruff**, **Mypy**, và **Pytest**:

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "bank-sota"
version = "0.1.0"
description = "Calibrated Cross-Paradigm Heterogeneous Ensemble Study on UCI Bank Marketing under Temporal Concept Drift"
readme = "README.md"
requires-python = ">=3.11,<3.13"
license = { text = "MIT" }
authors = [
  { name = "Hoang Tung", email = "author@example.edu" },
]
keywords = [
  "tabular-ml",
  "ensemble-learning",
  "tabpfn",
  "tabm",
  "concept-drift",
  "calibration",
  "uci-bank-marketing",
]

# Core dependencies: nhẹ, đủ để chạy audit, splitting, preprocessing, GBDT cơ bản & evaluation
dependencies = [
  "numpy>=1.26.4,<3.0.0",
  "pandas>=2.2.0,<3.0.0",
  "polars>=1.10.0",
  "pyarrow>=17.0.0",
  "scipy>=1.13.0",
  "scikit-learn>=1.5.2",
  "pandera>=0.20.0",
  "pydantic>=2.9.0",
  "hydra-core>=1.3.2",
  "omegaconf>=2.3.0",
  "typer>=0.12.5",
  "rich>=13.9.0",
  "tqdm>=4.66.0",
]

# Các nhóm tùy chọn cài đặt độc lập hoặc gộp qua `uv sync --all-extras`
[project.optional-dependencies]
gbdt = [
  "xgboost>=2.1.2",
  "lightgbm>=4.5.0",
  "catboost>=1.2.7",
]
deep = [
  "torch>=2.4.0",
  "rtdl-num-embeddings>=0.0.11",   # Piecewise Linear & Periodic embeddings cho TabM / FT-Transformer
  "tabm>=0.0.2",                    # TabM (Gorishniy et al., ICLR 2025)
  "pytabkit>=1.4.0",                # RealMLP (Holzmüller et al., NeurIPS 2024) & TabArena wrappers
  "einops>=0.8.0",
]
foundation = [
  "tabpfn>=2.0.0",                  # TabPFN v2 (Hollmann et al., Nature 2025)
  "tabpfn-extensions>=0.1.0",       # Bagging / post-hoc / large-data context extensions
]
glassbox = [
  "interpret>=0.6.4",               # Explainable Boosting Machine (EBM)
  "statsmodels>=0.14.4",            # Kiểm định thống kê & hồi quy tham chiếu
]
imbalance = [
  "imbalanced-learn>=0.12.4",       # Chỉ dùng cho Exp 4 Ablation (SMOTE/ADASYN vs Cost-Sensitive)
]
tracking = [
  "optuna>=4.0.0",
  "optuna-integration[catboost,lightgbm,xgboost,pytorch_lightning]>=4.0.0",
  "mlflow>=2.17.0",
]
explain = [
  "shap>=0.46.0",
  "matplotlib>=3.9.2",
  "seaborn>=0.13.2",
  "scienceplots>=2.1.1",            # Style biểu đồ chuẩn IEEE / Elsevier / Nature
]
all = [
  "bank-sota[gbdt,deep,foundation,glassbox,imbalance,tracking,explain]",
]

[project.scripts]
bank-sota = "bank_sota.cli:app"

[tool.hatch.build.targets.wheel]
packages = ["src/bank_sota"]

# PEP 735 Dependency Groups (cho phát triển, kiểm thử, xuất bản)
[dependency-groups]
dev = [
  "pytest>=8.3.3",
  "pytest-cov>=6.0.0",
  "pytest-xdist>=3.6.1",
  "ruff>=0.7.0",
  "mypy>=1.13.0",
  "pandas-stubs>=2.2.0",
  "pre-commit>=4.0.0",
  "ipykernel>=6.29.5",
  "jupyterlab>=4.3.0",
]

# ==================== Tooling Configuration ====================

[tool.ruff]
target-version = "py312"
line-length = 100
src = ["src", "tests"]

[tool.ruff.lint]
select = [
  "E", "W",    # pycodestyle
  "F",         # pyflakes
  "I",         # isort
  "B",         # flake8-bugbear
  "UP",        # pyupgrade
  "NPY",       # NumPy-specific rules (chống deprecated RNG API)
  "PT",        # flake8-pytest-style
  "SIM",       # flake8-simplify
]
ignore = ["E501"]

[tool.ruff.lint.isort]
known-first-party = ["bank_sota"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
plugins = ["pydantic.mypy"]
mypy_path = "src"

[[tool.mypy.overrides]]
module = [
  "catboost.*",
  "lightgbm.*",
  "xgboost.*",
  "tabpfn.*",
  "tabm.*",
  "pytabkit.*",
  "interpret.*",
  "shap.*",
  "mlflow.*",
  "scienceplots.*",
]
ignore_missing_imports = true

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
addopts = "-ra -q --strict-markers"
markers = [
  "slow: đánh dấu các test train mô hình DL/TFM tốn thời gian",
  "leakage: bộ test kiểm tra rò rỉ dữ liệu bắt buộc pass trước khi xuất kết quả paper",
]

[tool.coverage.run]
source = ["src/bank_sota"]
branch = true
```

---

## 4. Quy trình Vận hành Thực nghiệm với `uv` & `Makefile`

### 4.1. Khởi tạo Môi trường Tái lập Tuyệt đối
```bash
# 1. Tạo virtualenv chuẩn Python 3.12 và cài toàn bộ extras + dev tools
uv sync --all-extras --group dev

# 2. Nếu chỉ chạy CPU / không dùng PyTorch & TabPFN ban đầu (nhẹ, cài < 15 giây):
uv sync --extra gbdt --extra glassbox --extra tracking --extra explain --group dev

# 3. Chạy bộ kiểm định chống Data Leakage trước mọi thực nghiệm
uv run pytest -m leakage
```

### 4.2. Chuẩn hóa Lệnh chạy trong `Makefile`
- `make audit`: Chạy [`audit.py`](../src/bank_sota/data/audit.py) sinh bảng thống kê mô tả dữ liệu (kiểm tra trùng lặp, `unknown`, drift theo năm) xuất thành bảng LaTeX Table 1.
- `make freeze-splits`: Tạo và đóng băng các chỉ mục fold cho cả **Protocol 1 (Temporal Walk-Forward)** và **Protocol 2 (Deduplicated Group-KFold)** vào `artifacts/splits/`.
- `make train-experts`: Huấn luyện tuần tự/song song tất cả Level-1 experts theo cùng danh sách fold đã đóng băng, lưu xác suất OOF + tập test vào `artifacts/oof_predictions/`.
- `make train-ensemble`: Chạy tầng **CT-HSE Stacking + Multi-Obj GES + Saerens EM Prior Shift**, tính các kiểm định **DeLong / Paired Bootstrap**.
- `make paper`: Xuất toàn bộ bảng `.tex` và hình vector `.pdf` (PR curves, Reliability diagrams, SHAP summary, Profit Lift curves) vào `artifacts/paper_outputs/`.
