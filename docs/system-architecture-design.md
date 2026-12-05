# Thiết kế Hệ thống Toàn diện (End-to-End Research & Decision Support System Architecture)

> **Mục tiêu tài liệu:** Đặc tả kiến trúc hệ thống phần mềm và luồng dữ liệu cho nghiên cứu **UCI Bank Marketing SOTA Ensemble**. Hệ thống được thiết kế theo mô hình **Artifact-Driven Pipeline (DAG)** để đảm bảo: *(1) Chống rò rỉ dữ liệu tuyệt đối về mặt kiến trúc*, *(2) Tách rời huấn luyện các họ mô hình dị thể (GBDT, Deep Tabular, Foundation Model, Glassbox) qua OOF Prediction Bus*, và *(3) Hỗ trợ cả thực nghiệm khoa học tái lập (Paper Artifacts) lẫn triển khai suy luận thực tế (Batch Campaign Scoring).*

---

## 1. Kiến trúc Tổng thể Hệ thống (High-Level Architecture)

Hệ thống chia thành **6 tầng độc lập** giao tiếp qua các *Typed Artifact Contracts* (Parquet + JSON metadata + SHA-256 checksum):

```mermaid
flowchart TB
    subgraph S1["1. Data Ingestion & Audit Layer"]
        D0[("UCI Raw CSVs<br/>(Immutable)")] --> L1["Schema & Type Enforcer<br/>(Pandera)"]
        L1 --> L2["Temporal Reconstructor<br/>(26 year-month buckets)"]
        L2 --> L3["Duplicate & Conflict Auditor<br/>(1,710 dup groups / 237 conflicts)"]
    end

    subgraph S2["2. Split & Anti-Leakage Engine"]
        L3 --> SP1["Protocol 1: Temporal Walk-Forward<br/>(2008 -> 2009 -> 2010 & Expanding)"]
        L3 --> SP2["Protocol 2: StratifiedGroupKFold<br/>(Group by deduplicated feature hash)"]
        SP1 & SP2 --> SRF[("Frozen Split Registry<br/>artifacts/splits/*.parquet")]
    end

    subgraph S3["3. Fold-Isolated Feature Engine"]
        SRF --> FT["Fit-on-Train-Only Router"]
        FT --> P_GBDT["Branch A: GBDT Pipeline<br/>(Native Cat + Sentinel NaN)"]
        FT --> P_DL["Branch B: Deep Tabular Pipeline<br/>(Quantile/PLE + Cyclical + Scaled)"]
        FT --> P_TFM["Branch C: Foundation Pipeline<br/>(Minimal Clean + Context Sampler)"]
        FT --> P_LIN["Branch D: Glassbox Pipeline<br/>(Macro PCA + Spline + OHE)"]
    end

    subgraph S4["4. Heterogeneous Expert Training & OOF Bus"]
        P_GBDT --> E1["CatBoost / LightGBM / XGBoost"]
        P_DL --> E2["TabM / RealMLP / FT-Transformer"]
        P_TFM --> E3["Bagged-Retrieval TabPFN v2 / TabICL"]
        P_LIN --> E4["EBM / Spline-ElasticNet"]
        E1 & E2 & E3 & E4 --> OOF[("OOF Prediction Bus<br/>(Logits, Probs, Latency, Seeds)")]
        HPO["Optuna Nested HPO"] -.-> E1 & E2 & E4
        MLF[("MLflow Registry")] -.-> E1 & E2 & E3 & E4
    end

    subgraph S5["5. Meta-Ensemble & Drift Adaptation Engine"]
        OOF --> MF["Meta-Feature Builder<br/>(Logits + Epistemic σ + Context Gate)"]
        MF --> L2M["Level-2 Stacker / Multi-Obj GES"]
        L2M --> CAL["Temperature Scaling +<br/>Saerens EM Prior-Shift Adapter"]
    end

    subgraph S6["6. Evaluation, ROI & Publication Layer"]
        CAL --> EV["Statistical Engine<br/>(PR-AUC, DeLong, Bootstrap, ECE)"]
        CAL --> ROI["Business Policy Engine<br/>(Top-k% Lift, Expected Net Profit)"]
        CAL --> XAI["SHAP & Disagreement Analyzer"]
        EV & ROI & XAI --> PUB[("Auto LaTeX Tables (.tex)<br/>& 300-DPI Vector Figures (.pdf)")]
    end
```

---

## 2. Đặc tả Chi tiết Từng Tầng Hệ thống

### 2.1. Tầng 1: Data Ingestion, Schema Validation & Temporal Reconstruction
- **Cơ chế chống hỏng dữ liệu:** Mọi tệp CSV đọc bằng Polars/Pandas với dấu phân cách `;` và kiểm tra qua **Pandera Schema**:
  - Kiểm tra tập giá trị hợp lệ của `job`, `marital`, `education`, `poutcome`, `month`, `day_of_week`.
  - Ép kiểu tường minh `y: {"no": 0, "yes": 1}` và kiểm tra `duration == 0 ⇒ y == 0` như một *data integrity invariant*.
- **Thuật toán khôi phục thời gian (`TemporalReconstructor`):**
  - Do tệp `bank-full.csv` và `bank-additional-full.csv` được sắp xếp theo thời gian từ `may/2008` đến `nov/2010` nhưng cột `year` bị lược bỏ, module duyệt tuần tự cột `month`: mỗi khi `month_idx[t] < month_idx[t-1]`, biến `year` tăng thêm `1`.
  - Gán cho mỗi bản ghi cặp `(year_month_id, time_order_idx)` (tổng cộng **26 cụm** cho `bank-additional-full.csv` và **30 cụm** cho `bank-full.csv`).
- **Tạo khóa khử trùng (`FeatureSignatureHasher`):**
  - Tính mã băm SHA-256 trên vector đặc trưng **không chứa `duration` và `y`**, gán `dup_group_id` cho toàn bộ 41,188 dòng (nhận diện chính xác 1,710 nhóm trùng lặp và 237 nhóm mâu thuẫn nhãn).

### 2.2. Tầng 2: Split & Anti-Leakage Engine
Hệ thống khóa toàn bộ chỉ mục chia tập dữ liệu **trước khi chạy bất kỳ mô hình nào**, lưu thành tệp bất biến `artifacts/splits/{dataset}_{protocol}_{setting}.parquet`:

| Giao thức | Cơ chế hoạt động | Ràng buộc bất biến (Unit-tested) |
|---|---|---|
| **Protocol 1: Temporal Walk-Forward** | • **Stage T1:** Train `2008` (`n=27,690`) $\rightarrow$ Val `2009-H1` $\rightarrow$ Test `2009-H2`<br>• **Stage T2 (OOT Chính):** Train `2008–2009` (`n=39,130`, dùng 3 tháng cuối 2009 làm OOT Val) $\rightarrow$ Test `2010` (`n=2,058`)<br>• **Stage T3:** Expanding Window qua 26 cụm `(year, month)` | `max(train.time_order_idx) < min(val.time_order_idx) < min(test.time_order_idx)` |
| **Protocol 2: Group-Deduplicated 5-Fold CV** | Dùng `StratifiedGroupKFold(n_splits=5)` với `groups = dup_group_id` (lặp với 5 seeds = 25 folds) | Giao của `train_hashes` và `test_hashes` $= \emptyset$ (0% rò rỉ bản sao) |

> **Chế độ Leakage Audit (Setting A vs. Setting B):** Cấu hình `feature_drop_policy` hỗ trợ 3 chế độ: `precall_strict` (xóa `duration` — **mặc định bắt buộc**), `precall_no_macro_proxy` (xóa thêm `cons.price.idx` và `cons.conf.idx` để kiểm tra rò rỉ mốc 26 tháng), và `postcall_legacy` (giữ `duration` chỉ để đối chiếu lịch sử).

### 2.3. Tầng 3: Fold-Isolated Multi-Branch Feature Engine
Thay vì ép mọi mô hình dùng chung một ma trận đặc trưng (làm yếu cả cây quyết định lẫn mạng neural), hệ thống dùng **Multi-Branch Pipeline Factory** — nhưng **mọi trạng thái học (`fit`) đều bị cô lập nghiêm ngặt bên trong từng fold**:

- **Bước chung (Stateless Domain Transform):**
  - Tách sentinel `pdays` (`999`/`-1`) thành `was_previously_contacted` + `pdays_valid`.
  - Tạo biến cờ đồng khuyết thiếu `is_loan_profile_unknown` (`housing` & `loan` cùng `"unknown"`), `is_default_unknown`.
  - Tạo biến tương tác hành vi: `campaign_to_prev_ratio`, `prev_success_intensity`, mã hóa chu kỳ `(month_sin, month_cos, dow_sin, dow_cos)`.
- **Phân nhánh chuyên biệt theo họ mô hình (Stateful Fit-on-Train-Only):**
  - **Branch A (GBDT):** Giữ biến phân loại dạng `category` cho split tự nhiên; `pdays_valid` giữ `NaN` cho *sparsity-aware split*; không one-hot để tránh làm loãng độ sâu cây.
  - **Branch B (Deep Tabular — TabM / RealMLP):** Impute `pdays_valid` bằng median fold-train; áp dụng `QuantileTransformer(output_distribution='normal')` + `StandardScaler` fit trên train; biến phân loại qua learned Entity Embeddings hoặc smoothed Target Encoding (tính Out-of-Fold bên trong fold train để chống target leakage!).
  - **Branch C (Foundation — TabPFN v2 / TabICL):** Làm sạch tối giản (ordinal/categorical encoding nguyên bản, không thêm nhiều biến thừa làm loãng ngưỡng cột/ngữ cảnh in-context); hỗ trợ *Retrieval / Stratified Subsampling Context Builder* khi $N_{\text{train}} > 10,000$.
  - **Branch D (Glassbox — EBM / Spline-LogReg):** Giảm đa cộng tuyến vĩ mô bằng `MacroOrthogonalizer` (PCA/residualization trên `emp.var.rate`, `euribor3m`, `nr.employed` fit trên train), kết hợp B-splines và One-Hot Encoding.

### 2.4. Tầng 4: Execution Engine, OOF Prediction Bus & HPO
- **Giao diện thống nhất `BaseTabularExpert`:**
  Mọi model wrapper (`CatBoostExpert`, `TabMExpert`, `RealMLPExpert`, `TabPFNExpert`, `EBMExpert`, ...) phải tuân thủ hợp đồng chuẩn:
  ```python
  class BaseTabularExpert(Protocol):
      def fit(self, X_train, y_train, X_val=None, y_val=None, sample_weight=None) -> "BaseTabularExpert": ...
      def predict_proba(self, X) -> np.ndarray: ...  # shape (n_samples, 2)
      def predict_logit(self, X) -> np.ndarray: ...  # log-odds ổn định số học
  ```
- **OOF Prediction Bus (Contract Schema):**
  Mỗi lần chạy một expert sinh ra một tệp Parquet chuẩn hóa tại `artifacts/oof_predictions/{run_id}/{expert_name}_{seed}.parquet` gồm các cột:
  `[row_id, fold_id, split_role (oof|test), y_true, prob_raw, logit_raw, fit_time_sec, infer_time_ms]`.
  *Ưu điểm kỹ thuật:* Có thể huấn luyện TabM/TabPFN trên node GPU, CatBoost/EBM trên CPU, rồi tổng hợp OOF Bus để thử nghiệm hàng chục chiến lược stacking/calibration chỉ trong vài giây!
- **Chiến lược HPO chống Overfit (Optuna):**
  - Sử dụng **TPE Sampler + Median Pruner** trên **Inner Validation** (hoặc 5-fold OOF PR-AUC trừ đi độ phạt phương sai giữa các fold: $\text{Score} = \overline{\text{PR-AUC}} - 0.5 \cdot \text{Std}(\text{PR-AUC})$).
  - Bắt buộc chạy tối thiểu **5 random seeds** cho mỗi cấu hình tốt nhất trước khi đẩy vào OOF Bus.

### 2.5. Tầng 5: Meta-Ensemble & Concept Drift Adaptation Engine
- Tiêu thụ ma trận hợp nhất từ **OOF Prediction Bus** (đảm bảo chỉ dùng xác suất Out-of-Fold cho tập Train của Level-2 để không có *stacking leakage*).
- Xây dựng không gian Meta-Feature (`Logits` + `Cross-Paradigm Disagreement` + `Macro Context`), chạy đồng thời 2 nhánh Level-2:
  1. **Context-Gated Meta-Learner** (Level-2 Stacking).
  2. **Multi-Objective Caruana GES** (tối ưu PR-AUC + Brier Score).
- Qua tầng **Calibration & Drift Adaptation**:
  - Fit **Temperature Scaling ($T$)** trên Validation/OOF gần nhất.
  - Ở **Protocol 1 (Temporal Test 2010)**, kích hoạt **Saerens–Latinne–Decaestecker EM Prior-Shift Adapter** trên lô dữ liệu test chưa gán nhãn (hoặc ước lượng tỷ lệ mục tiêu kỳ vọng theo chính sách chiến dịch) để hiệu chỉnh $\hat{p}_{\text{adj}}$.

### 2.6. Tầng 6: Evaluation, Statistical Testing & Automated Paper Reporting
- **Kiểm định thống kê tự động (`stat_tests.py`):**
  - **DeLong's Test** so sánh đường cong ROC-AUC giữa Ensemble đề xuất và từng mô hình đơn mạnh nhất (CatBoost, TabM, TabPFN v2).
  - **Paired Bootstrap (10,000 resamples) & Wilcoxon Signed-Rank Test** cho PR-AUC và Brier Score (vì DeLong chỉ áp dụng cho ROC-AUC).
- **Mô-đun ROI Kinh doanh (`business_roi.py`):**
  - Mô phỏng ma trận chi phí–lợi ích: `Net_Profit(k) = TP(k) * (R - c) - FP(k) * c`, vẽ **Expected Profit Curve** và tính **Top-10% / Top-20% / Top-30% Lift** so với gọi ngẫu nhiên.
- **Tự động xuất Tài sản Bài báo (`reporting/`):**
  - Sinh trực tiếp tệp `.tex` dùng chuẩn `\toprule \midrule \bottomrule` (`booktabs`), tự động **in đậm** giá trị tốt nhất, **gạch chân** giá trị tốt nhì, và gắn dấu `* / ** / ***` theo $p$-value thực nghiệm.

---

## 3. Chiến lược Tài nguyên Tính toán & Suy luận Thực tế (Deployment View)

| Chế độ vận hành | Mô tả luồng chạy | Yêu cầu phần cứng & SLA |
|---|---|---|
| **Offline Research Mode** (Tạo kết quả paper) | Chạy full 10+ experts $\times$ 5 seeds $\times$ (Temporal + 5-Fold Group CV) + 5 Ablations | 1x GPU (16–24GB VRAM cho TabM/RealMLP/TabPFN v2) + 8–16 CPU cores; tổng thời gian ước tính ~1–3 giờ cho toàn bộ benchmark |
| **Production Batch Scoring** (Chấm điểm chiến dịch tháng mới) | Nạp batch khách hàng tiềm năng trước khi gọi điện $\rightarrow$ chạy Ensemble rút gọn (Top-3/Top-4 experts từ GES) $\rightarrow$ EM Prior Adjustment theo macro hiện hành $\rightarrow$ xuất danh sách xếp hạng Top-$k\%$ cho tổng đài viên kèm lý do **SHAP top-3 drivers** | Latency toàn batch ~40k khách hàng < 30 giây trên GPU đơn (hoặc có thể *Distill* CT-HSE sang một LightGBM/CatBoost student nếu triển khai pure-CPU dưới 10ms/request) |

---

## 4. Rủi ro Hệ thống & Cơ chế Phòng vệ (Guardrails)

1. **Rủi ro rò rỉ Target Encoding / Scaling khi dùng Cross-Validation:**
   - *Phòng vệ:* Bắt buộc wrap trong `sklearn.pipeline.Pipeline` và chạy kiểm thử tự động `test_fit_on_train_only.py` (thay đổi giá trị ở tập val/test không được làm thay đổi bất kỳ trọng số nào của scaler/encoder).
2. **Rủi ro Stacking Overfit trên tập OOF kích thước lớn nhưng ít biến:**
   - *Phòng vệ:* Level-2 Meta-learner chỉ sử dụng mô hình tuyến tính có L2 regularization mạnh, ràng buộc không âm hoặc Caruana GES; **cấm** dùng cây sâu ở Level-2 để tránh học nhiễu từ 237 nhóm mâu thuẫn nhãn.
3. **Rủi ro mất đồng bộ giữa `bank-additional-full.csv` và `bank-full.csv`:**
   - *Phòng vệ:* Tham số hóa toàn bộ tên cột và sentinel qua `configs/data/*.yaml` và Pandera contract riêng cho 2 phiên bản, không hardcode `999` hay tên cột `euribor3m` trong lõi `ensemble/` hay `evaluation/`.
