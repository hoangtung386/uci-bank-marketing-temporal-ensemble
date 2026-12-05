# Phân tích Chuyên sâu UCI Bank Marketing Dataset & Đề xuất Kiến trúc Ensemble SOTA cho Nghiên cứu Khoa học

> **Mục tiêu tài liệu:** Tổng hợp kết quả kiểm toán dữ liệu (empirical data audit) trực tiếp trên toàn bộ các tệp trong [`dataset/`](../dataset), chỉ ra các bẫy phương pháp luận (methodological pitfalls) khiến các bài báo thông thường bị từ chối, đồng thời đề xuất hệ thống mô hình SOTA hiện đại và kiến trúc **Heterogeneous Ensemble** đủ hàm lượng đóng góp học thuật (novelty) để công bố trên các tạp chí/hội nghị uy tín (Q1/Q2 hoặc workshop/conference về Tabular ML & Applied AI).

---

## 1. Giải phẫu Dữ liệu Thực nghiệm (Empirical Dataset Audit)

Thư mục [`dataset/`](../dataset) chứa **2 thế hệ dữ liệu** chiến dịch tiếp thị qua điện thoại (tiền gửi có kỳ hạn — *term deposit*, biến mục tiêu `y ∈ {yes, no}`) của một ngân hàng Bồ Đào Nha trong giai đoạn **05/2008 – 11/2010**, kèm 2 bản trích mẫu ngẫu nhiên 10%:

| Tệp dữ liệu | Số dòng | Số cột (Features + `y`) | Dương tính `y=yes` | Tỷ lệ mất cân bằng | Đặc điểm chính |
|---|---:|---:|---:|---:|---|
| [`bank-full.csv`](../dataset/bank/bank-full.csv) | 45,211 | 16 + 1 | 5,289 (11.70%) | 1 : 7.55 | Bản gốc [Moro et al., 2011]: có `balance`, `day`; `pdays = -1` (81.74%); **không** có biến vĩ mô |
| [`bank.csv`](../dataset/bank/bank.csv) | 4,521 | 16 + 1 | 521 (11.52%) | 1 : 7.68 | Mẫu ngẫu nhiên 10% từ `bank-full.csv` (không giữ thứ tự thời gian) |
| [`bank-additional-full.csv`](../dataset/bank-additional/bank-additional/bank-additional-full.csv) | 41,188 | 20 + 1 | 4,640 (11.27%) | 1 : 7.88 | Bản mở rộng [Moro et al., 2014]: bỏ `balance`, `day`; thêm `day_of_week` + **5 biến kinh tế vĩ mô**; `pdays = 999` (96.32%) |
| [`bank-additional.csv`](../dataset/bank-additional/bank-additional/bank-additional.csv) | 4,119 | 20 + 1 | 451 (10.95%) | 1 : 8.13 | Mẫu ngẫu nhiên 10% từ `bank-additional-full.csv` |

> **Khuyến nghị chọn benchmark chính:** Sử dụng **`bank-additional-full.csv`** làm bộ dữ liệu chính (vì giàu ngữ cảnh vĩ mô và là chuẩn tham chiếu phổ biến nhất từ bài báo *Decision Support Systems 2014*), đồng thời chạy bổ sung **`bank-full.csv`** làm *cross-version validation* (kiểm chứng mô hình không bị phụ thuộc hoàn toàn vào các biến vĩ mô, đặc biệt khi có biến tài chính cá nhân `balance`).

---

### 5 Phát hiện Cốt lõi Trực tiếp từ Dữ liệu (Quyết định Chất lượng Bài báo)

Qua kiểm tra trực tiếp các tệp CSV, bộ dữ liệu tồn tại **5 tính chất cấu trúc nghiêm trọng** mà phần lớn các bài báo cấp thấp bỏ qua:

#### 1.1. Target Leakage nghiêm trọng từ `duration`
- Tương quan Pearson với nhãn mục tiêu `y`:
  - `bank-additional-full.csv`: `corr(duration, y) = 0.4053`
  - `bank-full.csv`: `corr(duration, y) = 0.3945`
- Khi `duration == 0` (4 dòng ở `bank-additional-full.csv`, 3 dòng ở `bank-full.csv`), nhãn **chắc chắn 100%** là `y = no`.
- Thực tế nghiệp vụ ([`bank-additional-names.txt`](../dataset/bank-additional/bank-additional/bank-additional-names.txt#L56)): Thời lượng cuộc gọi **không thể biết trước khi gọi**; chỉ biết sau khi cuộc gọi kết thúc (tức đã biết kết quả `y`).
- **Hệ quả nghiên cứu:** Nhiều bài báo giữ `duration` rồi khoe ROC-AUC ~0.94–0.96 là kết quả **vô nghĩa về mặt triển khai thực tế**. Bài báo chuẩn mực **bắt buộc** phải thiết lập **Setting A (Realistic Pre-Call, loại bỏ `duration`)** làm đóng góp chính (AUC thực tế của các mô hình chuẩn thường nằm quanh `0.78–0.81+`), và chỉ đưa **Setting B (Post-Call Benchmark, giữ `duration`)** vào phụ lục để đối chiếu với các công trình cũ.

#### 1.2. Concept Drift & Temporal Leakage cực mạnh (2008 → 2010)
Dữ liệu trong `bank-full.csv` và `bank-additional-full.csv` được **sắp xếp theo trình tự thời gian** từ tháng 05/2008 đến tháng 11/2010. Khi khôi phục năm theo chu kỳ chuyển tháng, tỷ lệ đăng ký (`y = yes`) biến động dữ dội theo khủng hoảng tài chính toàn cầu & chu kỳ cắt giảm lãi suất Eurozone:

| Năm | `bank-full.csv` (`n`, tỷ lệ `yes`) | `bank-additional-full.csv` (`n`, tỷ lệ `yes`) | Bối cảnh |
|---|---:|---:|---|
| **2008** | 27,729 (`5.05%`) | 27,690 (`4.84%`) | Gọi diện rộng, lãi suất cao, tỷ lệ chuyển đổi rất thấp |
| **2009** | 14,862 (`17.06%`) | 11,440 (`19.48%`) | Lãi suất giảm mạnh, chiến dịch nhắm mục tiêu chọn lọc hơn |
| **2010** | 2,620 (`51.60%`) | 2,058 (`52.14%`) | Nhắm tệp khách hàng tiềm năng/tái tiếp thị, tỷ lệ chuyển đổi tăng **>10 lần** |

- **Phát hiện mang tính bước ngoặt cho bài báo:** Trong `bank-additional-full.csv`, hai biến `cons.price.idx` và `cons.conf.idx` có **đúng 26 giá trị duy nhất**, khớp 1–1 với **26 cặp `(year, month)`** của chiến dịch!
- Điều này có nghĩa là nếu dùng **Random Stratified K-Fold CV** (như >90% bài báo trên Kaggle/IEEE đang làm), mô hình cây quyết định (XGBoost/LightGBM/RF) có thể dùng `(cons.price.idx, cons.conf.idx, euribor3m)` như một **timestamp proxy** để nhận diện chính xác tháng/năm và "học thuộc" tỷ lệ `yes` của tháng đó (tạo ảo giác AUC tăng cao nhưng sụp đổ khi dự đoán tháng tương lai chưa từng thấy).

#### 1.3. Đa cộng tuyến (Multicollinearity) cực cao ở nhóm Kinh tế Vĩ mô
Trong `bank-additional-full.csv`, 5 biến vĩ mô có độ tương quan rất cao với nhau và tương quan âm mạnh với `y`:
- `corr(nr.employed, y) = -0.3547` (biến đơn lẻ mạnh nhất ngoài `duration`)
- `corr(euribor3m, y) = -0.3078`
- `corr(emp.var.rate, y) = -0.2983`
- **Cặp đa cộng tuyến:**
  - `corr(emp.var.rate, euribor3m) = 0.9722`
  - `corr(euribor3m, nr.employed) = 0.9452`
  - `corr(emp.var.rate, nr.employed) = 0.9070`
- Hệ quả: Các mô hình tuyến tính/neural không có regularization tốt hoặc tầm quan trọng biến (permutation/SHAP) dễ bị nhiễu và chia nhỏ trọng số giữa 3 biến gần như đồng tuyến này.

#### 1.4. Missingness có cấu trúc (`unknown` & Sentinel `pdays`)
- Không có `NaN` kỹ thuật, nhưng giá trị thiếu được mã hóa thành `"unknown"` (không phải ngẫu nhiên MCAR):
  - Trong `bank-additional-full.csv`: `housing == 'unknown'` và `loan == 'unknown'` **đồng xuất hiện 990 / 990 lần (100% co-missingness)** — phản ánh một nhóm hồ sơ khách hàng bị thiếu đồng bộ thông tin tín dụng/vay.
  - `default == 'unknown'` chiếm **20.87%** (8,597 dòng), trong khi `default == 'yes'` chỉ có **3 dòng (0.007%)**! (Ngược lại hoàn toàn với `bank-full.csv`, nơi `default == 'yes'` có 815 dòng và `unknown` = 0). Xóa dòng `"unknown"` hoặc one-hot thiếu cẩn trọng sẽ làm mất thông tin phân tầng rủi ro quan trọng.
- Sentinel `pdays`:
  - `bank-additional-full.csv`: `pdays == 999` chiếm **96.32%** (39,673 dòng) — nghĩa là chưa từng liên hệ trước đó. Nếu đưa trực tiếp `999` vào mô hình tuyến tính/neural/khoảng cách mà không tách biến chỉ báo (`pdays_contacted_before`) và biến đổi giá trị hợp lệ, thang đo bị kéo lệch cực đại.
  - Với nhóm khách hàng đã có lịch sử (`poutcome == 'success'`, n=1,373), tỷ lệ chuyển đổi đạt **65.11%** so với **8.83%** ở nhóm `nonexistent`. Tương tự theo tháng: `mar` (50.55%), `dec` (48.90%), `sep` (44.91%), `oct` (43.87%) cao gấp ~7–8 lần `may` (6.43%).

#### 1.5. Trùng lặp & Giới hạn Bayes (Aleatoric Uncertainty Floor)
- Trong `bank-additional-full.csv`:
  - Có **12 dòng trùng lặp hoàn toàn** cả 21 cột.
  - Khi loại bỏ `duration` (Setting A — bài toán thực tế), có **1,784 dòng trùng lặp tính cả nhãn `y`**. Nếu chỉ xét tập 19 biến đầu vào (loại `duration` và `y`), có **1,710 nhóm đặc trưng giống hệt nhau** (chiếm **2,021 dòng dư thừa**), và **237/1,710 nhóm có nhãn `y` mâu thuẫn nhau** (cùng hồ sơ nhưng một người mua, một người không).
- **Ý nghĩa cho paper:**
  1. Định lượng được **giới hạn bất định tự nhiên (Bayes noise floor)**: không mô hình nào có thể đạt độ chính xác 100% ở Setting A vì dữ liệu quan sát được chưa chứa đủ thông tin phân biệt 237 nhóm mâu thuẫn này.
  2. Nếu không khử trùng hoặc chia nhóm cẩn thận trong Random K-Fold, ~1,784 bản sao giống hệt sẽ bị chia vào cả Train và Test (train-test duplicate leakage), thổi phồng giả tạo hiệu năng mô hình.

---

## 2. Giao thức Đánh giá Chuẩn Reviewer (Evaluation Protocol)

Để vượt qua vòng phản biện khắt khe (Q1/Top-tier), tuyệt đối tránh 3 sai lầm phổ biến: *(1) giữ `duration`*, *(2) dùng SMOTE trước khi split CV hoặc đánh giá trên tập test cân bằng giả*, *(3) chỉ dùng Random K-Fold mà bỏ qua Temporal Shift*.

### 2.1. Thiết kế Dual-Protocol Validation
1. **Protocol 1 — Temporal Walk-Forward / Out-of-Time Evaluation (Đóng góp chính):**
   - Tận dụng thứ tự thời gian thực của bộ dữ liệu:
     - **Split T1 (Early-to-Mid Shift):** Train 2008 (`n=27,690`, pos `4.84%`) $\rightarrow$ Validate/Test nửa đầu 2009.
     - **Split T2 (Full Out-of-Time 2010):** Train 2008–2009 (`n=39,130`, pos `9.12%`) $\rightarrow$ Test 2010 (`n=2,058`, pos `52.14%`).
     - **Expanding Window theo cụm `(year, month)`** (GroupTimeSeriesSplit qua 26 mốc thời gian).
   - Mục đích: Đánh giá **khả năng tổng quát hóa vượt qua Concept Drift** và **độ chuẩn xác xác suất (Calibration)** khi phân phối lớp tiên nghiệm thay đổi mạnh.
2. **Protocol 2 — Deduplicated Stratified Group-Aware 5-Fold CV (Đối chiếu SOTA truyền thống):**
   - Gom nhóm các bản ghi trùng hệt vector đặc trưng (sau khi bỏ `duration`) vào cùng 1 fold (`StratifiedGroupKFold`) để loại bỏ triệt để *duplicate leakage*, chạy lặp với 5 random seeds ($5 \times 5$) để tính trung bình $\pm$ độ lệch chuẩn.

### 2.2. Hệ thống Metric Toàn diện (Ranking + Calibration + Business Impact)
Với bài toán mất cân bằng ~1:7.88 phục vụ ra quyết định gọi điện thoại:
- **PR-AUC (Average Precision):** Metric **quan trọng nhất** cho imbalanced classification vì nhạy với false positives ở lớp thiểu số (khác với ROC-AUC có thể trông đẹp nhờ số lượng `no` áp đảo).
- **ROC-AUC:** Bắt buộc có để so sánh đối chiếu với các công trình trước đó (kèm **DeLong test** kiểm định sai khác có ý nghĩa thống kê).
- **Brier Score & ECE (Expected Calibration Error):** Đo độ tin cậy của xác suất dự đoán $\hat{p}(y=1|x)$ — điều kiện tiên quyết để áp dụng ra quyết định theo kỳ vọng lợi ích.
- **MCC (Matthews Correlation Coefficient) & $F_\beta$-Score ($\beta \in \{1, 2\}$):** Đánh giá chất lượng phân loại tại ngưỡng tối ưu (tìm ngưỡng trên tập OOF/Validation, **tuyệt đối không** chỉnh ngưỡng trên tập Test).
- **Top-$k\%$ Lift & Cumulative Profit Gain (Business Metric):** Giả sử chi phí mỗi cuộc gọi là $c$ và lợi ích khi khách hàng gửi tiết kiệm là $R$, đường cong lợi nhuận kỳ vọng chứng minh ensemble giúp ngân hàng tiết kiệm bao nhiêu % chi phí cuộc gọi trong khi vẫn giữ được bao nhiêu % tổng lượng khách hàng chuyển đổi (ví dụ tại top 20%–30% khách hàng điểm cao nhất).

---

## 3. Hệ sinh thái Mô hình SOTA (Modern Tabular Model Families)

Theo các chuẩn đánh giá hiện đại như **TabArena** (2025) và **AutoGluon-Tabular**, sức mạnh thực sự của ensemble không đến từ việc ghép nhiều mô hình cùng một họ (ví dụ chỉ ghép XGBoost + LightGBM + Random Forest — *homogeneous tree ensemble*), mà đến từ **Cross-Paradigm Diversity**: kết hợp các mô hình có **inductive bias khác nhau hoàn toàn**.

```mermaid
flowchart LR
    X["Pre-call Features (No duration)<br/>+ Domain & Regime Features"] --> F1
    X --> F2
    X --> F3
    X --> F4

    subgraph L1["Level-1: 4 Heterogeneous Paradigms (OOF Predictions)"]
        F1["1. GBDT Family<br/>CatBoost, LightGBM, XGBoost"]
        F2["2. Tabular Foundation Models<br/>TabPFN v2 (Nature 2025) / TabICL"]
        F3["3. Modern Tabular Deep Learning<br/>TabM (ICLR 2025), RealMLP (NeurIPS 2024)"]
        F4["4. Smooth / Interpretable Models<br/>EBM (GAM) / Regularized Spline-LogReg"]
    end

    F1 --> M["Logit Transform +<br/>Cross-Paradigm Disagreement σ(x)"]
    F2 --> M
    F3 --> M
    F4 --> M

    subgraph L2["Level-2 & Post-Processing (Proposed Novelty)"]
        M --> S["Regularized Meta-Learner /<br/>Multi-Objective Greedy Ensemble (GES)"]
        S --> C["Calibration & Prior Shift Adaptation<br/>(Temperature Scaling + EM Prior Adjustment)"]
        C --> D["Cost-Sensitive Policy<br/>(Optimal Threshold / Top-k% Lift)"]
    end
```

### Nhóm 1: Modern GBDTs (Trụ cột phi tuyến & xử lý dữ liệu khuyết/categorical)
1. **CatBoost:** Sử dụng *Ordered Target Statistics* và *Symmetric (Oblivious) Trees*. Cực kỳ phù hợp với tập UCI Bank Marketing vốn nhiều biến phân loại (`job`, `education`, `month`, `poutcome`) và có thứ tự thời gian (giảm *target leakage* khi mã hóa phân loại và chống overfit tốt hơn trên biến vĩ mô).
2. **LightGBM:** Tốc độ cao, *histogram-based leaf-wise growth*, hỗ trợ native categorical splits (`max_bin_by_feature`, `min_data_per_group`), kết hợp regularization (`lambda_l1`, `lambda_l2`, `feature_fraction`).
3. **XGBoost (v2+ với `enable_categorical=True` & `tree_method='hist'`):** Cây cân bằng *depth-wise* với cơ chế *sparsity-aware splitting* cho các giá trị `unknown`/missing và tuning mạnh `colsample_bytree` để giảm lệ thuộc vào bộ 3 biến vĩ mô đa cộng tuyến.

### Nhóm 2: Tabular Foundation Models (In-Context Learning SOTA)
4. **TabPFN v2** (Hollmann et al., *Nature*, 2025): Mô hình Transformer tiền huấn luyện trên hàng triệu tập dữ liệu tổng hợp qua *In-Context Learning (ICL)*.
   - **Tại sao cực kỳ phù hợp với UCI Bank Marketing?** Bản `bank.csv` (4,521) và `bank-additional.csv` (4,119) nằm trọn trong ngữ cảnh chuẩn ($\le 10,000$ mẫu) của TabPFN v2; còn bản đầy đủ `bank-additional-full.csv` (41,188 dòng × 20 cột) có thể khai thác qua **Bagged / Subsampled Context Ensemble** (hoặc TabPFN v2 với subsample/retrieval-based context, hay biến thể context lớn hơn như **TabICL** / **TabPFN-v2 fine-tuning**).
   - **Giá trị cho bài báo:** TabPFN v2 mang lại *inductive bias* phi cây quyết định từ không gian meta-prior tổng hợp, thường đạt độ chuẩn xác xác suất (calibration) tự nhiên rất tốt và tạo bổ trợ cực mạnh khi ghép với GBDT.

### Nhóm 3: Modern Tabular Deep Learning (Thế hệ Neural Network mới 2024–2025)
*Lưu ý:* Các bài báo cũ thường dùng MLP cơ bản, TabNet hoặc FT-Transformer (2021) — vốn chậm và khó thắng GBDT. Để đạt chuẩn SOTA hiện nay, cần đưa vào **2 kiến trúc DL bảng tốt nhất hiện tại** (và giữ FT-Transformer làm baseline đối chiếu):
5. **TabM** (Gorishniy et al., *ICLR*, 2025): Kiến trúc *parameter-efficient ensemble* mô phỏng nhiều MLP đồng thời trên một backbone dùng chung kết hợp các adapter nhẹ (dựa trên BatchEnsemble) và **Piecewise Linear Embeddings (PLE)** / Periodic Embeddings cho biến số (`age`, `euribor3m`, `campaign`, `pdays`). Vừa có sẵn tính chất *implicit ensemble* nội tại, vừa học biên quyết định trơn mượt hơn cây quyết định.
6. **RealMLP** (Holzmüller et al., *NeurIPS*, 2024): MLP hiện đại với *Periodically Biased Linear DenseNet (PBLD)* embeddings, learnable scaling layers, robust preprocessing (clipping + Yeo-Johnson/Quantile transform), và cấu hình siêu tham số tối ưu sẵn. Trên **TabArena**, RealMLP và TabM nằm trong nhóm mô hình đơn mạnh nhất cạnh tranh trực tiếp với CatBoost/LightGBM.

### Nhóm 4: Smooth & Interpretable Models (Ổn định hóa ngoài phân phối thời gian)
7. **EBM (Explainable Boosting Machine — Glassbox GAM)** hoặc **Spline-augmented ElasticNet Logistic Regression**: Cây quyết định có nhược điểm là **không thể ngoại suy (extrapolate)** mượt khi giá trị `euribor3m` hoặc `nr.employed` dịch chuyển sang vùng mới ở năm 2010 (`min euribor3m = 0.634`, `min nr.employed = 4963.6`). Thêm một mô hình cộng tính/tuyến tính trơn giúp ensemble giữ được xu hướng đơn điệu mượt khi có drift, đồng thời tạo cầu nối giải thích được (interpretability) cho chuyên gia tài chính.

---

## 4. Đề xuất Kiến trúc Ensemble SOTA Mang Tính Đóng Góp Học thuật (Novelty cho Paper)

Nếu chỉ lấy trung bình cộng (Simple Averaging) hoặc Stacking cơ bản của XGBoost + LightGBM + CatBoost, bài báo rất dễ bị nhận xét là *"incremental engineering without methodological novelty"*. Dưới đây là đề xuất kiến trúc **CT-HSE: Calibrated Temporal-Aware Heterogeneous Stacking Ensemble** tích hợp 3 cơ chế nghiên cứu rõ ràng để làm đóng góp cốt lõi của paper:

### 4.1. Không gian Meta-Feature Chuyển đổi Logit + Bất đồng Đa mô hình (Disagreement-Aware Stacking)
Cho $M$ mô hình gốc đa dạng họ $\{f_1, \dots, f_M\}$ cho ra xác suất OOF $\hat{p}_m(x) \in (0, 1)$. Thay vì đưa trực tiếp $\hat{p}_m(x)$ vào tầng Meta-learner, ta xây dựng vector meta-feature giàu thông tin hơn:
1. **Log-Odds Transformation:**
   $$z_m(x) = \text{logit}(\text{clip}(\hat{p}_m(x), \epsilon, 1-\epsilon)) = \ln\frac{\hat{p}_m(x)}{1 - \hat{p}_m(x)}$$
   *Lý do:* Xác suất bị nén phi tuyến ở vùng gần 0 và 1 (đặc biệt khi tỷ lệ dương tính của dữ liệu là ~11%); không gian logit tuyến tính hóa việc kết hợp log-likelihood ratios theo nguyên lý Bayesian log-opinion pool.
2. **Epistemic Disagreement Signal (Độ bất đồng liên họ mô hình):**
   $$\sigma_{\text{cross}}(x) = \text{Std}\big(\{z_1(x), \dots, z_M(x)\}\big), \quad \Delta_{\text{tree-dl}}(x) = |\bar{z}_{\text{GBDT}}(x) - \bar{z}_{\text{DL/TFM}}(x)|$$
   *Giả thuyết khoa học:* Ở các vùng dữ liệu có nhiễu Bayes cao (như 237 nhóm trùng đặc trưng mâu thuẫn nhãn) hoặc vùng drift mới (năm 2010), các họ mô hình khác nhau sẽ bất đồng mạnh ($\sigma_{\text{cross}}$ lớn). Đưa $\sigma_{\text{cross}}(x)$ (cùng một số biến ngữ cảnh vĩ mô trọng yếu như `euribor3m` hoặc `pdays_is_new` — *Context-Gated Stacking*) giúp Meta-learner học được **trọng số động theo ngữ cảnh** (gần với Mixture-of-Experts nhẹ nhưng không bị overfit).

### 4.2. Multi-Objective Caruana Greedy Ensemble Selection (GES) vs. Constrained Logit Stacking
Triển khai và đối chứng 2 cơ chế kết hợp ở Level-2 (đều tối ưu trên OOF hoàn toàn không chạm tập Test):
- **Cơ chế A — Calibrated Greedy Ensemble Selection (GES):** Cải tiến thuật toán Caruana et al. (2004) bằng hàm mục tiêu kép kết hợp ranking và calibration:
  $$\mathcal{L}_{\text{GES}} = -(1-\lambda)\,\text{PR-AUC} + \lambda\,\text{BrierScore}$$
  (lựa chọn lặp có hoàn lại để tạo trọng số nguyên không âm, chống overfit tuyệt đối).
- **Cơ chế B — Non-negative Ridge/Logistic Meta-Learner trên không gian Logit** có ràng buộc $w_m \ge 0$ (giữ tính diễn giải đóng góp của từng họ mô hình).

### 4.3. Cơ chế Thích nghi Prior Shift cho Concept Drift (Điểm nhấn Đăng Bài!)
Đây là **đóng góp lý thuyết cực mạnh** xuất phát trực tiếp từ phát hiện ở Mục 1.2 (tỷ lệ dương tính nhảy từ `4.84%` năm 2008 $\rightarrow$ `19.48%` năm 2009 $\rightarrow$ `52.14%` năm 2010):
- Khi triển khai sang chiến dịch mới (hoặc quý mới), phân phối tiên nghiệm $\pi_{\text{target}} = P_{\text{new}}(y=1)$ thay đổi mạnh so với $\pi_{\text{train}} = P_{\text{train}}(y=1)$, khiến mọi mô hình chưa hiệu chỉnh bị lệch ngưỡng xác suất (ECE tăng vọt).
- Áp dụng **Temperature Scaling + Bayesian Prior-Odds Adjustment** (hoặc thuật toán EM của Saerens–Latinne–Decaestecker trên tập unlabeled batch của chiến dịch mới):
  $$\text{logit}(\hat{p}_{\text{adj}}(y=1|x)) = \frac{\text{logit}(\hat{p}(y=1|x))}{T} + \ln\left(\frac{\pi_{\text{target}}}{1-\pi_{\text{target}}} \cdot \frac{1-\pi_{\text{train}}}{\pi_{\text{train}}}\right)$$
- **Giá trị thực nghiệm:** Bảo toàn thứ tự xếp hạng (ROC-AUC / PR-AUC), đồng thời giảm mạnh **Brier Score & ECE** và giữ vững lợi nhuận ròng khi ra quyết định theo ngưỡng xác suất cố định qua các năm!

---

## 5. Chiến lược Feature Engineering & Xử lý Dữ liệu Chuẩn Xác

Mọi phép biến đổi học tham số (Target Encoding, QuantileTransformer, PCA, Imputation) **bắt buộc fit riêng trên từng tập Train của mỗi fold** để không gây rò rỉ dữ liệu.

1. **Xử lý Sentinel & Missingness có cấu trúc:**
   - Tách `pdays`: tạo `was_previously_contacted = (pdays != 999)` (hoặc `!= -1` ở `bank-full`), thay `999`/`-1` bằng `NaN` cho GBDT hoặc giá trị mã hóa riêng + `log1p(pdays_valid)` cho Neural Nets.
   - Tạo biến cờ đồng khuyết thiếu: `is_loan_profile_unknown = (housing == 'unknown') & (loan == 'unknown')` và `is_default_unknown = (default == 'unknown')`. Giữ `"unknown"` như một category hợp lệ thay vì xóa hay gán mode.
2. **Đặc trưng hành vi tiếp thị (Campaign Dynamics):**
   - `total_contacts = campaign + previous`
   - `campaign_to_prev_ratio = campaign / (previous + 1)` (đo độ "làm phiền" khách hàng trong chiến dịch hiện tại so với quá khứ — tỷ lệ càng cao thường tỷ lệ chuyển đổi càng giảm).
   - `prev_success_intensity = (poutcome == 'success') * log1p(previous)`
3. **Xử lý Đa cộng tuyến & Tách Bạch "Proxy Thời gian":**
   - Biến đổi chu kỳ cho lịch: `month_sin`, `month_cos`, `day_of_week_sin`, `day_of_week_cos`.
   - Nén nhóm macro tương quan cao (`emp.var.rate`, `euribor3m`, `nr.employed`) bằng `macro_pc1` (tùy chọn cho mô hình tuyến tính/neural) hoặc tạo đặc trưng **Macro Regime Shift** (ví dụ `euribor_below_2pct`, độ chênh lệch với mức nền).
   - **Thí nghiệm kiểm soát đặc biệt (Ablation bắt buộc):** So sánh kịch bản **Full Macro (20 biến)** vs. **No-Timestamp-Proxy (bỏ `cons.price.idx` & `cons.conf.idx` hoặc thay bằng xu hướng)** để chứng minh mô hình thực sự học hành vi kinh tế chứ không học thuộc 26 tháng.
4. **Cân bằng lớp (Imbalance Handling) — Nguyên tắc vàng cho Ensemble:**
   - **Không dùng SMOTE bừa bãi** cho pipeline SOTA chính: trên dữ liệu tabular hỗn hợp (categorical + skewed numeric + 237 nhóm mâu thuẫn nhãn), SMOTE thường tạo mẫu tổng hợp phi thực tế và **phá hỏng probability calibration**.
   - Thay vào đó: sử dụng **Focal Loss / Weighted BCE (`scale_pos_weight`)** kết hợp **Post-hoc Calibration (Isotonic / Platt / Temperature Scaling)** và **Threshold Optimization trên OOF** tối ưu MCC hoặc Expected Profit. Đưa SMOTE/ADASYN vào bảng *Ablation Study* để chứng minh bằng số liệu rằng Calibrated Cost-Sensitive Learning vượt trội hơn trên PR-AUC và Brier Score!

---

## 6. Kế hoạch Thực nghiệm & Các Bảng Ablation Đủ Chuẩn Đăng Paper

Để bài báo mang tính thuyết phục cao với cấu trúc chuẩn IMRaD, thiết kế thực nghiệm nên gồm **5 khối thí nghiệm (Experiments & Ablations)**:

| Thí nghiệm | Mục tiêu chứng minh trước Reviewer | Kết quả kỳ vọng |
|---|---|---|
| **Exp 1: Main Benchmark (No `duration`)** | So sánh công bằng 10+ mô hình đơn (LogReg, RF, XGB, LGBM, CatBoost, FT-Transformer, RealMLP, TabM, TabPFN v2, EBM) vs. **CT-HSE Ensemble** trên cả Protocol 1 (Temporal) & Protocol 2 (Group-Deduplicated CV) | CT-HSE đạt SOTA về **PR-AUC, ROC-AUC, Brier Score, ECE**; kiểm định **DeLong / Paired Bootstrap ($p < 0.05$)** |
| **Exp 2: Leakage & Duplicate Audit** | So sánh định lượng: *(a)* Có vs. không `duration`; *(b)* Random CV vs. Deduplicated Group CV vs. Temporal Split | Lượng hóa chính xác mức thổi phồng ảo từ `duration` và từ 26 timestamp proxies (`cons.price.idx`, `cons.conf.idx`) |
| **Exp 3: Homogeneous vs. Heterogeneous Ensemble** | So sánh ghép 3 GBDT (XGB+LGBM+Cat) vs. ghép đa họ (**GBDT + TabM/RealMLP + TabPFN v2 + EBM**) | Chứng minh *Cross-Paradigm Diversity* giảm lỗi tương quan và tăng PR-AUC/Brier rõ rệt hơn chỉ ghép cây |
| **Exp 4: Imbalance & Drift Adaptation Ablation** | So sánh `None` vs. `SMOTE` vs. `Class-weight` vs. `CT-HSE + Prior Shift Adjustment` trên tập test 2010 | Chứng minh SMOTE làm hỏng Brier/ECE; cơ chế Prior Shift Adjustment cải thiện mạnh ECE & Profit trên miền 2010 |
| **Exp 5: Explainability & Business ROI** | **SHAP** (Global summary + phân tích từng phân khúc `poutcome=success`, `student/retired`, `euribor3m`) + **Cumulative Gains / Cost-Benefit Curve** | Chuyển hóa điểm AUC thành giá trị kinh doanh: gọi ít hơn $X\%$ cuộc gọi vẫn thu được $Y\%$ khách hàng gửi tiết kiệm |

---

## 7. Gợi ý Định vị Bài báo (Paper Positioning & Target Venues)

### Đề xuất Tiêu đề (Draft Titles)
1. **Hướng Tabular SOTA & Concept Drift (Thiên về Phương pháp luận ML):**
   > *"Beyond Random Splits and Duration Leakage: Calibrated Cross-Paradigm Ensembling of GBDTs, Deep Tabular Networks, and Foundation Models under Temporal Drift in Bank Telemarketing"*
2. **Hướng Hệ Hỗ trợ Quyết định & Tài chính (Thiên về Ứng dụng DSS/Kinh doanh):**
   > *"Profit-Driven Propensity Modeling for Bank Term Deposit Subscription: A Heterogeneous Calibrated Ensemble Approach with Prior-Shift Adaptation"*

### 3 Đóng góp Chính (Summary of Contributions) cho Phần Introduction
1. **Methodological Audit & Realistic Benchmark:** Chỉ ra và định lượng 4 nguồn sai lệch trong văn liệu UCI Bank Marketing (*duration leakage*, *1,710 nhóm trùng lặp / 237 nhóm mâu thuẫn nhãn*, *26-month proxy leakage* qua `cons.price.idx`/`cons.conf.idx`, và *concept drift 4.84% → 52.14%*), từ đó chuẩn hóa giao thức đánh giá **Temporal + Deduplicated Dual-Protocol**.
2. **Cross-Paradigm Calibrated Ensemble (CT-HSE):** Đề xuất kết hợp đột phá 4 hệ quy chiếu SOTA hiện đại (**GBDTs + TabM/RealMLP + TabPFN v2 + EBM**) trên không gian **Logit + Cross-Paradigm Disagreement**, tích hợp **Multi-Objective GES** và **EM Prior-Shift Adaptation**.
3. **Economic & Explainable Decision Support:** Chứng minh hiệu quả vượt trội không chỉ qua PR-AUC/ROC-AUC/Brier Score (kèm kiểm định thống kê) mà còn qua **SHAP behavioral insights** và **Expected Profit Lift** cho chiến dịch telemarketing thực tế.

### Nơi gửi bài phù hợp (Target Venues)
- **Tạp chí Q1/Q2 (Ứng dụng & Hệ thống thông minh):** *Decision Support Systems* (chính là nơi công bố bản gốc Moro et al., 2014 — rất hợp làm follow-up benchmark paper), *Expert Systems with Applications*, *Applied Soft Computing*, *Knowledge-Based Systems*, *IEEE Access*.
- **Hội nghị / Workshop (Tabular ML):** *NeurIPS / ICML Table Representation Learning (TRL) Workshop*, *ECML-PKDD* (Applied Data Science track), *PAKDD*.

---

## 8. Tài liệu Tham khảo Cốt lõi (Key References)

1. **Moro, S., Laureano, R., & Cortez, P. (2011).** *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology.* ESM'2011 (bộ `bank-full.csv`).
2. **Moro, S., Cortez, P., & Rita, P. (2014).** *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 62, 22–31 (bộ `bank-additional-full.csv`).
3. **Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025).** *Accurate predictions on small data with a tabular foundation model (TabPFN v2).* Nature, 637.
4. **Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025).** *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling.* ICLR 2025.
5. **Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024).** *Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data (RealMLP).* NeurIPS 2024.
6. **Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P., Salinas, D., & Hutter, F. (2025).** *TabArena: A Living Benchmark for Machine Learning on Tabular Data.*
7. **Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004).** *Ensemble Selection from Libraries of Models.* ICML 2004.
8. **Saerens, M., Latinne, P., & Decaestecker, C. (2002).** *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure.* Neural Computation, 14(1), 21–41.
