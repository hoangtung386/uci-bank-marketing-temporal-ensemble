# Hướng dẫn Phân tích Dữ liệu (EDA Playbook) & Ma trận Quyết định Data Processing / Feature Engineering

> **Đối tượng sử dụng:** Đội AI Agent đang phát triển package `bank_sota` (đã có sẵn `src/bank_sota/data/loader.py`, `audit.py`, `features/domain.py`, `features/pipeline_factory.py`).
> **Mục tiêu:** Cung cấp quy trình **viết code phân tích dữ liệu (EDA) có hệ thống**, kèm toàn bộ số liệu tham chiếu thực nghiệm đã kiểm chứng trên `bank_additional_full` và `bank_full`, giúp đội Agent tự động đo lường mọi thuộc tính thống kê rồi **ra quyết định chọn kỹ thuật Data Processing & Feature Engineering tối ưu nhất** (không đoán mò, không tạo feature thừa, không làm hỏng các model nhạy phân phối như `spline_logreg`, `TabM`, `RealMLP` hay `Saerens EM`).

---

## 1. Bối cảnh & Chẩn đoán Nhanh Từ Kết quả Chạy Thử Hiện tại

Kiểm tra nhanh cấu trúc hiện tại của `src/bank_sota/` và kết quả chạy thử tại `artifacts/runs/bank_additional_full_A_T2/metrics.json` cho thấy **3 vấn đề trực tiếp bắt nguồn từ thiếu phân tích phân phối & drift trước khi xử lý dữ liệu**:

1. **`spline_logreg` tụt hiệu năng nặng ở Validation (`ROC-AUC = 0.533`, `PR-AUC = 0.495`) và sụp calibration (`ECE = 0.266`):**
   - *Nguyên nhân:* `pipeline_factory.py` đang đưa thẳng các biến cực lệch (`campaign` skew `4.76`, `previous` skew `3.83`) và `pdays_valid` (khuyết `96.32%`, điền median `6.0` tạo một gai Dirac khổng lồ) vào `StandardScaler` $\to$ `SplineTransformer(knots="uniform")`. Ngoài ra, các biến vĩ mô (`nr.employed`, `euribor3m`, `cons.price.idx`) bị đưa thô dù có đa cộng tuyến $>0.94$ và dịch chuyển ngoài miền ở năm 2010.
2. **Saerens EM (`blend_tscaled_em`) bị sụp về `pi_hat_test = 1.000` (`Brier = 0.479`, `LogLoss = 7.714`):**
   - *Nguyên nhân:* Giả định cốt lõi của Saerens EM là *Label Shift* ($P(x|y)$ bất biến). Nhưng dữ liệu `<=2009` vs `2010` có **Covariate Shift cực đoan** (`KS(nr.employed) = 1.000`, `Adversarial Validation AUC = 1.000`), khiến xác suất đầu ra chưa chuẩn hóa kết hợp dịch chuyển `P(x)` đẩy EM hội tụ cực đoan về `1.0`.
3. **Giữ nguyên `cons.price.idx` & `cons.conf.idx` làm Timestamp Proxy gây nhiễu ngược ở 2010:**
   - Trong `2008` (`y=4.84%`), `cons.price.idx` nằm trong `[92.756, 94.465]`. Năm `2009` giảm xuống `[92.201, 93.075]`. Nhưng sang `2010` (`y=52.14%`), `cons.price.idx` tăng quay lại `[93.369, 94.767]` — **trùng đúng miền năm 2008**! Cây quyết định học thuộc `cons.price.idx` như proxy của năm 2008 sẽ dự đoán sai trên 2010.

**Kết luận:** Trước khi thêm model mới, đội Agent **phải viết module EDA chuẩn hóa** để đo đủ 6 nhóm tín hiệu dưới đây, xuất báo cáo JSON + biểu đồ vào `artifacts/eda/`, rồi áp dụng đúng **Ma trận Quyết định ở Mục 4** để nâng cấp `src/bank_sota/features/`.

---

## 2. Quy trình 6 Bước Viết Code Phân tích Dữ liệu (EDA Pipeline Specification)

Hãy tạo module mới `src/bank_sota/data/eda.py` (kèm lệnh CLI `bank-sota eda --dataset ...` và test tương ứng) thực hiện tuần tự **6 bài kiểm toán định lượng** sau trên **Setting A (loại `duration`)**:

### Bước 1: Kiểm toán Phân phối Biến Số (Univariate Skewness, Outliers & Zero/Sentinel Inflation)
Với mỗi biến số $c \in \text{numeric\_cols} \setminus \{\text{duration}\}$ (riêng `pdays` tách riêng phần hợp lệ $x \neq \text{pdays\_sentinel}$):
- Tính: `min`, `p01`, `p25`, `p50`, `p75`, `p95`, `p99`, `max`, `mean`, `std`, **Skewness**, **Excess Kurtosis**, tỷ lệ `% zeros`, tỷ lệ `% negative` (quan trọng với `balance` ở `bank_full`), và tỷ lệ `% IQR outliers` ($x < Q_1 - 1.5\cdot\text{IQR}$ hoặc $x > Q_3 + 1.5\cdot\text{IQR}$).
- **Quy tắc chẩn đoán tự động trong code:**
  - Nếu $|\text{skew}| > 1.0$ và $x \ge 0$ $\Rightarrow$ gắn cờ `NEEDS_LOG1P_OR_QUANTILE`.
  - Nếu $|\text{skew}| > 1.0$ và có giá trị âm $\Rightarrow$ gắn cờ `NEEDS_SIGNED_LOG_OR_YEOJOHNSON`.
  - Nếu tỷ lệ khuyết/sentinel $> 50\%$ (`pdays` = `96.32%`) $\Rightarrow$ gắn cờ `CATEGORIZE_OR_QUANTILE_SEPARATE_INDICATOR` (tuyệt đối không điền median thô vào `SplineTransformer`!).

**Số liệu tham chiếu đã đo sẵn để kiểm chứng code của Agent:**

| Biến (`bank_additional_full`) | Min / Median / P95 / Max | Skew | Kurtosis | % Outlier (IQR) | Chẩn đoán |
|---|---|---:|---:|---:|---|
| `age` | `17 / 38 / 58 / 98` | `0.78` | `0.79` | `1.14%` | Lệch nhẹ, có cấu trúc **chữ U** theo tuổi |
| `campaign` | `1 / 2 / 7 / 56` | **`4.76`** | **`36.98`** | `5.84%` | Đuôi phải siêu dài $\to$ bắt buộc `log1p` / winsorize P99 cho Linear/DL |
| `previous` | `0 / 0 / 1 / 7` | **`3.83`** | **`20.11`** | `13.66%` | `86.34%` bằng `0` $\to$ tách `has_previous` + `log1p(previous)` |
| `pdays` (hợp lệ, $n=1,515$) | `0 / 6 / 14 / 27` | `1.46` | `2.56` | — | `96.32%` là `999`! Chỉ hợp lệ 3.68% $\to$ không dùng raw median imputation cho spline |
| `balance` *(chỉ có ở `bank_full`)* | `-8019 / 448 / 5768 / 102127` | **`8.36`** | **`140.75`** | `10.46%` | Có giá trị âm + đuôi rất dài $\to$ `signed_log1p` + cờ âm/0 |

---

### Bước 2: Kiểm toán Biến Phân loại & Tần suất Nhãn Hiếm (Cardinality, Rare Levels & Target Association)
Với mỗi biến phân loại $c \in \text{categorical\_cols}$:
- Tính: `cardinality`, danh sách nhãn hiếm (`share < 1%` và `count < 30`), tỷ lệ `"unknown"`, **Cramér's V** với `y`, và **Information Value (IV)** (kèm smoothed Weight of Evidence — WoE).
- **Quy tắc phân biệt Nhãn hiếm Có tín hiệu vs. Nhiễu:**
  - Nếu nhãn có `count < 30` (`default == 'yes'` chỉ có **3 mẫu**; `education == 'illiterate'` có **18 mẫu**) $\Rightarrow$ rủi ro overfit cao với OHE/Target Encoding không làm mịn $\to$ gắn cờ `NEEDS_SMOOTHED_TE_OR_RARE_BIN`.
  - Ngược lại, nếu nhãn `< 1%` nhưng `count >= 100` và tỷ lệ `y` chênh mạnh (`month == 'dec'`: `182` mẫu, `y = 48.90%`; `job == 'unknown'`: `330` mẫu) $\Rightarrow$ **cấm gộp vào `Other`**, phải giữ nguyên!

**Số liệu tham chiếu (`bank_additional_full`):**
- Tín hiệu mạnh nhất (`Cramér's V`): `poutcome` (`0.3205`), `month` (`0.2744`), `job` (`0.1528`), `contact` (`0.1447`), `default` (`0.0994`).
- Tín hiệu biên gần bằng 0: `loan` (`0.0052`), `housing` (`0.0117`), `day_of_week` (`0.0252`) $\to$ Tuy nhiên `housing == 'unknown' & loan == 'unknown'` đồng xuất hiện **990/990 lần (100%)**, nên giữ cờ tương tác đồng khuyết thiếu thay vì xóa biến ngay.

---

### Bước 3: Kiểm toán Phi tuyến & Tương tác Hành vi (Non-Linearity & Monotonicity Profiling)
Kiểm tra tỷ lệ chuyển đổi $P(y=1 \mid x \in \text{bin})$ theo từng phân vị/khoảng để phát hiện **hình dạng hàm phi tuyến** mà mô hình tuyến tính không tự học được:
1. **`age` Profiling (Binning `[0,25,35,45,55,65,120]`):**
   - Thực nghiệm cho thấy đường cong **chữ U cực rõ**: `<=25`: `20.95%` $\to$ `25–35`: `11.72%` $\to$ `35–45`: **`8.51%`** (đáy) $\to$ `45–55`: `8.69%` $\to$ `55–65`: `15.22%` $\to$ **`>65`: `46.85%`**.
   - *Hàm ý FE:* Tạo `age_dist_from_mid = abs(age - 40)` hoặc age splines/buckets cho Linear & Neural.
2. **`campaign` Decay Profiling (`[1, 2, 3, 4-5, 6-10, >10]`):**
   - Giảm đơn điệu mạnh: `1` (`13.04%`) $\to$ `2` (`11.46%`) $\to$ `3` (`10.75%`) $\to$ `4–5` (`8.68%`) $\to$ `6–10` (`6.32%`) $\to$ `>10` (`3.11%`).
   - *Hàm ý FE:* `log1p(campaign)` + `is_first_call = (campaign == 1)` + `campaign_capped_p99`.
3. **`balance` Profiling ở `bank_full` (`<0`, `0`, `0-500`, `500-2k`, `2k-10k`, `>10k`):**
   - `<0`: `5.58%` $\to$ `0`: `8.31%` $\to$ `(0,500]`: `10.25%` $\to$ `(500,2k]`: `13.02%` $\to$ `(2k,10k]`: `16.61%` $\to$ `>10k`: `16.28%` (bão hòa).
   - *Hàm ý FE:* `signed_log1p(balance)` + `is_negative_balance` + `is_zero_balance`.
4. **2-Way Interaction Scan (Tính Mutual Information / $\Delta$ Conversion trên cặp biến):**
   - Kiểm tra các cặp giả thuyết: `(poutcome × contact)`, `(job × age_group)`, `(euribor3m_regime × poutcome)`, `(campaign × previous)`.

---

### Bước 4: Kiểm toán Đa cộng tuyến & Tín hiệu Thông tin (VIF, Correlation Matrix & Mutual Information)
Tính trên tập dữ liệu pre-call:
- Ma trận tương quan Spearman & Pearson cho toàn bộ biến số; tính **VIF (Variance Inflation Factor)** cho từng biến số.
- **Mutual Information (MI)** với `y` (`sklearn.feature_selection.mutual_info_classif`).
- **Kết quả tham chiếu `bank_additional_full`:**
  - Nhóm vĩ mô dính chặt: `corr(emp.var.rate, euribor3m) = 0.9722`, `corr(euribor3m, nr.employed) = 0.9452`, `corr(emp.var.rate, nr.employed) = 0.9070`.
  - Top MI với `y`: `euribor3m` (`0.0718`), `cons.price.idx` (`0.0697`), `cons.conf.idx` (`0.0685`), `nr.employed` (`0.0661`), `emp.var.rate` (`0.0560`), `pdays` (`0.0398`), `poutcome` (`0.0304`), `month` (`0.0264`).

---

### Bước 5: Kiểm toán Độ trôi Dữ liệu theo Thời gian (Covariate Drift, PSI, KS & Adversarial Validation) — **BƯỚC QUAN TRỌNG NHẤT**
Viết hàm `compute_temporal_drift_report(df, split_year=2010)` (và từng cặp năm `2008 vs 2009`, `<=2009 vs 2010`) để tính:
1. **KS-Statistic & PSI (Population Stability Index)** cho từng biến số giữa Train (`<=2009`) và Test (`2010`).
2. **TVD (Total Variation Distance)** cho từng biến phân loại giữa `<=2009` và `2010`.
3. **Adversarial Validation (Train 5-fold LightGBM phân biệt `is_2010 = 1` vs `0`)** và xuất **Feature Importance của Adversarial Classifier**.

**Số liệu tham chiếu đã đo — Giải mã hoàn toàn hiện tượng ở `metrics.json`:**
- **Adversarial Validation AUC (`<=2009` vs `2010`) = `1.00000`** (khi giữ biến vĩ mô) và **`0.94007`** (ngay cả khi bỏ toàn bộ 5 biến vĩ mô!).
- **KS Drift (`<=2009` vs `2010`):**
  - `nr.employed`: **`KS = 1.000`** (tách biệt hoàn toàn: 2008 là `[5176.3, 5228.1]`, 2009 là `[5017.5, 5099.1]`, 2010 là `[4963.6, 5008.7]`!).
  - `euribor3m`: **`KS = 0.946`**
  - `emp.var.rate`: **`KS = 0.708`**
  - `cons.price.idx`: **`KS = 0.572`** (và như đã chỉ ra: giá trị năm 2010 quay trùng về dải năm 2008!).
  - `previous`: **`KS = 0.478`** (`TVD(poutcome) = 0.4777`, `TVD(month) = 0.3692`, `TVD(job) = 0.2621`).

> **Ý nghĩa quyết định cho Agent:** Bất kỳ feature hay mô hình nào bám chặt vào giá trị tuyệt đối của `nr.employed` hoặc nhận diện mốc tháng từ `cons.price.idx` / `cons.conf.idx` sẽ bị **vỡ ngoài phân phối** khi chuyển sang năm 2010. Đồng thời, vì `Adversarial AUC = 1.000` (Covariate Shift nặng), không được chạy vanilla Saerens EM không kiểm soát trên toàn tập test 2010 mà phải có **damping / shrinkage hoặc prior estimation ổn định**.

---

### Bước 6: Kiểm toán Cận trên Bayes & Phân tích Lỗi Nhãn Mâu thuẫn (Aleatoric Noise Audit)
- Phân tích sâu **237 nhóm trùng lặp mâu thuẫn nhãn** (`audit.py` đã đếm được số nhóm): tính **tỷ lệ Bayes tối đa khả dĩ (empirical Bayes ceiling)** trên dữ liệu không có `duration`, đồng thời kiểm tra nhóm 237 xung đột đó tập trung ở những giá trị nào (thường là gọi lại nhiều lần cùng một khách hàng trong cùng tháng).

---

## 3. Cấu trúc Output của Module EDA Cần Code

Khi chạy `bank-sota eda --dataset bank_additional_full`, code phải sinh ra thư mục `artifacts/eda/{dataset}/`:
1. `eda_summary.json`: Chứa toàn bộ thống kê 6 bước (univariate stats, rare categories, Cramér's V, IV, MI, VIF, KS/PSI/TVD drift, Adversarial AUC + top adversarial features, Bayes ceiling).
2. `feature_recommendations.json`: Danh sách quy tắc tự động sinh ra từ ngưỡng kiểm toán (ví dụ cột nào cần `log1p`, cột nào là `timestamp_proxy_suspect`, cột nào bị `zero_overlap_drift`).
3. Các biểu đồ chẩn đoán (`.png`, 150–300 DPI):
   - `01_numeric_distributions_skew.png` (raw vs `log1p`/`quantile`).
   - `02_nonlinear_conversion_profiles.png` (`age`, `campaign`, `euribor3m`, `balance`).
   - `03_macro_correlation_and_year_trajectories.png` (biểu đồ đường 26 tháng của 5 biến vĩ mô & tỷ lệ `y`).
   - `04_temporal_drift_ks_tvd_adversarial.png` (thanh ngang KS/TVD và top Adversarial Features).

---

## 4. Ma trận Quyết định: Từ Kết quả EDA $\to$ Data Processing & Feature Engineering Tối ưu

Sau khi module EDA chạy xong và xác nhận các tín hiệu trên, đội Agent **bắt buộc ánh xạ 1–1** sang nâng cấp `src/bank_sota/features/domain.py` và `src/bank_sota/features/pipeline_factory.py` theo bảng chuẩn sau:

| Phát hiện từ EDA | Vấn đề nếu xử lý ngây thơ | Kỹ thuật Processing & Feature Engineering Tối ưu (Áp dụng theo Nhánh Model) |
|---|---|---|
| `campaign` (`skew=4.76`), `previous` (`skew=3.83–41.85`), `balance` (`skew=8.36`, có số âm) | `StandardScaler` + `SplineTransformer` bị méo bởi ngoại lai; Neural MLP hội tụ kém | • **Domain:** Thêm `log1p_campaign`, `log1p_previous`, `signed_log1p_balance`, `is_first_campaign_call`, `has_previous_contact`, `is_negative_balance`, `is_zero_balance`.<br>• **Pipeline Linear/Spline/DL:** Bắt buộc `Winsorizer(0.005, 0.995)` hoặc `QuantileTransformer(output_distribution="normal")` (fit trên Train only!) **trước** `StandardScaler` / `SplineTransformer`. |
| `pdays` có `96.32%` là sentinel (`999`/`-1`); phần hợp lệ chỉ chiếm `3.68%` | Điền median (`6.0`) vào `96.32%` dòng rồi đưa vào `SplineTransformer` tạo gai giả khổng lồ | • Tách **2 biến trực giao**: `was_previously_contacted` (0/1) và **binned recency** (`pdays_bucket`: `never`, `0-3d`, `4-7d`, `8-14d`, `15d+` hoặc `inv_pdays = 1/(1+pdays_valid)` với `0` khi chưa từng liên hệ!). **Không** dùng raw `pdays_valid` đưa qua `SimpleImputer(median)` cho Spline/Linear! |
| `age` có hình dạng **chữ U cực mạnh** (`21%` ở `<=25`, `8.5%` ở `35–45`, `47%` ở `>65`) | Logistic/Linear chỉ học đơn điệu tăng hoặc giảm | • Thêm `age_dist_from_40 = abs(age - 40)`, `age_is_young = (age <= 25)`, `age_is_senior = (age >= 60)`, và giữ `SplineTransformer` riêng cho `age` (không áp cho biến nhị phân/cờ!). |
| `housing` & `loan` đồng khuyết thiếu `990/990` lần; `default=yes` chỉ có `3` dòng | Xóa `"unknown"` làm mất phân tầng; OHE trên `default=yes` (3 mẫu) gây overfit | • Giữ `"unknown"` làm giá trị hợp lệ + cờ `is_loan_profile_unknown`, `is_default_unknown`.<br>• Với biến phân loại cho **Linear/DL**: dùng `OneHotEncoder(min_frequency=30)` (gộp hiếm `<30` mẫu như `default=yes`, `education=illiterate`) + **Out-of-Fold Smoothed Target Encoding** (`TargetEncoder(smooth="auto")` fit trong fold). **Không** gộp `month='dec'` (182 mẫu, conversion `48.9%`). |
| Đa cộng tuyến Macro (`r > 0.90–0.97`) + `cons.price.idx` quay đầu năm 2010 + `KS(nr.employed) = 1.000` | Cây học thuộc 26 mốc tháng qua `cons.price.idx`/`cons.conf.idx`; Linear đảo dấu hệ số vì đa cộng tuyến; OOD 2010 vỡ | • **Tạo 2 Feature Regimes rõ ràng trong Config (để làm Ablation Study!):**<br>  1. `full_macro_clean`: Giữ biến vĩ mô nhưng thêm `macro_pc1` (SVD fit trên train từ `emp.var.rate`, `euribor3m`, `nr.employed`), `euribor_low_regime = (euribor3m < 2.0)`.<br>  2. `drift_robust` (khuyên dùng cho T2): **Loại bỏ `cons.price.idx` & `cons.conf.idx`** (26-month timestamp proxies gây nhiễu ngược năm 2010), giữ `euribor3m` & `emp.var.rate`, đồng thời thêm biến tương tác không trôi (*client-only interactions*: `poutcome × contact`, `poutcome × is_senior`, `job_tier`).<br>• **Pipeline Linear/Spline:** Chỉ đưa `macro_pc1` (1–2 thành phần trực giao) qua Spline, không chạy Spline trên cả 5 biến macro dính chùm! |
| Tương tác hành vi mạnh (`poutcome`, `contact`, `month`, `campaign`) | Mô hình tuyến tính & MLP nông bỏ sót tương tác bậc 2 | • Tạo tương tác đã kiểm chứng ý nghĩa thống kê:<br>  - `is_poutcome_success = (poutcome == "success")`<br>  - `is_high_season_month = month.isin(["mar", "sep", "oct", "dec"])` *(lưu ý kiểm tra có leak temporal không ở Protocol 1!)*<br>  - `cellular_and_prev_success = (contact == "cellular") & (poutcome == "success")`<br>  - `campaign_fatigue = np.log1p(campaign) / (1.0 + np.log1p(previous))` |
| `Adversarial AUC = 1.000` (`<=2009` vs `2010`) khiến **Saerens EM** sụp về `1.0` | EM giả định $P(x|y)$ không đổi nhưng thực tế $P(x)$ trôi hoàn toàn | • Trong `calibration.py`: Thêm **Damped/Clipped EM** ($\hat{\pi} \in [\pi_{\min}, \pi_{\max}]$ hoặc $\alpha$-damping $\pi^{(s+1)} = (1-\alpha)\pi^{(s)} + \alpha \bar{p}^{(s)}$) **hoặc** chạy **Temporal Sample Weighting** ($w_i = \exp(\beta \cdot \text{time\_id})$ hoặc trọng số nghịch đảo từ Adversarial Classifier clipped $[0.2, 5.0]$) trên tập Train để mô hình thích nghi với phân phối gần nhất! |

---

## 5. Tiêu chuẩn Nghiệm thu Sau khi Nâng cấp EDA & Feature Engineering

Sau khi hoàn thiện module EDA và cập nhật `features/`, đội Agent phải chạy kiểm chứng lại trên **cả Protocol 1 (T2: 2010 OOT) và Protocol 2 (5-Fold Group CV)** và xác nhận đạt 4 tiêu chí sau:

1. **Tất cả `tests/unit/` (đặc biệt `test_fit_on_train_only.py` và `test_no_leakage_splits.py`) PASS 100%** sau khi thêm các transformer mới (`QuantileTransformer`, `TargetEncoder`, `MacroPCA`, `Winsorizer`).
2. **`spline_logreg` thoát khỏi trạng thái sụp đổ trên Validation** (`Val ROC-AUC` phải tăng rõ rệt từ `0.533` lên tiệm cận nhóm cây/tuyến tính chuẩn, chứng minh việc sửa `pdays_valid` + `log1p` + `QuantileTransformer` + bỏ đa cộng tuyến cho spline có tác dụng thực).
3. **`blend_tscaled_em` không còn sụp về `pi_hat_test = 1.0` (`Brier = 0.479`)**, Brier Score và ECE sau hiệu chỉnh phải **tốt hơn hoặc bằng** mô hình tốt nhất chưa hiệu chỉnh.
4. **Có bảng Ablation so sánh trực tiếp:** `Raw/V1 Features` vs. `EDA-Driven V2 Features` vs. `Drift-Robust (No Macro Timestamp Proxies)` trên cả **Protocol 1** và **Protocol 2**.
