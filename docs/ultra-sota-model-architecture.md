# Kiến trúc Mô hình Siêu Phức hợp Hướng SOTA: `H²-CTMoE` (Hierarchical Hybrid Cross-Paradigm Context-Gated Temporal-Adaptive Mixture-of-Experts)

> **Mục tiêu tài liệu:** Đặc tả kiến trúc mô hình và thuật toán ensemble ở mức độ chuyên sâu nhất cho bài toán **UCI Bank Marketing (`bank-additional-full.csv` & `bank-full.csv`)**, kết hợp **5 hệ quy chiếu học máy bảng hiện đại nhất (2024–2026)** cùng cơ chế **Context-Gated Mixture-of-Experts**, **Epistemic Disagreement Modeling**, **Retrieval-Augmented Foundation Inference**, và **EM Prior-Shift Adaptation**. Tài liệu cung cấp đầy đủ công thức toán học, cấu trúc từng tầng, hàm mất mát và cơ chế chống quá khớp (*anti-overfitting guardrails*) để đẩy hiệu năng thực nghiệm (PR-AUC, ROC-AUC, Brier Score, Expected Profit) lên ngưỡng SOTA.

---

## 1. Động lực Lý thuyết: Tại sao Ensemble Thông thường Chưa Đạt SOTA Trên Tập Dữ liệu Này?

Dựa trên kết quả kiểm toán dữ liệu thực nghiệm, bài toán dự đoán đăng ký tiền gửi (`y ∈ {0, 1}`, không dùng `duration`) chứa **4 lực cản cấu trúc đồng thời** mà bất kỳ kiến trúc đơn lẻ hoặc *tree-only ensemble* nào cũng gặp trần hiệu năng:

1. **Ranh giới hỗn hợp (Axis-Aligned vs. Smooth Manifold):** Các biến hành vi (`poutcome == success`, `pdays == 999`, `contact == cellular`) tạo ranh giới phân mảnh dạng bậc thang (thế mạnh của **GBDT**), trong khi bộ biến vĩ mô liên tục (`euribor3m`, `nr.employed`, `age`) có xu hướng đơn điệu/phi tuyến trơn (thế mạnh của **TabM / RealMLP / GAM**).
2. **Độ trôi phân phối thời gian & Prior Shift ($4.84\% \to 19.48\% \to 52.14\%$):** Cây quyết định không thể ngoại suy mượt ngoài biên giá trị lịch sử (`euribor3m` giảm xuống `0.634` ở năm 2010), và mọi mô hình tĩnh đều bị lệch xác suất hậu nghiệm khi $P_t(y=1)$ thay đổi theo chế độ kinh tế.
3. **Ngữ cảnh cục bộ & Hồ sơ lặp (1,710 nhóm trùng lặp, 237 nhóm mâu thuẫn nhãn):** Cần cơ chế **Retrieval / In-Context Learning** (như **TabPFN v2** & **TabR-style kNN retrieval**) để tận dụng láng giềng gần nhất theo thời gian thực và lượng hóa bất định ngẫu nhiên (*aleatoric uncertainty*).
4. **Cạnh tranh giữa Ranking và Calibration:** Mất cân bằng lớp `1:7.88` khiến các mô hình tối ưu thuần `LogLoss` thường đánh giá thấp xác suất vùng dương, còn các phương pháp oversampling như SMOTE lại phá vỡ *probability calibration*.

Kiến trúc **`H²-CTMoE`** được thiết kế để giải quyết trực diện cả 4 lực cản trên qua **4 tầng (Tiers)** liên kết chặt chẽ.

---

## 2. Sơ đồ Kiến trúc Tổng thể `H²-CTMoE`

```mermaid
flowchart TB
    X["Input x = (x_num, x_cat, x_macro, x_missing_mask)"] --> T0

    subgraph T0["TIER 0: Dual-Stream Representation & Temporal-Regime Encoding"]
        T0A["Stream A (Tree-Native):<br/>Sentinel NaN + Co-missing Flags +<br/>Campaign Ratios + Native Cats"]
        T0B["Stream B (Neural / Continuous):<br/>PLE + Periodic Fourier Embeddings +<br/>OOF Target Encoding + Quantile-Normal"]
        T0C["Regime Context Vector c(x):<br/>Macro Orthogonal PC1, Regime Flags,<br/>Missingness Signature, Contact History"]
    end

    T0A --> E_GBDT
    T0A & T0B --> E_TFM
    T0B --> E_DL
    T0A & T0B --> E_GLS

    subgraph T1["TIER 1: Cross-Paradigm 5-Family Expert Zoo (Out-of-Fold Logits)"]
        E_GBDT["1. Multi-Loss GBDTs<br/>• CatBoost (Ordered + Oblivious)<br/>• LightGBM (GOSS + Focal/BCE)<br/>• XGBoost (Hist + L1/L2)"]
        E_DL["2. Modern Deep Tabular<br/>• TabM (ICLR 2025: k=32 BatchEnsemble + PLE)<br/>• RealMLP (NeurIPS 2024: PBLD + SWA)<br/>• TabR-MLP / FT-Transformer (Attention + kNN)"]
        E_TFM["3. Foundation In-Context Models<br/>• Global Bagged TabPFN v2 (16x Stratified Context)<br/>• Local Retrieval TabPFN v2 (kNN-4096 Context)<br/>• TabICL (Full-Context TFM)"]
        E_GLS["4. Smooth Extrapolators<br/>• EBM (GA²M Pairwise)<br/>• Spline-ElasticNet"]
    end

    E_GBDT & E_DL & E_TFM & E_GLS --> MF

    subgraph T2["TIER 2: Uncertainty-Aware Context-Gated MoE Meta-Learner"]
        MF["Meta-Feature Tensor Φ(x):<br/>• Expert Logits z_m(x) + Rank Percentiles r_m(x)<br/>• Epistemic Variance σ²_within, σ²_between, Δ_tree-dl<br/>• TabM Internal Head Std σ_tabm(x)"]
        T0C --> GATE["Context Gating Network<br/>g(c(x)) = Softmax(W_g·c(x)/τ_g)"]
        MF --> GATE
        GATE --> MOE["Gated Log-Opinion Pool<br/>z_moe(x) = Σ g_m(c(x))·(α_m z_m + β_m)<br/>+ Regularized Residual δ(Φ(x))"]
        MF --> GES["Multi-Objective Caruana GES<br/>min -(1-λ)PR-AUC + λ·Brier"]
        MOE & GES --> BLEND["Convex Fusion:<br/>z_L2(x) = η·z_moe(x) + (1-η)·z_ges(x)"]
    end

    subgraph T3["TIER 3: Drift Adaptation, Calibration & Cost-Sensitive Policy"]
        BLEND --> TS["Temperature Scaling (1/T)"]
        TS --> EM["Saerens–Latinne–Decaestecker<br/>EM Prior-Shift Adaptation (Batch π_target)"]
        EM --> POL["Uncertainty-Aware Decision Policy<br/>E[Profit(x)] - γ·σ_epi(x) > τ*"]
    end
```

---

## 3. Đặc tả Chi tiết Từng Tầng Kiến trúc

### 3.1. Tier 0: Dual-Stream Representation & High-Frequency Embeddings
Để cả cây quyết định lẫn mạng neural đều khai thác tối đa cấu trúc bảng hỗn hợp, dữ liệu đầu vào đi qua 2 luồng biểu diễn song song (mọi tham số `fit` cô lập theo fold):

1. **Stream A (Tree-Native & Structural Missingness):**
   - Phân tách biến sentinel `pdays`: tạo cờ nhị phân $I_{\text{prev}} = \mathbb{I}(\text{pdays} \neq 999)$ và giữ `pdays_valid` ở dạng `NaN` khi chưa từng liên hệ (giúp XGBoost/LightGBM học hướng rẽ mặc định cho `NaN`).
   - Mã hóa khuyết thiếu có cấu trúc: `is_loan_co_missing = (housing == 'unknown') & (loan == 'unknown')` (bắt chính xác cụm 990 hồ sơ đồng khuyết thiếu) và `is_default_unknown`.
   - Biến động lực tiếp thị phi tuyến: `contact_intensity = campaign / (previous + 1)`, `prev_success_score = (poutcome == 'success') * log1p(previous)`, và chu kỳ thời gian `(sin/cos month, sin/cos day_of_week)`.

2. **Stream B (Neural High-Frequency Numerical Embeddings — Bắt ngưỡng sắc nét như Cây):**
   Mạng MLP thông thường gặp hiện tượng *spectral bias* (khó học các bước nhảy gắt trên biến số như `euribor3m < 1.5` hay `age ∈ [20, 25]` của sinh viên và `age > 60` của người nghỉ hưu). Do đó, Stream B dùng **2 cơ chế nhúng biến số SOTA**:
   - **Piecewise Linear Embeddings (PLE)** (Gorishniy et al., 2022/2025): Chia mỗi biến số $x_j$ thành $B_j$ khoảng phân vị (hoặc khoảng theo cây quyết định nông huấn luyện trên fold-train), ánh xạ $x_j \mapsto e^{\text{PLE}}_j(x_j) \in \mathbb{R}^{B_j}$ với các thành phần nội suy tuyến tính từng đoạn trong $[0, 1]$.
   - **Periodic Fourier Embeddings:**
     $$e^{\text{Per}}_j(x_j) = \big[\sin(2\pi c_{j,1} x_j), \cos(2\pi c_{j,1} x_j), \dots, \sin(2\pi c_{j,k} x_j), \cos(2\pi c_{j,k} x_j)\big]$$
     với tần số học được $c_{j,r} \sim \mathcal{N}(0, \sigma^2_{\text{freq}})$.
   - **Latent Macro Orthogonalization:** Do `emp.var.rate`, `euribor3m`, `nr.employed` tương quan $> 0.90$, dùng SVD/PCA trên tập train để tạo 2 thành phần trực giao `(macro_pc1, macro_pc2)` riêng cho nhóm Neural/Linear nhằm ổn định gradient.

---

### 3.2. Tier 1: Hệ sinh thái 5 Họ Mô hình Dị thể (Cross-Paradigm Expert Zoo)

Tầng 1 gồm **10–11 mô hình nền tảng** thuộc **4 hệ quy chiếu tính toán hoàn toàn khác nhau**, đảm bảo ma trận sai số $e_m(x) = y - \hat{p}_m(x)$ giữa các họ có độ tương quan thấp:

#### Họ 1: Multi-Loss Gradient Boosted Decision Trees (3–4 Experts)
- **Expert 1.1 — CatBoost-Ordered:** Dùng *Ordered Target Statistics* trên biến phân loại + *Oblivious Trees* (`depth=6–8`). Đặc biệt mạnh ở Protocol 1 (Temporal) nhờ giảm *prediction shift* khi mã hóa `job`, `education`, `month`, `poutcome`.
- **Expert 1.2 — LightGBM-Leafwise (LogLoss) & LightGBM-Focal:** Chạy song song 2 biến thể hàm mất mát: Binary LogLoss chuẩn (để giữ calibration) và **Focal Loss** ($\gamma = 1.5, \alpha = 0.75$) để tập trung gradient vào các mẫu biên khó phân biệt trong 11.27% lớp dương.
- **Expert 1.3 — XGBoost-Hist-Regularized:** Cây *depth-wise* (`tree_method='hist'`, `enable_categorical=True`), áp dụng `colsample_bylevel` và `colsample_bytree` mạnh (`0.5–0.7`) nhằm buộc các cây sử dụng luân phiên giữa nhóm biến cá nhân (`age`, `job`, `poutcome`) và nhóm vĩ mô (`nr.employed`, `euribor3m`), chống lệ thuộc vào timestamp proxy.

#### Họ 2: Modern Deep Tabular Networks (3 Experts)
- **Expert 2.1 — TabM (Gorishniy et al., ICLR 2025):**
  - Kiến trúc *Parameter-Efficient BatchEnsemble* chia sẻ phần lớn ma trận trọng số $W^{(\ell)}$ nhưng sở hữu $k = 32$ vector điều biến riêng $\{r_i^{(\ell)}, s_i^{(\ell)}\}_{i=1}^{32}$:
    $$h_i^{(\ell+1)} = \phi\Big(\big((h_i^{(\ell)} \odot r_i^{(\ell)}) W^{(\ell)}\big) \odot s_i^{(\ell)} + b_i^{(\ell)}\Big)$$
  - Đầu ra của TabM vừa cho trung bình logit $\bar{z}_{\text{TabM}}(x) = \frac{1}{k}\sum_{i=1}^k z_i(x)$, vừa cung cấp **độ bất đồng nội tại** $\sigma_{\text{TabM}}(x) = \text{Std}_i(z_i(x))$ đẩy thẳng lên Tier 2!
- **Expert 2.2 — RealMLP (Holzmüller et al., NeurIPS 2024):**
  - Kết hợp *PBLD (Periodically Biased Linear DenseNet)* embeddings, *Learnable Scaling Layer*, hàm kích hoạt SELU/Mish + Dropout có cấu trúc, huấn luyện bằng **Cosine Annealing + Stochastic Weight Averaging (SWA)** trên 5 checkpoint cuối để làm phẳng bề mặt mất mát (rất tốt khi chuyển từ 2009 sang 2010).
- **Expert 2.3 — Retrieval-Augmented Tabular Attention (`TabR-Light` / `FT-Transformer`):**
  - Thay vì chỉ xét từng dòng độc lập, cơ chế **kNN-Attention Retrieval** truy vấn $K=64$ hồ sơ gần nhất trong *fold-train memory bank* theo không gian nhúng (dùng khoảng cách $L_2$ có trọng số trên biến khách hàng & lịch sử `poutcome`), tổng hợp nhãn $y_j$ của láng giềng qua Softmax Attention trước khi đi qua Residual MLP. Cơ chế này mô hình hóa trực tiếp xác suất thực nghiệm của 1,710 cụm hồ sơ lặp và 237 cụm mâu thuẫn nhãn!

#### Họ 3: Tabular Foundation Models — In-Context Learning (2–3 Experts)
- **Expert 3.1 — Global Stratified-Bagged TabPFN v2 (Hollmann et al., Nature 2025):**
  - Vì `bank-additional-full.csv` có 41,188 dòng (vượt cửa sổ ngữ cảnh tối ưu ~10,000 dòng của TabPFN v2 chuẩn), xây dựng ensemble $B = 16$ lần lấy mẫu phân tầng (*stratified context bags*, mỗi bag $N_{\text{ctx}} = 8,192$ giữ nguyên tỷ lệ `y` hoặc tạo lớp cân bằng kèm hiệu chỉnh prior-odds). Trung bình logit qua 16 bag cho xác suất hậu nghiệm toàn cục mượt mà dựa trên *synthetic causal prior*.
- **Expert 3.2 — Local Regime-Retrieval TabPFN v2 (`kNN-TabPFN`):**
  - Với mỗi batch dữ liệu test (hoặc từng tháng kiểm thử), truy vấn **$K = 4,096$ mẫu huấn luyện gần nhất** trong không gian chuẩn hóa `(macro + client_profile)` làm *in-context support set* cho TabPFN v2. Điều này giúp TabPFN v2 thích nghi tức thì với chế độ lãi suất thấp gần nhất (ví dụ cuối 2009 khi dự đoán 2010) mà không bị nhiễu bởi hàng chục nghìn mẫu lãi suất cao của năm 2008.
- **Expert 3.3 — TabICL (Large-Context Tabular Foundation Model):**
  - Hỗ trợ đưa trực tiếp ngữ cảnh lớn hơn ($30k+$ dòng) vào transformer phân cấp theo cột và hàng, đối chiếu bổ sung cho TabPFN v2.

#### Họ 4: Smooth Extrapolation & Glassbox Models (2 Experts)
- **Expert 4.1 — EBM (Explainable Boosting Machine - GA²M):** Học hàm cộng tính $f(x) = \beta_0 + \sum_j f_j(x_j) + \sum_{j<k} f_{jk}(x_j, x_k)$ mượt, giải thích trực quan bằng đồ thị đóng góp từng biến.
- **Expert 4.2 — Spline-ElasticNet Logistic Regression:** Mô hình tuyến tính trên B-splines giúp neo giữ xu hướng tuyến tính khi gặp giá trị vĩ mô ngoài miền lịch sử.

---

### 3.3. Tier 2: Context-Gated Mixture-of-Experts Meta-Learner & Uncertainty Fusion

Đây là **lõi sáng tạo toán học chính** của mô hình `H²-CTMoE`, thay thế hoàn toàn phép trung bình tuyến tính tĩnh $w^\top \hat{p}$:

#### Bước 1: Xây dựng Tensor Đặc trưng Tầng Meta $\Phi(x)$
Với mỗi mẫu $x$, từ $M$ mô hình gốc ở Tier 1 cho ra xác suất OOF $\hat{p}_m(x)$, ta trích xuất 4 nhóm tín hiệu:
1. **Log-Odds Vector:** $z_m(x) = \ln\frac{\text{clip}(\hat{p}_m(x), \epsilon, 1-\epsilon)}{1 - \text{clip}(\hat{p}_m(x), \epsilon, 1-\epsilon)}$
2. **Rank-Normalized Quantile Vector:** $r_m(x) = \frac{\text{rank}(\hat{p}_m(x))}{N + 1} \in (0, 1)$ (giúp chuẩn hóa khi một họ mô hình có biên độ logit rộng hơn họ khác).
3. **Phân rã Bất định Nhận thức (Epistemic Uncertainty Decomposition):**
   - Độ bất đồng toàn cục: $\sigma_{\text{total}}(x) = \text{Std}_{m=1..M}\big(z_m(x)\big)$
   - Độ bất đồng liên họ (*Inter-Paradigm Divergence*):
     $$\Delta_{\text{GBDT-DL}}(x) = |\bar{z}_{\text{GBDT}}(x) - \bar{z}_{\text{DL}}(x)|, \quad \Delta_{\text{GBDT-TFM}}(x) = |\bar{z}_{\text{GBDT}}(x) - \bar{z}_{\text{TFM}}(x)|$$
   - Độ bất đồng nội tại của TabM: $\sigma_{\text{TabM}}(x)$.
4. **Vector Ngữ cảnh Chế độ $c(x)$ (5–6 biến nén, chống overfit):**
   `[euribor3m_scaled, was_previously_contacted, poutcome_is_success, is_missing_profile, campaign_log]`

#### Bước 2: Mạng Cổng Ngữ cảnh (Context-Gated Log-Opinion Pool)
Thay vì tin tưởng cùng một bộ trọng số cho mọi khách hàng, mạng cổng $g_\theta(c(x))$ phân bổ trọng số động theo từng phân khúc và chế độ vĩ mô:
$$g_m(c(x)) = \frac{\exp\big((W_g c(x) + b_g)_m / \tau_g\big)}{\sum_{j=1}^M \exp\big((W_g c(x) + b_g)_j / \tau_g\big)}$$
Logit kết hợp có điều kiện:
$$z_{\text{moe}}(x) = \sum_{m=1}^{M} g_m(c(x)) \cdot \big(\alpha_m z_m(x) + \beta_m\big) + \delta_\psi\big(\text{concat}[z(x), r(x), \sigma_{\text{total}}(x), \Delta(x)]\big)$$
trong đó $\delta_\psi(\cdot)$ là một nhánh residual tuyến tính/MLP nông (1 lớp ẩn $d=16$, Dropout $0.3$, Weight Decay mạnh $\lambda_2 = 10^{-2}$) học hiệu chỉnh phi tuyến nhỏ khi các họ mô hình mâu thuẫn mạnh ($\sigma_{\text{total}}(x)$ cao).

#### Bước 3: Tối ưu Đa mục tiêu & Trộn Lồi Bảo toàn (Convex Fusion với Multi-Objective GES)
Hàm mất mát huấn luyện tầng Meta kết hợp **Weighted BCE + Brier Calibration + Entropy Regularization của Cổng** (tránh cổng sụp đổ chỉ chọn 1 expert):
$$\mathcal{L}_{\text{meta}} = \text{BCE}_{\text{weighted}}\big(\sigma(z_{\text{moe}}(x)), y\big) + \lambda_{\text{brier}} \big(\sigma(z_{\text{moe}}(x)) - y\big)^2 - \lambda_{\text{ent}} \mathcal{H}\big(g(c(x))\big) + \lambda_{\text{reg}}\|\theta, \psi\|_2^2$$
Song song, ta chạy **Multi-Objective Caruana Greedy Ensemble Selection (GES)** (chọn có hoàn lại $K=100$ bước trên OOF để cực tiểu hóa $-(1-\lambda)\text{PR-AUC} + \lambda\text{Brier}$), thu được $z_{\text{ges}}(x)$. Cuối cùng trộn lồi:
$$z_{\text{L2}}(x) = \eta \cdot z_{\text{moe}}(x) + (1 - \eta) \cdot z_{\text{ges}}(x), \quad \eta \in [0, 1] \text{ chọn trên Nested Val}$$
> *Tại sao bước trộn lồi $\eta$ lại quan trọng?* Nếu gặp kịch bản drift cực đoan mà mạng cổng bị lệch nhẹ, nhánh GES bảo toàn tính chất *convex hull* của các mô hình tốt nhất để đảm bảo hiệu năng tối thiểu luôn đạt đỉnh.

---

### 3.4. Tier 3: Temperature Scaling, EM Prior-Shift Adaptation & Cost-Sensitive Policy

1. **Temperature Scaling ($T > 0$):** Tối ưu $T$ bằng L-BFGS trên tập Validation OOT (hoặc OOF) để cực tiểu hóa Negative Log-Likelihood:
   $$\hat{p}_{\text{cal}}(x) = \sigma\left(\frac{z_{\text{L2}}(x)}{T}\right)$$
2. **Saerens–Latinne–Decaestecker EM Prior-Shift Adaptation (Xử lý Drift 2008 $\to$ 2010):**
   Khi nhận một chiến dịch mới $\mathcal{D}_{\text{target}}$ chưa có nhãn (chỉ có features), giả sử phân phối điều kiện $P(x|y)$ ổn định hơn phân phối biên $P(y)$, thuật toán EM lặp đến khi hội tụ ($s = 0, 1, 2, \dots$):
   - Khởi tạo $\hat{\pi}^{(0)} = \pi_{\text{train}}$.
   - **E-step (cập nhật xác suất hậu nghiệm cho từng mẫu $i \in \mathcal{D}_{\text{target}}$):**
     $$\hat{p}_i^{(s)} = \frac{\frac{\hat{\pi}^{(s)}}{\pi_{\text{train}}} \hat{p}_{\text{cal}}(x_i)}{\frac{\hat{\pi}^{(s)}}{\pi_{\text{train}}} \hat{p}_{\text{cal}}(x_i) + \frac{1 - \hat{\pi}^{(s)}}{1 - \pi_{\text{train}}}\big(1 - \hat{p}_{\text{cal}}(x_i)\big)}$$
   - **M-step (cập nhật ước lượng tỷ lệ tiên nghiệm mới của chiến dịch):**
     $$\hat{\pi}^{(s+1)} = \frac{1}{|\mathcal{D}_{\text{target}}|}\sum_{i \in \mathcal{D}_{\text{target}}} \hat{p}_i^{(s)}$$
   Thường hội tụ sau $< 20$ vòng lặp (< 5 mili-giây!), đưa xác suất dự đoán khớp chính xác với bối cảnh tỷ lệ chuyển đổi mới của chiến dịch.
3. **Chính sách Ra quyết định Nhạy Chi phí & Bất định (Uncertainty-Penalized Profit Policy):**
   Thay vì ngưỡng cứng $0.5$, xếp hạng khách hàng theo **Risk-Adjusted Expected Net Profit**:
   $$\text{Score}_{\text{call}}(x) = \hat{p}_{\text{final}}(x) \cdot R - c - \gamma_{\text{risk}} \cdot \sigma_{\text{epi}}(x)$$
   (trong đó $R$: lợi nhuận kỳ vọng khi mở sổ tiết kiệm; $c$: chi phí cuộc gọi tổng đài; $\gamma_{\text{risk}} \ge 0$: hệ số ngại rủi ro với các mẫu có độ bất đồng mô hình cao). Chỉ thực hiện gọi khi $\text{Score}_{\text{call}}(x) > 0$ hoặc lấy Top-$k\%$ ngân sách tổng đài.

---

## 4. Giao thức Huấn luyện Chống Rò rỉ (Leakage-Free Nested Stacking) & Sức ép Tính toán

### 4.1. Quy tắc Bắt buộc để Không Bị "Stacking Leakage"
1. **Strict Out-of-Fold Generation:** Toàn bộ `TabM`, `RealMLP`, `CatBoost`, `XGBoost`, `LightGBM`, `TabPFN v2`, `EBM` đều được huấn luyện $K$-fold trên đúng bộ chia fold đóng băng; mọi phép `PLE binning`, `QuantileTransformer`, `TargetEncoder`, `Macro PCA` nằm **bên trong** vòng lặp từng fold.
2. **Temporal Meta-Training:** Ở **Protocol 1 (Out-of-Time)**, không được dùng dữ liệu test (2010) để tune siêu tham số Level-1 hay train Level-2. Ta dùng các cửa sổ trượt trên 2008–2009 để sinh OOF cho Level-2, dùng 3 tháng cuối 2009 làm OOT Calibration/Validation để chọn $(T, \eta)$, sau đó đánh giá **một lần duy nhất (single-shot)** trên tập 2010.
3. **Chống suy biến từ Pseudo-Labeling (Lưu ý khi mở rộng):** Nếu sử dụng Semi-Supervised Pseudo-Labeling giữa các model mạnh trên tập unlabeled, chỉ được phép thực hiện trong khuôn khổ *transductive batch* sau khi tách bạch hoàn toàn khỏi quá trình đánh giá OOF, và **khuyến nghị giữ tách biệt thành một Ablation phụ** để đảm bảo tính minh bạch tuyệt đối trước reviewer.

### 4.2. Phân tích Độ phức tạp & Chi phí Suy luận (Complexity Budget)

| Thành phần | Độ phức tạp Huấn luyện | Độ trễ Suy luận (40k mẫu) | Phương án Tối ưu (Nếu triển khai Production) |
|---|---|---|---|
| **3 GBDTs (Cat/LGBM/XGB)** | $O(\text{trees} \cdot \text{depth} \cdot N_{\text{train}})$ — rất nhanh (~1–2 phút) | $< 0.5$ giây (CPU) | Giữ nguyên |
| **TabM + RealMLP + TabR** | GPU ~5–15 phút / fold (5 seeds) | ~1–3 giây (GPU) | Export sang ONNX / FP16 |
| **Global Bagged + kNN TabPFN v2** | Không train (ICL), tốn ở bước forward $O(B \cdot (N_{\text{ctx}} + N_{\text{batch}})^2)$ | ~15–45 giây (GPU) | Cache kNN index bằng FAISS; hoặc **Knowledge Distillation** sang LightGBM Student (mất <1% AUC, latency < 50ms) |
| **Tier 2 + Tier 3 (CTMoE + EM)** | $< 5$ giây trên OOF | $< 0.05$ giây | Tuyến tính hóa hoàn toàn |

---

## 5. Lộ trình Ablation Chứng minh Sức mạnh của Kiến trúc Siêu Phức hợp

Để chứng minh từng tầng của `H²-CTMoE` thực sự đóng góp vào hiệu năng chứ không phải *"over-engineering vô ích"*, bảng Ablation bắt buộc phải kiểm chứng từng bước tăng dần (*Incremental Component Analysis*):

1. `Baseline`: Best Single GBDT (Tuned CatBoost).
2. `+ Stream 0/B`: Thêm Domain Feature Engineering + Structural Missingness + PLE/Periodic Embeddings.
3. `+ Cross-Paradigm Averaging`: Ghép đơn giản CatBoost + TabM + RealMLP + TabPFN v2 + EBM (chứng minh **Cross-Paradigm Diversity > Homogeneous GBDT Ensemble**).
4. `+ Meta-Feature Tensor Φ(x) & Context-Gated MoE`: Thay trung bình cộng bằng Logit + Rank + Epistemic Disagreement + Context Gate + Convex GES.
5. `+ Tier 3 (Temperature Scaling + Saerens EM Prior Shift)`: Chứng minh bước nhảy vọt về **Brier Score, ECE và Net Profit** trên tập Out-of-Time 2010.

> *Kết luận thiết kế:* Kiến trúc `H²-CTMoE` cân bằng được cả **độ phức tạp biểu diễn tối đa** (kết hợp GBDT, Deep Implicit Ensemble TabM, PBLD RealMLP, Retrieval TabR, Foundation TabPFN v2/TabICL và EBM) lẫn **kỷ luật chống quá khớp chặt chẽ** (OOF Logit-Rank pooling, L2-constrained residual, Multi-objective Caruana GES, và EM Prior-Shift Adaptation), tạo nên một khung phương pháp luận vững chắc cho bài báo SOTA.
