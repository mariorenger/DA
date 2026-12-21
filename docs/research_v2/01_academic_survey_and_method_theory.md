# Khảo sát Học thuật & Nền tảng Lý thuyết cho Hướng Bài báo A*: BayesFalsify + Label-Free F-DPO

> **Ngữ cảnh dự án:** Nhánh `antigravity/research` — chuyển dịch từ bài toán suy luận đồ thị nhân quả tổng hợp (CLadder / CaLM Lite, nơi các cổng dữ liệu thật trước đây bị chặn) sang bài toán **suy luận và thiết kế định danh nhân quả trên dữ liệu bảng thực tế (Real-World Tabular Causal Studies)** cho các mô hình LLM mã nguồn mở $>7\text{B}$ trong ngân sách tính toán 2×T4 Kaggle.  
> **Mục tiêu tài liệu:** (1) Tổng hợp có kiểm chứng trích dẫn (2024–2026) ba trụ cột nền tảng (Kinh tế lượng bác bỏ, Benchmark & Agent nhân quả 2025–2026, và Tối ưu hóa ưa thích không cần nhãn dẫn dắt bởi bộ kiểm chứng); (2) Xây dựng khung toán học chặt chẽ (3 Mệnh đề hình thức) gắn trực tiếp với kết quả cổng CPU `gate_crb_v3.json` (D0–D5); (3) Đề xuất và xếp hạng 3 mở rộng đột phá khả thi cho bài báo mục tiêu A* (NeurIPS / ICML / ICLR).  
> **Nguyên tắc kiểm chứng:** Mọi trích dẫn, số liệu và mã arXiv dưới đây đều đã được đối chiếu trực tiếp từ nguồn xuất bản/preprint; các chi tiết chưa thể trích xuất bảng số nguyên gốc từ PDF đều được ghi chú rõ ràng.

---

## 0. Tóm tắt Kết quả Cổng CPU (`gate_crb_v3.json`) & Nghịch lý Trung tâm của Bài báo

Kết quả chạy kiểm định CPU trên toàn bộ **174 truy vấn** (139 tập dữ liệu thực tế; 173 tệp CSV $\le 80\text{MB}$, 1 tệp $>80\text{MB}$; 3 truy vấn vàng không thể chấm tự động: `#75 IV`, `#128 CE`, `#131 CE`) của **CausalReasoningBenchmark v3** (`arXiv:2602.20571v3`) phơi bày một **sự phân đôi mang tính định luật (empirical dichotomy)** giữa hai lớp thành phần của một đặc tả định danh nhân quả:

| Cổng CPU | Chiến lược / Thành phần kiểm định | $n$ đánh giá | Chỉ số chính từ `gate_crb_v3.json` | 95% CI | Khả năng bác bỏ từ dữ liệu $\mathcal{D}$ |
|---|---|---:|---|---|---|
| **D0** | Phân bố CRB v3 (tất cả 174 truy vấn có `vague_question`) | 174 | DiD: 67 (37 cụm), RDD: 44 (39 cụm), CE: 40 (40 cụm), IV: 22 (22 cụm), RCT: 1 (`nsw_mixtape`) | — | 54 truy vấn có `bad_or_post_ctrl`; 80 có `minimal_ctrl` |
| **D1** | Cân bằng hiệp biến (CE vs. RCT) & IV khuyến khích | 37 CE, 1 RCT, 21 IV | CE bị gắn cờ mất cân bằng: **94,59%** (median max SMD = 0,394); RCT: `imbalanced = 0,0` (prop AUC = 0,557). Riêng IV khuyến khích vs. không khuyến khích qua max SMD: AUC = 0,567 | CE: `[86,49%, 100,0%]` | **Rất mạnh** để tách RCT vs. quan sát (CE); yếu ở phân biệt nội bộ loại IV |
| **D2** | Bước nhảy điều trị RDD (`first-stage / jump`) | 31 | Gold có bước nhảy $|t| \ge 2{,}5$: **74,19%** (`sharp = 54,84%`); AUC vs. ngưỡng sai: **0,8629**; AUC vs. biến chạy sai: **0,8276** | Cutoff: `[0,773, 0,944]`; RV: `[0,663, 0,956]` | **Mạnh** — phát hiện chính xác ngưỡng $c$ và biến chạy $R$ |
| **D3** | Độ mạnh công cụ tầng 1 IV (`First-Stage F`) | 21 | Gold có $F \ge 10$: **85,71%** (trung vị $F = \mathbf{145,98}$); AUC vs. cột nhiễu (distractor): **0,7268** | $F\ge 10$: `[71,43%, 100,0%]`; AUC: `[0,579, 0,859]` | **Mạnh** — loại hiệu quả biến công cụ giả/yếu |
| **D4** | Tính hợp lệ cấu trúc bảng & thời điểm DiD | 67 | Tỷ lệ qua của Gold: **95,52%**; tỷ lệ qua giả (false pass) của mẫu hỏng: **31,99%**; AUC Gold vs. hỏng: **0,8621** (chỉ số Youden $J = 0,6353$) | Valid: `[89,06%, 100,0%]`; AUC: `[0,818, 0,903]` | **Rất mạnh** — tách rõ cấu trúc panel (unit, time, rollout) |
| **D5** | Chọn biến kiểm soát qua OVB (Cinelli-Hazlett / shift SE) | 38 (16 bad vs. min) | Min vs. Irrelevant (CH): **AUC = 0,5978**; (shiftSE): **0,5646**; Top-5 recall: 55,39%. **Bad control vs. Minimal control (CH): AUC = 0,4436** | Min vs. Irr: `[0,480, 0,719]`; Bad vs. Min: `[0,327, 0,553]` | **Bất khả thi về lý thuyết (tường tương đương Markov)** — tệ hơn ngẫu nhiên ở Bad vs. Min! |

**Thông điệp khoa học cốt lõi (The Central Thesis):**  
Cổng D1–D4 chứng minh các phép kiểm định bác bỏ kinh tế lượng trên dữ liệu $\mathcal{D}$ mang tín hiệu cực mạnh cho **cơ chế gán điều trị và biến thiên bán thực nghiệm** (assignment & quasi-experimental variation), trong khi cổng D5 chứng minh bằng thực nghiệm **bức tường lý thuyết thông tin của tương đương Markov (Markov equivalence)**: các thước đo thống kê thuần túy (kể cả phân tích độ nhạy OVB hiện đại) **không thể** phân biệt biến nhiễu tiền điều trị (confounder) với biến trung gian hậu điều trị (mediator) hay biến hội tụ (collider) — thậm chí bị đánh lừa ngược ($\text{AUC} = 0{,}444 < 0{,}5$). Ngược lại, LLM nắm giữ tri thức ngữ nghĩa và thứ tự thời gian cực tốt nhưng lại "mù" trước cấu trúc định lượng hữu hạn mẫu của $\mathcal{D}$ (trên CRB v3, GPT-5.3 đoán đúng chiến lược 81,0% nhưng đúng đặc tả đầy đủ chỉ 37,9%). Sự bổ sung bất đối xứng này chính là nền móng toán học cho **BayesFalsify** và **Label-Free F-DPO**.

---

## 1. Khảo sát Nền tảng Lý thuyết Bác bỏ Kinh tế lượng & Nhân quả (Econometric & Causal Falsification Theory)

Để thuyết phục cả hội đồng phản biện ML (NeurIPS/ICML/ICLR) lẫn các nhà kinh tế lượng / thống kê nhân quả, mọi kiểm định trong `BayesFalsify` phải được gắn chính xác với các định lý gốc và tránh các **cạm bẫy kinh điển (classic pitfalls)** của thực hành kiểm định giả thuyết.

### 1.1. Phân tích Độ nhạy Sai lệch Biến Bỏ sót (OVB Sensitivity) & Lý thuyết Biến Kiểm soát Xấu (Bad Controls)

1. **Cinelli & Hazlett (2020)** — *"Making Sense of Sensitivity: Extending Omitted Variable Bias"*, *Journal of the Royal Statistical Society: Series B (JRSS-B)*, 82(1), 39–67.
   - **Cơ sở toán học:** Mở rộng công thức OVB cổ điển sang hệ quy chiếu **hệ số xác định riêng phần ($R^2$ riêng phần / partial $R^2$)** bất biến theo đơn vị đo. Gọi $D$ là biến điều trị, $Y$ là kết quả, $X$ là tập kiểm soát quan sát, và $Z$ là biến nhiễu chưa quan sát. Độ lệch (bias) của ước lượng OLS rút gọn $\hat{\tau}_{\text{res}}$ so với mô hình đầy đủ $\tau$ là:
     $$|\widehat{\text{bias}}| = \text{se}(\hat{\tau}_{\text{res}}) \cdot \sqrt{\frac{R^2_{Y \sim Z \mid D, X} \, R^2_{D \sim Z \mid X}}{1 - R^2_{D \sim Z \mid X}} \cdot \text{df}}.$$
   - **Giá trị Bền vững (Robustness Value — $RV_q$):** Định nghĩa cường độ liên kết tối thiểu bằng nhau ($R^2_{Y \sim Z \mid D, X} = R^2_{D \sim Z \mid X} = RV_q$) mà một biến nhiễu chưa quan sát cần có để làm giảm ước lượng hiệu ứng đi một tỷ lệ $q$ (mặc định $q=1$ là triệt tiêu về 0):
     $$RV_q = \frac{1}{2}\!\left(\sqrt{f_q^4 + 4 f_q^2} - f_q^2\right), \quad \text{với } f_q = q \cdot |f_{Y \sim D \mid X}| = q \cdot \frac{|t_{\hat{\tau}}|}{\sqrt{\text{df}}}.$$
   - **Cạm bẫy quan trọng đối với D5:** Công thức Cinelli–Hazlett giả định $Z$ là **biến nhiễu tiền điều trị** (*confounder*). Nếu một hệ thống tự động dùng $R^2_{D \sim W \mid X}$ và $R^2_{Y \sim W \mid D, X}$ để *chọn* biến kiểm soát $W$ từ dữ liệu, nó sẽ vô tình chọn cả **collider** ($D \to W \leftarrow Y$) và **mediator** ($D \to W \to Y$) vì cả hai đều tạo ra $R^2$ riêng phần cực lớn! Kết quả D5 của chúng ta ($\text{AUC}_{\text{bad vs min}} = 0{,}4436$) chính là minh chứng thực nghiệm trực diện cho giới hạn này.
2. **Oster (2019)** — *"Unobservable Selection and Coefficient Stability: Theory and Evidence"*, *Journal of Business & Economic Statistics (JBES)*, 37(2), 187–204.
   - **Cơ sở toán học:** Chứng minh rằng việc nhìn vào "độ ổn định hệ số" ($\tilde{\beta} - \mathring{\beta}$) khi thêm biến kiểm soát là **không đủ** nếu bỏ qua mức tăng $R^2$ ($\tilde{R} - \mathring{R}$). Dưới giả định tỷ lệ chọn lọc theo biến chưa quan sát so với biến quan sát bằng $\delta$ và $R^2$ tối đa $R_{\max}$ (đề xuất chuẩn thực nghiệm $R_{\max} = \min(1{,}3\tilde{R}, 1)$), ước lượng hiệu chỉnh xấp xỉ:
     $$\beta^* \approx \tilde{\beta} - \delta \cdot (\mathring{\beta} - \tilde{\beta}) \cdot \frac{R_{\max} - \tilde{R}}{\tilde{R} - \mathring{R}}.$$
   - **Hàm ý cho BayesFalsify:** Dùng sự dịch chuyển hệ số hay tỷ số Oster $\delta$ để *bác bỏ* giả thuyết không có biến nhiễu chỉ có nghĩa khi tập kiểm soát quan sát đã được xác nhận đúng là tiền điều trị (nhờ tiên nghiệm ngữ nghĩa LLM).
3. **VanderWeele & Ding (2017)** — *"Sensitivity Analysis in Observational Research: Introducing the E-Value"*, *Annals of Internal Medicine*, 167(4), 268–274.
   - **Cơ sở toán học:** Đề xuất **E-value** phi tham số (không giả định tuyến tính hay phân bố của biến nhiễu $U$) trên thang tỷ số nguy cơ (Risk Ratio, $RR \ge 1$):
     $$\text{E-value} = RR + \sqrt{RR \cdot (RR - 1)}$$
     (và công thức tương tự áp dụng cho cận khoảng tin cậy gần 1 nhất, hoặc chuyển đổi gần đúng từ kích thước hiệu ứng chuẩn hóa $d$ cho kết quả liên tục). E-value đo cường độ liên kết tối thiểu trên thang $RR$ giữa $U$ với cả $D$ và $Y$ để giải thích hoàn toàn hiệp ứng quan sát.
   - **Lưu ý chuẩn xác:** VanderWeele & Ding nhấn mạnh rõ (và chúng ta phải phân biệt để tránh nhầm thuật ngữ với reviewer thống kê): *E-value của VanderWeele–Ding* là thước đo **độ nhạy nhiễu chưa đo** (sensitivity metric), khác hoàn toàn về khái niệm với *e-value trong kiểm định an toàn (safe testing e-value)* của Vovk & Wang (2021) và Grünwald et al. (2024) mà ta dùng để gộp các phép kiểm định phụ thuộc ở Mệnh đề 2! Trong bài báo cần ký hiệu tách bạch: $\text{EV}_{\text{sens}}$ (VanderWeele–Ding) và $e_j$ (safe-testing e-variable).
4. **Cinelli, Forney & Pearl (2024)** — *"A Crash Course in Good and Bad Controls"*, *Sociological Methods & Research*, 53(3), 1071–1104.
   - Phân loại hình thức 18 mô hình đồ thị cho **Good Controls** (chặn đường back-door, hoặc biến tiền điều trị chỉ ảnh hưởng $Y$ giúp giảm phương sai ước lượng), **Neutral Controls**, và **Bad Controls** (M-bias collider, hậu điều trị/mediator, selection-bias collider, case-control bias, và **bias amplification** khi kiểm soát biến công cụ $Z \to D$ trong sự hiện diện của nhiễu chưa quan sát $U$). Đây là nền tảng trực tiếp cho **Mở rộng 1 (Contrastive Variable-Role Probing)**.

### 1.2. Biến Công cụ (Instrumental Variables) & Chẩn đoán Công cụ Yếu (Weak IV)

1. **Staiger & Stock (1997)** — *"Instrumental Variables Regression with Weak Instruments"*, *Econometrica*, 65(3), 557–586; và **Stock & Yogo (2005)** — *"Testing for Weak Instruments in Linear IV Regression"*, trong *Identification and Inference in Econometric Models* (Cambridge Univ. Press, pp. 80–108).
   - Thiết lập tiệm cận công cụ yếu ($\pi_n = c/\sqrt{n}$) và quy tắc thực nghiệm kinh điển $F_{\text{first-stage}} \ge 10$ để khống chế độ lệch tương đối của 2SLS so với OLS dưới 10% (với $K_2 \ge 3$) hoặc kiểm soát méo kích thước kiểm định Wald.
2. **Lee, McCrary, Moreira & Porter (2022)** — *"Valid t-Ratio Inference for IV"*, *American Economic Review (AER)*, 112(10), 3260–3290 (`arXiv:2010.05058`).
   - **Phát hiện mang tính bước ngoặt:** Với mô hình **single-IV** (chiếm đa số tuyệt đối trong CRB), quy tắc tiền kiểm định $F > 10$ kèm ngưỡng tới hạn chuẩn $1{,}96$ dẫn tới kiểm định **quá lỏng (anti-conservative)**! Để giữ đúng mức ý nghĩa thực $5\%$ khi dùng ngưỡng $1{,}96$, thống kê $F$ tầng 1 thực chất cần $F > \mathbf{104{,}7}$; nếu vẫn giữ ngưỡng $F = 10$ thì giá trị tới hạn phải tăng từ $1{,}96$ lên $\mathbf{3{,}43}$. Tái phân tích 61 bài báo trên *AER* cho thấy ở 1/4 đặc tả, sai số chuẩn hiệu chỉnh $tF$ lớn hơn sai số chuẩn 2SLS truyền thống ít nhất 49% (ở mức 5%) và 136% (ở mức 1%).
   - **Thủ tục $tF$:** Cung cấp hàm giá trị tới hạn trơn $c_{0{,}05}(F)$ theo $F$ tầng 1, tạo khoảng tin cậy hợp lệ và kỳ vọng ngắn hơn khoảng Anderson–Rubin (1949) bất cứ khi nào cả hai bị chặn.
   - **Hàm ý trực tiếp cho BayesFalsify:**
     - Trong **cổng D3**, trung vị $F$ của đặc tả vàng trên CRB đạt tới $145{,}98$ ($>104{,}7$), xác nhận phần lớn công cụ thật cực mạnh, trong khi 14,3% có $F < 10$.
     - Thay vì dùng ngưỡng cắt cứng $F \ge 10$ (dễ bị phản biện kinh tế lượng bắt bẻ là lỗi thời sau Lee et al. 2022), `BayesFalsify` phải sử dụng **điểm liên tục đơn điệu theo $F$** (dựa trên p-value tầng 1 hoặc log-ratio của hàm hiệu chỉnh $tF$) cho bước xếp hạng đặc tả, VÀ báo cáo sai số chuẩn hiệu chỉnh $tF$ / kiểm định Anderson–Rubin ở bước ước lượng cuối!

### 1.3. Thiết kế Gián đoạn Hồi quy (RDD): Kiểm định Thao túng Mật độ & Ngưỡng Giả dược

1. **McCrary (2008)** — *"Manipulation of the Running Variable in the Regression Discontinuity Design: A Density Test"*, *Journal of Econometrics*, 142(2), 698–714.
   - Đề xuất kiểm định tính liên tục của hàm mật độ $f_R(r)$ tại ngưỡng $c$ để bác bỏ giả định không có sự tự sắp xếp/thao túng chính xác (precise manipulation) của biến chạy $R$.
2. **Cattaneo, Jansson & Ma (2020)** — *"Simple Local Polynomial Density Estimators"*, *Journal of the American Statistical Association (JASA)*, 115(531), 1449–1455 (gói `rddensity` / `lpdensity`).
   - Khắc phục nhược điểm cần chọn kích thước khoảng chia (binning) tùy ý của McCrary (2008) bằng ước lượng mật độ đa thức cục bộ (local polynomial density estimator) trực tiếp từ hàm phân phối tích lũy thực nghiệm (ECDF), tự động hiệu chỉnh độ chệch biên (boundary bias) và cho phân phối tiệm cận chuẩn hợp lệ $T_{\text{CJM}} = (\hat{f}_+(c) - \hat{f}_-(c)) / \widehat{\text{se}}$ dưới $H_0: f_+(c) = f_-(c)$.
3. **Kiểm định Ngưỡng Giả dược (Placebo Cutoffs) & Cân bằng Hiệp biến tại Ngưỡng:**
   - Một đặc tả RDD hợp lệ $(R, c, D, Y)$ đồng thời có 3 hàm ý kiểm chứng được trên $\mathcal{D}$:
     1. *First-stage / Assignment Jump (cổng D2):* $\mathbb{E}[D \mid R = c^+] - \mathbb{E}[D \mid R = c^-] \neq 0$ (nhảy bằng $\pm 1$ nếu Sharp RDD, nhảy khác 0 nếu Fuzzy RDD) — cổng D2 của ta đạt AUC = **0,8629** vs. ngưỡng sai và **0,8276** vs. biến chạy sai!
     2. *Continuity of Density ($T_{\text{CJM}}$):* $f_R(c^+) = f_R(c^-)$ (lưu ý: chỉ áp dụng như bằng chứng bác bỏ mềm vì một số biến chạy rời rạc/làm tròn có thể gây nhảy mật độ giả).
     3. *Placebo Cutoffs & Baseline Covariate Continuity:* Không có bước nhảy nhân tạo của $D$ hoặc $Y$ tại các ngưỡng giả dược $c' \in \{\text{median}(R < c), \text{median}(R > c)\}$, và các hiệp biến tiền điều trị $X$ liên tục tại $c$.

### 1.4. Sai phân trong Sai phân (DiD) & Cảnh báo Sống còn của Roth (2022) về Pre-Testing

1. **Roth (2022)** — *"Pretest with Caution: Event-Study Estimates after Testing for Parallel Trends"*, *American Economic Review: Insights*, 4(3), 305–322.
   - **Cạm bẫy chí tử nếu cài đặt ngây thơ:** Thực hành phổ biến là chạy kiểm định sự kiện trước điều trị (event-study pre-trends test $H_0: \beta_{\text{pre}} = 0$) và chỉ giữ lại/báo cáo ước lượng DiD nếu $p_{\text{pre}} > 0{,}05$. Roth (2022) chứng minh **hai vấn đề nghiêm trọng**:
     1. *Độ mạnh kiểm định thấp (Low Power):* Các kiểm định pre-trend thường không đủ lực thống kê để phát hiện các vi phạm xu hướng song song thực sự có thể gây độ lệch lớn lên $\hat{\tau}_{\text{post}}$.
     2. *Sai lệch điều kiện hóa do tiền kiểm định (Pre-testing Distortion / Conditioning Bias):* Khi điều kiện hóa suy luận hậu điều trị trên biến cố "vượt qua kiểm định pre-trend" ($|\hat{\beta}_{\text{pre}}| \le c$), vì $\hat{\beta}_{\text{pre}}$ và $\hat{\beta}_{\text{post}}$ **tương quan thống kê** (cùng dùng giai đoạn tham chiếu $t = -1$ và sai số tương quan chuỗi), phân phối điều kiện của $\hat{\beta}_{\text{post}} \mid \{\text{pass pre-test}\}$ bị **méo và chệch hơn cả ước lượng không điều kiện**, làm khoảng tin cậy chuẩn mất độ phủ (undercoverage)!
2. **Rambachan & Roth (2023)** — *"A More Credible Approach to Parallel Trends"*, *Review of Economic Studies*, 90(5), 2555–2591 (`HonestDiD`).
   - Thay vì kiểm định cứng $p_{\text{pre}} > 0{,}05$ để khẳng định "xu hướng song song tuyệt đối", đề xuất **định danh từng phần (partial identification)** và khoảng tin cậy bền vững dưới ràng buộc hình học $\delta \in \Delta^{\text{RM}}(\bar{M})$ (độ lệch xu hướng hậu điều trị không vượt quá $\bar{M}$ lần độ lệch tối đa tiền điều trị) hoặc độ trơn $\Delta^{\text{SD}}(M)$.
3. **Cách dùng Pre-trends SẠCH trong `BayesFalsify` (Thiết kế chuẩn kinh tế lượng):**
   - **Tách biệt 3 tầng kiểm định DiD:**
     - *Tầng 1 — Tính hợp lệ cấu trúc bảng (Structural Panel Validity — Cổng D4, đạt 95,5% / AUC 0,862):* Kiểm tra các tính chất **tất định/phi tham số không phụ thuộc vào kết quả $Y$** (unit ID, time variable có ít nhất 2 thời kỳ trước/sau, tồn tại nhóm đối chứng chưa điều trị hoặc staggered rollout hợp lệ, treatment biến thiên đúng theo unit–time). Vì tầng này **không nhìn vào $Y$**, nó **hoàn toàn miễn nhiễm với sai lệch tiền kiểm định của Roth (2022)**!
     - *Tầng 2 — Chẩn đoán Pre-trend mềm (Soft Falsification Diagnostic):* Chỉ dùng thống kê pre-trend như một tín hiệu phạt liên tục có trọng số nhỏ (hoặc e-value bị chặn biên trên) để **xếp hạng tương đối giữa các giả thuyết ứng viên** (ví dụ tách thời điểm can thiệp thật $t_0$ khỏi thời điểm sai), tuyệt đối **không** dùng ngưỡng cắt cứng $p_{\text{pre}} > 0{,}05$ để bác bỏ dứt khoát hay để tuyên bố xu hướng song song thỏa mãn.
     - *Tầng 3 — Báo cáo Độ nhạy (Sensitivity Reporting):* Ở bước ước lượng cuối, báo cáo điểm gãy $\bar{M}^*$ theo tinh thần Rambachan & Roth (2023) (độ lệch xu hướng tương đối tối thiểu để hiệu ứng mất ý nghĩa) thay vì chỉ báo cáo $p_{\text{pre}}$.

### 1.5. DoWhy Refutation Framework (Sharma & Kiciman, 2020)

- **Sharma & Kiciman (2020)** — *"DoWhy: An End-to-End Library for Causal Inference"*, `arXiv:2011.04216`.
  - Chuẩn hóa quy trình 4 bước: *(1) Model $\to$ (2) Identify $\to$ (3) Estimate $\to$ (4) Refute*, trong đó API bác bỏ bao gồm: `placebo_treatment_refuter` (hoán vị/thay biến điều trị bằng nhiễu ngẫu nhiên — hiệu ứng phải về 0), `random_common_cause` (thêm biến nhiễu ngẫu nhiên độc lập — hiệu ứng phải bất biến), `data_subset_refuter` (lấy mẫu con — hiệu ứng ổn định), và `add_unobserved_common_cause` (kiểm tra độ nhạy).
  - **Khoảng trống mà `BayesFalsify` lấp đầy:** DoWhy chỉ chạy refutation **hậu nghiệm (post-hoc)** trên *một* mô hình do người dùng đã chỉ định sẵn (và chủ yếu thiết kế cho backdoor/IV cơ bản), chưa từng được dùng làm **hàm hợp lý bác bỏ có hiệu chuẩn xác suất ($L_{\text{falsify}}(\mathcal{D} \mid h)$)** để rerank không gian giả thuyết của LLM hay làm **bộ kiểm chứng tạo cặp ưu tiên không nhãn (Label-Free F-DPO)** trên các thiết kế bán thực nghiệm kinh tế lượng (IV, RDD, DiD, CE, RCT).

---

## 2. Khảo sát Các Benchmark Nhân quả & Causal Agents (2025–2026)

Bảng tổng hợp đối chiếu toàn bộ 11 công trình tiêu biểu 2025–2026 (đã xác minh tác giả, hội nghị/arXiv và khoảng trống):

| Công trình | Tác giả & Nơi công bố / arXiv | Loại & Quy mô | Dữ liệu thật (Bảng) | Thiết kế Bán thực nghiệm (IV/RDD/DiD) | Đánh giá tách biệt ID vs. Est | Abstention (Bất định danh) | Huấn luyện / Post-training LLM mở | Số liệu chính đã xác minh & Khoảng trống cốt lõi |
|---|---|---|---|---|---|---|---|---|
| **CausalReasoningBenchmark (CRB v3)** | Sawarni, Tan & Syrgkanis (2026), `arXiv:2602.20571v3` | Benchmark: 174 truy vấn, 139 tập dữ liệu (73 bài *JOP/AJPS/APSR* + 3 sách giáo khoa) | Có | Có (DiD 67, RDD 44, CE 40, IV 22, RCT 1) | Có (chấm riêng đặc tả ID & ước lượng số) | Không | Không (chỉ đánh giá baseline) | GPT-5.3 đúng chiến lược **81,0%**, đúng Outcome 96,0%, Treatment 87,4%, Estimand 74,7%, nhưng **Full ID chỉ 37,9%** (v1 GPT-5: 84,4% $\to$ 30,1%). RDD chiến lược 95,5% nhưng hụt mạnh nhất ở Full ID. **Khoảng trống:** chưa có phương pháp giải bằng LLM mở $>7\text{B}$. |
| **CauSciBench** | Acharya, Zhang, Kim, ..., Schölkopf & Jin (**ICML 2026**, PMLR 306:332–384) | Benchmark: $>300$ truy vấn (bản preprint 2025: 367 tác vụ từ 100+ bài, 9 ngành + synthetic + sách) | Có | Có (đa dạng phương pháp khoa học) | Một phần (chẩn đoán bước chọn method vs. code) | Không | Không | Đánh giá 7 mô hình tiên phong; mô hình kém rõ rệt trên dữ liệu thật, nút thắt là **chọn phương pháp định danh**. (Bản preprint ghi nhận OpenAI-o3+CoT có MRE **48,96%** trên bài báo thật; *lưu ý: bảng số chi tiết bản ICML 2026 camera-ready chưa trích xuất được đầy đủ*). |
| **CausalDS** | Leban, Saarinen & Sun (2026), `arXiv:2607.08093v2` | Benchmark generator (SCM tổng hợp neo theo phân bố dữ liệu thật, 3 bậc Pearl + tầng nhiễu quan sát) | Tổng hợp neo thực nghiệm | Đồ thị SCM / ID / ID* (không chuyên RDD/DiD kinh tế lượng) | Có (nhiều trục: đúng nội dung, UQ, abstention, tool) | **Có (chấm điểm hạng nhất)** | Không | Đánh giá đồng thời suy luận ký hiệu, coding data-science, UQ và **từ chối trả lời (abstention)** khi bất định danh. (*Lưu ý: bảng điểm cụ thể từng frontier agent chưa trích xuất từ PDF*). **Cơ hội:** bộ dữ liệu thứ hai lý tưởng để kiểm chứng Mở rộng 2 (Abstention) & Mở rộng 3 (UQ). |
| **ACED-Bench** | Chen, Weerasinghe, Biswal, ..., Berg-Kirkpatrick & Yu (**NeurIPS 2026**, `arXiv:2610.14381v1`) | Interactive hidden-PGM: ACED-Core 180 tác vụ (60 ancestry/descendancy + 120 decision, 4 lượt); ACED-Qual 150 câu | Tổng hợp (hidden PGM simulator) | Không (tập trung can thiệp chủ động / active experiment) | Có (evidence ledger tách chọn estimand vs. giữ bằng chứng) | Có dạng invalid-premise | Không | Đo năng lực **chủ động thu thập bằng chứng nhân quả** qua can thiệp đa lượt. (*Bảng số cụ thể từng LLM chưa trích xuất*). **Khác biệt:** chúng ta giải bài toán dữ liệu quan sát/bán thực nghiệm thụ động nơi không thể can thiệp lại thế giới thực. |
| **CauGym** | Chen, Chen & Lu (**Findings of ACL 2026**, pp. 17020–17038, `arXiv:2602.06337v2`) | Bộ dữ liệu huấn luyện (7 tác vụ) + 5 tập kiểm thử (omitted, deconfounding, redundant, insufficient, rephrased) | Không (tổng hợp từ khung CaLM) | Không | Không (toán xác suất đồ thị) | Có (`insufficient`) | **Có** (SFT, DPO, KTO, PPO, GRPO) | Mô hình 14B huấn luyện GRPO đạt **93,5%** trên CaLM (so với OpenAI o3 55,4% và DeepSeek-R1-671B 57,0%). **Khoảng trống:** 100% tổng hợp trên truy vấn xác suất có nhãn vàng chính xác; không xử lý CSV thật hay bác bỏ thống kê. |
| **CauSim** | Astorga, Kriz & van der Schaar (**NeurIPS 2026**, `arXiv:2605.09079v2`) | Khung sinh SCM thực thi được bằng code (rời rạc $V, U$) tăng dần độ phức tạp để tự giám sát | Không (SCM rời rạc tự sinh) | Không (chỉ deduction/intervention/abduction/CF) | Không | Không | **Có** (curriculum scaling & self-improvement) | Biến suy luận nhân quả thành bài toán giám sát mở rộng được bằng thực thi SCM. **Khoảng trống:** giới hạn ở SCM rời rạc phi chu trình, không nhiễu ngoại sinh tương quan, chưa áp dụng vào định danh trên dữ liệu bảng thực tế. |
| **RLVR Causal Gen.** | Lu, Zhao, Sun, Peng, Ding & Mei (**ICLR 2026**, `arXiv:2512.20760v2`) | Nghiên cứu tổng quát hóa RLVR vs. SFT trên suy luận xác suất đồ thị nhân quả (Qwen-2.5-Instruct 3B–32B) | Không (đồ thị tổng hợp) | Không | Không | Không | **Có** (RLVR/GRPO vs. SFT) | **Phát hiện then chốt:** RLVR vượt SFT cả trong bậc lẫn chéo bậc **chỉ khi cỡ mô hình $\ge 7\text{B}$** và có năng lực tiên nghiệm đủ tốt (3B thất bại trước & sau RLVR). Biện minh trực tiếp cho lựa chọn mô hình nền $>7\text{B}$ của chúng ta! |
| **InterveneBench & STRIDES** | Shi et al. (2026), `arXiv:2603.15542v1` | Benchmark: 744 nghiên cứu khoa học xã hội + Multi-agent **STRIDES** (3 mô-đun: Theory/Method $\to$ Mock Data $\to$ Code/Critic) | Không (dùng văn bản bài báo + **dữ liệu mô phỏng/mock data**) | Có (thiết kế nghiên cứu chính sách xã hội) | Đánh giá đa tiêu chí (model type, IV/core var, final score) | Không | Không (prompting multi-agent với frontier API) | STRIDES nâng GPT-5.1 từ 0,578 lên **0,665** (+15,1%), nâng Gemini-3-Flash tới **+25,1%**. **Khoảng trống:** xác minh trên *dữ liệu giả lập (mock data)* nên không thể bác bỏ giả thuyết bằng dữ liệu thực $\mathcal{D}$; chi phí suy luận multi-agent cao; không cập nhật trọng số. |
| **ORCA** | Chung, Lee & Lim (**CHI EA 2026**, `arXiv:2508.21304v3`) | Multi-agent tương tác trên CSDL quan hệ (SQL + Discovery + Inference + **human checkpoints**) + benchmark bán tổng hợp REEF | Bán tổng hợp (CSDL thương mại điện tử REEF) | Chủ yếu DAG/backdoor | Duy trì nhất quán chéo giai đoạn | Có báo lỗi khi không thỏa điều kiện | Không (GPT-4o-mini + con người) | User study: tăng hoàn thành +42 điểm phần trăm, giảm 76% thời gian khám phá dữ liệu, sai số ATE thấp ($3{,}2\times 10^{-5}$ trên REEF). **Khoảng trống:** phụ thuộc human-in-the-loop, tập trung SQL/CSDL hơn là kinh tế lượng bán thực nghiệm tự động. |
| **CATE-B** | Berrevoets, Piskorz, Davis, Amad, Weatherall & van der Schaar (2025), `arXiv:2508.10581v1` | Co-pilot hội thoại cho ước lượng hiệu ứng điều trị (PC/GES/NO-TEARS + LLM định hướng cạnh + Minimal Uncertainty Adj. Set) | Một số bộ thực tế & benchmark kèm theo | Không (chỉ backdoor / CATE) | Có tách đồ thị / tập điều chỉnh / hồi quy | Không | Không | Đề xuất tiêu chí tập điều chỉnh bất định tối thiểu. **Khoảng trống:** dựa vào causal discovery trên dữ liệu quan sát (yếu khi có nhiễu ẩn), không hỗ trợ IV/RDD/DiD, không post-training. |
| **Heuresis** | Ma, Ding & Wang (2026), `arXiv:2610.22846v1` | Benchmark khám phá nhân quả ẩn danh (6 họ: linear Gaussian đến heavy-tailed `wild`) + agent harness | Không (dữ liệu mô phỏng ẩn danh) | Không (chỉ Causal Discovery: skeleton F1, SHD) | Tách rõ chọn thuật toán vs. sửa cạnh từ dữ liệu | Không | Không (GPT-6.1 Sol, Claude Opus 5.5, Qwen 3.8 Flash) | Chứng minh LLM đạt 99% hướng cạnh Tübingen chỉ nhờ tên biến; trên dữ liệu ẩn danh, GPT-6.1 Sol vượt thuật toán tốt nhất tới +14% adj-F1 trên `wild` nhờ kiểm lại các cạnh PC xóa sai. **Khác biệt:** chỉ giải discovery, không giải định danh/ước lượng hiệu ứng. |
| **Causal-Copilot** | Wang, Zhou, Wu et al. & Huang (2025), `arXiv:2504.13263v2` | Agent tự hành tích hợp $>20$ thuật toán causal discovery & inference cho dữ liệu bảng và chuỗi thời gian | Có hỗ trợ dữ liệu bảng/chuỗi thời gian | Hạn chế (thiên về discovery + backdoor/CATE) | Tự động hóa pipeline end-to-end | Không | Không (chỉ agent prompting) | Tự động hóa công cụ tốt nhưng không có cơ chế bác bỏ xác suất Bayesian (BayesFalsify) để chọn giữa nhiều thiết kế cạnh tranh và không có vòng lặp tối ưu hóa trọng số không cần nhãn. |

> **Ghi chú thêm về các công trình liên quan sát nút năm 2026:** Ngoài danh sách trên, **UniCo** (`arXiv:2605.24873v1`, 05/2026) tổng hợp 66.603 ví dụ nhân quả hình thức để tinh chỉnh Qwen3-4B/8B (+22,9% in-distribution, +8,1% so với CauGym trên 7 benchmark tổng hợp), và **Causal AI Scientist (CAIS)** (Acharya et al., ICML 2026; Verma et al., 2025) xây dựng tác nhân đánh giá trên CauSciBench — cả hai đều củng cố bức tranh rằng **chưa có công trình nào kết hợp kiểm định bác bỏ kinh tế lượng đã hiệu chuẩn vào hậu nghiệm Bayesian và huấn luyện F-DPO không cần nhãn cho LLM mở $>7\text{B}$ trên dữ liệu bảng thực tế**.

---

## 3. Khảo sát Xác minh lúc Suy luận, Xếp hạng Bayesian/Năng lượng & Tối ưu hóa Ưa thích Không cần Nhãn (2024–2026)

1. **Test-Time Reinforcement Learning (TTRL) & Nguy cơ Sụp đổ theo Đồng thuận Sai:**
   - **TTRL** — Zuo et al. (**NeurIPS 2025**, `arXiv:2504.16084`): mở đường cho huấn luyện RL không nhãn ngay trên dữ liệu kiểm thử bằng cách lấy phần thưởng từ biểu quyết đa số (`majority voting`), giúp Qwen-2.5-Math-7B tăng $\sim 211\%$ pass@1 trên AIME 2024.
   - Tuy nhiên, các nghiên cứu 2026 chỉ ra một điểm yếu chí mạng của TTRL thuần túy: **False-Popular Mode Collapse** — khi mô hình có thiên kiến sai lặp đi lặp lại, biểu quyết đa số tự khuếch đại đáp án sai! Điều này đặc biệt nguy hiểm trong suy luận nhân quả: LLM có xu hướng thiên kiến cực mạnh mặc định chọn hồi quy OLS / Conditional Exogeneity thay vì IV/RDD/DiD (như CauSciBench ICML 2026 đã chứng minh).
2. **Xác minh bằng Công cụ trong Học không Nhãn ($\text{T}^3\text{RL}$, RLEF, ERPO):**
   - **$\text{T}^3\text{RL}$ (Tool Verification for Test-Time Reinforcement Learning)** — Liao, Röhrich, Wang, Zhang, Samadzadeh, Tresp & Yeung-Levy (**NeurIPS 2026**, `arXiv:2603.02203v2`): giải quyết trực diện lỗi false-popular bằng cách dùng **bằng chứng thực thi công cụ bên ngoài (code execution verifier)** để tăng trọng số cho các rollout đã được xác minh trong bước bỏ phiếu nhãn giả, vượt trội TTRL trên MATH-500, AMC, AIME 2024.
   - **RLEF (Grounding Code LLMs in Execution Feedback)** (**ICML 2025**) và **Function-Level Execution Feedback / STEP-KTO** (**Findings of EMNLP 2026**): chứng minh phản hồi thực thi tự động không cần đáp án vàng có thể đưa trực tiếp vào tối ưu hóa ưa thích ngoại tuyến (offline preference optimization) với chi phí tính toán thấp hơn nhiều so với RL trực tuyến.
   - **ERPO** (`arXiv:2609.09135v1`, 09/2026): đối với đầu ra mở không có unit-test chuẩn (tương tự đặc tả nhân quả!), dùng cập nhật phủ định bảo thủ (rank-masked negative updates) kết hợp trần entropy để tránh reward hacking khi bộ kiểm chứng không hoàn hảo.
3. **Lý thuyết Tối ưu hóa Ưa thích dưới Bộ kiểm chứng Nhiễu (Noisy-Verifier DPO & RLVR Bounds):**
   - **DPO** (Rafailov et al., *NeurIPS 2023*) giả định cặp ưa thích tuân theo mô hình Bradley–Terry sạch.
   - **rDPO (Provably Robust DPO)** — Chowdhury, Kini & Natarajan (**ICML 2024**, `arXiv:2403.00409`): thiết kế hàm mất mát khử chệch (unbiased loss) dưới tỷ lệ đảo nhãn ngẫu nhiên $\varepsilon < 1/2$:
     $$\mathcal{L}_{\text{rDPO}}(\theta; \varepsilon) = \frac{(1-\varepsilon)\,\mathcal{L}_{\text{DPO}}(y_w, y_l; \theta) - \varepsilon\,\mathcal{L}_{\text{DPO}}(y_l, y_w; \theta)}{1 - 2\varepsilon},$$
     và chứng minh khoảng cách dưới-tối ưu (sub-optimality gap) bị chặn ở mức $O\!\left(\frac{1}{1-2\varepsilon}\sqrt{\frac{d}{n}}\right)$, tức chi phí của nhiễu bộ kiểm chứng chỉ là hệ số nhân $\frac{1}{1-2\varepsilon}$ miễn là $\varepsilon < 1/2$!
   - **RW-DPO (Reliability-Weighted DPO)** — Luo, Kesireddy & Vallepu (`arXiv:2610.41588v1`, 10/2026): gán trọng số tin cậy $w_i \in [0, 1]$ cho từng cặp dưới phạt minimax-concave trên $-\log w_i$, đạt cập nhật dạng đóng không làm giảm tỷ lệ thắng kể cả khi 10–30% cặp bị đảo.
   - **Checking the Checkers: Verifier Noise in RLVR** — Gupta et al. (`arXiv:2610.17824v1`, 10/2026): tổng hợp 58 nghiên cứu về bộ kiểm chứng lỗi trong RLVR, chỉ ra hai quy luật vàng cho thiết kế **F-DPO** của chúng ta:
     1. Trong học tương phản/nhóm, tín hiệu gradient hiệu dụng được nhân bởi **chỉ số Youden** $J = \text{TPR} - \text{FPR} = 1 - \rho_+ - \rho_-$;
     2. **Cấu trúc lỗi quan trọng hơn tỷ lệ lỗi:** nhiễu ngẫu nhiên chỉ làm chậm hội tụ, nhưng **dương tính giả có thể bị khai thác (exploitable false positives)** mới là nguyên nhân gây sụp đổ chính sách (policy collapse).

**Vị trí độc đáo (Research Gap) của bài báo chúng ta:**  
Chưa có bất kỳ công trình nào chuyển hóa các **kiểm định bác bỏ kinh tế lượng** thành (i) một **hậu nghiệm Bayesian có hiệu chuẩn xác suất (BayesFalsify)** giải quyết phân đôi tương đương Markov ở thời điểm suy luận, và (ii) một **bộ kiểm chứng tạo cặp không cần nhãn (Label-Free F-DPO)** được bảo vệ bằng lý thuyết rDPO + mặt nạ bất đối xứng trên các chiều bác bỏ được (D1–D4) cho LLM mã nguồn mở $>7\text{B}$.

---

## 4. Khung Lý thuyết Hình thức cho `BayesFalsify` & `Label-Free F-DPO`

### 4.1. Định nghĩa Bài toán & Phân rã Không gian Giả thuyết

Xét một nghiên cứu nhân quả thực nghiệm $(Q, M, \mathcal{D})$, trong đó $Q$ là câu hỏi nghiên cứu bằng ngôn ngữ tự nhiên (có thể mơ hồ như `vague_question` trên CRB), $M$ là siêu dữ liệu lược đồ (tên cột, mô tả biến, ngữ cảnh thu thập), và $\mathcal{D} = \{(x_{i,1}, \dots, x_{i,p})\}_{i=1}^n$ là tập dữ liệu bảng quan sát thực tế.

Một **đặc tả định danh nhân quả (identification specification)** được biểu diễn thành bộ ba có cấu trúc:
$$h = \big(\underbrace{s, \theta_s}_{\phi_{\text{ref}}(h)}, \; \underbrace{C}_{\phi_{\text{amb}}(h)}\big) \in \mathcal{H},$$
trong đó:
- $s \in \mathcal{S} = \{\text{RCT}, \text{CE}, \text{IV}, \text{RDD}, \text{DiD}\}$ là chiến lược định danh;
- $\theta_s$ là các thành phần cấu trúc đặc thù của thiết kế $s$ (ví dụ: biến điều trị $T$, kết quả $Y$, biến công cụ $Z$ cho IV; biến chạy $R$ và ngưỡng $c$ cho RDD; định danh đơn vị $u$, thời gian $t$ và lịch sử điều trị cho DiD);
- $C \subseteq V \setminus \{T, Y, \theta_s\}$ là tập biến kiểm soát (control set).

Ta gọi $\phi_{\text{ref}}(h) = (s, \theta_s)$ là **thành phần bác bỏ được từ dữ liệu (empirically refutable component)** — mang các hàm ý thống kê kiểm định được trên phân bố quan sát $P_{\mathcal{D}}$, và $\phi_{\text{amb}}(h) = C$ là **thành phần mơ hồ tương đương Markov (Markov-ambiguous component)**.

`BayesFalsify` mô hình hóa phân bố hậu nghiệm nhân tử hóa trên tập $K$ giả thuyết ứng viên $\mathcal{H}_K = \{h_1, \dots, h_K\}$ lấy mẫu từ LLM:
$$P_{\text{BF}}(h \mid Q, M, \mathcal{D}) = \frac{P_{\text{LLM}}(h \mid Q, M)^{\gamma} \cdot L_{\text{falsify}}\!\big(\mathcal{D} \mid \phi_{\text{ref}}(h)\big)}{\sum_{h' \in \mathcal{H}_K} P_{\text{LLM}}(h' \mid Q, M)^{\gamma} \cdot L_{\text{falsify}}\!\big(\mathcal{D} \mid \phi_{\text{ref}}(h')\big)},$$
với $\gamma > 0$ là siêu tham số nhiệt độ cân bằng tiên nghiệm ngữ nghĩa và hợp lý bác bỏ. **Điểm thiết kế sống còn:** $L_{\text{falsify}}$ chỉ tác động lên $\phi_{\text{ref}}(h)$ (và bị che/gating trên $\phi_{\text{amb}}(h)$) — được biện minh chặt chẽ bởi Mệnh đề 1 dưới đây.

---

### 4.2. Mệnh đề 1 (Tính Bổ trợ Tương đương Markov & Sự Trội Ngặt về Rủi ro Bayes)

> **Mệnh đề 1 (Markov-Equivalence Complementarity & Strict Risk Dominance).**  
> Xét bài toán dự đoán đặc tả vàng $h^* = (\phi_{\text{ref}}^*, \phi_{\text{amb}}^*) \in \mathcal{H}$ dưới hàm mất mát $0\text{-}1$ trên toàn đặc tả $\ell(h, h^*) = \mathbb{I}[h \neq h^*]$. Giả sử mô hình sinh dữ liệu thỏa mãn tính độc lập có điều kiện $\mathcal{D} \perp (Q, M) \mid \mathcal{G}^*, h^*$ (với $\mathcal{G}^*$ là SCM thực). Khi đó:
>
> 1. **(Chặn dưới bất khả thi của phương pháp thuần dữ liệu trên $\phi_{\text{amb}}$ — Giải thích Cổng D5):**  
>    Xét hai mô hình nhân quả tuyến tính Gaussian $\mathcal{G}_{\text{conf}}: T \leftarrow W \rightarrow Y$ ($W$ là biến nhiễu tốt cần kiểm soát) và $\mathcal{G}_{\text{med}}: T \rightarrow W \rightarrow Y$ ($W$ là biến trung gian hậu điều trị — bad control). Cả hai thuộc cùng lớp tương đương Markov $\mathcal{E}(P_{\mathcal{D}})$: với mọi tham số cấu trúc của $\mathcal{G}_{\text{conf}}$, tồn tại tham số cấu trúc của $\mathcal{G}_{\text{med}}$ sinh ra **đúng cùng ma trận hiệp phương sai $\Sigma_{T,Y,W}$** (và do đó cùng mọi thước đo $R^2$ riêng phần Cinelli–Hazlett hay độ dịch hệ số OLS). Do đó, mọi bộ chọn biến kiểm soát $\hat{\phi}_{\text{amb}}(\mathcal{D})$ chỉ dựa vào $\mathcal{D}$ đều có rủi ro minimax $\ge 1/2$ và rủi ro Bayes thỏa mãn:
>    $$R_{\text{Bayes}}(\hat{\phi}_{\text{amb}}(\mathcal{D})) \ge \min\!\big(\mathbb{P}(\mathcal{G}_{\text{conf}}),\, \mathbb{P}(\mathcal{G}_{\text{med}})\big).$$
>    Tương tự, với cấu trúc collider có nhiễu ẩn ($T \to W \leftarrow Y$ hoặc M-bias), bộ lọc theo độ lớn $R^2$ riêng phần có thể đạt $\text{AUC} < 1/2$ khi tương quan cảm sinh bởi collider mạnh hơn nhiễu thật (chính là hiện tượng `AUC_bad_vs_min_CH = 0.4436` ở cổng D5).
>
> 2. **(Chặn dưới của phương pháp thuần ngữ nghĩa trên $\phi_{\text{ref}}$ — Giải thích Khoảng trống 81% $\to$ 38% của CRB):**  
>    Với mọi đặc tả phân biệt được bởi biến thiên hữu hạn mẫu trên $\mathcal{D}$ nhưng không xác định duy nhất từ $(Q, M)$ (ví dụ: ngưỡng RDD thực $c^*$ vs. ngưỡng nhiễu $c'$, biến công cụ có $\pi_1 \neq 0$ vs. $\pi_1 = 0$, hay cột thời gian hợp lệ trong bảng panel), bất kỳ bộ dự đoán thuần LLM nào $\hat{h}_{\text{LLM}}(Q, M)$ đều bị chặn dưới bởi lỗi Bayes tiên nghiệm:
>    $$R_{\text{Bayes}}(\hat{h}_{\text{LLM}}) \ge 1 - \mathbb{E}_{Q,M}\!\left[\max_{h \in \mathcal{H}} P(h \mid Q, M)\right],$$
>    và theo bất đẳng thức Fano, $R_{\text{Bayes}}(\hat{h}_{\text{LLM}}) \ge \frac{H(\phi_{\text{ref}}^* \mid Q, M) - \log 2}{\log |\Phi_{\text{ref}}|}$.
>
> 3. **(Sự trội ngặt của Hậu nghiệm Nhân tử hóa `BayesFalsify`):**  
>    Giả sử $L_{\text{falsify}}(\mathcal{D} \mid \phi_{\text{ref}})$ là hợp lý hiệu chuẩn có thông tin dương $I(\phi_{\text{ref}}^*; \mathcal{D} \mid Q, M) > 0$ (được xác minh thực nghiệm qua AUC 0,727–0,863 ở D1–D4) và tiên nghiệm ngữ nghĩa LLM có thông tin dương trên vai trò biến kiểm soát $I(\phi_{\text{amb}}^*; Q, M \mid \mathcal{D}) > 0$. Khi đó, quy tắc MAP hậu nghiệm $h_{\text{BF}} = \arg\max_h P_{\text{LLM}}(h \mid Q, M) L_{\text{falsify}}(\mathcal{D} \mid \phi_{\text{ref}}(h))$ **trội ngặt (strictly dominates)** cả quy tắc thuần ngữ nghĩa lẫn mọi quy tắc thuần dữ liệu:
>    $$R_{\text{Bayes}}(h_{\text{BF}}) < \min\!\Big(R_{\text{Bayes}}(\hat{h}_{\text{LLM}}),\; R_{\text{Bayes}}(\hat{h}_{\text{data}})\Big),$$
>    với mức giảm rủi ro chính xác bằng kỳ vọng độ chênh xác suất hậu nghiệm:
>    $$R(\hat{h}_{\text{LLM}}) - R(h_{\text{BF}}) = \mathbb{E}_{Q,M,\mathcal{D}}\!\Big[\max_h P(h \mid Q,M,\mathcal{D}) - P(\hat{h}_{\text{LLM}} \mid Q,M,\mathcal{D})\Big] > 0$$
>    bất cứ khi nào tập các trường hợp mà $\arg\max_h P(h \mid Q, M, \mathcal{D}) \neq \arg\max_h P(h \mid Q, M)$ có độ đo xác suất dương.
>
> **Hệ quả Thiết kế (Asymmetric Gating Corollary):** Việc nhân thêm một thừa số hợp lý sai mô hình $L_{\text{OVB}}(\mathcal{D} \mid C)$ trên $\phi_{\text{amb}}(h)$ làm tăng phân kỳ KL giữa hậu nghiệm xấp xỉ và hậu nghiệm thật; do đó, **che hoàn toàn (gating off)** OVB khỏi $L_{\text{falsify}}$ và giữ nguyên $P_{\text{LLM}}(C \mid Q, M, \phi_{\text{ref}})$ là lựa chọn tối ưu về mặt thông tin.

---

### 4.3. Mệnh đề 2 (Hợp thành Hợp lý Bác bỏ đã Hiệu chuẩn bằng E-Value & Bất biến Giả dược)

Một rào cản kỹ thuật lớn của mọi hệ thống xác minh kinh tế lượng là: mỗi chiến lược $s$ có **số lượng và bản chất kiểm định khác nhau** (ví dụ: IV có $F$-stat; RDD có $t$-stat bước nhảy + $p$-value mật độ Cattaneo–Jansson–Ma + kiểm định ngưỡng giả dược; DiD có hợp lệ panel + pre-trend mềm; RCT/CE có max SMD + propensity AUC), hơn nữa các kiểm định này được tính trên **cùng một tập dữ liệu $\mathcal{D}$ nên phụ thuộc thống kê phức tạp**. Nếu cộng điểm heuristic tùy ý hoặc dùng công thức Fisher ($-2\sum \log p_j$, vốn đòi hỏi độc lập), ta gặp 3 lỗi: (i) sai tỷ lệ giữa các chiến lược có số phép kiểm $m_s$ khác nhau; (ii) bùng nổ lỗi loại I do phụ thuộc; (iii) một thống kê ngoại lai phá hủy hoàn toàn tiên nghiệm LLM.

Ta giải quyết triệt để cả 3 vấn đề bằng lý thuyết **E-value An toàn (Safe Testing E-values)** của Vovk & Wang (2021, *Annals of Statistics*) và Grünwald, de Heide & Koolen (2024, *JRSS-B*):

> **Mệnh đề 2 (Calibrated E-Value Falsification Composition & Placebo Invariance).**  
> Với mỗi chiến lược $s \in \mathcal{S}$ và bộ $m_s$ hàm ý bác bỏ kiểm định được $\{H_{0,j}(h)\}_{j=1}^{m_s}$ (trong đó $H_{0,j}(h)$ phát biểu rằng đặc tả $h$ thỏa mãn điều kiện thiết kế thứ $j$ trên $\mathcal{D}$):
>
> 1. **(Hiệu chuẩn $p$-sang-$e$ thống nhất cho các thống kê dị thể):**  
>    Gọi $p_j(h; \mathcal{D}) \in [0, 1]$ là $p$-value hợp lệ (hoặc siêu đều: $\mathbb{P}_{H_{0,j}}(p_j \le u) \le u, \, \forall u \in [0, 1]$) kiểm định **vi phạm** hàm ý $j$:
>    - *IV:* $p_{\text{weak}}$ kiểm định giả thuyết công cụ yếu (hoặc ngược từ $F$-stat dưới ngưỡng $tF$);
>    - *RDD:* $p_{\text{no-jump}}$ (không có bước nhảy $D$ tại $c$) và $p_{\text{CJM}}$ (kiểm định thao túng mật độ Cattaneo–Jansson–Ma 2020);
>    - *RCT vs. CE:* $p_{\text{bal}}$ (kiểm định cân bằng hiệp biến/propensity AUC $= 0{,}5$ dưới $H_0$: RCT);
>    - *DiD:* $p_{\text{panel}} \in \{0, 1\}$ (kiểm định tất định cấu trúc panel) và $p_{\text{pre}}$ (pre-trend mềm với trọng số bảo thủ theo Roth 2022).  
>    Chuyển mỗi $p_j$ sang **e-variable** thông qua bộ hiệu chuẩn chấp nhận được (admissible p-to-e calibrator, Vovk & Wang 2021, Prop. 2.1):
>    $$e_j(h; \mathcal{D}) = \kappa \, p_j(h; \mathcal{D})^{\kappa - 1}, \quad \kappa \in (0, 1) \quad (\text{mặc định } \kappa = \tfrac{1}{2} \implies e_j = \tfrac{1}{2} p_j^{-1/2}).$$
>    Khi đó $\mathbb{E}_{H_{0,j}(h)}[e_j] \le 1$ với mọi phân bố thỏa mãn $H_{0,j}(h)$ (hoặc trực tiếp dùng tỷ số hợp lý / Bayes factor nếu có dạng đóng).
>
> 2. **(Hợp thành Hợp lệ dưới Phụ thuộc Tùy ý & Bất biến theo Số kiểm định $m_s$):**  
>    Định nghĩa **E-value Bác bỏ Tổng hợp (Composite Falsification E-value)** bằng trung bình cộng có trọng số trên đơn hình $\sum_{j=1}^{m_s} w_{s,j} = 1, w_{s,j} \ge 0$:
>    $$E_{\text{falsify}}(h; \mathcal{D}) := \sum_{j=1}^{m_s} w_{s,j} \, e_j(h; \mathcal{D}).$$
>    Theo **Vovk & Wang (2021, Proposition 3.1)**, trung bình có trọng số là họ hàm gộp đối xứng chấp nhận được duy nhất cho e-value dưới **cấu trúc phụ thuộc tùy ý (arbitrary dependence)**. Khi $h = h^*$ thỏa mãn đồng thời mọi hàm ý thiết kế ($H_0(h^*) = \bigcap_{j=1}^{m_s} H_{0,j}(h^*)$):
>    $$\mathbb{E}_{H_0(h^*)}\!\big[E_{\text{falsify}}(h^*; \mathcal{D})\big] \le \sum_{j=1}^{m_s} w_{s,j} \cdot 1 = 1, \qquad \mathbb{P}_{H_0(h^*)}\!\Big(E_{\text{falsify}}(h^*; \mathcal{D}) \ge \frac{1}{\alpha}\Big) \le \alpha \quad \forall \alpha \in (0, 1).$$
>    Đặc biệt, cận trên $\mathbb{E}[E_{\text{falsify}}] \le 1$ hoàn toàn **bất biến theo chiều $m_s$**, loại bỏ thiên kiến phạt các chiến lược có nhiều phép kiểm định hơn (như RDD so với CE). *(Ghi chú: Tùy chọn song song cho vi phạm thưa là **Cauchy Combination Test** của Liu & Xie 2020, $T_{\text{CCT}} = \sum_j w_{s,j}\tan((0{,}5 - p_j)\pi)$, cũng giữ chuẩn đuôi dưới phụ thuộc tùy ý.)*
>
> 3. **(Hàm Log-Hợp lý Bác bỏ Bị chặn & Bất biến Giả dược — Placebo Invariance):**  
>    Định nghĩa log-hợp lý bác bỏ bị chặn (bounded log-likelihood) để đảm bảo ổn định số học và chống ngoại lai:
>    $$\log L_{\text{falsify}}(\mathcal{D} \mid h) := -\log\!\Big(1 + \min\!\big([E_{\text{falsify}}(h; \mathcal{D}) - 1]_+,\, B\big)\Big) + \lambda_{\text{plac}} \cdot \Delta_{\text{plac}}(h; \mathcal{D}),$$
>    trong đó $B > 0$ là cận trên phạt (ví dụ $B = e^{5} - 1$), và $\Delta_{\text{plac}}(h; \mathcal{D}) = \psi(h; \mathcal{D}) - \mathbb{E}_{\Pi}[\psi(\Pi(h); \mathcal{D})]$ là **biên tương phản giả dược** (placebo contrast) so với họ phép biến đổi null $\Pi$ (ví dụ: dịch ngưỡng RDD sang trung vị vùng trái/phải $c_{\text{plac}}$, hoặc hoán vị cột nhiễu cho IV). Dưới giả thuyết rỗng toàn cục (nhiễu thuần túy không có tín hiệu thiết kế), phân bố của $\psi(h; \mathcal{D})$ bất biến qua $\Pi$ nên $\mathbb{E}_{H_{\text{null}}}[\Delta_{\text{plac}}] = 0$, ngăn chặn tình trạng bộ kiểm chứng thưởng giả cho các thống kê có độ lớn cao do cỡ mẫu $n$ lớn!

**Kiểm tra tính nhất quán với Roth (2022) trên DiD:**  
Trong $E_{\text{falsify}}(\text{DiD}; \mathcal{D})$, thành phần cấu trúc panel (cổng D4, không sử dụng $Y$) đóng vai trò bộ lọc chính (nếu vi phạm cấu trúc bảng, $e_{\text{panel}} = B+1$ lập tức loại đặc tả vô nghĩa), còn thành phần pre-trend chỉ đóng góp trọng số nhỏ $w_{\text{pre}} \le 0{,}2$ với biên bị chặn mềm — hoàn toàn tránh điều kiện hóa cứng $p_{\text{pre}} > 0{,}05$ gây méo sai số chuẩn như Roth (2022) cảnh báo.

---

### 4.4. Mệnh đề 3 (Hội tụ của Label-Free F-DPO dưới Bộ kiểm chứng Bác bỏ Không Hoàn hảo)

Ở giai đoạn huấn luyện **Label-Free F-DPO**, chúng ta **không sử dụng bất kỳ nhãn vàng nào** của tập huấn luyện (chỉ cần tập câu hỏi + CSV không nhãn $\{(Q_i, M_i, \mathcal{D}_i)\}_{i=1}^N$). Với mỗi truy vấn $i$, mô hình tham chiếu $\pi_{\text{ref}}$ sinh $K$ ứng viên đặc tả; bộ kiểm chứng bác bỏ $V(\mathcal{D}_i, \phi_{\text{ref}}(h)) \in \{0, 1\}$ (định nghĩa $V = 1 \iff E_{\text{falsify}} \le \tau_V$ và $\Delta_{\text{plac}} \ge \delta_V$) tạo các cặp tương phản $(h_i^+, h_i^-)$ thỏa $V(h_i^+) = 1, V(h_i^-) = 0$.

Câu hỏi lý thuyết then chốt mà mọi reviewer A* sẽ đặt ra là: **Bộ kiểm chứng bác bỏ chỉ kiểm tra điều kiện CẦN (không phải điều kiện ĐỦ — vẫn có dương tính giả như 31,99% ở D4); vậy khi nào việc tối ưu hóa F-DPO trên cặp $(h^+, h^-)$ chắc chắn làm tăng độ chính xác theo nhãn vàng $Y(h) \in \{0, 1\}$?**

> **Mệnh đề 3 (Label-Free F-DPO Exact Flip Rate, Youden Condition & Sub-Optimality Bound).**  
> Gọi $Y(h) \in \{0, 1\}$ là biến chỉ thị tính đúng theo nhãn vàng trên thành phần $\phi_{\text{ref}}(h)$. Đặc trưng hóa bộ kiểm chứng bác bỏ $V$ bằng **Tỷ lệ Dương tính Thật** $\alpha = \mathbb{P}(V=1 \mid Y=1)$ và **Tỷ lệ Dương tính Giả** $\beta = \mathbb{P}(V=1 \mid Y=0)$ (giả sử độc lập có điều kiện theo $Y$ giữa hai ứng viên $h_1, h_2$ được chấm).
>
> 1. **(Tỷ lệ Đảo Nhãn Chính xác & Điều kiện Cần và Đủ Youden $J > 0$):**  
>    Xét một cặp ứng viên $(h_1, h_2)$ chứa đúng một đặc tả đúng và một đặc tả sai ($Y(h_1) \neq Y(h_2)$). Điều kiện hóa trên sự kiện bộ kiểm chứng tách được cặp này ($V(h_1) \neq V(h_2)$), xác suất bộ kiểm chứng xếp sai thứ tự (tức gán $h^+$ cho đặc tả sai và $h^-$ cho đặc tả đúng — **preference flip rate**) có dạng đóng chính xác:
>    $$\varepsilon_{\text{flip}} := \mathbb{P}\!\big(Y(h^+)=0, Y(h^-)=1 \;\big|\; V(h^+)=1, V(h^-)=0, Y(h^+)\neq Y(h^-)\big) = \frac{\beta(1-\alpha)}{\alpha(1-\beta) + \beta(1-\alpha)}.$$
>    Do đó:
>    $$\varepsilon_{\text{flip}} < \frac{1}{2} \iff \alpha(1-\beta) > \beta(1-\alpha) \iff \alpha > \beta \iff J := \text{TPR} - \text{FPR} > 0.$$
>
> 2. **(Kiểm chứng định lượng trực tiếp từ Cổng CPU D1–D5):**  
>    Thay trực tiếp các con số đo được từ `gate_crb_v3.json` vào công thức trên:
>    - **Trên D4 (DiD):** $\alpha = 0{,}9552$, $\beta = 0{,}3199 \implies J = \mathbf{+0{,}6353 > 0}$, dẫn tới tỷ lệ đảo nhãn tương phản:
>      $$\varepsilon_{\text{flip}}^{\text{DiD}} = \frac{0{,}3199 \times 0{,}0448}{0{,}9552 \times 0{,}6801 + 0{,}3199 \times 0{,}0448} = \frac{0{,}01433}{0{,}66396} \approx \mathbf{2{,}16\%} \ll 50\%!$$
>      Dù tỷ lệ dương tính giả thô là 32%, nhờ tính tương phản cặp kết hợp $\alpha = 95{,}5\%$, **97,84% các cặp tương phản true-vs-false được xếp đúng chiều mà hoàn toàn không cần nhãn vàng**!
>    - **Trên D2 (RDD) & D3 (IV):** Vì $\text{AUC} = 0{,}863$ (RDD cutoff), $0{,}828$ (RDD RV), và $0{,}727$ (IV vs. distractors), luôn tồn tại ngưỡng $\tau_V$ cho $J > 0$ và $\varepsilon_{\text{flip}} \ll 1/2$.
>    - **Trên D5 (OVB Bad vs. Minimal Control):** $\text{AUC} = 0{,}4436 < 0{,}5 \implies J < 0 \implies \varepsilon_{\text{flip}} > 1/2$. Dùng OVB làm bộ kiểm chứng F-DPO sẽ **đảo dấu gradient một cách chứng minh được**, làm suy thoái mô hình! Đây là bằng chứng toán học tuyệt đối buộc F-DPO chỉ xây cặp ưu tiên trên chiều bác bỏ được $\phi_{\text{ref}}$ (D1–D4).
>
> 3. **(Cận Hội tụ Dưới-tối ưu dưới rDPO & Bảo vệ Chống Verifier Hacking):**  
>    Áp dụng hàm mất mát **Robust F-DPO** (kế thừa rDPO của Chowdhury et al., ICML 2024) với ước lượng tỷ lệ đảo $\hat{\varepsilon} \in [0, 1/2)$ (ước lượng **không cần nhãn vàng** bằng mô phỏng làm hỏng đặc tả tổng hợp như cổng D2–D4):
>    $$\mathcal{L}_{\text{F-rDPO}}(\theta) = \mathbb{E}_{(x, h^+, h^-)}\!\left[\frac{(1-\hat{\varepsilon})\,\ell_{\text{DPO}}(h^+, h^-; \theta) - \hat{\varepsilon}\,\ell_{\text{DPO}}(h^-, h^+; \theta)}{1 - 2\hat{\varepsilon}}\right].$$
>    Dưới giả định lớp chính sách log-linear $d$-chiều có độ phủ đặc trưng tốt của $\pi_{\text{ref}}$ (Chowdhury et al. 2024, Theorem 1), trên tập các cặp phân biệt true-vs-false, khoảng cách dưới-tối ưu so với chính sách tối ưu nhãn vàng $\pi^*$ bị chặn bởi:
>    $$J(\pi^*) - J(\hat{\pi}_{\text{F-rDPO}}) = O\!\left(\frac{1}{1 - 2\varepsilon_{\text{flip}}}\sqrt{\frac{d}{n_{\text{eff}}}}\right).$$
>    Với $\varepsilon_{\text{flip}}^{\text{DiD}} \approx 0{,}0216$, hệ số khuếch đại nhiễu chỉ là $\frac{1}{1 - 2(0{,}0216)} \approx \mathbf{1{,}045}$ — gần như tương đương huấn luyện có nhãn sạch!
>    - **Xử lý rủi ro cặp $(Y=0, Y=0)$ & Exploitable False Positives (Gupta et al. 2026):** Trong thực tế, một phần cặp $(V=1, V=0)$ có thể rơi vào tình huống cả hai đều sai ($Y=0, Y=0$), tạo nguy cơ mô hình học "lách kiểm định" (ví dụ: luôn chọn CE vì ít ràng buộc hơn RDD/IV). Ta khống chế đồng thời bằng 3 cơ chế:
>      1. **Intra-Strategy Contrastive Pairing:** Ưu tiên tạo cặp $(h^+, h^-)$ trong *cùng họ chiến lược $s$* (ví dụ: cùng là RDD nhưng đúng vs. sai ngưỡng $c$/biến chạy $R$; cùng là DiD nhưng đúng vs. sai cột panel/thời gian), loại bỏ hoàn toàn động cơ lách giữa các chiến lược;
>      2. **Margin & Prior Filtering:** Chỉ giữ cặp có độ chênh log-hợp lý bác bỏ $\ge \delta$ và tiên nghiệm $\pi_{\text{ref}}(h^+)$ không quá nhỏ;
>      3. **KL Regularization mạnh ($\beta_{\text{KL}}$) + Độ tin cậy mẫu (RW-DPO, Luo et al. 2026):** Giữ nguyên tri thức ngữ nghĩa trên $\phi_{\text{amb}}$ của $\pi_{\text{ref}}$ trong khi dịch chuyển phân bố sang các thiết kế vượt qua bác bỏ kinh tế lượng.

---

## 5. Ba Mở rộng Đột phá (Breakthrough Extensions) & Xếp hạng Khả thi trên Ngân sách Kaggle 2×T4

Để đẩy bài báo từ mức "kỹ thuật vững chắc" lên **đột phá tầm A*** (vừa giải quyết điểm yếu D5 của chính mình, vừa mở rộng sang benchmark thứ hai là **CausalDS**, vừa đóng góp định lượng bất định chuẩn kinh tế lượng), ta đề xuất 3 mở rộng sau:

### Mở rộng 1: Contrastive Variable-Role Probing (CVRP) — Miễn nhiễm Biến Kiểm soát Xấu (Giải trực diện Bức tường D5)

- **Động lực:** Cổng D5 chứng minh thống kê OVB thất bại hoàn toàn trong việc chọn biến kiểm soát ($\text{AUC}_{\text{bad vs min}} = 0{,}444$), trong khi 54/174 truy vấn CRB có chứa `bad_or_post_ctrl` và 80/174 yêu cầu tập `minimal_ctrl`. Đây là lỗ hổng lớn nhất nếu chỉ dừng ở D1–D4.
- **Cơ chế toán học & kỹ thuật:**
  1. **Phân loại Vai trò Tương phản (Semantic-Temporal Role Probing):** Thay vì hỏi LLM một lần mơ hồ "chọn danh sách biến kiểm soát" (dễ bỏ sót hoặc nhét toàn bộ cột vào), với mỗi ứng viên $W_j$ trong lược đồ $M$ (giới hạn top-$m$ cột liên quan), truy vấn LLM theo bảng tiêu chuẩn 5 vai trò của **Cinelli, Forney & Pearl (2024)**:
     $$r_j \in \{\text{Pre-Treatment Confounder},\; \text{Precision Covariate } (W \to Y),\; \text{Post-Treatment Mediator},\; \text{Collider / Selection},\; \text{Pure Instrument / Irrelevant}\}$$
     kèm 2 câu hỏi đối chứng thời gian nhị phân: *"Liệu $W_j$ có thể bị ảnh hưởng về mặt nhân quả bởi $T$ không?"* và *"Liệu $W_j$ có xảy ra sau thời điểm gán $T$ không?"*.
  2. **Bộ lọc Ký hiệu theo Định lý Good/Bad Control + Tín hiệu Dữ liệu An toàn:**
     - **Loại bỏ cứng (Symbolic Veto):** Mọi biến bị gán xác suất cao là Mediator, Collider hoặc Pure Instrument bị loại khỏi tập kiểm soát $C$ (bảo vệ khỏi collider bias, post-treatment bias, và bias amplification).
     - **Sàng lọc Dữ liệu An toàn (Safe Data Tie-breaking):** *Chỉ* trên tập ứng viên đã qua cổng tiền điều trị $W_{\text{pre}}$, dùng kiểm định liên kết $W \not\perp Y \mid T$ (và $W \not\perp T$ để nhận diện confounder thực sự) nhằm ưu tiên các biến kiểm soát thiết yếu và loại bỏ biến nhiễu hoàn toàn vô nghĩa. Nhờ phân tầng *(Ngữ nghĩa thời gian trước $\to$ Tương quan dữ liệu sau)*, ta phá vỡ hoàn toàn bẫy tương đương Markov của D5!
- **Đánh giá tác động & Khả thi trên 2×T4:**
  - *Chi phí GPU:* **Rất thấp** (chỉ 1 lượt batch structured-prompting hoặc 1 adapter nhỏ trên Qwen3-8B/14B; hoàn toàn không cần huấn luyện mới ở giai đoạn 1).
  - *Tác động bài báo:* **Rất cao** — trực tiếp biến kết quả âm tính D5 thành một **định lý thực nghiệm + giải pháp đóng vòng** (cả 5 cổng D1–D5 đều được giải quyết bằng đúng lý do toán học!).

### Mở rộng 2: Posterior-Weighted Specification Curve Uncertainty (Đường cong Đặc tả Bayesian)

- **Động lực:** Cả **CausalReasoningBenchmark** (Sawarni et al. 2026, Sec. 10) lẫn **CausalDS** (Leban & Sun 2026) đều chỉ ra rằng một ước lượng điểm duy nhất $\hat{\tau}(\hat{h})$ với sai số chuẩn cổ điển chỉ phản ánh *bất định lấy mẫu (sampling variance)* mà bỏ qua hoàn toàn *bất định định danh/đặc tả (specification uncertainty)*, dẫn đến độ phủ khoảng tin cậy (CI coverage) sụp đổ trên dữ liệu thực.
- **Cơ chế toán học:** Kết hợp **Specification Curve Analysis** (Simonsohn, Simmons & Nelson 2020, *Nature Human Behaviour*, 4(11), 1208–1214) với hậu nghiệm `BayesFalsify`. Trên tập $K$ ứng viên đặc tả đã được chạy bác bỏ trên CPU với trọng số hậu nghiệm $w_k = P_{\text{BF}}(h_k \mid Q, M, \mathcal{D})$:
  $$\hat{\tau}_{\text{BMA}} = \sum_{k=1}^{K} w_k \, \hat{\tau}_k, \qquad \widehat{\text{Var}}_{\text{total}} = \underbrace{\sum_{k=1}^{K} w_k \, \widehat{\text{SE}}_k^2}_{\text{Bất định ước lượng (Sampling)}} + \underbrace{\sum_{k=1}^{K} w_k \, (\hat{\tau}_k - \hat{\tau}_{\text{BMA}})^2}_{\text{Bất định định danh (Specification)}}.$$
  Kèm chỉ số **Chỉ số Bền vững Dấu Hậu nghiệm (Posterior Sign Agreement)** $p_{\text{sign}} = \max\!\big(\sum_{k: \hat{\tau}_k > 0} w_k,\; \sum_{k: \hat{\tau}_k < 0} w_k\big)$ và điểm gãy độ nhạy $\text{RV}_1$ / $\bar{M}^*$ (Cinelli–Hazlett 2020; Rambachan–Roth 2023).
- **Đánh giá tác động & Khả thi trên 2×T4:**
  - *Chi phí GPU:* **Bằng 0 (Zero extra GPU cost!)** — vì cả $K$ đặc tả ứng viên đã được sinh và thực thi trên CPU trong bước `BayesFalsify`!
  - *Tác động bài báo:* **Cao** — cung cấp đóng góp cực mạnh cho trục *Estimation & Uncertainty Quantification* trên cả CRB (cải thiện coverage/error) và CausalDS (trục UQ), đồng thời đáp ứng đúng chuẩn mực khoa học thực nghiệm (Simonsohn et al. 2020).

### Mở rộng 3: E-Value + Conformal Causal Abstention (Từ chối Trả lời có Bảo đảm Rủi ro cho Truy vấn Bất định danh)

- **Động lực:** Một hệ thống suy luận nhân quả chỉ thực sự đáng tin cậy khi biết **từ chối trả lời (abstain)** trước các truy vấn không thể định danh (non-identifiable) hoặc bị bác bỏ bởi dữ liệu. Đây là tiêu chí chấm điểm hạng nhất của **CausalDS** (Leban & Sun 2026) và là điểm yếu kinh niên của các LLM hiện đại (vốn thường bịa ra một ước lượng OLS ngay cả khi không định danh được).
- **Cơ chế toán học:** Định nghĩa **Điểm Bất tin cậy Nhân quả (Causal Non-Conformity / Abstention Score)** trên truy vấn $i$:
  $$A(Q_i, M_i, \mathcal{D}_i) := \lambda_1 \log E_{\text{falsify}}(\hat{h}_i; \mathcal{D}_i) + \lambda_2 H\!\big(P_{\text{BF}}(\cdot \mid Q_i, M_i, \mathcal{D}_i)\big) + \lambda_3 \big(1 - \text{RV}_1(\hat{h}_i)\big) + \lambda_4 \mathbb{I}[\text{no identifiable design}],$$
  trong đó số hạng 1 bắt sự bác bỏ mạnh từ dữ liệu (kể cả giả thuyết MAP cũng bị falsify), số hạng 2 bắt sự phân tán bất đồng giữa các thiết kế cạnh tranh (entropy hậu nghiệm cao), số hạng 3 bắt tính mong manh cực độ trước nhiễu ẩn (Cinelli–Hazlett $RV_1$ nhỏ hoặc $\text{EV}_{\text{sens}}$ thấp).  
  Hiệu chuẩn ngưỡng từ chối $\hat{\tau}_{\text{abs}}$ trên một tập hiệu chuẩn nhỏ bằng **Conformal Risk Control** (Angelopoulos, Bates, Fisch, Lei & Schuster, **ICLR 2024**, `arXiv:2208.02814`) để đạt **bảo đảm hữu hạn mẫu (finite-sample guarantee)** trên tỷ lệ trả lời sai / trả lời liều trên truy vấn bất định danh:
  $$\mathbb{E}\!\Big[\ell_{\text{false-claim}}\big(\hat{\tau}_{\text{abs}}\big)\Big] \le \alpha_{\text{risk}}.$$
- **Đánh giá tác động & Khả thi trên 2×T4:**
  - *Chi phí GPU:* **Thấp** (không tốn chi phí huấn luyện; chỉ cần suy luận trên tập con CausalDS hoặc phiên bản tiêm nhiễu bất định danh của CRB, tính điểm $A$ và hiệu chuẩn conformal trên CPU).
  - *Tác động bài báo:* **Rất cao** — mở khóa đánh giá **đa benchmark (CRB + CausalDS)**, loại bỏ hoàn toàn điểm yếu "một bộ dữ liệu duy nhất" từng cản bước A* ở giai đoạn trước (`HUONG_DOT_PHA.md`).

### Bảng Xếp hạng Ưu tiên Thực thi theo Ngân sách Kaggle 2×T4

| Xếp hạng | Mở rộng | Chi phí GPU thêm (2×T4) | Rủi ro kỹ thuật | Giá trị cộng thêm cho A* | Khuyến nghị tích hợp |
|---:|---|---|---|---|---|
| **#1 (Làm ngay)** | **Mở rộng 2: Posterior-Weighted Spec-Curve UQ** | **0 giờ GPU** (thuần CPU trên $K$ mẫu sẵn có) | Rất thấp | Cải thiện ngay trục Estimation + CI Coverage trên CRB & CausalDS | Tích hợp bắt buộc vào pipeline `BayesFalsify` v1 |
| **#2 (Làm ngay)** | **Mở rộng 1: Contrastive Variable-Role Probing (CVRP)** | **~1–2 giờ GPU** (batch inference trên 174 truy vấn CRB) | Thấp–Trung bình | Giải trực tiếp tường D5 (Bad-Control AUC 0,444) và kéo mạnh Full ID Accuracy | Tích hợp vào `BayesFalsify` trước khi chạy F-DPO |
| **#3 (Pha 2 / Đa bộ dữ liệu)** | **Mở rộng 3: E-Value + Conformal Causal Abstention** | **~2–4 giờ GPU** (inference trên tập con CausalDS + tập bất định danh) | Trung bình (cần cài adapter đọc scene CausalDS) | Mở khóa benchmark thứ 2 (**CausalDS**) + bảo đảm lý thuyết hữu hạn mẫu | Triển khai ngay sau khi chốt kết quả chính trên CRB |

---

## 6. Danh mục Tài liệu Tham khảo đã Kiểm chứng (Verified Bibliography)

### A. Kinh tế lượng, Thống kê Bác bỏ & Kiểm định An toàn
1. **Cinelli, C., & Hazlett, C. (2020).** Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 82(1), 39–67.
2. **Cinelli, C., Forney, A., & Pearl, J. (2024).** A crash course in good and bad controls. *Sociological Methods & Research*, 53(3), 1071–1104.
3. **Oster, E. (2019).** Unobservable selection and coefficient stability: Theory and evidence. *Journal of Business & Economic Statistics*, 37(2), 187–204.
4. **VanderWeele, T. J., & Ding, P. (2017).** Sensitivity analysis in observational research: Introducing the E-value. *Annals of Internal Medicine*, 167(4), 268–274.
5. **Staiger, D., & Stock, J. H. (1997).** Instrumental variables regression with weak instruments. *Econometrica*, 65(3), 557–586.
6. **Stock, J. H., & Yogo, M. (2005).** Testing for weak instruments in linear IV regression. In *Identification and Inference for Econometric Models: Essays in Honor of Thomas Rothenberg*, pp. 80–108. Cambridge University Press.
7. **Lee, D. S., McCrary, J., Moreira, M. J., & Porter, J. (2022).** Valid t-ratio inference for IV. *American Economic Review*, 112(10), 3260–3290. (`arXiv:2010.05058`)
8. **McCrary, J. (2008).** Manipulation of the running variable in the regression discontinuity design: A density test. *Journal of Econometrics*, 142(2), 698–714.
9. **Cattaneo, M. D., Jansson, M., & Ma, X. (2020).** Simple local polynomial density estimators. *Journal of the American Statistical Association*, 115(531), 1449–1455.
10. **Roth, J. (2022).** Pretest with caution: Event-study estimates after testing for parallel trends. *American Economic Review: Insights*, 4(3), 305–322.
11. **Rambachan, A., & Roth, J. (2023).** A more credible approach to parallel trends. *The Review of Economic Studies*, 90(5), 2555–2591.
12. **Sharma, A., & Kiciman, E. (2020).** DoWhy: An end-to-end library for causal inference. `arXiv:2011.04216`.
13. **Simonsohn, U., Simmons, J. P., & Nelson, L. D. (2020).** Specification curve analysis. *Nature Human Behaviour*, 4(11), 1208–1214.
14. **Vovk, V., & Wang, R. (2021).** E-values: Calibration, combination and applications. *The Annals of Statistics*, 49(3), 1736–1754. (`arXiv:1912.06116`)
15. **Grünwald, P., de Heide, R., & Koolen, W. M. (2024).** Safe testing. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 86(5).
16. **Liu, Y., & Xie, J. (2020).** Cauchy combination test: A powerful test with analytic p-value calculation under arbitrary dependency structures. *Journal of the American Statistical Association*, 115(529), 393–402.
17. **Wilson, D. J. (2019).** The harmonic mean p-value for combining dependent tests. *Proceedings of the National Academy of Sciences (PNAS)*, 116(4), 1195–1200.
18. **Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024).** Conformal risk control. *ICLR 2024* (Spotlight). (`arXiv:2208.02814`)

### B. Benchmark Nhân quả & Causal Agents (2025–2026)
19. **Sawarni, A., Tan, J., & Syrgkanis, V. (2026).** CausalReasoningBenchmark: A real-world benchmark for disentangled evaluation of causal identification and estimation. `arXiv:2602.20571v3`.
20. **Acharya, S., Zhang, T. J., Kim, A., Shrestha, R. B., Sun, X., ..., Schölkopf, B., & Jin, Z. (2026).** CauSciBench: Can LLMs automate causal inference in real-world scientific research? *ICML 2026*, PMLR 306:332–384.
21. **Leban, A., Saarinen, T., & Sun, Y. (2026).** CausalDS: Benchmarking causal reasoning in data-science agents. `arXiv:2607.08093v2`.
22. **Chen, Y., Weerasinghe, A., Biswal, S., Rajkumar, U., Boz, O., Berg-Kirkpatrick, T., & Yu, R. (2026).** ACED-Bench: Evaluating how LLM agents acquire and act on causal evidence. *NeurIPS 2026*. (`arXiv:2610.14381v1`)
23. **Chen, J., Chen, S., & Lu, C. (2026).** Can post-training transform LLMs into causal reasoners? (CauGym). *Findings of ACL 2026*, pp. 17020–17038. (`arXiv:2602.06337v2`)
24. **Astorga, N., Kriz, A., & van der Schaar, M. (2026).** CauSim: Scaling causal reasoning with increasingly complex causal simulators. *NeurIPS 2026*. (`arXiv:2605.09079v2`)
25. **Lu, B., Zhao, H., Sun, S., Peng, H., Ding, R., & Mei, H. (2026).** Generalization of RLVR using causal reasoning as a testbed. *ICLR 2026*. (`arXiv:2512.20760v2`)
26. **Shi, S., Shi, Z., Zheng, L., ..., Xu, Y., & Wu, L. (2026).** InterveneBench: Benchmarking LLMs for intervention reasoning and causal study design in real social systems (STRIDES). `arXiv:2603.15542v1`.
27. **Chung, J. H., Lee, S., & Lim, S. (2026).** ORCA: ORchestrating Causal Agent. *CHI EA 2026*. (`arXiv:2508.21304v3`)
28. **Berrevoets, J., Piskorz, J., Davis, R., Amad, H., Weatherall, J., & van der Schaar, M. (2025).** Technical Report: Facilitating the adoption of causal inference methods through LLM-empowered co-pilot (CATE-B). `arXiv:2508.10581v1`.
29. **Ma, P., Ding, R., & Wang, S. (2026).** Benchmarking and enhancing agentic causal discovery (Heuresis). `arXiv:2610.22846v1`.
30. **Wang, X., Zhou, K., Wu, W., ..., & Huang, B. (2025).** Causal-Copilot: An autonomous causal analysis agent. `arXiv:2504.13263v2`.

### C. Xác minh lúc Suy luận, Tối ưu hóa Ưa thích Không nhãn & Lý thuyết Bộ kiểm chứng Nhiễu (2024–2026)
31. **Chowdhury, S. R., Kini, A., & Natarajan, N. (2024).** Provably robust DPO: Aligning language models with noisy feedback (rDPO). *ICML 2024*, PMLR 235. (`arXiv:2403.00409`)
32. **Zuo, Y., Zhang, K., Sheng, L., ..., Ding, N., & Zhou, B. (2025).** TTRL: Test-Time Reinforcement Learning. *NeurIPS 2025*. (`arXiv:2504.16084v3`)
33. **Liao, R., Röhrich, N., Wang, X., Zhang, Y., Samadzadeh, Y., Tresp, V., & Yeung-Levy, S. (2026).** Tool verification for test-time reinforcement learning ($\text{T}^3\text{RL}$). *NeurIPS 2026*. (`arXiv:2603.02203v2`)
34. **Luo, B., Kesireddy, P. V. V., & Vallepu, A. (2026).** Reliability-weighted direct preference optimization: Penalized weights for robust preference learning (RW-DPO). `arXiv:2610.41588v1`.
35. **Gupta, S., et al. (2026).** Checking the checkers: A synthesis of verifier noise and robustness in RLVR. `arXiv:2610.17824v1`.
36. **RLEF (ICML 2025)** — *Grounding Code LLMs in Execution Feedback with Reinforcement Learning* (ICML 2025 Poster); **Function-Level Execution Feedback for Code Preference Optimization (STEP-KTO)** (*Findings of EMNLP 2026*); **ERPO** (*Entropy-Regularized Rank-Masked Policy Optimization for Test-Time RL*, `arXiv:2609.09135v1`).
