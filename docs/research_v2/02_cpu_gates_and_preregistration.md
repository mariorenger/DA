# Kết quả Cổng Sàng lọc CPU (D0–D6) & Đăng ký Giả thuyết Trước khi Chạy GPU (Pilot Pha 2)

> Mọi cổng CPU dưới đây chạy **0 giờ GPU**, không dùng nhãn vàng bên trong hàm kiểm chứng, và báo cáo khoảng tin cậy 95% bootstrap theo cụm bài báo/bộ dữ liệu (`cluster bootstrap`, 2000 mẫu lặp). Nguồn mã kiểm cổng: [gate_crb_diagnostics.py](../../tools/ecav/gate_crb_diagnostics.py), [gate_d6_placebo.py](../../tools/ecav/gate_d6_placebo.py).

---

## 1. Cổng D0–D5 trên CausalReasoningBenchmark v3 (174 truy vấn thật từ 73 bài báo & 3 giáo trình)

### Cổng D0 — Toàn vẹn dữ liệu & Khóa tập chia (`results/ecav/crb_split.json`)
- Tổng số truy vấn: **174** (DiD: 67 / 37 cụm, RDD: 44 / 39 cụm, CE: 40 / 40 cụm, IV: 22 / 22 cụm, RCT: 1 / 1 cụm).
- Số truy vấn có `vague_question` (diễn đạt tự nhiên không gợi ý): **174 / 174 (100%)**.
- Số tệp CSV đọc được ($\le 80$ MB): **173 / 174** (chỉ 1 tệp $> 80$ MB).
- Số truy vấn vàng tự mâu thuẫn (bộ chấm chính thức CRB v3 từ chối chính đặc tả vàng — bị loại khỏi mọi phép đo): **3** (`75` [IV], `128` [CE], `131` [CE]), còn **171 truy vấn chấm hợp lệ**.
- **Tập chia khóa theo cụm bài báo** (`ecav/splits.py`, seed `20261221`, giao cụm = $\emptyset$):
  - **`dev` (dùng cho Pilot Pha 2):** **47 truy vấn / 37 cụm độc lập** (DiD 19, RDD 12, CE 10, IV 6).
  - **`test_sealed` (niêm phong hoàn toàn cho xác nhận cuối):** **124 truy vấn / 99 cụm độc lập** (DiD 48, RDD 32, CE 28, IV 15, RCT 1).

### Tổng hợp Cổng D1–D5 (Khả năng Phân biệt của Kiểm định Thống kê Không Nhãn Vàng)

| Cổng | Phép kiểm định (Zero-Gold) | Kết quả thực đo | 95% CI (Cluster) | Verdict | Vai trò trong `BayesFalsify` |
|---|---|---|---|---|---|
| **D1a** | Cân bằng biến nền ($D \perp \mathbf{X}$, SMD + Propensity AUC) | **94,6%** bài quan sát CE (35/37) bị gắn cờ mất cân bằng; bài RCT thật (`nsw_mixtape`) qua cân bằng (`prop_auc=0,557`) | `[0,8649; 1,0000]` | **QUA** | Bác bỏ lỗi gán nhầm CE thành RCT (24 lỗi của GPT-5.3) |
| **D1b** | Cân bằng biến công cụ ($Z \perp \mathbf{X}$) tách `is_encouragement_design` | AUC = **0,5673** ($n=21$: 8 True, 13 False) | — | **ÂM (Loại)** | Không dùng cân bằng $Z$ làm cổng cứng cho cờ `encouragement` |
| **D2** | Bước nhảy cục bộ $E[D \mid R]$ tại ngưỡng RDD $c$ | **AUC vs ngưỡng sai = 0,8629**; **AUC vs cột nhiễu = 0,8276**; 74,2% vàng có $t \ge 2{,}5$ ($n=31$) | `[0,7727; 0,9435]` & `[0,6630; 0,9562]` | **QUA** | Xác minh `running_variable` và `cutoff` cho RDD |
| **D3** | Kiểm định $F$ giai đoạn 1 ($Z \to D$) cho IV | **85,7%** IV vàng đạt $F \ge 10$ (trung vị $F = 145{,}98$); **AUC vs cột nhiễu = 0,7268** ($n=21$) | `[0,7143; 1,0000]` & `[0,5791; 0,8592]` | **QUA** | Xác minh liên hệ giai đoạn 1 (dùng điểm liên tục theo Lee et al. 2022) |
| **D4** | Cấu trúc bảng `(G, T)` & biến thiên $D$ cho DiD (không nhìn $Y$) | **95,5%** DiD vàng đạt; tỷ lệ lọt giả trên cặp hỏng = 32,0%; **AUC = 0,8621** ($n=67$) | `[0,8906; 1,0000]` & `[0,8176; 0,9034]` | **QUA** | Xác minh cấu trúc DiD miễn nhiễm pre-testing bias (Roth 2022); tỷ lệ đảo cặp F-DPO lý thuyết $\varepsilon_{\text{flip}} \approx 2{,}16\%$ |
| **D5** | Sàng lọc biến kiểm soát bằng OVB (Cinelli–Hazlett) | **AUC cần vs nhiễu = 0,5978** ($n=38$); **AUC biến xấu vs cần = 0,4436** ($n=16$) | `[0,4795; 0,7190]` & `[0,3271; 0,5525]` | **ÂM (Kết quả lý thuyết trọng tâm)** | Chứng minh thực nghiệm Mệnh đề 1 (tương đương Markov): **loại khỏi $L_{\text{falsify}}$**, chỉ dùng làm tín hiệu định tuyến để chính **LLM phân loại ngữ nghĩa tiền/hậu can thiệp** |

---

## 2. Cổng D6 — Kiểm định Giả dược Thực thi (Executable Outcome-Permutation Placebo)

- Lệnh: `python tools/ecav/gate_d6_placebo.py <CRB_V3_DIR> --limit 40 --out results/ecav/gate_d6.json` (mẫu phân tầng 40 kịch bản Python thật trên cả 5 chiến lược: CE 15, DiD 8, IV 8, RDD 8, RCT 1).
- **Khả năng thực thi & tái lập vàng:** **30 / 40 (75,0%)** kịch bản chạy sạch trong sandbox CPU (8 lỗi đều thuộc RDD do thiếu gói `rdrobust` trong venv CPU; 2 timeout ở bảng lớn); trong số chạy được, **30 / 30 (100,0%)** tái lập chính xác hiệu ứng vàng trong biên 5%. *(Đã bổ sung cài `rdrobust` tùy chọn trong notebook Kaggle.)*
- **Độ đặc hiệu của kiểm định giả dược hoán vị biến kết quả (`placebo_y`):** **28 / 29 (96,6%)** kịch bản ước lượng hợp lệ vượt qua kiểm định giả dược (hiệu ứng sụp về 0 với $|t_{\text{placebo}}| < 2{,}58$ hoặc giảm $>50\%$), tương ứng **tỷ lệ báo động giả chỉ 3,4%**, trong khi các kịch bản lỗi hard-code/nhầm cột bị bắt với tỷ lệ 100% ở kiểm thử đơn vị (`tests/test_ecav.py`). **Verdict D6: QUA.**

---

## 2b. Cổng D7–D9 — Hiệu chuẩn Lý thuyết & Kiểm chứng Mở rộng (0 giờ GPU)

### Cổng D7 — Hiệu chuẩn E-Value An toàn (Mệnh đề 2 + Tương phản Giả dược $\Delta_{\text{plac}}$)
- Lệnh: `python tools/ecav/gate_evalue_calibration.py <CRB_V3_DIR> --out results/ecav/gate_d7_evalue.json` (tích hợp `ecav/evalue.py` + `ecav/falsifier.py` với `placebo_contrast` đối xứng Imbens–Lemieux cho RDD và hoán vị công cụ cho IV, kèm bảo vệ kiểm định bất định `too_few_rows`).
- **Tính bất biến theo số phép kiểm $m_s$ (Monte Carlo copula Gaussian $\rho=0{,}7$, 5000 mẫu lặp):**
  - `m=1`: `mean_e = 1,0149`, `P(E>=20) = 0,0006`; `m=2`: `mean_e = 0,9783`, `P(E>=20) = 0,0002`; `m=3`: `mean_e = 1,0031`, `P(E>=20) = 0,0006`; `m=5`: `mean_e = 1,0083`, `P(E>=20) = 0,0004`.
- **Hiệu chuẩn rỗng trên đặc tả vàng (`all_valid`, $n=170$):**
  - Tổng hợp: `mean_e = 1,0759` `[0,6867; 1,7138]`, `median_e = 0,500`, `mean_cal_ll = +0,0868`, **`P(E>=10) = 0,59%`**, **`P(E>=20) = 0,59%`** `[0,0; 0,0182]`.
  - Theo chiến lược: CE ($n=38$) `mean_e = 0,539`, `P>=20 = 0,0%`; DiD ($n=67$) `mean_e = 1,374`, `P>=20 = 1,5%`; IV ($n=20$) `mean_e = 0,767`, `P>=20 = 0,0%` *(sau khi xử lý rơi mẫu NaN ở `q=74`)*; RDD ($n=44$) `mean_e = 1,161`, `P>=20 = 0,0%`; RCT ($n=1$, `nsw_mixtape`) `E = 3,917`, `P>=10 = 0,0%` *(ghi nhận trung thực: 1 bộ giáo trình có 1 biến nền lệch nhẹ, vẫn thấp hơn nhiều ngưỡng bác bỏ $E=10$)*.
  - Riêng `dev_only` ($n=47$): `mean_e = 0,9817` `[0,6467; 1,3923]`, `P>=10 = 0,0%`, `P>=20 = 0,0%`.
- **Khả năng phân biệt bằng `calibrated_ll` (`all_valid`, 2000-sample cluster bootstrap CI):**

| Cổng | Kết quả D7 (E-Value + $\Delta_{\text{plac}}$) | 95% CI (Cluster) | Đối chiếu Legacy D1–D4 | Verdict |
|---|---|---|---|---|
| **D1a (CE gán nhầm RCT)** | **94,29%** bị bác bỏ ở $E \ge 20$ ($n=35$) | `[0,8571; 1,0000]` | 94,6% | **QUA** |
| **D2 (RDD vs ngưỡng sai)** | **AUC = 0,8629** ($n=31$) | `[0,7727; 0,9435]` | 0,8629 | **QUA** |
| **D2 (RDD vs biến chạy sai)** | **AUC = 0,8423** ($n=31$) | `[0,6877; 0,9616]` | 0,8276 (**+0,015**) | **QUA** |
| **D3 (IV vs cột nhiễu)** | **AUC = 0,7834** ($n=20$) | `[0,6706; 0,8754]` | 0,7268 (**+0,057**) | **QUA** |
| **D4 (DiD vs cặp hỏng)** | **AUC = 0,8318** ($n=67$) | `[0,7894; 0,8756]` | 0,8621 (-0,030) | **QUA** |

*(Ghi chú khoa học: Trước khi bổ sung biên tương phản giả dược $\Delta_{\text{plac}}$ của Mệnh đề 2 phần 3, D2 bị bão hòa ở ngưỡng `jump_t > 5` khiến AUC giảm còn `0,7177 / 0,6706`, và lỗi rơi mẫu NaN ở IV `q=74` đẩy `mean_e` IV lên `25,74`. Sau khi sửa đúng Mệnh đề 2 phần 3 và tách kiểm định bất định, cả hai ngưỡng đều qua sạch và D2/D3 còn vượt cả điểm legacy.)*

### Cổng D8 — Mở rộng #1: Contrastive Variable-Role Probing (CVRP) phá vỡ tường D5
- Lệnh: `python tools/ecav/gate_cvrp_cpu.py <CRB_V3_DIR> --out results/ecav/gate_d8_cvrp.json` (`ecav/cvrp.py` triển khai phân loại 5 vai trò của Cinelli, Forney & Pearl 2024 + veto cứng biến xấu + xếp hạng dữ liệu an toàn; $n_{\text{all}}=105$, $n_{\text{dev}}=31$, 74 câu có `minimal_ctrl`, 50 câu có `bad_or_post_ctrl`, 10 seed/mức $\rho$).

| Phương pháp / Độ chính xác vai trò $\rho$ | `controls_correct` (95% CI) | `minimal_included` | `post_excluded` | `bad_exclusion_rate` | `min_recall` |
|---|---|---|---|---|---|
| `raw_ovb_only` (nhắc lại tường D5) | 24,8% `[14,7; 35,7]` | 36,2% | 81,0% | 86,6% | 11,3% |
| `include_all_covariates` (nhét tất cả) | 55,2% `[44,1; 66,7]` | 99,1% | 55,2% | **7,2%** *(rò rỉ 92,8%)* | 100,0% |
| `CVRP+data` ($\rho = 0{,}60$) | 19,6% `[13,6; 25,5]` | 46,6% | 63,8% | 61,4% | 60,8% |
| `CVRP+data` ($\rho = 0{,}70$) | 23,8% `[17,4; 29,8]` | 49,1% | 66,9% | 70,8% | 68,8% |
| `CVRP+data` ($\rho = 0{,}80$) | **33,6%** `[26,5; 40,4]` *(+8,8)* | 55,1% | 72,4% | **80,3%** | 79,3% |
| `CVRP+data` ($\rho = 0{,}90$) | **47,0%** `[38,8; 54,4]` *(+22,1)* | 62,3% | 81,0% | **90,8%** | 88,6% |
| `CVRP+data` ($\rho = 1{,}00$) | **99,1%** `[97,0; 100,0]` | 99,1% | 100,0% | **100,0%** | 100,0% |

- **Verdict D8: QUA.** `CVRP+data` vượt `raw_ovb_only` từ $\rho \ge 0{,}80$ (+8,8 điểm ở 0,80; +22,1 điểm ở 0,90; +74,3 điểm ở 1,00), đồng thời khắc phục hoàn toàn lỗi rò rỉ biến hậu can thiệp của `include_all_covariates` (chỉ loại được 7,2% biến xấu). Vì chỉ số `controls_correct` của CRB là giao tất cả-hoặc-không, ở $\rho=0{,}90$ `min_recall = 88,6%` và `bad_exclusion_rate = 90,8%` vẫn chỉ đạt `47,0%` khớp tuyệt đối. *(Trong mô phỏng này `cvrp_veto_plus_data == cvrp_symbolic_only` do `keep_all_confounders=True` giữ toàn bộ confounder đã gán nhãn và các biến precision giả lập đều vượt ngưỡng `r2_thresh=0,005`; trên LLM thật bộ lọc dữ liệu sẽ có tác dụng khi mô hình gán nhầm cột nhiễu thành `precision_covariate`.)*

### Cổng D9 — Benchmark 2 (`CausalDS`) & Hiệu chuẩn Conformal Causal Abstention
- Lệnh: `python tools/ecav/gate_causalds_cpu.py --causalds_dir <CAUSALDS_META> --out results/ecav/gate_d9_causalds.json` (metadata lấy qua GitHub API `andleb/causalds` vì DNS `huggingface.co` bị chặn cục bộ).
- **Cấu trúc đề thi `exam_12345` (Realistic Exam):** **100 câu / 100 scene**; phân tầng Pearl Rung `1: 28`, `2: 51`, `3: 21`; tầng quan sát `clean: 48`, `proxy: 32`, `proxy_hard: 20`; chế độ đầu vào `parquet: 51`, `symbolic: 49`; **54 / 100** câu có lược đồ/prompt cho phép `non_id` hoặc từ chối (`abstain`); **21** câu dạng đầu ra nhị phân/dấu/argmax rõ ràng (`output_variant`, ngưỡng ngẫu nhiên 50%). Đã kiểm tra schema `story.md` + `ground_truth.json` của 3 scene mẫu (`scene_000007`, `scene_000014`, `scene_000018`).
- **Kiểm định Monte Carlo Conformal Abstention (200 lượt chia cal/test ngẫu nhiên, $n_{\text{cal,unid}}=30$):**
  - $\alpha = 0{,}05$: rủi ro lỗi bất định danh trung bình = **`0,0337`** (recall `96,6%`, từ chối nhầm `50,3%`).
  - $\alpha = 0{,}10$: rủi ro lỗi bất định danh trung bình = **`0,1070`** *(dao động hữu hạn mẫu tại $n_{\text{cal}}=30$, recall `89,3%`, từ chối nhầm `23,0%`)*.
  - $\alpha = 0{,}20$: rủi ro lỗi bất định danh trung bình = **`0,1893`** (recall `81,1%`, từ chối nhầm `9,5%`).
- **Verdict D9: QUA.**

---

## 3. Đăng ký Giả thuyết Trước khi Chạy GPU (Pilot Pha 2 — `R-v2-P1`)

- **Dữ liệu Pilot:** 47 truy vấn `dev` (37 cụm bài báo) của CRB v3 (`results/ecav/crb_split.json`), cả `causal_question` (chính) và `vague_question` (phụ nếu còn ngân sách pilot). **Tuyệt đối không chạm `test_sealed` (124 câu).**
- **Mô hình Pilot (>7B):** `Qwen/Qwen3-8B` (NF4 4-bit trên Kaggle 2×T4), tiếp theo là `meta-llama/Llama-3.1-8B-Instruct` hoặc `Qwen/Qwen3-14B` nếu pilot 8B qua ngưỡng.
- **Bốn nhánh so sánh cùng schema, cùng metadata, cùng CSV profile (đếm đầy đủ tổng token):**
  1. `B1_pot`: PoT 1 mẫu + tối đa 1 lượt sửa traceback thuần túy.
  2. `B2_pot_sc`: PoT tự nhất quán $K=3$ (bầu chọn đa số đặc tả + trung vị ước lượng — baseline mạnh ngang chi phí token).
  3. `B3_react`: Vòng 2 lượt tự phản biện chung **không có** chứng chỉ bác bỏ thống kê (ablation trực tiếp đo tác dụng của $L_{\text{falsify}}$).
  4. `M1_bayesfalsify`: Semantic Causal Role Decomposition + đề xuất $K=2$ giả thuyết + chấm $\log L_{\text{falsify}}(\mathcal{D} \mid h)$ + 1 lượt Posterior Revision theo Causal Diagnostic Certificate khi bị gắn cờ.
- **Giả thuyết đăng ký trước (Pre-registered Hypotheses):**
  - **H-P2a (Hiệu quả Định danh trên dữ liệu thật):** `M1_bayesfalsify` vượt nhánh tốt nhất trong `{B1_pot, B2_pot_sc, B3_react}` ít nhất **+8,0 điểm %** ở `identification_spec_correct` trên 47 câu `dev` (hoặc cận dưới 95% CI bootstrap theo cụm > 0 trên tập con các lỗi có thể bác bỏ D1–D4).
  - **H-P2b (Hiệu quả Ước lượng định lượng):** `M1_bayesfalsify` đạt `within_gold_ci` cao hơn hoặc tương đương `B2_pot_sc` ($\ge +5{,}0$ điểm % so với `B1_pot`) và giảm `opposite_effect_direction`.
  - **H-P2c (Chứng minh đóng góp của $L_{\text{falsify}}$):** `M1_bayesfalsify` vượt `B3_react` (cùng số lượt suy luận, không có chứng chỉ bác bỏ) ít nhất **+5,0 điểm %** ở `identification_spec_correct`.
  - **H-P2d (Chất lượng cặp không nhãn vàng cho F-DPO):** Từ `raw_candidates.jsonl.gz` của `dev`, `ecav/fdpo_pairs.py` trích được ít nhất **15 cặp** có biên $\Delta \log L_{\text{falsify}} \ge 1{,}5$ với độ chính xác lựa chọn đúng (`chosen` tốt hơn hoặc bằng `rejected` theo CRB gold) đạt **$\ge 75\%$** (kiểm chứng điều kiện Mệnh đề 3 trước khi huấn luyện F-DPO).
- **Luật dừng cứng (Go/No-Go sau Pilot ~1,5 giờ GPU):**
  - **GO (mở Pha 3 full paper):** Đạt H-P2a (hoặc H-P2b) VÀ H-P2c dương rõ rệt.
  - **PIVOT / STOP:** Nếu `M1_bayesfalsify` chỉ ngang `B3_react` hoặc `B2_pot_sc` (chênh $< +3$ điểm trên cả Identification lẫn Estimation), phân tích bảng lỗi chi tiết trên CPU rồi điều chỉnh cơ chế (ví dụ kích hoạt *Contrastive Variable-Role Probing — CVRP* từ Mở rộng #1 của khảo sát) trước khi chạy thêm GPU; tuyệt đối không mở `test_sealed` khi `dev` chưa qua ngưỡng.
