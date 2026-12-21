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
