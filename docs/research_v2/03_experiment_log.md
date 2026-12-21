# Nhật ký Thí nghiệm Khoa học — Nhánh `antigravity/research`

> Ghi lại đầy đủ mọi kiểm tra CPU, cổng sàng lọc, pilot GPU và kết quả âm/dương (kèm ngày giờ UTC, mã thực thi, số liệu, khoảng tin cậy và đường dẫn tệp).

---

## 2026-12-21 (Pha 1 — Khảo sát, Lý thuyết, Cổng CPU & Xây dựng Gói `ecav/`)

### [2026-12-21 17:05 UTC] Khởi tạo nhánh nghiên cứu mới
- Tạo nhánh `antigravity/research` từ `claude/funny-cori-rt5wrv` (`934b6b2`), giữ nguyên nhánh cũ.
- Kiểm toán toàn bộ lịch sử đóng các nhánh dữ liệu thật ở nhánh cũ (CRB G2 AUC 0,513 trên 17 mục; CauSciBench thật trần 29%; QRData-CI trần 26%; ID-Query dừng ở C2) và khảo sát tài liệu A* 2025–2026.

### [2026-12-21 17:17 UTC] Cổng sàng lọc CPU D0–D5 trên CausalReasoningBenchmark v3 (0 giờ GPU)
- Lệnh: `python tools/ecav/gate_crb_diagnostics.py <CRB_V3_DIR> --out results/ecav/gate_crb_v3.json`
- Dữ liệu lưu: [results/ecav/gate_crb_v3.json](../../results/ecav/gate_crb_v3.json).
- Kết quả chính (95% CI bootstrap theo cụm bài báo, 2000 mẫu lặp):
  - **D0:** 174 truy vấn, 171 chấm hợp lệ (loại `75, 128, 131`), 174/174 có `vague_question`, 173 CSV $\le 80$ MB.
  - **D1a (Balance RCT vs CE):** **94,6%** `[0,8649; 1,0000]` bài quan sát CE bị phát hiện mất cân bằng; bài RCT thật qua cân bằng (`prop_auc = 0,557`). **QUA.**
  - **D1b (Balance IV encouragement):** AUC = `0,5673` ($n=21$). **ÂM — không dùng.**
  - **D2 (RDD local discontinuity):** AUC vs ngưỡng sai = **0,8629** `[0,7727; 0,9435]`; AUC vs cột nhiễu = **0,8276** `[0,6630; 0,9562]` ($n=31$). **QUA.**
  - **D3 (IV first-stage F):** **85,7%** `[0,7143; 1,0000]` đạt $F \ge 10$ (trung vị $F = 145{,}98$); AUC vs cột nhiễu = **0,7268** `[0,5791; 0,8592]` ($n=21$). **QUA.**
  - **D4 (DiD panel & switching, không nhìn Y):** **95,5%** `[0,8906; 1,0000]` vàng đạt; AUC vs cặp hỏng = **0,8621** `[0,8176; 0,9034]` ($n=67$). **QUA.** (Tỷ lệ đảo cặp lý thuyết cho F-DPO $\varepsilon_{\text{flip}} \approx 2{,}16\%$.)
  - **D5 (OVB screen chọn biến kiểm soát):** AUC cần vs nhiễu = `0,5978` `[0,4795; 0,7190]`; AUC xấu vs cần = `0,4436` `[0,3271; 0,5525]`. **ÂM (xác nhận Mệnh đề 1 — tương đương Markov):** không đưa vào $L_{\text{falsify}}$, giao cho LLM phân loại vai trò ngữ nghĩa.

### [2026-12-21 17:27 UTC] Khóa tập chia `dev` / `test_sealed` theo cụm bài báo
- Lệnh: `python ecav/splits.py <CRB_V3_DIR> --out results/ecav/crb_split.json` (seed `20261221`).
- Tệp khóa: [results/ecav/crb_split.json](../../results/ecav/crb_split.json).
- `dev`: **47 truy vấn / 37 cụm bài báo** (DiD 19, RDD 12, CE 10, IV 6).
- `test_sealed`: **124 truy vấn / 99 cụm bài báo** (DiD 48, RDD 32, CE 28, IV 15, RCT 1), giao cụm = $\emptyset$.

### [2026-12-21 17:29 UTC] Khảo sát học thuật & Khung lý thuyết hình thức (Subagent `Academic Technical Surveyor`)
- Tài liệu hoàn chỉnh (71 KB): [docs/research_v2/01_academic_survey_and_method_theory.md](01_academic_survey_and_method_theory.md).
- Xác minh 12 công trình 2025–2026, chuẩn hóa cảnh báo Roth (2022) & Lee et al. (2022), xây dựng 3 Mệnh đề hình thức (Mệnh đề 1–3) và 3 mở rộng đột phá (CVRP, Specification Curve Uncertainty, E-value Conformal Abstention).

### [2026-12-21 17:34 UTC] Kiểm thử đơn vị, Smoke Test CPU đầu cuối & Đóng gói Notebook Kaggle Pilot
- Unit tests (`tests/test_ecav.py`): **ĐẠT 100%** (bao gồm kiểm tra bắt lỗi `RCT FALSIFIED`, `PLACEBO REFUTATION FAILED`, `IV WEAK FIRST STAGE`, `RDD cutoff`, và ưu tiên bóc JSON tránh xung đột với `print` trong mã Python).
- End-to-end mock pilot trên 6 câu CRB v3 `dev` (`ecav/pilot_runner.py`, `ecav/fdpo_pairs.py`, `ecav/spec_curve.py`): chạy sạch toàn bộ 4 nhánh (`B1_pot`, `B2_pot_sc` `tok_out=312`, `B3_react`, `M1_bayesfalsify` `tok_out=306`), trích được 6 cặp F-DPO không nhãn vàng, tính `spec_curve` (`mean_n_eff=1,569`).
- Tối ưu tốc độ trên CSV lớn (`>15k` dòng cho balance/OVB, `>40k` dòng cho placebo) sau khi phát hiện 2 tệp DiD 68 MB trong `dev`.
- Đóng gói notebook tự chứa: [notebooks/ecav_pilot_kaggle.ipynb](../../notebooks/ecav_pilot_kaggle.ipynb) (**40,8 KB**) và script đẩy [kaggle/push_ecav_pilot.sh](../../kaggle/push_ecav_pilot.sh).

### [2026-12-21 17:35 UTC] Cổng D6 — Executable Outcome-Permutation Placebo trên 40 kịch bản thật CRB v3
- Lệnh: `python tools/ecav/gate_d6_placebo.py <CRB_V3_DIR> --limit 40 --out results/ecav/gate_d6.json`
- Dữ liệu lưu: [results/ecav/gate_d6.json](../../results/ecav/gate_d6.json).
- Kết quả: **30/40 (75,0%)** kịch bản chạy được (8 lỗi RDD thiếu `rdrobust`, 2 timeout); **30/30 (100,0%)** tái lập khớp hiệu ứng vàng trong biên 5%; **28/29 (96,6%)** vượt qua kiểm định giả dược hoán vị $Y$ (tỷ lệ báo động giả chỉ **3,4%**). **Verdict: QUA.**

---

## 2026-12-21 (Pha 2 — Pilot GPU trên Kaggle 2×T4, 47 câu `dev` / 37 cụm bài báo CRB v3)

### [2026-12-21 17:40 UTC] Đẩy 2 kernel Pilot Pha 2 song song (2 họ mô hình >7B)
- Nâng cấp `ecav/pilot_runner.py` hỗ trợ chia 2 shard song song trên 2 GPU T4 (`CUDA_VISIBLE_DEVICES=0` và `1`, mỗi GPU 23–24 câu) rồi tự gộp, kèm OOM fallback và lỗi từng câu độc lập.
- Tài khoản ưu tiên (theo yêu cầu người dùng):
  1. **`m81extend/ecav-pilot-qwen3-8b`**: `Qwen/Qwen3-8B` (NF4 4-bit, `dev` 47 câu, `causal_question`, 4 nhánh `B1_pot`, `B2_pot_sc`, `B3_react`, `M1_bayesfalsify`, ước lượng ~1,5 giờ).
  2. **`mario123475/ecav-pilot-llama31-8b`**: `NousResearch/Meta-Llama-3.1-8B-Instruct` (NF4 4-bit, `dev` 47 câu, `causal_question`, 4 nhánh tương tự, ước lượng ~1,5 giờ).
- Giả thuyết đăng ký trước: `H-P2a..d` tại [02_cpu_gates_and_preregistration.md](02_cpu_gates_and_preregistration.md).


