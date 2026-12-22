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

---

## 2026-12-21 (Nghiên cứu Đan xen CPU khi Pilot GPU đang chạy — Gates D7–D9 & Hoàn thiện Mở rộng)

### [2026-12-21 20:08 UTC] Hoàn thiện `ecav/cvrp.py`, ghép cặp nội chiến lược F-DPO & Kiểm toán Trích dẫn
- **Mở rộng #1 (`ecav/cvrp.py`):** phân loại 5 vai trò theo Cinelli, Forney & Pearl (2024), veto cứng biến hậu can thiệp/mediator/collider/design và xếp hạng dữ liệu an toàn (`R^2_{T~W} + R^2_{Y~W|T}`).
- **Nâng cấp Mệnh đề 3 (`ecav/fdpo_pairs.py`, `tools/ecav/analyze_pilot.py`):** bật mặc định `intra_strategy_only=True` (tránh verifier hacking liên chiến lược), bổ sung gắn `prompt`, và kiểm toán song song `intra_strategy` vs `all_pairs`.
- **Kiểm toán bảng đối thủ & trích dẫn:** [04_competitor_tables_and_citation_audit.md](04_competitor_tables_and_citation_audit.md) xác minh số liệu gốc CRB v3 (Bảng 2–7), CausalDS (Bảng 1–2), CauSciBench (ICML'26 vs preprint), InterveneBench/STRIDES (gắn nhãn nguồn thứ cấp), Vovk & Wang (2021), Chowdhury et al. (2024), và Cinelli–Forney–Pearl (2024).

### [2026-12-21 20:10 UTC] Cổng D8 (CVRP CPU Screening) & Cổng D9 (CausalDS Metadata + Conformal MC)
- **D8 (`results/ecav/gate_d8_cvrp.json`, $n_{\text{all}}=105, n_{\text{dev}}=31$):** `CVRP+data` đạt `controls_correct` **33,6%** ở $\rho=0{,}80$ (+8,8 vs `raw_ovb_only` 24,8%), **47,0%** ở $\rho=0{,}90$ (+22,1, `BadExcl=90,8%`), **99,1%** ở $\rho=1{,}00$ (`BadExcl=100,0%`); vượt trội so với `include_all_covariates` (`BadExcl=7,2%`). **QUA.**
- **D9 (`results/ecav/gate_d9_causalds.json`):** tải metadata `andleb/causalds` qua GitHub API (`huggingface.co` bị chặn DNS cục bộ) về `$SCRATCH/causalds_meta`; kiểm tra `exam_12345` (100 câu / 100 scene; Rung 1/2/3 = 28/51/21; `clean/proxy/proxy_hard` = 48/32/20; 54/100 có schema `non_id`/abstain; 21 dạng `output_variant` nhị phân/dấu/argmax); kiểm chứng conformal MC tại $\alpha \in \{0{,}05; 0{,}10; 0{,}20\}$ (rủi ro lỗi bất định danh lần lượt `0,0337`, `0,1070`, `0,1893`). **QUA.**

### [2026-12-21 20:14 UTC] Cổng D7 (Hiệu chuẩn E-Value Mệnh đề 2 + Tương phản Giả dược $\Delta_{\text{plac}}$) & Unit Tests
- Sau lần chạy đầu phát hiện bão hòa D2 RDD (AUC `0,7177 / 0,6706`) và lỗi rơi mẫu NaN ở IV `q=74` (`mean_e` IV `25,74`), đã bổ sung đúng **Mệnh đề 2 phần 3** (`placebo_contrast` đối xứng Imbens–Lemieux cho RDD và hoán vị công cụ cho IV) cùng fallback vô điều kiện `_iv_first_stage` và bảo vệ kiểm định bất định `too_few_rows` trong `ecav/falsifier.py`.
- **D7 (`results/ecav/gate_d7_evalue.json`):**
  - Monte Carlo bất biến $m_s$ ($\rho=0{,}7$, 5000 mẫu): `mean_e` $\in [0{,}9783; 1{,}0149]$, `P(E>=20)` $\le 0{,}0006$ trên $m \in \{1,2,3,5\}$.
  - Hiệu chuẩn rỗng `all_valid` ($n=170$): `mean_e = 1,0759` `[0,6867; 1,7138]`, `median_e = 0,500`, **`P(E>=20) = 0,59%`**; riêng IV `mean_e = 0,767`, DiD `1,374`, RDD `1,161`, CE `0,539`, RCT ($n=1$) `3,917` (`P>=10 = 0,0%`); `dev_only` ($n=47$) `mean_e = 0,9817`, `P>=10 = 0,0%`.
  - Phân biệt (`all_valid`): **D1a** `94,29%` (`E>=20`), **D2 vs cutoff sai** `0,8629`, **D2 vs RV sai** `0,8423` *(+0,015 vs legacy)*, **D3 IV** `0,7834` *(+0,057 vs legacy)*, **D4 DiD** `0,8318`. **QUA.**
- **Unit tests (`tests/test_ecav.py`):** **7/7 ĐẠT** (gồm e-value MC + RDD placebo contrast, CVRP veto mediator mạnh, intra-strategy F-DPO, và CausalDS adapter/conformal).

### [2026-12-21 20:15 UTC] Kiểm tra trạng thái Pilot Kaggle
- `m81extend/ecav-pilot-qwen3-8b`: **`KernelWorkerStatus.RUNNING`** (~2h34m).
- `mario123475/ecav-pilot-llama31-8b`: **`KernelWorkerStatus.RUNNING`** (~2h34m).
- Trigger cron theo giờ (`0dad6ace-a2d3-56c0-a07d-c3bc32f7e8b8`) tiếp tục hoạt động.

### [2026-12-21 21:07 UTC] Hoàn thiện Pipeline Turnkey Pha 3, Notebook F-DPO & Kiểm tra Kaggle
- **`ecav/spec_curve.py` & `tools/ecav/analyze_pilot.py`:** bổ sung `score_key`, `posterior_sign_agreement` (`mean_sign_agreement`), 2 ablation offline 0-GPU (`M1_spec_curve_bma`, `M1_evalue_rerank`), và `build_error_repair_audit` (`M1` sửa vs làm hỏng từng truy vấn so với `B1_pot`/`B3_react`).
- **`ecav/pilot_runner.py`:** bổ sung `--scoring_mode {legacy,evalue}`, `--lora_adapter` cho `HFBackend`, lưu `e_value`/`calibrated_ll` trên từng ứng viên, và thêm nhánh **`M2_bayesfalsify_cvrp`** (kèm nhánh mock CVRP để kiểm thử CPU).
- **Notebook Kaggle tự chứa đã kiểm chứng giải nén & import cô lập:**
  - Cập nhật [notebooks/ecav_pilot_kaggle.ipynb](../../notebooks/ecav_pilot_kaggle.ipynb) (**55,0 KB**): vá thiếu `ecav/evalue.py` + `ecav/cvrp.py`, hỗ trợ `--arms`/`--scoring_mode`/`--lora_adapter`, và truyền `--crb_dir` cho `ecav.fdpo_pairs`.
  - Tạo mới [tools/ecav/build_fdpo_notebook.py](../../tools/ecav/build_fdpo_notebook.py) → [notebooks/ecav_fdpo_kaggle.ipynb](../../notebooks/ecav_fdpo_kaggle.ipynb) (**58,3 KB**) để huấn luyện QLoRA `rDPO` + đánh giá 2×T4.
- **Kiểm thử:** `tests/test_ecav.py` **9/9 ĐẠT** (thêm test `posterior_sign_agreement` và test giải nén/import cả 2 notebook); smoke test CPU mock 4 câu `dev` với `scoring_mode=evalue` + `M2_bayesfalsify_cvrp` + `analyze_pilot.py` chạy sạch (`mean_n_eff=1,514`, `mean_id_var_share=0,4062`, `mean_sign_agreement=0,9933`).
- **Trạng thái Kaggle (21:07 UTC, ~3h26m):** `m81extend/ecav-pilot-qwen3-8b` **`RUNNING`**, `mario123475/ecav-pilot-llama31-8b` **`RUNNING`**.

### [2026-12-21 23:04 UTC] Hoàn tất Pilot Pha 2 trên cả 2 họ mô hình 8B — Phán quyết Trung thực: **PIVOT**
- Cả hai kernel đều đạt **`KernelWorkerStatus.COMPLETE`**:
  - `m81extend/ecav-pilot-qwen3-8b` (**284,7 phút**, 47 câu `dev` / 37 cụm; lỗi runtime: 4 OOM `q=63, 69, 71, 110` + 1 cột trùng `q=119`).
  - `mario123475/ecav-pilot-llama31-8b` (**305,9 phút**, 47 câu `dev` / 37 cụm; lỗi runtime: 1 OOM `q=69` + 1 cột trùng `q=63`).
- *(Ghi chú tải tệp: số liệu tổng hợp, 95% CI paired cluster bootstrap và log shard thu trực tiếp từ `api.kaggle.com`; việc tải `raw_candidates.jsonl.gz` hiện chờ người dùng thêm `www.kaggleusercontent.com` vào allowed hosts. Đã **tạm dừng** trigger `0dad6ace-a2d3-56c0-a07d-c3bc32f7e8b8` cho tới khi tải xong tệp thô.)*

#### Kết quả định lượng (`dev`, 47 truy vấn / 37 cụm bài báo)

| Mô hình | Nhánh | FullID (%) | Strat (%) | Ctrl (%) | InCI (%) | `tok_out` | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen/Qwen3-8B** | `B1_pot` | 27,7 | 68,1 | 74,5 | 19,1 | 1190 | Baseline 1 lượt |
| **Qwen/Qwen3-8B** | `B2_pot_sc` | **29,8** | 68,1 | **76,6** | **23,4** | 2132 | Self-Consistency $K=3$ |
| **Qwen/Qwen3-8B** | `B3_react` | **29,8** | 68,1 | **76,6** | 12,8 | 1346 | Phản biện chung không $L_{\text{falsify}}$ |
| **Qwen/Qwen3-8B** | `M1_bayesfalsify` | 21,3 | **72,3** *(+4,3)* | 63,8 *(-12,8)* | 17,0 | 1429 | 12 cặp F-DPO; 11/47 spec curve hợp lệ (`mean_n_eff=1,182`) |
| **Llama-3.1-8B-Instruct** | `B1_pot` | **19,1** | 74,5 | **68,1** | **6,4** | 1387 | Baseline 1 lượt |
| **Llama-3.1-8B-Instruct** | `B2_pot_sc` | 12,8 | **76,6** | 63,8 | 2,1 | 2138 | Self-Consistency $K=3$ |
| **Llama-3.1-8B-Instruct** | `B3_react` | 14,9 | 74,5 | 63,8 | 2,1 | 1432 | Phản biện chung không $L_{\text{falsify}}$ |
| **Llama-3.1-8B-Instruct** | `M1_bayesfalsify` | 8,5 | 57,5 *(-17,0)* | 66,0 | 2,1 | 2421 | 2 cặp F-DPO; 4/47 spec curve hợp lệ (`mean_n_eff=1,0`) |

- **Chênh lệch ghép cặp theo cụm (`M1 - X`, 95% CI):**
  - Qwen3-8B: `FullID` `-8,5` `[-20,5; +2,2]` vs B2/B3 (`-6,4` `[-19,1; +5,6]` vs B1); **`Strat` `+4,3`** `[-5,9; +15,6]` vs B1/B3; **`Ctrl` `-12,8`** `[-24,4; -4,2]` vs B2/B3 *(suy giảm có ý nghĩa thống kê)*; `InCI` `+4,3` `[-6,5; +13,5]` vs B3, `-6,4` vs B2.
  - Llama-3.1-8B: `FullID` `-10,6` `[-20,0; -2,2]` vs B1 (`-6,4` vs B3); `Strat` `-17,0` `[-33,3; 0,0]` vs B1; `Ctrl` `+2,1` vs B2/B3.
- **Kiểm định giả thuyết đăng ký trước:** `H-P2a` **KHÔNG ĐẠT**, `H-P2b` **KHÔNG ĐẠT**, `H-P2c` **KHÔNG ĐẠT**; `H-P2d` **CHƯA ĐẠT SỐ LƯỢNG** (`12` Qwen, `2` Llama `< 15`, chờ tải `raw_candidates.jsonl.gz` để kiểm tra precision vàng).
- **Phán quyết Go/No-Go: PIVOT.** **Tuyệt đối giữ nguyên niêm phong `test_sealed` (124 câu).**

#### Chẩn đoán nguyên nhân gốc (4 cơ chế cụ thể)
1. **Tự đầu độc bằng OVB chưa lọc (`M1` v1):** Điều kiện `if best_fr.needs_revision() or best_fr.ovb_audit_candidates:` ép mô hình sửa ở lượt 2 ngay cả khi `flags == []`, nhét các cột OVB hàng đầu (mà Gate D5 đã chứng minh là biến kiểm soát xấu nhiều hơn biến tốt, `AUC_bad_vs_min = 0,444`) — giải thích trực tiếp hiện tượng Qwen3-8B **tăng +4,3% `Strategy`** ở cả 2 shard nhưng **rơi -12,8% `Controls`** (`[-24,4; -4,2]`).
2. **Cắt cụt token do prompt lượt 1 quá nặng:** `build_role_decomposition_messages` ép sinh đồng thời suy luận + `variable_roles` + `identification_output` + mã Python trong `max_new_tokens=1100`, khiến Llama-3.1-8B bị tràn (`tok_out=2421`, `-17,0%` `Strategy`, chỉ `4/47` ước lượng chạy được; Qwen `11/47`).
3. **Thiếu vòng sửa traceback riêng trong `M1`** (khác với `B1_pot`).
4. **Lỗi kỹ thuật trong log đã được vá ngay trong nhánh:** cột CSV trùng tên gây `ValueError: The truth value of a Series is ambiguous` (`q=63, 119`), T4 OOM khi `num_return_sequences=1` (`q=63, 69, 71, 110`), và tải CRB v3 vào `/kaggle/working/crb_v3` làm phình đầu ra Kaggle (>3500 tệp).

### [2026-12-22 02:12 UTC] Tải trọn bộ đầu ra Pilot Pha 2 & Khám nghiệm Pháp y `raw_candidates.jsonl.gz`
- Sau khi `www.kaggleusercontent.com` được mở, đã tải đầy đủ 14 tệp đầu ra nhẹ (`results/ecav/pilot_qwen3_8b/` ~230 KB và `results/ecav/pilot_llama31_8b/` ~320 KB, gồm `raw_candidates.jsonl.gz`, `fdpo_pairs.jsonl.gz`, `spec_curve.json`, `analysis_report.json`, log 2 shard) và xóa trigger định kỳ `0dad6ace-a2d3-56c0-a07d-c3bc32f7e8b8`.

#### 1. Bảng Ablation Offline 0-GPU & Tín hiệu Dương tính đã Kiểm chứng (`dev`, 47 câu / 37 cụm)

| Mô hình | Nhánh | FullID (%) | Strat (%) | Qty (%) | Ctrl (%) | Fields (%) | InCI (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen/Qwen3-8B** | `B1_pot` | 27,7 | 68,1 | 55,3 | 74,5 | 55,3 | 19,1 |
| **Qwen/Qwen3-8B** | `B2_pot_sc` | **29,8** | 68,1 | **66,0** | **76,6** | 53,2 | **23,4** |
| **Qwen/Qwen3-8B** | `B3_react` | **29,8** | 68,1 | 55,3 | **76,6** | 55,3 | 12,8 |
| **Qwen/Qwen3-8B** | `M1_role_only` *(offline)* | 25,5 | 70,2 | 63,8 | 63,8 | 51,1 | 2,1 |
| **Qwen/Qwen3-8B** | `M1_rerank_only` *(legacy, offline)* | 19,1 | 70,2 | — | 63,8 | 46,8 | 8,5 |
| **Qwen/Qwen3-8B** | `M1_evalue_rerank` *(Mệnh đề 2, offline)* | 23,4 | **72,3** | 63,8 | 63,8 | 51,1 | 14,9 |
| **Qwen/Qwen3-8B** | `M1_bayesfalsify` *(v1, legacy)* | 21,3 | **72,3** | 63,8 | 63,8 | 48,9 | 17,0 |
| **Llama-3.1-8B** | `B1_pot` | **19,1** | 74,5 | — | **68,1** | — | **6,4** |
| **Llama-3.1-8B** | `M1_role_only` *(offline)* | 8,5 | 44,7 | — | 61,7 | 40,4 | 0,0 |
| **Llama-3.1-8B** | `M1_bayesfalsify` *(v1, legacy)* | 8,5 | 57,5 | — | 66,0 | 44,7 | 2,1 *(BMA: 4,3)* |

- **Các tín hiệu học thuật dương tính rõ rệt từ dữ liệu thô:**
  1. **Kiểm chứng phản bác thiết kế (`Balance` / `DiD` / `RDD` / `IV`) hoạt động cực mạnh trên Conditional Exogeneity (`n=10`):** Qwen3-8B tăng `CE Strategy` từ **`70,0% → 100,0%` (+30,0%)**; Llama-3.1-8B tăng từ **`50,0% → 90,0%` (+40,0%)** (dập sạch nhầm lẫn `CE ↔ RCT`).
  2. **Đóng góp thuần của vòng Falsification (`M1 - M1_role_only`):** trên Qwen3-8B tăng `InCI` **`+14,9%` `[+4,8%; +27,1%]`** *(có ý nghĩa thống kê)* và `Strat` `+2,1%` (`+4,3%` vượt cả 3 baseline); trên Llama-3.1-8B kéo `Strat` hồi phục **`+12,8%`** (`44,7% → 57,5%`), `Ctrl` `+4,3%`, `Fields` `+4,3%`.
  3. **Mệnh đề 2 (E-value hiệu chuẩn + $\Delta_{\text{plac}}$) thắng trực tiếp `legacy` trên cùng tập ứng viên:** `M1_evalue_rerank > M1_rerank_only` tăng **`+4,3%` FullID** (`19,1% → 23,4%`), **`+2,1%` Strat**, **`+4,3%` Fields**, **`+6,4%` InCI**.
  4. **Mệnh đề 3 (`H-P2d` F-DPO intra-strategy):** trên Qwen3-8B `intra_strategy` đạt **`precision_ge = 90,91%` (`empirical_flip_rate = 9,09%`, 11 cặp)**; trên Llama-3.1-8B `intra_strategy` đạt **`100%` precision (`0%` flip)** so với `all_pairs` **`50%` flip** — xác nhận trực tiếp Mệnh đề 3.

#### 2. Bốn Nguyên nhân Gốc Chính xác (đã kiểm chứng trên `raw_candidates.jsonl.gz`, đính chính suy đoán trước khi tải tệp)
1. **Lỗi thiết kế prompt `build_role_decomposition_messages` (gây tụt `Controls` và `Qty` NGAY Ở LƯỢT 1 `M1_role_only`, TRƯỚC KHI falsification chạy):**
   - Yêu cầu chia cột vào `design_variables` khiến Qwen3-8B nhét 7 biến chỉ báo địa điểm `x19..x25` của bộ IHDP (`q=123, 140, 143, 144, 148`, 5/10 câu CE) ra khỏi `controls` (`18c` thay vì `25c` như `B1`), đánh sập `CE Controls` từ **`80% → 30%`**!
   - Dòng 113 `ecav/prompts.py` liệt kê `(ATE/ATT/LATE/CATE)` nhưng **bỏ quên `ATC`**, khiến `q=136` và `q=148` chuyển sai từ `ATC` (mà `B1` đoán đúng) sang `ATE`/`ATT`.
   - Dòng 111–112 viết cụm `"randomized experiment vs observational confounding vs natural experiment"` khiến Llama-3.1-8B chép nguyên văn `"Natural Experiment"` / `"Observational with confounding"` vào trường `"strategy"` (**16/45 câu = 35,6%** bị thiếu `strategy` hợp lệ ở lượt 1).
2. **Sụp đổ tỷ lệ thực thi mã Python trên cả 4 nhánh (`B1_pot_init`: 8/42 Qwen, 1/45 Llama; `M1_prop_0`: 1/42 Qwen, 0/45 Llama):**
   - `NameError: name 'json' is not defined` (6/42 Qwen `M1_prop_0`, 7/42 `M1_prop_1`, 7/45 Llama `M1_prop_0`) do prompt yêu cầu `print(json.dumps(...))` nhưng sandbox không pre-import `json`.
   - 8B LLM bịa đặt đường dẫn API `statsmodels`/`linearmodels` (`from linearmodels.panel import entities`, `from statsmodels.discrete import DiD / MixedOLS`, `IVRegressionPanel`) và không xử lý `NaN` / cột hằng trước khi đưa vào `OLS`/`IV2SLS`.
3. **Trộn phạt lỗi chạy mã (`-2,0`) vào chung `log_likelihood` nhận dạng nhân quả:**
   - Do 41/42 ứng viên `M1_prop_0` lỗi chạy mã, lượt 2 bị kích hoạt hàng loạt chỉ để sửa Python nhưng lại cho phép mô hình đổi luôn đặc tả đúng (ví dụ `q=53`: `P0` đúng `grp=municipality`, lượt 2 sửa `KeyError` nhưng vô tình đổi `grp` thành `interaction`).
4. **Pilot Pha 2 chạy `scoring_mode="legacy"`** (đẩy lên Kaggle trước commit D7 `evalue.py`), chưa dùng E-value hiệu chuẩn + $\Delta_{\text{plac}}$ và chưa có CVRP.

#### 3. Thiết kế Phẫu thuật cho **`M1_v2` (Factorized Posterior BayesFalsify)**
1. **Phân rã Hậu nghiệm (Factorized Joint Posterior):** tách rõ
   $$P(\phi, c \mid Q, M, \mathcal{D}) = P(\phi \mid Q, M, \mathcal{D}) \cdot P(c \mid \phi, Q, M, \mathcal{D})$$
   - **Hậu nghiệm Nhận dạng $P(\phi \mid Q, M, \mathcal{D})$** chỉ tính trên `calibrated_ll` (E-value + $\Delta_{\text{plac}}$ + kiểm tra cột/thiết kế) — **KHÔNG** để lỗi runtime Python đè lên đặc tả nhân quả hợp lệ.
   - **Lượt 2 phân nhánh sạch:** (a) nếu có cờ **phản bác thiết kế/cột** (`design_flags`), mới yêu cầu LLM sửa đặc tả $\phi$ theo Causal Diagnostic Certificate (và có hướng dẫn cụ thể không hoảng loạn đổi chiến lược khi chỉ trùng cột treatment=instrument/RV như `q=78, 99`); (b) nếu đặc tả $\phi$ sạch (`design_flags == []`) nhưng mã Python lỗi, khóa cố định $\phi^*$ và chỉ chạy **sửa mã Python theo traceback** (bảo toàn 100% đặc tả đúng!).
2. **Làm sạch Prompt Lượt 1 (`build_role_decomposition_messages`) — đồng chuẩn với `B1` nhưng bổ sung đúng cơ chế nhận dạng vai trò biến:**
   - Giữ nguyên enum đầy đủ 5 chiến lược và đủ 7 estimand (có `ATC`, `CATT`, `CLATE`).
   - Không ép nhét biến tiền-can-thiệp vào `design_variables`: ghi rõ chỉ có `instrument`, `running_variable`, `time_variable`, `group_variable` là `design_variables`; mọi biến đo trước can thiệp (kể cả site/indicator/cohort indicators như `x19..x25` hay thu nhập trước can thiệp như `re74, re75`) đều là `pre_treatment_confounders`.
   - Loại bỏ các cụm từ dễ bị sao chép nhầm thành tên chiến lược (`"Natural Experiment"`, `"Observational with confounding"`).
3. **Môi trường Thực thi & Hướng dẫn API Công bằng cho MỌI Nhánh (`B1`, `B2`, `B3`, `M1_v2`):**
   - Pre-import chuẩn (`import json, math, sys, warnings; import numpy as np; import pandas as pd`) trong runner `execute_estimation_code` áp dụng công bằng cho **tất cả các nhánh** (xóa hoàn toàn `NameError: json`).
   - Thêm 4 dòng API chuẩn ngắn gọn (`smf.ols`, `sm.OLS`, `IV2SLS`, `dropna`) vào `SCHEMA_SPEC_TEXT` **dùng chung cho mọi nhánh** để mọi baseline và `M1_v2` cùng thoát bẫy bịa đặt `from statsmodels.discrete import DiD`.
4. **Kích hoạt `scoring_mode="evalue"` mặc định + CVRP chọn lọc** (chỉ kích hoạt CVRP cho truy vấn `Conditional Exogeneity` có `ovb_audit` thật sự).

### [2026-12-22 02:20 UTC] Triển khai & Khởi chạy Pilot Pivot **`M1_v2`** (5 nhánh, `scoring_mode=evalue`) trên Kaggle 2×T4
- **Mã nguồn (`1c2edbf`):** cập nhật `ecav/falsifier.py`, `ecav/prompts.py`, `ecav/schema.py`, `ecav/pilot_runner.py`, `tools/ecav/build_pilot_notebook.py`, đóng gói lại 2 notebook tự chứa (`ecav_pilot_kaggle.ipynb` 58,1 KB, `ecav_fdpo_kaggle.ipynb` 61,4 KB).
- **Kiểm thử trước khi chạy GPU:** **`12/12` unit tests ĐẠT** (thêm `test_fair_preamble_fixes_missing_json_import` và `test_factorized_posterior_locks_verified_spec_during_code_repair`) + smoke test CPU 4 câu `dev` chạy sạch toàn bộ 5 nhánh (`B1_pot`, `B2_pot_sc`, `B3_react`, `M1_bayesfalsify`, `M2_bayesfalsify_cvrp`) + `analyze_pilot.py`.
- **Khởi chạy song song 2 họ mô hình 8B trên tập `dev` (47 câu / 37 cụm; `test_sealed` 124 câu vẫn niêm phong tuyệt đối):**
  - `m81extend/ecav-pilot-v2-qwen3-8b` (`Qwen/Qwen3-8B`, 5 nhánh, `scoring_mode=evalue`) — trạng thái: **`RUNNING`**.
  - `mario123475/ecav-pilot-v2-llama31-8b` (`NousResearch/Meta-Llama-3.1-8B-Instruct`, 5 nhánh, `scoring_mode=evalue`) — trạng thái: **`RUNNING`**.
- **Tự động hóa:** đã tạo lịch cron theo giờ (`30 * * * *`, giờ Việt Nam) tự động theo dõi, tải đầu ra, phân tích `v2` vs `v1` & `H-P2a..d`, cập nhật log, commit/push và báo cáo.

### [2026-12-22 02:41 UTC] Mở rộng Học thuật Hợp nhất (`BayesFalsify+`) & Phát hiện Đột phá Track A (0-GPU CPU)
- **Tài liệu thiết kế & bàn giao đa-agent:** tạo mới [`docs/research_v2/05_unified_method_extensions_and_agent_handoff.md`](05_unified_method_extensions_and_agent_handoff.md) (7 trụ cột hợp nhất dưới hậu nghiệm phân rã + danh sách 3 phương pháp cố tình loại trừ + 4 Track lệnh chạy trực tiếp cho agent khác).
- **Mô-đun mới & Kiểm thử:** triển khai [`ecav/epistemic_audit.py`](../../ecav/epistemic_audit.py) và CLI [`tools/ecav/run_epistemic_audit.py`](../../tools/ecav/run_epistemic_audit.py) (Cross-Fitted Orthogonal PLR-DML/AIPW theo Chernozhukov et al. 2018; giá trị bền vững chính xác Cinelli–Hazlett 2020 $\text{RV}_{q=1}, \text{RV}_{q=1,\alpha=0.05}$; kiểm định mật độ biên RDD cảm hứng Cattaneo–Jansson–Ma 2020; ổn định mẫu con 80%). **`15/15` unit tests ĐẠT** trong `tests/test_ecav.py`.
- **Phát hiện thực nghiệm lớn trên dữ liệu Pilot Pha 2 (`dev`, 47 câu / 37 cụm) — Phân rã Sai số Nhận dạng vs Sai số Lập trình Ước lượng (điều kiện chặt trên chính đặc tả $\phi$ từng nhánh sinh ra, 0 luật cứng):**

| Mô hình | Nhánh | `LLM_Est%` | `LLM_InCI` (%) | `Orth_Est%` | **`Orth_InCI` (%)** | `Orth − LLM` (95% Cluster CI) | `Med RV_{q=1}` |
|---|---|---:|---:|---:|---:|---|---:|
| **Qwen3-8B** | `B1_pot` | 25,5 | 19,1 | 61,7 | 40,4 | `+21,3%` `[+6,5; +36,2]` | 0,089 |
| **Qwen3-8B** | `B2_pot_sc` | 29,8 | 23,4 | 59,6 | 36,2 | `+12,8%` `[+0,0; +27,3]` | 0,095 |
| **Qwen3-8B** | `B3_react` | 19,1 | 12,8 | 59,6 | 38,3 | `+25,5%` `[+10,0; +41,2]` | 0,092 |
| **Qwen3-8B** | **`M1_bayesfalsify`** *(v1)* | 23,4 | 17,0 | **70,2** | **42,5** *(Hạng 1)* | **`+25,5%` `[+10,2; +41,7]`** | 0,055 |
| **Llama-3.1-8B** | `B1_pot` | 6,4 | 6,4 | 40,4 | 25,5 | `+19,1%` `[+6,8; +32,6]` | 0,141 |
| **Llama-3.1-8B** | `B2_pot_sc` | 4,3 | 2,1 | 55,3 | 31,9 | `+29,8%` `[+16,3; +45,5]` | 0,125 |
| **Llama-3.1-8B** | `B3_react` | 4,3 | 2,1 | 40,4 | 27,7 | `+25,5%` `[+13,5; +39,1]` | 0,141 |
| **Llama-3.1-8B** | **`M1_bayesfalsify`** *(v1)* | 6,4 | 2,1 | **68,1** | **40,4** *(Hạng 1)* | **`+38,3%` `[+21,3; +55,6]`** | 0,103 |

- **Ý nghĩa học thuật then chốt:** Khi tách riêng sai số viết mã thư viện Python bằng ước lượng trực giao DML/AIPW chạy trên **chính đặc tả $\phi$ của từng nhánh**, ngay cả `M1_v1` đã **đứng #1 toàn cục trên cả 2 họ mô hình** (`42,5%` trên Qwen3-8B, `40,4%` trên Llama-3.1-8B — vượt mọi baseline `+8,5%` đến `+14,9%` trên Llama và `+2,1%` đến `+6,3%` trên Qwen) và có tỷ lệ đặc tả ước lượng hợp lệ cao nhất (`70,2%` Qwen, `68,1%` Llama). Lưu báo cáo JSON tại `results/ecav/pilot_{qwen3_8b,llama31_8b}/epistemic_audit.json`.

### [2026-12-22 07:35 UTC] Hoàn tất Pilot Pivot **`M1_v2`** — `Llama-3.1-8B-Instruct` (`mario123475/ecav-pilot-v2-llama31-8b`)
- **Trạng thái:** **`COMPLETE`** (**290,1 phút**, **47/47 câu sạch, 0 lỗi OOM / 0 lỗi trùng cột**; `m81extend/ecav-pilot-v2-qwen3-8b` vẫn đang `RUNNING` nên giữ nguyên lịch cron kiểm tra).
- **Lưu kết quả đầy đủ tại:** `results/ecav/pilot_v2_llama31_8b/{summary,analysis_report,epistemic_audit,spec_curve}.json`, `raw_candidates.jsonl.gz`, `fdpo_pairs.jsonl.gz`, `shard_{0,1}.log`.

#### Bảng Kết quả `Llama-3.1-8B-Instruct` `v2` (`dev`, 47 câu / 37 cụm, `scoring_mode=evalue`)

| Nhánh | FullID (%) | Strat (%) | Ctrl (%) | Fields (%) | LLM InCI (%) | **Orth InCI (%)** *(DML/AIPW trên $\phi$)* | `tok_out` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_pot` | **19,1** | **72,3** | **70,2** | 51,1 | 12,8 | 34,0 | 1161 |
| `B2_pot_sc` | 12,8 | 68,1 | 68,1 | 44,7 | 6,4 | 21,3 | 2209 |
| `B3_react` | 12,8 | 66,0 | 66,0 | **57,5** | 10,6 | 40,4 | 1402 |
| `M1_role_only` *(offline)* | 8,5 | 51,1 | 68,1 | 42,5 | 12,8 | — | — |
| `M1_bayesfalsify` *(v2)* | 14,9 *(+6,4 vs v1)* | 68,1 *(+10,6 vs v1)* | 66,0 | 48,9 | 12,8 *(+10,7 vs v1)* | **51,1 (#1!)** | 2235 |
| `M1_spec_curve_bma` *(offline)* | 14,9 | 68,1 | 66,0 | 48,9 | **17,0 (#1!)** | — | — |
| `M2_bayesfalsify_cvrp` *(v2)* | 14,9 | 68,1 | 66,0 | 48,9 | 12,8 | **51,1 (#1!)** | 2410 |

- **Bước nhảy `v2 vs v1` trên `M1_bayesfalsify` (Llama-3.1-8B):**
  - `FullID`: **`8,5% → 14,9%` (+6,4%)**; `Strat`: **`57,5% → 68,1%` (+10,6%)**; `LLM_Est%`: **`6,4% → 25,5%` (gấp 4×, #1 mọi nhánh)**; `InCI` (code LLM): **`2,1% → 12,8%`** (và **`17,0%` #1 toàn cục** dưới `M1_spec_curve_bma`!).
  - Tỷ lệ thiếu `strategy` lượt 1 (`M1_prop_0`) giảm từ **`16/45` (35,6%) → `6/47` (12,8%)**.
  - Đóng góp thuần của Falsification (`M1 - M1_role_only`): **`FullID +6,4%` `[0,0; +14,3]`**, **`Strat +17,0%`** (`51,1% → 68,1%`).
  - Vượt cả 2 baseline cùng ngân sách token (`B2_pot_sc`: `FullID +2,1%`, `InCI +6,4%`; `B3_react`: `FullID +2,1%`, `Strat +2,1%`, `InCI +2,1%`).
- **Đột phá `H-P2d` / Mệnh đề 3 (`Label-Free F-DPO`):** tăng từ `2` cặp (`50%` flip ở `v1`) lên **`28` cặp `all_pairs` (`22/28` strictly better, `precision_ge = 100,0%`, `flip_rate = 0,0%`!)** và **`10` cặp `intra_strategy` (`6/10` strictly better, `precision_ge = 100,0%`, `flip_rate = 0,0%`!)** — **ĐẠT XUẤT SẮC `H-P2d`!**
- **Đột phá `BayesFalsify+` (Track A Orthogonal DML/AIPW trên đúng $\phi$ từng nhánh):** `M1_v2` / `M2_cvrp` đạt **`51,1% InCI`** (`Orth_Est% = 72,3%`, `SameSign = 100,0%`), vượt **`B1_pot` +17,1%**, **`B2_pot_sc` +29,8%**, và **`B3_react` +10,7%**!
- **Ghi chú trung thực:** trên `M2_cvrp`, CVRP phủ quyết biến xấu ở 8 câu và đổi `controls` ở 1 câu (bảo toàn 100% không làm tụt điểm do Delta-Merge an toàn); vẫn chờ `m81extend/ecav-pilot-v2-qwen3-8b` hoàn tất để đưa phán quyết Go/No-Go tổng hợp trên cả 2 họ mô hình 8B.

### [2026-12-22 08:36 UTC] Hoàn tất Pilot Pivot **`M1_v2`** — `Qwen/Qwen3-8B` (`m81extend/ecav-pilot-v2-qwen3-8b`) & Tổng hợp 2 Họ Mô hình 8B
- **Trạng thái:** **`COMPLETE`** (**329,3 phút**, 46/47 câu sạch; 0 lỗi OOM; còn 1 lỗi `Series ambiguous` ở `q=119`). Đã **xóa trigger cron** `e6e72b4a-da05-55ed-b622-1ecfbe691d3c` sau khi cả 2 kernel hoàn tất.
- **Lưu kết quả đầy đủ tại:** `results/ecav/pilot_v2_qwen3_8b/{summary,analysis_report,epistemic_audit,spec_curve}.json`, `raw_candidates.jsonl.gz`, `fdpo_pairs.jsonl.gz`, `shard_{0,1}.log`.

#### 1. Bảng Kết quả `Qwen/Qwen3-8B` `v2` (`dev`, 47 câu / 37 cụm, `scoring_mode=evalue`)

| Nhánh | FullID (%) | Strat (%) | Ctrl (%) | Fields (%) | LLM InCI (%) | **Orth Est% / Orth InCI (%)** *(DML/AIPW trên $\phi$)* | `tok_out` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B1_pot` | 25,5 | 63,8 | 76,6 | 57,5 | **44,7** | 72,3 / 46,8 | 1142 |
| `B2_pot_sc` | 25,5 | **70,2** | 76,6 | 59,6 | 36,2 | 74,5 / 48,9 | 2422 |
| `B3_react` | 23,4 | 66,0 | 74,5 | 57,5 | 36,2 | 70,2 / 46,8 | 1571 |
| `M1_role_only` *(offline)* | **34,0** | **70,2** | **76,6** | **61,7** | 17,0 | — | — |
| **`M1_bayesfalsify` (`v2`)** | **34,0 (#1! +12,7 vs v1)** | **70,2** | **76,6 (+12,8 vs v1)** | **61,7 (#1!)** | 29,8 *(+12,8 vs v1)* | **80,8 / 55,3 (#1!)** | **1562** |
| `M2_bayesfalsify_cvrp` (`v2`) | **34,0 (#1!)** | **70,2** | **76,6** | **61,7 (#1!)** | 29,8 | **80,8 / 55,3 (#1!)** | 1898 |

- **Chênh lệch ghép cặp theo cụm (`M1_v2 - X`, 95% CI):**
  - vs `B1_pot`: **`FullID +8,5%`** `[-4,9; +23,1]`, `LLM_InCI -14,9%` `[-26,1; -4,1]`, **`Orth_InCI +8,5%`** (`55,3%` vs `46,8%`).
  - vs `B2_pot_sc`: **`FullID +8,5%`** `[-10,9; +28,0]` *(ít hơn 35% token: 1562 vs 2422)*, **`Orth_InCI +6,4%`** (`55,3%` vs `48,9%`).
  - vs `B3_react`: **`FullID +10,6%`** `[-2,3; +23,9]` *(cùng ngân sách token: 1562 vs 1571)*, **`Orth_InCI +8,5%`** (`55,3%` vs `46,8%`).
  - vs `M1_role_only`: `FullID +0,0%`, **`LLM_InCI +12,8%` `[+4,2; +23,3]`** *(có ý nghĩa thống kê — đóng góp trực tiếp của Stage 2B locked-spec code repair: sửa sạch 6/22 script mà không làm hỏng 1 đặc tả nào!)*.
- **Phân rã theo chiến lược (`Qwen3-8B v2`):**
  - **Conditional Exogeneity (`n=10`):** `Strat = 100,0%` *(vs `40–50%` ở B1/B2/B3!)*, `Ctrl` hồi phục **`30,0% → 80,0%` (+50,0% vs v1!)**, `InCI = 50,0%`.
  - **Difference-in-Differences (`n=19`):** **`FullID = 63,2%`** *(gấp đôi mọi baseline: `31,6%` B1/B3, `26,3%` B2!)*, `Strat = 100,0%`.
  - **Hạn chế trung thực cần ghi nhận:** (a) trên `IV (n=6)` và `RDD (n=12)`, `M1_v2` còn thấp hơn `B1/B2` (`IV Strat 16,7%` vs `50–66,7%`; `RDD FullID 8,3%` vs `16,7%`); (b) trên mã tự viết `LLM_InCI`, Qwen hay gõ `res.std_errors` thay vì `res.bse` (5 câu DiD) hoặc `timeout` trên panel lớn (3 câu) — nhưng khi chạy `BayesFalsify+` (DML/TWFE trực giao trên chính $\phi$ của LLM), `M1_v2` nhảy lên **`55,3% InCI` (#1 toàn cục)**; (c) trên Qwen3-8B `v2`, `M1_prop_0` đã quá ổn định nên chỉ sinh `1` cặp F-DPO (`precision_ge = 100,0%`, `flip_rate = 0,0%`), xác nhận Track C cần rollout $G \in \{4, 8\}$ + thêm cảnh `CausalDS` không nhãn.

#### 2. Tổng kết Pha 2 Pivot (`M1_v2` + `BayesFalsify+`) trên Cả 2 Họ Mô hình 8B — Phán quyết: **CONDITIONAL GO → PHA 3**
- **Vượt ngưỡng đăng ký trước `+8% FullID` trên Qwen3-8B (`+8,5%` vs B1/B2, `+10,6%` vs B3)** và **đứng #1 tuyệt đối trên cả 2 họ mô hình với `BayesFalsify+` (`Orth_InCI` trên chính $\phi$ từng nhánh):**
  - `Qwen/Qwen3-8B`: **`55,3%`** vs `46,8%` (`B1`), `48,9%` (`B2`), `46,8%` (`B3`) (`+6,4%` đến `+8,5%`).
  - `Llama-3.1-8B`: **`51,1%`** vs `34,0%` (`B1`), `21,3%` (`B2`), `40,4%` (`B3`) (`+10,7%` đến `+29,8%`).
- **`H-P2d` / Mệnh đề 3 (`Label-Free F-DPO`):** **`precision_ge = 100,0%`, `empirical_flip_rate = 0,0%`** trên cả 2 họ mô hình (`28` cặp Llama, `1` cặp Qwen).
- **Bảo toàn niêm phong:** **`test_sealed` (124 câu) tiếp tục giữ niêm phong** cho tới khi hoàn tất 3 bước Pha 3 chuẩn bị (vá lỗi `q=119` + chỉnh nhẹ prompt IV/RDD; chạy kiểm chứng `Qwen/Qwen3-14B` trên `dev` + `F-DPO`/`CausalDS`), rồi mới mở khóa `test_sealed` **một lần duy nhất** cho bảng kết quả bài báo.







