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


