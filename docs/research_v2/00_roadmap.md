# Lộ trình Nghiên cứu Đột phá trên Nhánh `antigravity/research`

> Nhánh này tách biệt hoàn toàn với nhánh cũ `claude/funny-cori-rt5wrv` (kết thúc ở Round 106 — hệ bộ đọc cấu trúc + engine trên dữ liệu tổng hợp CLadder/CaLM). Mục tiêu của nhánh mới là xây dựng một **bài báo chuẩn hội nghị A\* (NeurIPS / ICML / ICLR / ACL)** giải quyết trực diện hai nút thắt lớn nhất của nhánh cũ: (1) thoát khỏi kiến trúc cứng nhắc kiểu rule-based parser, để LLM (>7B) suy luận và trả lời tự nhiên như LLM thực thụ; và (2) chứng minh cải thiện đo được trên **dữ liệu nghiên cứu thực nghiệm thật** (`CausalReasoningBenchmark v3`, 174 truy vấn từ 73 bài báo thật) kết hợp **benchmark chống rò rỉ dữ liệu** (`CausalDS`).

## 1. Kiến trúc Phương pháp: `BayesFalsify` + `Label-Free F-DPO`

Thay vì ép LLM dịch sang một khuôn cố định rồi giao cho bộ giải luật cứng, ta phát biểu suy luận nhân quả trên dữ liệu bảng thật thành **suy diễn hậu nghiệm Bayesian có kiểm chứng bác bỏ**:

$$P(h \mid Q, M, \mathcal{D}) \propto \underbrace{P_{\text{LLM}}(h \mid Q, M)^{\gamma}}_{\text{Tiên nghiệm ngữ nghĩa (LLM)}} \times \underbrace{L_{\text{falsify}}(\mathcal{D} \mid \phi_{\text{ref}}(h))}_{\text{Hợp lý bác bỏ thống kê không nhãn vàng}}$$

1. **Semantic Causal Role Decomposition** (`ecav/prompts.py`, `ecav/schema.py`): LLM phân rã vai trò nhân quả–thời gian của biến (*tiền can thiệp / hậu can thiệp / trung gian / collider / công cụ / biến chạy*) bằng ngôn ngữ tự nhiên — giải phần mà thống kê thuần bất lực do tương đương Markov (Mệnh đề 1, Cổng D5).
2. **Calibrated Executable Statistical Falsification (`L_falsify`)** (`ecav/falsifier.py`): Kiểm định không nhãn vàng các điều kiện định danh đặc thù trên dữ liệu thật $\mathcal{D}$ (cân bằng biến nền RCT vs CE, bước nhảy cục bộ RDD, kiểm định F giai đoạn 1 IV, cấu trúc bảng & chuyển trạng thái DiD không nhìn $Y$ theo Roth 2022) kết hợp **Universal Outcome-Permutation Placebo Refutation** trên chính mã Python LLM sinh ra (Mệnh đề 2).
3. **Test-Time Posterior Revision**: Phản hồi bằng *Causal Diagnostic Certificate* cô đọng, kèm đối chứng công bằng cùng số token (`B1_pot`, `B2_pot_sc`, `B3_react`).
4. **Label-Free Falsification-DPO (`F-DPO`)** (`ecav/fdpo_pairs.py`): Tự động trích cặp `(chosen, rejected)` từ chính biên chênh lệch $\log L_{\text{falsify}}$ **không cần nhãn vàng** (Mệnh đề 3: với cổng D4 DiD, tỷ lệ đảo cặp lý thuyết $\varepsilon_{\text{flip}} \approx 2{,}16\%$), huấn luyện QLoRA-rDPO trên 8B/14B để nâng cấp trực tiếp trọng số LLM (cải thiện ngay cả khi suy luận 1 lượt không cần vòng lặp).

## 2. Cấu trúc Tài liệu & Mã nguồn Khoa học trên Nhánh Này

| Đường dẫn | Nội dung | Trạng thái |
|---|---|---|
| [01_academic_survey_and_method_theory.md](01_academic_survey_and_method_theory.md) | Khảo sát chuyên sâu 2024–2026 (kinh tế lượng, benchmark, agents, label-free RL/DPO), 3 Mệnh đề hình thức & 3 mở rộng đột phá | **Hoàn tất** |
| [02_cpu_gates_and_preregistration.md](02_cpu_gates_and_preregistration.md) | Kết quả đầy đủ 7 cổng sàng lọc CPU (D0–D6), khóa tập chia `dev`/`test_sealed` và đăng ký trước giả thuyết cho Pilot Pha 2 | **Hoàn tất** |
| [03_experiment_log.md](03_experiment_log.md) | Nhật ký thí nghiệm có ngày giờ, số liệu, ngân sách token và verdict theo từng pha | **Đang cập nhật liên tục** |
| [04_competitor_tables_and_citation_audit.md](04_competitor_tables_and_citation_audit.md) | Bảng đối thủ & kiểm toán trích dẫn gốc (CRB v3, CausalDS, CauSciBench, Vovk–Wang, Chowdhury, Cinelli–Forney–Pearl) | **Hoàn tất** |
| [05_unified_method_extensions_and_agent_handoff.md](05_unified_method_extensions_and_agent_handoff.md) | Kiến trúc hợp nhất 7 trụ cột (`BayesFalsify+`: E-value, CVRP, DML/AIPW, RV_q, SpecCurve, Conformal CausalDS, F-DPO/F-GRPO) & Hàng đợi chạy đa-agent | **Hoàn tất (sẵn sàng chạy)** |
| `ecav/` | Gói mã nguồn sạch, độc lập (`splits`, `schema`, `evalue`, `cvrp`, `falsifier`, `epistemic_audit`, `prompts`, `evaluator`, `pilot_runner`, `fdpo_pairs`, `spec_curve`, `train_fdpo`, `causalds_adapter`) | **15/15 unit tests ĐẠT** |
| `results/ecav/crb_split.json` | Tập chia khóa theo cụm bài báo: `dev` (47 câu, 37 cụm) và `test_sealed` (124 câu, 99 cụm), loại 3 câu vàng lỗi (`75, 128, 131`) | **Đã khóa** |
| `tools/ecav/` | Bộ kiểm cổng CPU (`D0–D9`), `analyze_pilot.py`, `run_epistemic_audit.py` & bộ đóng gói notebook Kaggle (`build_pilot_notebook.py`, `build_fdpo_notebook.py`) | **Đã chạy & kiểm chứng** |
| `notebooks/ecav_pilot_kaggle.ipynb` & `ecav_fdpo_kaggle.ipynb` | Notebook Kaggle 2×T4 tự chứa cho Pilot `M1_v2 + M2_cvrp` (`scoring_mode=evalue`) và huấn luyện QLoRA `rDPO` | **Đang chạy `M1_v2`** |
| `tests/test_ecav.py` | Kiểm thử đơn vị và tích hợp trên CPU (schema, e-value, CVRP, Factorized Posterior, DML/AIPW, RV_q, RDD density, notebooks) | **15/15 ĐẠT** |

## 3. Kế hoạch Ba Pha & Luật Dừng Khoa học

- **Pha 1 (CPU — Đã hoàn tất):** Khảo sát học thuật + chạy cổng CPU D0–D6 + khóa tách tập bài báo + viết & kiểm thử `ecav/` + sinh notebook Kaggle.
- **Pha 2 (GPU Pilot — ~1–1,5 giờ trên Kaggle 2×T4):** Chạy trên 47 câu `dev` của CRB v3 (Qwen3-8B, sau đó Qwen3-14B / Llama-3.1-8B), lưu toàn bộ ứng viên thô `raw_candidates.jsonl.gz`.
  - *Ngưỡng đi tiếp đăng ký trước:* `M1_bayesfalsify` vượt baseline mạnh nhất cùng ngân sách token (`B2_pot_sc`, `B3_react`) ít nhất **+8 điểm** ở `Full Identification` hoặc `Within Gold CI` (và phân tích sai số cho thấy phần tăng đến thực chất từ $L_{\text{falsify}}$).
- **Pha 3 (Full Paper A\* — Mở rộng sau khi Pilot đạt):**
  1. Chạy xác nhận một lần trên 124 câu `test_sealed` (cả `causal_question` lẫn `vague_question`) trên đa họ/cỡ mô hình (`Qwen3-8B`, `Llama-3.1-8B`, `Qwen3-14B`, `Qwen3-32B`).
  2. Huấn luyện **Label-Free `F-DPO` (rDPO)** từ cặp không nhãn vàng (CRB `dev` + cảnh sinh mới `CausalDS`) và đo cải thiện ở chế độ LLM 1 lượt + đo quên.
  3. Đánh giá mở rộng trên **CausalDS** (bổ sung *E-Value + Conformal Abstention*) và báo cáo *Posterior-Weighted Specification Curve Uncertainty*.

## 4. Quy ước Phân tầng Mô hình cho Nhánh `antigravity/research`

- **Tầng Mô hình Mạnh (Planning / `pro`):** Đề xuất phương pháp nghiên cứu, xây dựng mệnh đề toán học, thiết kế thí nghiệm và giả thuyết đăng ký trước, phản biện (red-team), đánh giá Go/No-Go, và kiểm chéo nguồn/số liệu cuối cùng trước khi đưa vào paper hoặc slide.
- **Tầng Mô hình Nhẹ (Execution / subagent `flash` cho survey & code theo chỉ dẫn; `flash_lite` chỉ cho tra cứu đơn giản):** Thực hiện khảo sát tài liệu theo danh sách câu hỏi và tiêu chí xác minh do mô hình mạnh giao; viết mã theo đặc tả kỹ thuật chi tiết; chạy unit test, cổng CPU, đẩy/tải kernel Kaggle và cập nhật nhật ký thí nghiệm.
- **Hai hàng rào kiểm soát bắt buộc:**
  1. *Kiểm soát khảo sát:* Mọi trích dẫn, mã arXiv và con số benchmark do agent nhẹ thu thập phải kèm URL và đoạn trích gốc, và được mô hình mạnh kiểm chéo trước khi đưa vào tài liệu chính hoặc bài báo (khớp quy ước `CLAUDE.md` mục 3b).
  2. *Kiểm soát mã nguồn:* Mô hình nhẹ chỉ viết mã theo đặc tả rõ giao diện, công thức và bẫy cần tránh; mọi mô-đun mới bắt buộc qua unit test và kiểm tra chống rò rỉ (`dev` vs `test_sealed`) trên CPU trước khi chạy GPU.

