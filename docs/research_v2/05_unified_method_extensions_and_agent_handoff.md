# Đề xuất Mở rộng Học thuật Hợp nhất & Hướng dẫn Thực thi Đa-Agent (`BayesFalsify+`)

> **Tài liệu thiết kế cấp kiến trúc (Planning Tier) trên nhánh `antigravity/research`.**
> Mục tiêu: kết hợp có chọn lọc các phương pháp kinh tế lượng & thống kê–ML hàng đầu (2018–2026) đã được kiểm chứng trích dẫn thành **một khung Bayesian thống nhất duy nhất** (không ghép chắp vá), đồng thời cung cấp **hàng đợi tác vụ + câu lệnh chạy trực tiếp** để bất kỳ agent nào khác (hoặc máy chạy GPU độc lập) có thể kéo git về và thực thi ngay lập tức.

---

## 1. Kiến trúc Hợp nhất: 7 Trụ cột Dưới Một Hậu nghiệm Phân rã Duy nhất

Toàn bộ phương pháp quy về bài toán suy diễn hậu nghiệm phân rã có kiểm chứng trên giả thuyết nhân quả $h = (\phi, c)$ gồm đặc tả nhận dạng $\phi$ và mã ước lượng Python $c$:

$$P(\phi, c \mid Q, M, \mathcal{D}) = \underbrace{P_{\text{LLM}}(\phi \mid Q, M)^\gamma \cdot L_{\text{E-val}}(\mathcal{D} \mid \phi)}_{\text{Tầng 1: Hậu nghiệm Nhận dạng (M1\_v2 + CVRP)}} \;\times\; \underbrace{P(c \mid \phi, Q, M, \mathcal{D})}_{\text{Tầng 2: Ước lượng & Đối chứng Trực giao}}$$

### Bảng Tổng hợp Các Phương pháp Khảo sát đã Tích hợp & Đóng góp Học thuật

| # | Trụ cột Phương pháp | Nền tảng Lý thuyết (đã kiểm chứng) | Vấn đề thực nghiệm giải quyết | Mô-đun chạy được trên Git |
|---|---|---|---|---|
| **1** | **Factorized Posterior + Calibrated E-Value + $\Delta_{\text{plac}}$** | Vovk & Wang (2021, *Ann. Stat.*); Imbens & Lemieux (2008); Mệnh đề 2 | Chuẩn hóa mọi kiểm định dị thể/phụ thuộc (RCT/IV/RDD/DiD/Placebo) về 1 thước đo bất biến $m_s$; khóa $\phi^*$ khi sửa lỗi code | [`ecav/evalue.py`](../../ecav/evalue.py), [`ecav/falsifier.py`](../../ecav/falsifier.py), [`ecav/pilot_runner.py`](../../ecav/pilot_runner.py) |
| **2** | **Contrastive Variable-Role Probing (`CVRP`) + Safe Delta-Merge** | Cinelli, Forney & Pearl (2024, *Sociol. Methods Res.*); Mệnh đề 1 | Phá bức tường tương đương Markov (Gate D5: `AUC_bad_vs_min = 0,444`) bằng phủ quyết biến trung gian/collider theo ngữ nghĩa-thời gian trước khi xếp hạng thống kê | [`ecav/cvrp.py`](../../ecav/cvrp.py) (`M2_bayesfalsify_cvrp`) |
| **3** | **Cross-Fitted Orthogonal DML / AIPW Audit** *(MỚI)* | Chernozhukov et al. (2018, *Econometrics Journal*, 21(1):C1–C68) | Tách bạch **Sai số Nhận dạng (Identification Error)** vs **Sai số Lập trình/Ước lượng (Estimation Error)** trên đúng $\phi$ do LLM đề xuất (không luật cứng); phát hiện lỗi sai dạng hàm / sai dấu / sai thang đo trong mã Python LLM | [`ecav/epistemic_audit.py`](../../ecav/epistemic_audit.py), [`tools/ecav/run_epistemic_audit.py`](../../tools/ecav/run_epistemic_audit.py) |
| **4** | **Chứng chỉ Tri thức 2 Chiều ($E_{\text{falsify}} \times \text{RV}_q$)** *(MỚI)* | Cinelli & Hazlett (2020, *JRSS-B*, 82(1):39–67) + Vovk & Wang (2021) | Kết hợp Trục 1 (*Bác bỏ giả thiết kiểm định được* $E_{\text{falsify}}$) và Trục 2 (*Độ nhạy nhiễu ẩn không kiểm định được* $\text{RV}_{q=1}, \text{RV}_{q=1,\alpha=0.05}$) — giúp LLM trả lời chuẩn nhà kinh tế lượng | [`ecav/epistemic_audit.py`](../../ecav/epistemic_audit.py) |
| **5** | **Posterior-Weighted Specification Curve BMA + Refutation mở rộng** | Simonsohn, Simmons & Nelson (2020, *Nat. Hum. Behav.*); Cattaneo, Jansson & Ma (2020, *JASA*, 115(531):1449–1455); Sharma & Kiciman (2020) | Phân tách phương sai ước lượng vs phương sai nhận dạng (`id_var_share`, `posterior_sign_agreement`); bổ sung kiểm định thao túng mật độ biên RDD và ổn định mẫu con 80% | [`ecav/spec_curve.py`](../../ecav/spec_curve.py), [`ecav/epistemic_audit.py`](../../ecav/epistemic_audit.py) |
| **6** | **E-Value + Split-Conformal Causal Abstention (`CausalDS`)** | Angelopoulos & Bates (2023); `andleb/causalds` | Từ chối trả lời có bảo đảm rủi ro ($\le \alpha$) trên các câu bất định danh (`non_id`, `proxy_hard`) và kiểm chứng chống rò rỉ dữ liệu ngoài CRB v3 | [`ecav/causalds_adapter.py`](../../ecav/causalds_adapter.py) |
| **7** | **Label-Free `F-DPO (rDPO)` → `F-GRPO` đa-rollout không nhãn vàng** | Chowdhury et al. (2024, *ICML*); Shao et al. (2024, arXiv:2402.03300); Mệnh đề 3 | Chưng cất năng lực tự kiểm chứng bác bỏ vào thẳng trọng số mô hình (8B/14B) để LLM 1 lượt trả lời đúng ngay; mở rộng nguồn cặp không nhãn bằng cảnh sinh mới `CausalDS` (500+ cặp, 0 rò rỉ `test_sealed`) | [`ecav/fdpo_pairs.py`](../../ecav/fdpo_pairs.py), [`ecav/train_fdpo.py`](../../ecav/train_fdpo.py), [`notebooks/ecav_fdpo_kaggle.ipynb`](../../notebooks/ecav_fdpo_kaggle.ipynb) |

---

## 2. Các Phương pháp Khảo sát CỐ TÌNH LOẠI TRỪ (Kỷ luật Khoa học)

Để bài báo gọn, sắc và không trở thành "túi thủ thuật", ta **không** tích hợp 3 nhóm sau và sẽ nêu rõ lý do trong mục *Discussion / Limitations*:
1. **Khám phá đồ thị nhân quả thuần thống kê (`PC`, `GES`, `NOTEARS`) để chọn biến kiểm soát:** Gate D5 đã chứng minh trên 105 tập dữ liệu thật CRB v3 rằng đồ thị/tương quan thuần cho `AUC(bad vs min) = 0,4436 < 0,5` (phù hợp Mệnh đề 1 về tương đương Markov).
2. **Bộ đọc luật cứng / regex ép khuôn NL → Spec (nhánh cũ):** Triệt tiêu khả năng lý luận tự nhiên của LLM và sụp đổ trên metadata bài báo thực nghiệm tự do.
3. **Cắt cổng DiD theo kiểm định xu hướng song song trên $Y$ (`pre-trend p < 0,05`):** Roth (2022, *AER: Insights*) chứng minh lọc theo pre-trend trên $Y$ gây méo suy luận hậu-chọn-mẫu (*pre-testing bias*). Ta chỉ kiểm tra cấu trúc bảng $(G, T, D)$ không nhìn $Y$ ở pha lọc thiết kế.

---

## 3. Lộ trình Thực thi cho Các Agent Khác (`MULTI-AGENT HANDOFF`)

> **Luật cứng BẮT BUỘC cho mọi agent chạy từ nhánh `antigravity/research`:**
> 1. **Chỉ dùng mô hình `> 7B`** (`8B`, `14B`, `32B`). Không chạy thí nghiệm bài báo trên mô hình $\le 7\text{B}$.
> 2. **KHÔNG BAO GIỜ chạm tập `test_sealed` (124 câu trong `results/ecav/crb_split.json`)** cho tới khi pilot trên `dev` (47 câu) vượt điều kiện Go/No-Go đã đăng ký trước trong [`02_cpu_gates_and_preregistration.md`](02_cpu_gates_and_preregistration.md).
> 3. **Không bao giờ ghi `KAGGLE_API_TOKEN` hay token bất kỳ vào file/commit.** Luôn truyền qua biến môi trường dòng lệnh.
> 4. **Mọi commit phải chạy qua `python -m unittest` / `tests/test_ecav.py` ĐẠT 100%**, không commit tệp `> 20 MB`, và cập nhật kết quả (kể cả kết quả âm tính + 95% cluster bootstrap CI) vào [`03_experiment_log.md`](03_experiment_log.md).

### Track A — CPU 0-GPU: Phân rã Sai số Nhận dạng vs Ước lượng & Chứng chỉ 2D (Chạy ngay được)
Chạy kiểm toán `DML/AIPW + Cinelli-Hazlett RV_q + RDD Density + Subset Stability` trên mọi thư mục pilot đã tải (`pilot_qwen3_8b`, `pilot_llama31_8b`, và sau đó `pilot_v2_*`):

```bash
python tools/ecav/run_epistemic_audit.py \
  --pilot_dir results/ecav/pilot_qwen3_8b \
  --crb_dir /path/to/crb_v3 \
  --out results/ecav/pilot_qwen3_8b/epistemic_audit.json

python tools/ecav/run_epistemic_audit.py \
  --pilot_dir results/ecav/pilot_llama31_8b \
  --crb_dir /path/to/crb_v3 \
  --out results/ecav/pilot_llama31_8b/epistemic_audit.json
```
- **Đầu ra kỳ vọng cho Paper (Bảng Ablation mới):** so sánh `InCI` của `(LLM spec + LLM Python code)` vs `(LLM spec + Orthogonal DML/AIPW)` vs `(Concordance-gated BMA)`, kèm thống kê `RV_{q=1}` trung vị và tỷ lệ phát hiện thao túng RDD.

### Track B — Kaggle GPU (`2×T4`): Pilot Pivot `M1_v2 + M2_cvrp` trên 8B & Mở rộng `Qwen/Qwen3-14B`
- Hiện 2 kernel 8B (`m81extend/ecav-pilot-v2-qwen3-8b`, `mario123475/ecav-pilot-v2-llama31-8b`) đang chạy `dev` 5 nhánh (`B1`, `B2`, `B3`, `M1_v2`, `M2_cvrp`, `scoring_mode=evalue`).
- Agent khác có thể đóng gói & đẩy bản **`Qwen/Qwen3-14B`** trên `dev` (4-bit NF4 ~9 GB VRAM, chạy tốt trên 2×T4 song song 2 shard):

```bash
python tools/ecav/build_pilot_notebook.py \
  --model Qwen/Qwen3-14B \
  --subset dev \
  --scoring_mode evalue \
  --arms B1_pot B2_pot_sc B3_react M1_bayesfalsify M2_bayesfalsify_cvrp \
  --out /tmp/kaggle_v2_qwen3_14b/ecav_pilot_v2_qwen3_14b.ipynb
```

### Track C — Kaggle GPU (`2×T4`): Huấn luyện Label-Free `F-DPO (rDPO)` / Nâng cấp `F-GRPO`
1. Sau khi `pilot_v2_*` hoàn tất, trích xuất cặp `intra_strategy` không nhãn vàng (kỳ vọng số cặp tăng mạnh nhờ `exec_ok` tăng từ 2% lên >60%):
   ```bash
   python -m ecav.fdpo_pairs results/ecav/pilot_v2_qwen3_8b/raw_candidates.jsonl.gz \
     --crb_dir /path/to/crb_v3 \
     --out results/ecav/pilot_v2_qwen3_8b/fdpo_pairs.jsonl.gz
   ```
2. Đóng gói & chạy huấn luyện QLoRA `rDPO` ($\varepsilon_{\text{flip}}$ ước lượng thực nghiệm, ví dụ `0.10`):
   ```bash
   python tools/ecav/build_fdpo_notebook.py \
     --model Qwen/Qwen3-8B \
     --pairs results/ecav/pilot_v2_qwen3_8b/fdpo_pairs.jsonl.gz \
     --out notebooks/ecav_fdpo_kaggle.ipynb
   ```
3. **Mở rộng `F-GRPO` (Pha 3 — nếu muốn tăng quy mô cặp từ ~30 lên 500+ không rò rỉ CRB):**
   - Sinh rollout ($G=4$) trên 100 cảnh bảng thật của `CausalDS` (`exam_12345`) + 47 câu CRB `dev`.
   - Phần thưởng thuần không nhãn:
     $$R(h) = \text{calibrated\_ll}(\phi) + 0{,}5\,\mathbb{I}[\text{exec\_ok} \wedge \text{placebo\_pass}] + 0{,}3\,\mathbb{I}[\text{DML\_concordant}(z < 2)]$$
   - Tối ưu bằng `TRL GRPOTrainer` (hoặc lặp 2 vòng `rDPO` trên QLoRA 4-bit cho 2×T4) và đánh giá lại chế độ **1-turn zero-loop** trên `test_sealed` (so sánh `Base 1-turn` vs `F-DPO/F-GRPO 1-turn` vs `F-DPO + BayesFalsify`).

### Track D — Anti-Contamination Benchmark #2: `CausalDS` + Conformal Causal Abstention
1. Dùng [`ecav/causalds_adapter.py`](../../ecav/causalds_adapter.py) để chạy `Qwen3-8B` / `Qwen3-14B` trên 100 mục `CausalDS` (`exam_12345`: 28 Rung 1, 51 Rung 2, 21 Rung 3; 54 mục `non_id`/abstain).
2. Tách 50% calibration / 50% evaluation theo `scene_id`, hiệu chuẩn ngưỡng từ chối $\hat{\tau}_\alpha$ bằng `calibrate_abstention_threshold` tại $\alpha \in \{0{,}05, 0{,}10, 0{,}20\}$, báo cáo đường cong `Selective Accuracy vs Coverage` và `Abstention Recall` trên nhóm bất định danh (`non_id`).

---

## 4. Cấu trúc Bảng Kết quả Mục tiêu cho Bài báo A\*

1. **Table 1 (Main CRB v3 `test_sealed`, 124 queries / 99 paper clusters, `>7B` multi-family):** `B1_pot`, `B2_pot_sc`, `B3_react`, `M1_v2 (BayesFalsify)`, `M2 (BayesFalsify+CVRP)`, `F-DPO 1-turn`, `F-DPO + M2` — báo cáo `FullID`, `Strat`, `Ctrl`, `InCI`, `tok_out` và 95% cluster bootstrap CI.
2. **Table 2 (Identification vs Estimation Decomposition — Track A):** `LLM-code` vs `Cross-Fitted DML/AIPW on LLM-spec` vs `Concordance-Gated BMA`, chứng minh nguồn gốc sai số trên dữ liệu thực nghiệm thật.
3. **Table 3 (Ablations & Theory Verification):** `legacy` vs `calibrated E-value + Δ_plac` (Prop. 2); raw OVB vs `CVRP` (Prop. 1 / Gate D5 & D8); `all_pairs` vs `intra_strategy` F-DPO (Prop. 3); `causal_question` vs `vague_question`.
4. **Table 4 (Uncertainty & 2D Epistemic Certificate):** Posterior Specification Curve (`n_eff`, `id_var_share`, `sign_agreement`) + Cinelli–Hazlett `RV_{q=1}` + RDD Manipulation & Subset Refutation stability.
5. **Table 5 (Anti-Contamination External Validity on `CausalDS`):** Accuracy theo Rung 1/2/3 & Conformal Abstention Risk $\le \alpha$ trên 54 mục bất định danh.
