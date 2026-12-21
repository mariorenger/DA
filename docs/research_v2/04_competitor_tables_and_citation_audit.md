# Bảng Đối thủ & Kiểm toán Trích dẫn Học thuật (Verified Competitor Tables & Citation Audit)

> Tài liệu này tập hợp số liệu nguyên bản đã kiểm chứng trực tiếp từ bản arXiv/PMLR gốc (URL + phiên bản cụ thể) cho các benchmark và nền tảng lý thuyết cốt lõi của `BayesFalsify` + `F-DPO` (`docs/research_v2/01_academic_survey_and_method_theory.md`).

---

## 1. CausalReasoningBenchmark v3 (Benchmark 1 — Dữ liệu thực nghiệm thật)

- **Nguồn xác minh:** Sawarni, A., Tan, J., & Syrgkanis, V. (2026). *CausalReasoningBenchmark: A Real-World Benchmark for Disentangled Evaluation of Causal Identification and Estimation*. `arXiv:2602.20571v3` (27/09/2026). URL: https://arxiv.org/html/2602.20571v3
- **Cấu trúc bộ dữ liệu (Bảng 2–4 nguyên bản):**
  - Tổng cộng **174 truy vấn / 139 bộ dữ liệu**: **120 truy vấn / 85 bộ dữ liệu** từ 73 bài báo bình duyệt (*JOP, AJPS, APSR*) và **54 truy vấn / 54 bộ dữ liệu** từ 3 giáo trình kinh tế lượng (*The Mixtape*, *The Effect*, *What If*).
  - Phân bố chiến lược: DiD **67** (37 bộ dữ liệu), RDD **44** (39), CE **40** (40), IV **22** (22), RCT **1** (1).

### Bảng 5 — Hiệu năng tổng hợp của GPT-5.3 Baseline (174 truy vấn)

| Nhóm chỉ số | Chỉ số | Giá trị báo cáo (GPT-5.3) |
|---|---|---|
| Identification | Strategy correct | **81.0%** (141/174) |
| Identification | Causal quantity correct | 74.7% (130/174) |
| Identification | Treatments correct | 87.4% (152/174) |
| Identification | Outcomes correct | 96.0% (167/174) |
| Identification | Minimal controlling set included | 75.9% (132/174) |
| Identification | Post-treatment set excluded | 94.3% (164/174) |
| Identification | Controls correct | 70.7% (123/174) |
| Identification | Strategy-specific fields correct | 90.8% (158/174) |
| Identification | **Identification spec correct (all checks)** | **37.9%** (66/174) |
| Estimation | Median absolute error $\|\hat{\tau}-\tau^\star\|$ | 0.052 `[0.005, 0.447]` |
| Estimation | Median percentage error | 13.5% |
| Estimation | Median CI Jaccard overlap | 0.63 |
| Estimation | CI Overlap | 89.1% |
| Estimation | Estimate Within gold CI | 83.3% |
| Estimation | Null Hypothesis Agreement | 79.3% |
| Estimation | Opposite Direction Flag | 1.15% |

### Bảng 6 — Phân rã theo từng chiến lược (GPT-5.3 Baseline)

| Chiến lược | #Queries | Strategy (%) | Full ID (%) | Med. %Err (%) |
|---|---:|---:|---:|---:|
| Difference-in-Differences | 67 | 94.0 | 59.7 | 9.7 |
| Regression Discontinuity | 44 | 95.5 | 11.4 | 21.0 |
| Instrumental Variable | 22 | 86.4 | 36.4 | 50.1 |
| Conditional Exogeneity | 40 | 40.0 | 30.0 | 4.0 |
| RCT | 1 | 100.0 | 100.0 | 0.0 |
| **Overall** | **174** | **81.0** | **37.9** | **13.5** |

### Bảng 7 — Phân loại lỗi định danh trên 108 trường hợp sai (có thể chồng lấp)

| Nhóm lỗi | Loại lỗi cụ thể | Số ca |
|---|---|---:|
| Control variables | Missing required controls | 42 |
| Control variables | Included bad / post-treatment controls | 10 |
| Estimand | `CATE → LATE` (chủ yếu ở RDD) | 28 |
| Estimand | `CLATE → LATE` | 7 |
| Estimand | Other estimand errors | 9 |
| Strategy | `CE → RCT` (nhầm nghiên cứu quan sát thành RCT) | 24 |
| Strategy | `DiD → CE` or `IV → CE` | 7 |
| Strategy | Other strategy errors | 2 |
| Variable specification | Wrong treatment variable | 22 |
| Variable specification | Wrong outcome variable | 7 |
| Design-specific fields | Wrong IV-specific fields | 9 |
| Design-specific fields | Wrong RDD / DiD-specific fields | 7 |

---

## 2. CausalDS (Benchmark 2 — Anti-Contamination SCM + Abstention)

- **Nguồn xác minh:** Leban, A., Saarinen, T., & Sun, Y. (2026). *CausalDS: Benchmarking Causal Reasoning in Data-Science Agents*. `arXiv:2607.08093v2` (14/10/2026). URL: https://arxiv.org/html/2607.08093v2 ; mã nguồn: https://github.com/andleb/causalds *(README của kho ghi chú `Paper (ICLR 2027)` — cần giữ ghi chú này khi trích dẫn).*

### Bảng 1 — Realistic Exam Leaderboard (100 tasks, trung bình 3 lần chạy; `CausalDSScore ↓`)

| Hạng | Mô hình (`●` đóng, `▲` mở) | CausalDSScore ↓ | Comp. rank ↓ | Pass Rate ↑ (%) | any-of-3 / all-of-3 (%) | Med. NRel. Err ↓ | $S_{\text{NR}}$ ↓ | Valid cont. | Tokens (k/task) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `●` GPT-6 Astra | 0.2112 | 0.288 | 96.1 ± 1.7 | 100.0 / 94.1 | 0.084 ± 0.041 | 0.507 ± 0.186 | 39.0/39 | 5.1 |
| 2 | `▲` GLM 5.3 | 0.2682 | 0.348 | 72.8 ± 2.0 | 82.4 / 64.7 | 0.080 ± 0.011 | 0.454 ± 0.047 | 38.3/39 | 235.9 |
| 3 | `●` Gemini 3.1 Pro | 0.2754 | 0.409 | 78.7 ± 3.2 | 88.2 / 67.6 | 0.140 ± 0.081 | 0.525 ± 0.197 | 38.3/39 | 160.3 |
| 4 | `▲` DeepSeek V4.1 Flash | 0.2805 | 0.379 | 73.5 ± 2.9 | 85.3 / 64.7 | 0.149 ± 0.042 | 0.489 ± 0.035 | 39.0/39 | 247.4 |
| 5 | `●` Claude Fable 5.1† | 0.2940 | 0.500 | 68.6† ± 2.9 | 79.4† / 61.8† | 0.103 ± 0.012 | 0.501 ± 0.048 | 35.0/39† | 25.0 |
| 6 | `▲` Kimi K3 | 0.2943 | 0.470 | 66.7 ± 6.1 | 82.4 / 52.9 | 0.099 ± 0.013 | 0.464 ± 0.052 | 39.0/39 | 74.9 |
| 7 | `▲` K2-MoVA 36B-A4B | 0.3003 | 0.561 | 72.1 ± 4.8 | 85.3 / 58.8 | 0.166 ± 0.059 | 0.527 ± 0.162 | 38.3/39 | 455.8 |
| 8 | `●` Claude Opus 4.8 | 0.3537 | 0.409 | 81.4 ± 1.7 | 88.2 / 76.5 | 0.186 ± 0.033 | 0.747 ± 0.167 | 38.7/39 | 21.5 |
| 9 | `▲` Kimi K2.6 | 0.3848 | 0.561 | 76.8 ± 10.0 | 91.2 / 61.8 | 0.186 ± 0.038 | 0.790 ± 0.259 | 38.7/39 | 439.1 |
| 10 | `▲` Qwen 3.6 35B | 0.3925 | 0.712 | 66.5 ± 3.8 | 82.4 / 55.9 | 0.203 ± 0.041 | 0.764 ± 0.167 | 35.0/39 | 200.7 |
| 11 | `●` GPT-5.5 | 0.5603 | 0.530 | 81.0 ± 1.2 | 94.1 / 70.6 | 0.223 ± 0.042 | 1.308 ± 0.252 | 37.7/39 | 31.2 |
| 12 | `▲` Gemma 4 26B | 0.6621 | 0.833 | 59.2 ± 3.0 | 79.4 / 41.2 | 0.267 ± 0.041 | 1.352 ± 0.168 | 38.7/39 | 32.7 |

### Điểm nhấn Bảng 2 — Hard Exam (200 tasks, 3 runs; $n_{\text{bin}}=97$)

- Top dẫn đầu: GLM 5.3 (`0.5591`, PR `73.0%`), Claude Fable 5.1 (`0.6270`, PR `85.4%`), DeepSeek V4.1 Flash (`0.6390`, PR `83.9%`), GPT-6 Astra (`0.7325`, PR `90.4%`, $S_{\text{NR}} = 1.475$).
- Mô hình mở 26B–35B: Qwen 3.6 35B (`1.3367`, PR `57.6%`, Med. NRel. Err `0.375`), Gemma 4 26B (`1.5941`, PR `47.4%`, Med. NRel. Err `1.022`).
- **Phát hiện gốc thúc đẩy Mở rộng #2 & #3 của chúng ta:** Trong Section 6 của CausalDS, tác giả khẳng định khoảng tin cậy danh nghĩa 95% đều thiếu độ phủ (ba phần tư số ca trượt là khoảng đặt đúng tâm nhưng quá hẹp) và các mô hình dù trả lời đúng gần như mọi truy vấn định danh được vẫn chỉ từ chối khoảng một nửa số truy vấn bất định danh.

---

## 3. CauSciBench (ICML 2026) & InterveneBench / STRIDES (2026)

### CauSciBench
- **Bản chính thức ICML 2026:** Acharya, S., Zhang, T. J., Kim, A., ..., Schölkopf, B., & Jin, Z. (2026). *CauSciBench: Can LLMs Automate Causal Inference in Real-World Scientific Research?* `PMLR 306:332–384`. URL: https://proceedings.mlr.press/v306/acharya26a.html ; PDF OpenReview: https://openreview.net/pdf?id=v9d4RqaPFO
  - Đánh giá **7 mô hình tiên phong** trên **hơn 300 truy vấn** từ 3 nguồn (bài báo thật, QRData-CI, tổng hợp). Hai nguyên nhân suy giảm chính trên dữ liệu thật: chọn sai phương pháp (thiên lệch mạnh về OLS) và chọn quá nhiều biến kiểm soát.
- **Bản preprint 2025:** https://zhijing-jin.com/files/papers/2025_CauSciBench.pdf
  - 367 tác vụ dựa trên hơn 100 bài báo thuộc 9 lĩnh vực; mô hình tốt nhất là **OpenAI-o3 (CoT)** vẫn có **MRE = 48.96%** trên bài báo thật.

### InterveneBench / STRIDES
- **Nguồn:** Shi, S., et al. (2026). *InterveneBench: Benchmarking LLMs for Intervention Reasoning and Causal Study Design in Real Social Systems*. `arXiv:2603.15542v1`. *(Ghi nhận qua tóm tắt học thuật thứ cấp — cần đối chiếu PDF gốc trước khi đưa con số cuối vào bản nộp camera-ready.)*
- 744 nghiên cứu khoa học xã hội bình duyệt; vanilla GPT-5.1 đạt `0.578` tổng hợp (`49.3%` chọn đúng chiến lược); hệ đa tác nhân STRIDES đạt `0.665` (+15.1%; +25.1% trên Gemini-3-Flash); Best-of-6 chỉ tăng +7.5%; SFT trực tiếp gây quên thảm khốc cho cấu hình đa tác nhân.

---

## 4. Kiểm toán Các Trích dẫn Lý thuyết Cốt lõi

| Công trình | Nơi đăng / URL | Mệnh đề / Định lý xác minh | Ghi chú đối chiếu với `BayesFalsify` |
|---|---|---|---|
| **Vovk, V., & Wang, R. (2021)** | *Annals of Statistics* 49(3), 1736–1754; https://arxiv.org/pdf/1912.06116 | **Prop. 2.1**: bộ hiệu chuẩn $p$-to-$e$ là hàm giảm $f:[0,1]\to[0,\infty]$ tích phân $\le 1$ (như $\kappa p^{\kappa-1}$). **Prop. 3.1**: trung bình cộng $M_K$ trội thiết yếu (*essentially dominates*) mọi hàm gộp e-value đối xứng dưới phụ thuộc tùy ý. | Khớp trực tiếp với Mệnh đề 2 và triển khai `ecav/evalue.py` + Gate D7. |
| **Chowdhury, S. R., Kini, A., & Natarajan, N. (2024)** | *ICML 2024* (PMLR 235); https://arxiv.org/abs/2403.00409 | Hàm mất mát rDPO không chệch với nhiễu đảo nhãn $\varepsilon < 1/2$; **cận dưới-tối ưu** $O\!\left(\frac{1}{1-2\varepsilon}\sqrt{\frac{d}{n}}\right)$ dưới lớp chính sách log-linear và độ phủ đặc trưng tốt của SFT. | Khớp trực tiếp với Mệnh đề 3 và `ecav/train_fdpo.py`. |
| **Cinelli, C., Forney, A., & Pearl, J. (2024)** | *Sociological Methods & Research* 53(3), 1071–1104; https://ideas.repec.org/a/sae/somere/v53y2024i3p1071-1104.html | Phân loại good/bad controls (confounder, precision covariate, mediator, collider/selection, instrument/M-bias). | Khớp trực tiếp với Mở rộng #1 (`ecav/cvrp.py`) + Gate D8. |

---

## 5. Ghi chú Nhất quán Phiên bản (Consistency Audit Note)

1. **CausalDS:** Bản arXiv là `2607.08093v2` (14/10/2026), trong khi README của kho GitHub chính thức ghi `Paper (ICLR 2027)`. Trong tài liệu của ta nên ghi rõ cả arXiv ID lẫn ghi chú venue theo README kho nguồn.
2. **CRB v2 vs. v3:** Số liệu GPT-5.3 thay đổi từ `v2` (173 truy vấn: Strategy `79.2%`, Full ID `34.1%`) sang **`v3`** (174 truy vấn: Strategy **`81.0%`**, Full ID **`37.9%`**). Toàn bộ thí nghiệm của nhánh `antigravity/research` khóa chặt theo **`v3`** (171/174 truy vấn chấm vàng hợp lệ).
3. **CauSciBench:** Bản preprint 2025 báo cáo 367 tác vụ và OpenAI-o3 CoT `48.96%` MRE; bản camera-ready ICML 2026 ghi "over 300 queries" và "7 frontier models". Cần phân biệt rõ nguồn preprint và camera-ready khi trích dẫn số lượng truy vấn và MRE.
4. **InterveneBench / STRIDES:** Số liệu `744`, `0.578`, `0.665` hiện thu từ tóm tắt học thuật thứ cấp; trước khi nộp bài cần kiểm lại PDF trực tiếp trên arXiv (`2603.15542v1`).
5. **Chưa có phương pháp mở >7B chuẩn:** Hiện chưa có bảng đối chiếu chính thức cho các mô hình mở 8B–32B trên CRB v3 (chỉ có GPT-5.3 baseline). Điều này mở ra khoảng trống đóng góp thực nghiệm rõ ràng cho `BayesFalsify` + `F-DPO`.
