# Hướng C: power analysis cho test-time selection bằng label-free internal signal ở 8B và 14B

Ngày viết: 2026-12-01. Không dùng GPU. Mọi số dưới đây được tạo lại bằng `python tools/power_vote2.py > results/vote/power_r59.json` (file đã lưu) từ `results/vote/q3-8b/chains_scored.csv` và `results/vote/q25-14b/chains_scored.csv` (Round 53, N = 4, nhiệt độ 0.7). Tài liệu này là cơ sở cho các ngưỡng trong `docs/prereg/R59_C.md`.

## 1. Tóm tắt

* Ở N = 4 chỉ 14 đến 15% số bài là mixed (có cả sample đúng và sample sai), nên mọi selector chỉ có thể đổi đáp án ở số bài đó. Một perfect within-question ranker dùng cho best-of-N đạt đúng oracle: cộng 5.0 điểm so với majority ở 8B và cộng 4.6 điểm ở 14B (đo trực tiếp trên dữ liệu Round 53).
* Mô hình beta-binomial của per-question sample accuracy dự báo tỉ lệ mixed tăng lên khoảng 19 đến 21% ở N = 8 và 24 đến 26% ở N = 16, tức gần gấp đôi N = 4.
* Simulator (đã kiểm tra lại ở N = 4 với số liệu thật) cho thấy với within-question AUROC đo ở Round 53, confidence-weighted vote theo mean log-probability ở N = 16 hơn majority ở cùng N khoảng cộng 1.2 điểm ở 8B và cộng 2.4 điểm ở 14B. Với AUROC theo các giá trị trong literature (0.59 đến 0.62) lợi ích ở 14B còn khoảng cộng 1.2 đến cộng 1.7 điểm.
* Với 680 bài ở 14B, quy tắc quyết định gain ít nhất cộng 1.0 điểm và cận dưới khoảng tin cậy 95% lớn hơn 0 có power 0.99 nếu AUROC thật là 0.672, 0.85 nếu là 0.623 và 0.56 nếu là 0.590. Ở 8B cần khoảng 1200 bài để có power 0.70 ở AUROC 0.596. Vì vậy 14B là kiểm định chính; 8B là kiểm định phụ, chỉ chạy nếu ngân sách GPU cho phép.
* Literature ở GSM8K với model 7B đến 14B báo lợi ích nhỏ hơn 1 điểm (self-certainty cộng 0.15 ở N = 8, CISC trung bình cộng 0.5 đến cộng 0.9 trên GSM8K, CGES chênh dưới 0.15). GSM-Plus khó hơn GSM8K nên còn nhiều bài mixed hơn; dù vậy kỳ vọng thực tế là lợi ích từ 1 đến 2.5 điểm ở 14B, không phải lớn hơn.

## 2. Tái phân tích N = 4 (dữ liệu thật, không calibration)

Arms tính lại từ điểm thô, label-free: trọng số exp(z) với z là điểm chuẩn hoá trong từng câu hỏi (nhiệt độ 1, không tune), majority với tie-break ngẫu nhiên (trung bình 200 lần). Khoảng tin cậy là paired bootstrap trên bài, 4000 lần lấy lại; đơn vị là điểm phần trăm.

| Model | n bài | majority | oracle (perfect ranker, best-of-N) | best mean_lp | wvote mean_lp | best min_lp | wvote min_lp |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 402 | 84.1 | 89.1 (cộng 5.0 [3.1, 7.0]) | âm 0.8 [âm 2.2, 0.5] | âm 0.5 [âm 1.8, 0.7] | cộng 0.2 [âm 1.1, 1.5] | 0.0 [âm 1.3, 1.3] |
| Qwen2.5-14B NF4 | 252 | 86.7 | 91.3 (cộng 4.6 [2.5, 7.0]) | cộng 0.7 [âm 1.6, 2.9] | cộng 1.0 [âm 1.2, 3.2] | cộng 0.7 [âm 1.7, 3.0] | âm 0.2 [âm 1.8, 1.4] |

Majority ở đây cao hơn số 83.8 của Round 53 vì Round 53 phá hoà theo sample đầu tiên còn ở đây hoà được tính trung bình; khác biệt này là do quy tắc tie-break, không phải do dữ liệu. Các số này khớp với Round 53: không có lợi ích phát hiện được ở N = 4.

Cấu trúc của đáp án sai: xác suất hai sample sai của cùng một câu hỏi cho cùng một đáp án là 0.68 (8B) và 0.75 (14B). Lỗi có tính nhất quán cao, đó là lý do majority khó bị lật và là lý do một selector cần AUROC trong câu hỏi đủ cao.

## 3. Số bài mixed dự báo ở N = 8 và N = 16

Phân phối số sample đúng trên 4 (k = 0, 1, 2, 3, 4): 8B 44, 16, 15, 25, 302; 14B 22, 8, 11, 19, 192. Mô hình beta-binomial khớp tốt (8B kỳ vọng 43.6, 17.0, 16.1, 23.2, 302.1; 14B 21.1, 11.0, 11.1, 16.6, 192.2); mô hình hỗn hợp có thêm khối điểm tại p = 1 cho trọng số 0, nên được thay bằng beta-binomial thuần (8B a = 0.299, b = 0.063; 14B a = 0.401, b = 0.074). Plug-in binomial dùng p = k/4 là cận dưới, vì nó coi 302 và 192 câu toàn đúng là không bao giờ mixed.

Tỉ lệ bài mixed (phần trăm, khoảng tin cậy 95% bootstrap trên câu hỏi, 300 lần):

| Model | N | plug-in binomial | beta-binomial |
|---|---|---|---|
| 8B | 4 | 10.2 [7.7, 13.3] | 14.0 [10.6, 18.0] (quan sát 13.9) |
| 8B | 8 | 12.9 [9.4, 15.7] | 19.4 [14.2, 23.6] |
| 8B | 16 | 13.8 [10.4, 17.0] | 24.3 [18.2, 29.6] |
| 14B | 4 | 11.1 [7.9, 14.4] | 15.3 [10.8, 19.8] (quan sát 15.1) |
| 14B | 8 | 14.0 [10.5, 18.2] | 21.2 [15.9, 27.3] |
| 14B | 16 | 15.0 [10.4, 19.7] | 26.4 [18.7, 34.4] |

Số bài mixed kỳ vọng ở N = 16: khoảng 180 trên 680 bài ở 14B (Round 53 có 38) và khoảng 290 trên 1200 bài ở 8B (Round 53 có 56).

Theo loại GSM-Plus (beta-binomial, N = 4, 8, 16): adding operation 21.6, 29.6, 35.9 (8B) và 25.6, 35.1, 42.9 (14B); digit expansion 11.4, 15.7, 19.6 và 11.3, 15.6, 19.6; numerical substitution 9.1, 12.7, 15.9 và 9.5, 12.8, 15.0. Adding operation cho gần gấp đôi số bài mixed. Pre-registration giữ cả ba loại cân bằng để claim vẫn là GSM-Plus numeric variants; loại adding operation được báo cáo riêng như phân tích mô tả.

## 4. Simulator và kiểm tra ở N = 4

Mô hình sinh: p của mỗi câu hỏi lấy từ beta-binomial; mỗi sample đúng với xác suất p; sample sai lấy đáp án sai chủ đạo với xác suất rho = căn bậc hai của 0.68 hoặc 0.75 (0.83 và 0.87), ngược lại là một đáp án riêng; điểm của chain đúng theo N(d, 1), chain sai theo N(0, 1), với d = căn 2 nhân Phi nghịch đảo của AUROC, để AUROC trong câu hỏi bằng giá trị đo. Trọng số của weighted vote là exp(z) như ở mục 2. 60000 câu hỏi mô phỏng mỗi ô.

Kiểm tra ở N = 4 (mô phỏng so với quan sát): majority 83.5 so với 83.8 đến 84.1 (8B) và 85.7 so với 86.1 đến 86.7 (14B); oracle 89.1 so với 89.1 và 91.6 so với 91.3; mixed 14.1 so với 13.9 và 15.7 so với 15.1; lợi ích weighted vote cộng 0.4 so với khoảng âm 0.5 đến 0.0 (8B) và cộng 1.5 so với cộng 1.0 đến cộng 1.2 (14B). Simulator hơi lạc quan ở 8B (khoảng 0.5 điểm) và gần đúng ở 14B.

Lợi ích so với majority ở cùng N (điểm phần trăm; wvote là weighted vote, best là best-of-N, top50 là giữ nửa tốt hơn rồi vote):

| Model | AUROC giả định | N = 4 wvote | N = 8 wvote | N = 16 wvote | N = 16 best | N = 16 top50 |
|---|---|---|---|---|---|---|
| 8B | 0.596 (đo) | cộng 0.4 | cộng 0.9 | cộng 1.2 | cộng 0.8 | cộng 1.0 |
| 8B | 0.495 (cận dưới) | âm 0.9 | âm 0.6 | âm 0.2 | âm 1.6 | âm 0.1 |
| 8B | 0.704 (cận trên) | cộng 1.7 | cộng 2.4 | cộng 2.7 | cộng 3.2 | cộng 2.0 |
| 8B | 0.623 (CISC P(True)) | cộng 0.7 | cộng 1.3 | cộng 1.6 | cộng 1.4 | cộng 1.2 |
| 8B | 1.0 (perfect) | cộng 5.6 | cộng 7.5 | cộng 9.0 | cộng 9.0 | cộng 3.9 |
| 14B | 0.672 (đo) | cộng 1.5 | cộng 2.2 | cộng 2.4 | cộng 2.7 | cộng 1.9 |
| 14B | 0.533 (cận dưới) | âm 0.5 | cộng 0.1 | cộng 0.4 | âm 0.8 | cộng 0.3 |
| 14B | 0.781 (cận trên) | cộng 2.9 | cộng 3.6 | cộng 4.0 | cộng 5.1 | cộng 2.9 |
| 14B | 0.590 (CISC response probability) | cộng 0.4 | cộng 0.9 | cộng 1.2 | cộng 0.7 | cộng 1.0 |
| 14B | 0.623 (CISC P(True)) | cộng 0.9 | cộng 1.4 | cộng 1.7 | cộng 1.5 | cộng 1.3 |
| 14B | 1.0 (perfect) | cộng 5.9 | cộng 7.9 | cộng 9.2 | cộng 9.2 | cộng 4.3 |

Ba nhận xét dùng cho thiết kế. (i) Weighted vote ổn định hơn best-of-N: khi AUROC thấp, best-of-N mất điểm (âm 1.6 ở 8B cận dưới), còn weighted vote gần 0; vì vậy arm chính là weighted vote. (ii) Majority bão hoà: từ N = 8 lên N = 16 majority chỉ tăng 0.2 điểm ở cả hai model, trong khi weighted vote ở N = 8 đã hơn majority ở N = 16 (8B 84.7 so với 84.0, 14B 88.0 so với 86.0 trong mô phỏng ở AUROC đo). Đây là so sánh matched compute có lợi cho majority và là giả thuyết phụ. (iii) Với perfect ranker, weighted vote với trọng số hiệu chỉnh hoàn hảo bằng oracle; với trọng số exp(z) cố định và top50 thì không (top50 perfect chỉ cộng 3.9 đến 4.3 vì nó giữ lại nửa số chain dù chỉ có một chain đúng).

## 5. Power

Hiệu số theo bài giữa weighted vote và majority ở N = 16 khác 0 ở khoảng 2.5% (8B) đến 3.3% (14B) số bài (p cộng 1.9 và p trừ 0.6 ở 8B; p cộng 3.0 và p trừ 0.3 ở 14B). Độ lệch chuẩn theo bài khoảng 0.14 đến 0.16.

Minimum detectable effect (MDE, power 0.8, alpha 0.05 hai phía, weighted vote ở N = 16 so với majority ở N = 16), điểm phần trăm:

| n bài | 300 | 500 | 680 | 1000 | 1200 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|
| 8B (AUROC 0.596) | 2.3 | 1.8 | 1.5 | 1.3 | 1.2 | 1.0 | 0.9 |
| 14B (AUROC 0.672) | 2.7 | 2.1 | 1.8 | 1.5 | 1.3 | 1.2 | 1.0 |

Power của quy tắc quyết định đã đăng ký (gain quan sát ít nhất cộng 1.0 điểm và cận dưới 95% lớn hơn 0), 4000 nghiên cứu mô phỏng mỗi ô:

| Model, AUROC thật | n = 300 | 500 | 680 | 1000 | 1200 | 2000 |
|---|---|---|---|---|---|---|
| 14B, 0.672 | 0.80 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 |
| 14B, 0.623 | 0.51 | 0.73 | 0.85 | 0.94 | 0.95 | 0.99 |
| 14B, 0.590 | 0.29 | 0.46 | 0.56 | 0.68 | 0.71 | 0.75 |
| 8B, 0.596 | 0.30 | 0.47 | 0.58 | 0.68 | 0.71 | 0.74 |
| 8B, 0.623 | 0.47 | 0.70 | 0.82 | 0.90 | 0.92 | 0.97 |

Ở N = 4 cùng quy tắc có power 0.09 (8B) và 0.62 (14B) ngay cả với 680 bài, và chỉ khoảng 0.06 (8B, 402 bài) và 0.3 (14B, 252 bài) ở cỡ mẫu của Round 53, giải thích vì sao Round 53 không thấy gì. Kết luận cho thiết kế: 14B với khoảng 680 bài là đủ nếu AUROC trong câu hỏi không thấp hơn khoảng 0.62; 8B cần 1200 bài để power đạt khoảng 0.7 và vẫn nhạy với winner curse của AUROC 0.596 (khoảng tin cậy chạm 0.5).

Power của so sánh compute có lợi cho majority (weighted vote trên 8 sample đầu so với majority trên cả 16 sample, quy tắc gain ít nhất cộng 0.5 và cận dưới lớn hơn 0): 14B lợi ích mô phỏng cộng 1.9 (AUROC 0.672), cộng 1.2 (0.623), cộng 0.8 (0.590), power ở 680 bài 0.80, 0.43, 0.21; 8B lợi ích cộng 0.75 (0.596) và cộng 1.1 (0.623), power ở 1200 bài 0.31 và 0.60. So sánh này yếu hơn H-C1 về power, nên pre-registration dùng nó làm kiểm định phụ và đọc H-C1 như matched compute chỉ khi chi phí chấm điểm r không quá 0.25 và majority bão hoà.

Kiểm tra tách rời: mọi uid của Round 53 (402 và 252) và của Round 52 (598) nằm trong tập bị loại của `hgcd/vote2.py`, và không uid nào xuất hiện trong danh sách 1200 bài của Round 59 (đã chạy kiểm tra).

Rủi ro chính được ghi lại: (a) winner curse, vì AUROC 0.672 được đo trên 38 bài và literature cho giá trị trung bình thấp hơn (CISC: response probability 59.0%, P(True) 62.3%, Qwen2.5-14B trên GSM8K với P(True) 65.5%); (b) simulator giả định điểm của chain đúng và sai có phân phối chuẩn cùng phương sai và độc lập với độ khó; (c) tỉ lệ mixed ở N = 16 có khoảng tin cậy rộng (18.7 đến 34.4% ở 14B).

## 6. Literature 2025 đến 2026 về confidence-weighted self-consistency ở 7B đến 14B (đã mở trang)

* Taubenfeld và cộng sự 2025, Confidence Improves Self-Consistency in LLMs (CISC), https://arxiv.org/html/2502.06233. Bảng 1 (macro trên 9 model, 4 dataset): accuracy cộng 1.1 (budget 5) và cộng 0.8 (budget 10) với response probability, cộng 1.6 và cộng 1.1 với P(True). Bảng 6 (chỉ GSM8K, gộp các model): response probability cộng 0.7 và cộng 0.5, P(True) cộng 0.9 và cộng 0.6. Bảng 3: WQD trung bình response probability 59.0%, P(True) 62.3%. Bảng 10: WQD của Qwen2.5-14B trên GSM8K với P(True) là 65.5. Bài không công bố accuracy riêng của Qwen2.5-14B trên GSM8K trong phần text đã đọc.
* Kang, Zhao, Song 2025, Scalable Best-of-N Selection via Self-Certainty, https://arxiv.org/html/2502.18581. Bảng 1, Llama-3.1-8B-Instruct, GSM8K: greedy 84.00; N = 8 self-consistency 89.42, self-certainty 87.32, Borda tốt nhất 89.57 (cộng 0.15); N = 64 self-consistency 90.99, Borda 91.07. Self-certainty dùng một mình thua majority.
* Fu và cộng sự 2025, Deep Think with Confidence (DeepConf), https://arxiv.org/html/2508.15260. Model DeepSeek-8B, Qwen3-8B, Qwen3-32B, GPT-OSS; dataset AIME, BRUMO, HMMT, GPQA; không có GSM8K và không có kết quả vote ở N nhỏ hơn hoặc bằng 16. Cửa sổ group 2048 token, tail 2048 token. Qwen3-8B AIME25 ở 512 trace: majority 82.6, mọi bộ lọc top 10% thấp hơn (74.0 đến 77.9); top 10% làm giảm accuracy ở 8 trên 20 setting. Vì chain GSM-Plus chỉ khoảng 110 đến 170 token, cửa sổ phải được thu nhỏ (mục pre-registration dùng 16 và 32 token).
* Aghazadeh và cộng sự 2025, CGES: Confidence-Guided Early Stopping, https://arxiv.org/html/2511.02603. Qwen2.5-7B, GSM8K: self-consistency 93.40, 93.91, 94.39 ở budget 4, 8, 16; CGES cộng 0.08, âm 0.08, âm 0.13 với 1.8 đến 4.5 lần gọi. Lợi ích chính là tiết kiệm compute, không phải accuracy.
* Kim và cộng sự 2026, Reliability-Aware Adaptive Self-Consistency (ReASC), https://arxiv.org/abs/2601.02970. 5 model từ 3B đến 27B; claim giảm 70% chi phí so với self-consistency trên GSM8K với Gemma-3-4B-it ở accuracy tương đương (abstract; không có số accuracy ở 7B đến 14B trong phần đã đọc).

Kỳ vọng rút ra: trên GSM8K với model 7B đến 14B, label-free confidence weighting cho cộng 0.1 đến cộng 0.9 điểm ở budget 5 đến 10. Lợi ích của confidence chủ yếu là giảm số sample, không phải tăng trần accuracy. Kỳ vọng cộng 2.4 điểm của simulator ở 14B nằm ở phía lạc quan; ngưỡng cộng 1.0 điểm của pre-registration được chọn vì nó là mức lợi ích thực tế nhỏ nhất đáng báo cáo và vẫn có power 0.85 nếu AUROC bằng giá trị P(True) trung bình của CISC.
