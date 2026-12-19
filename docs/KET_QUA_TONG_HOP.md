# Kết quả tổng hợp để so sánh (cập nhật 16/12/2026)

File này gom mọi số liệu chính của giai đoạn 2 ở một chỗ. Số liệu gốc, giả thuyết đăng ký và phán quyết từng vòng nằm ở `REVIEW.md`; nhật ký việc làm ở `docs/worklog.md`; bảng so sánh tự động trên 1100 câu ở `docs/results_comparison_1100.md` (sinh bởi `tools/make_comparison.py`, đọc lại từ các file kết quả đã lưu, chạy lại được).

## 1. Kết luận một dòng
Hệ "LLM dịch câu hỏi sang đặc tả, engine định danh nhân quả tính, LLM viết câu trả lời" hơn mọi baseline đã đo (suy luận ngắn, suy nghĩ đầy đủ, lời giải mẫu văn bản, tự nhất quán m=3, program-of-thought) ở bốn trên năm mô hình trên CLadder tổng hợp; phần lợi thế riêng của engine nằm ở các loại câu cần định danh (chọn tập điều chỉnh, trung gian, chọn mẫu). Không đạt ở Phi-4 vì bước dịch. Chưa có bằng chứng trên dữ liệu thật.

## 2. Qwen3 trên các tập CLadder (Round 62 đến 69; token trung bình mỗi câu)
| Hệ | Tập báo cáo n=1319 | Kiểm chứng chéo n=1620 | Chưa từng đánh giá n=3302 | 14B AWQ n=440 | Token (8B) |
|---|---|---|---|---|---|
| Suy luận ngắn | 76,6 | 74,7 | 73,5 | 72,3 | 663 |
| Suy nghĩ đầy đủ | 78,7 | 78,3 | không chạy | 78,0 | 2397 |
| Suy nghĩ giới hạn | 71,7 | 70,6 | không chạy | 74,3 | 982 |
| Lời giải mẫu văn bản | 72,6 | 75,6 | 71,9 | 78,4 | 558 |
| **Engine** | **89,8** | **85,2** | **87,4** | **89,8** | 851 |
| Engine có lớp quy ước (khám phá, không đăng ký) | 91,4 | 87,8 | 89,3 | 91,8 | |
Engine trừ suy nghĩ đầy đủ: +11,1 [+8,6; +13,8] (báo cáo), +7,0 [+4,8; +9,2] (kiểm chứng chéo, khoảng theo cụm câu chuyện [+2,4; +12,1]). Trần của engine trên biểu diễn đúng: 95,8. Bộ phân loại khuôn mẫu không dùng mô hình ngôn ngữ: 75,4 trên tập kiểm chứng chéo.

## 3. Năm mô hình trên cùng 1100 câu chưa từng đánh giá (Round 69 đến 80)
Chi tiết, kèm khoảng tin cậy và theo loại câu: `docs/results_comparison_1100.md`. Tóm tắt (độ đúng %):
| Hệ | Qwen3-8B | Llama-3.1-8B | Granite-3.1-8B | Nemo 12B | Phi-4 14B |
|---|---|---|---|---|---|
| Suy luận ngắn | 73,7 | 64,3 | 66,1 | 63,1 | 73,0 |
| Lời giải mẫu văn bản | 72,1 | 57,9 | 61,3 | 66,3 | 69,5 |
| Tự nhất quán m=3 | 74,3 | 66,6 | 63,8 | 64,0 | 74,9 |
| Program-of-thought tốt nhất | 77,5 | 65,7 | 68,4 | 69,5 | 72,9 |
| **Hệ sản phẩm (engine khóa)** | **90,3** | **80,4** | **79,5** | **82,1** | 72,5 |
| Mô hình viết câu cuối, báo cáo tự đủ ý | 90,6 | 79,2 | 75,5 | 80,9 | chưa chạy |
Hệ sản phẩm trừ program-of-thought: +12,7; +14,6; +11,1; +12,6; −0,5. Trừ tự nhất quán: +16,0; +13,7; +15,6; +18,1; −2,5. Chỉ trên loại cần định danh, trừ program-of-thought: +19,4; +18,4; +15,9; +17,4; +2,1 (Phi-4 không đạt).

## 4. Sổ giả thuyết đã đăng ký và phán quyết (Round 69 đến 80)
| Vòng | Giả thuyết | Kết quả |
|---|---|---|
| 69 | H-E4 engine hơn lời giải mẫu văn bản trên 3302 câu; H-E5 lớp quy ước; H-E6 không phụ thuộc nghĩa tên biến | Đạt cả ba (+15,57; +1,85; chênh nonsense +0,60) |
| 70 | G-A2 lời giải mẫu tự sinh | Không đạt cả ba điều kiện; dừng |
| 71 | H-K1 probe hơn bộ phân loại khuôn mẫu; H-K2; H-K3 | Không đạt H-K1 (−11,98) và H-K2; H-K3 đạt |
| 72 | H-B1/H-B2 hơn PoT tự nhất quán (bảng) | Đạt ở 8B (+25,2), không đạt ở 14B (+9,9, cận dưới 0,000) |
| 73 | H-M1 họ khác trên tập kiểm chứng chéo | Đạt: Granite +15,56, Llama +14,57 |
| 74 | H-N1/H-N2/H-N3 trên 1100 câu chưa dùng | H-N1 đạt cả hai (+14,64; +14,91); H-N2 đạt Llama (+1,27), không đạt Granite (+0,64) |
| 75 | H-P1 Nemo 12B và Phi-4 14B | Đạt Nemo (+15,64); không đạt Phi-4 (−0,64; đặc tả hợp lệ 88%, loại truy vấn đúng 78%) |
| 76 | H-R1 mô hình viết câu cuối; H-R2 mất ≤1 điểm; H-R3 trung thực | H-R1 đạt cả bốn (+7,1 đến +13,3); H-R2 không đạt (mất 2,6 đến 8,7); H-R3 chỉ Granite |
| 77 | H-S1 báo cáo tự đủ ý giữ phán quyết; H-S2; H-S3 | H-S2 đạt cả bốn (+9,5 đến +16,9); H-S1 chỉ Qwen3-8B; H-S3 Granite và Nemo |
| 78 | H-F1/H-F2 bằng chứng một phần cho câu bị từ chối | Không đạt cả bốn (−2,8 đến −7,2); đóng |
| 79 | H-C1 hơn tự nhất quán m=3 cùng hoặc hơn chi phí | Đạt bốn mô hình (+13,7 đến +18,1) với 44 đến 63% token; Phi-4 −2,45 |
| 80 | H-O1/H-O2 hơn program-of-thought, tổng và theo loại định danh | Đạt cả hai ở bốn mô hình (+11,1 đến +14,6; +15,9 đến +19,4) |
| 81 | H-G1 hơn RAG kèm tự nhất quán m=3 cùng hoặc hơn chi phí | Đạt ở bốn mô hình (+15,2; +20,9; +19,2; +15,2), Phi-4 +3,0 |
| 82 | Chưng cất engine vào LoRA (pilot) | Nhánh đăng ký không đạt (−0,9); hạt giống 1 đạt +25,9; chênh hạt giống +26,8; đăng ký Round 83 nhân bản |
| 83 | Chưng cất engine vào LoRA, ba hạt giống trace, Qwen3-8B | H-F1, H-F2 đạt (backadj 77,0; 80,0; 84,8 so với 49,9); ans 57,0; ate không tăng; độ đúng tổng giảm do quên |
| 84 | Cùng công thức trên Llama-3.1-8B | H-X1 đạt (backadj 87 đến 90 so với 46,7), H-X2 không đạt (ans 78,2): chuyển giao chủ yếu từ dữ liệu; độ đúng tổng không giảm (+2,8 đến +3,8) |

## 5. Các hướng đã đóng (kết quả âm, ghi vào báo cáo mục 10)
Định tuyến theo cờ từ chối (R67); bầu chọn nhiều bản dịch; cổng CausalReasoningBenchmark (AUC 0,513); pilot bảng thật CauSciBench: trần 29% với đặc tả vàng (15/12); QRData-CI 39 câu: trần 26% (16/12); lời giải mẫu tự sinh (R70); probe trên trạng thái ẩn (R71); verifier 14B; bằng chứng một phần cho câu bị từ chối (R78); Corr2Cause (bước dịch chỉ là biểu thức chính quy); Phi-4 không dịch đủ tốt (R75).

## 6. Phạm vi được và không được tuyên bố
Được: trên CLadder tổng hợp, ở Qwen3-8B, Llama-3.1-8B, Granite-3.1-8B và Mistral-Nemo 12B, hệ sản phẩm hơn baseline tốt nhất 13,4 đến 16,5 điểm, hơn tự nhất quán m=3 và program-of-thought cùng hoặc hơn chi phí, với lợi thế riêng ở các loại cần định danh. Không được: hiệu quả trên dữ liệu thật; độc lập họ mô hình (Phi-4 hỏng); LLM tự giữ phán quyết mà không cần khóa (chỉ Qwen3-8B); baseline suy nghĩ ngoài Qwen3; tính mới về thuật toán. Một hạt giống, giải mã tham lam.

## 7. Còn chờ hoặc chưa làm
Qwen3-14B ở dạng LLM đứng cuối (cần dịch lại 1100 câu); Round 81 (RAG kèm tự nhất quán) đang chạy; slide luận văn cuối chờ phản hồi của người dùng.

## Cập nhật 18/12/2026: thước đo cặp đổi một cạnh (Rounds 85 đến 90)

Thước đo: E4a, 1415 cặp niêm phong dựng từ các câu backadj của CLadder ngoài bộ 1100 (đổi, bỏ hoặc thêm đúng một cạnh, câu chữ giữ nguyên, nhãn đổi). Độ đúng cặp là cả hai câu đúng; mô hình trả cùng đáp án cho cả cặp được 0, ngẫu nhiên được 25. Mỗi dòng là một hạt giống, 200 đến 500 cặp, cặp 0 đến 999 đã dùng, 1000 đến 1414 còn niêm phong.

| Hệ | Độ đúng cặp | Round |
|---|---|---|
| Bộ đọc cấu trúc prompted (4 ví dụ mẫu) cộng back-door rule | 98,4 đến 99,7 (CLadder), 94,4 và 96,8 (câu chữ viết lại) | 85, 88, 90 |
| Bộ đọc tinh chỉnh cộng rule | 99,7 (không hơn prompted) | 85 |
| SFT đầu cuối chỉ đáp án, Qwen3-8B | 64,0 đến 64,2 | 85, 86 |
| SFT đầu cuối kèm cặp đổi cạnh, Qwen3-8B | 82,0 và 79,6 (+16,8 [+10,0; +23,9] so với đối chứng) | 86 |
| SFT đầu cuối chỉ đáp án và kèm cặp, Llama | 58,8 và 63,6 (+4,8 [-3,1; +13,2]) | 87 |
| trace-v3 (suy diễn), Qwen3-8B | 59,0 | 85 |
| IIT (can thiệp hidden state), Qwen3-8B | 26,6; khởi động ấm 57,8 | 85, 86 |
| CoT thường, Qwen3-8B và Llama | 10,0 và 9,0 | 89 |

Kết luận ngắn: độ đúng CLadder của mô hình đầu cuối đã tinh chỉnh (86 đến 96% backadj) không phản ánh việc đọc cạnh; engine cộng bộ đọc giải được cặp mà không cần huấn luyện; CoT không phản ứng với cạnh; dữ liệu đối lập giúp ở Qwen3-8B nhưng chưa nhân bản ở Llama; IIT thất bại. Giới hạn: một loại truy vấn, một bộ dữ liệu, các lần viết lại là của mình. Chi tiết và ngưỡng đăng ký ở `REVIEW.md` (Rounds 85 đến 90) và `docs/HUONG_DOT_PHA.md`.

## Bộ thứ hai: CaLM BAS-C (Rounds 91 và 92, 18/12/2026)

CaLM Lite, nhiệm vụ chọn tập điều chỉnh back-door tối đa, tối thiểu hoặc bất kỳ trong ba lựa chọn, đồ thị 5 đến 20 đỉnh, 300 câu (100 mỗi nhánh), không huấn luyện gì, bộ đọc có ba ví dụ mẫu. Trần của rule so với đáp án vàng là 97,7%.

| Mô hình | Bộ đọc + rule | CoT thường | Hiệu |
|---|---|---|---|
| Qwen3-8B | 97,7% [96,0; 99,0] | 50,3% [44,7; 56,0] | +47,3 [+41,7; +53,0] |
| Llama-3.1-8B | 95,3% [93,0; 97,7] | 35,7% [30,3; 41,0] | +59,7 [+53,7; +65,3] |

CoT giảm theo cỡ đồ thị (Qwen3-8B 73 xuống 36, Llama 46 xuống 27), bộ đọc thì không (từ 15 đỉnh: 99,1% ở cả hai). Lần chạy đầu của Round 91 cho bộ đọc Qwen3-8B 75,7% vì ngân sách 260 token cắt cụt đầu ra ở đồ thị lớn; Round 92 sửa ngân sách và bắt ngoại lệ chu trình. Giới hạn: bộ tổng hợp, một họ câu hỏi, hai mô hình, 300 câu.

Mở rộng sang hai họ khác của CaLM Lite (Rounds 93 và 94, 100 câu mỗi họ, một ví dụ mẫu mỗi họ, không huấn luyện). Trần của rule so với đáp án vàng: front-door 99%, biến công cụ 94%.

| Họ câu hỏi | Qwen3-8B bộ đọc + rule | Qwen3-8B CoT | Llama bộ đọc + rule | Llama CoT |
|---|---|---|---|---|
| Back-door (300 câu) | 97,7 | 50,3 | 95,3 | 35,7 |
| Front-door (100 câu) | 98,0 [95,0; 100,0] | 60,0 [50,0; 69,0] | 74,0 [65,0; 82,0] | 46,0 [36,0; 55,0] |
| Biến công cụ (100 câu) | 94,0 [89,0; 98,0] | 78,0 [70,0; 86,0] | 73,0 [64,0; 81,0] | 45,0 [36,0; 55,0] |

Bộ đọc hơn CoT ở cả sáu ô, từ 16 đến 60 điểm. Ở biến công cụ, CoT của Qwen3-8B mạnh hơn (78%, hoàn hảo trên đồ thị đến 8 đỉnh) nên lợi thế chỉ +16 [+7; +26], dưới ngưỡng +20 đã đăng ký. Llama mất 20 điểm ở hai họ mới vì đọc sai các lựa chọn (36 và 25 trên 100 câu), không phải vì rule; chưa sửa.

Round 95 (Llama, ba ví dụ mẫu mỗi họ): front-door 68,0% [59,0; 77,0], biến công cụ 84,0% [76,0; 91,0], lựa chọn viết sai 47 và 23 trên 100 câu; back-door 95,0 đến 98,0. Số ví dụ mẫu không giải thích lỗi của Llama ở hai họ mới; tuyên bố cho front-door và biến công cụ giới hạn ở Qwen3-8B. Hướng này đóng.

## Xác nhận trên cặp niêm phong (Round 98, 19/12/2026)

Cặp E4a 1000 đến 1414 (415 cặp), chấm một lần, ngưỡng đăng ký trước: bộ đọc prompted + rule Qwen3-8B 98,1% và Llama 98,8% (đạt, ngưỡng 95); SFT chỉ đáp án Qwen3-8B hạt giống 2 67,5% (đạt, ngưỡng tối đa 75); SFT kèm cặp đổi cạnh 87,7%, hơn đối chứng +20,2 [+12,3; +28,6] (đạt, ngưỡng +10). Kết quả lát phát triển (98,4 đến 99,7; 64,0 đến 64,2; +16,8) được xác nhận. Giới hạn không đổi: hiệu ứng dữ liệu cặp mới ở Qwen3-8B, một loại câu hỏi, một họ benchmark.

## Rounds 96 và 97 (19/12/2026): CaLM CEI-B (thuật toán ID đầy đủ) và ATE-P, NDE-P (engine CLadder)

| Nhiệm vụ (100 câu mỗi tập) | Qwen3-8B bộ đọc + engine | Qwen3-8B CoT | Llama bộ đọc + engine | Llama CoT |
|---|---|---|---|---|
| CEI-B, bốn mức nhiễu ẩn, 400 câu | 99,2 [98,2; 100,0] | 47,2 [42,5; 52,0] | 98,8 [97,5; 99,8] | 49,2 [44,2; 54,2] |
| ATE-P và NDE-P, basic và hard, 400 câu (độ lớn hiệu ứng) | 91,5 (PoT 59,0) | 58,5 | 66,8 (PoT 27,8) | 43,3 |

CEI-B: CoT ở mức ngẫu nhiên (50%) ở cả hai mô hình; hiệu +52,0 và +49,5. ATE-P và NDE-P: trên hai tập hard gộp, bộ đọc hơn CoT +29,0 (Qwen3-8B) và +16,5 (Llama), hơn PoT +29,0 và +32,0. Ngưỡng "từ 85% mỗi tập" không đạt (Qwen3-8B 80% ở NDE hard; Llama dưới 85 ở cả bốn tập); tổn thất chính là đầu ra không có đáp án vì bộ đọc để trống các xác suất (28 và 118 trên 400). Đính chính (19/12, sau EVAL_6): một phần ba câu có đáp án vàng bằng 0 (đồ thị không có đường có hướng từ biến điều trị đến biến kết quả); ở nhóm hiệu ứng khác 0 của ATE, PoT ngang bộ đọc (99 và 96 so với 99 và 99), lợi thế của engine nằm ở NDE (Qwen3-8B bộ đọc 88 và 76, PoT 57 và 67) và ở việc nhận ra hiệu ứng bằng 0 (PoT 17,4% và 6,1% ở nhóm đó). Các số post hoc 92,0 và 79,5 đã rút, không được trích dẫn. H-97b chỉ đạt một phần: CoT Qwen3-8B ở ATE-P hard là 72%, trên ngưỡng 70.

## Ví dụ mẫu chéo họ (Round 100, 19/12/2026)

Hai ví dụ mẫu mỗi họ lấy từ họ khác (back-door chấm với ví dụ của front-door và biến công cụ, và ngược lại), chỉ bộ đọc, 100 câu mỗi nhiệm vụ.

| Nhiệm vụ | Qwen3-8B chéo họ | Qwen3-8B cùng họ | Llama chéo họ | Llama cùng họ |
|---|---|---|---|---|
| back-door max, min, mix | 98, 98, 97 | 98, 98, 97 | 98, 68, 67 | 95,3 trung bình |
| front-door | 99 | 98,0 | 99 | 74,0 và 68,0 |
| biến công cụ | 94 | 94,0 | 89 | 73,0 và 84,0 |

Qwen3-8B không mất điểm nào khi ví dụ mẫu đến từ họ khác. Llama mất 27 đến 29 điểm ở min và mix (không viết được giá trị ask chưa từng thấy) nhưng tăng 25 điểm ở front-door và 5 đến 16 điểm ở biến công cụ nhờ ví dụ có dòng lựa chọn nhiều biến; kết quả này đảo lại cách đọc ở Round 95 và là phát hiện post hoc.

## Baseline thinking và cỡ 14B (Rounds 99 và 101, 19/12/2026)

Qwen3-8B chế độ thinking, ngân sách 4000 token: CEI-B 40,0% [30,0; 49,0] (trả lời 72%, 29% dùng hết ngân sách), back-door 24,0% [17,3; 30,7] (trả lời 49%, 95% dùng hết ngân sách), cặp E4a 20,0% (câu gốc 37,0, câu đã đổi 81,0). Bộ đọc dùng trung bình 176 token mỗi câu back-door. Kết luận: tuyên bố "hơn CoT" đứng vững với baseline thinking ở ngân sách 4000 token; không tuyên bố cho ngân sách lớn hơn (Round 101 phần hai thử 8000 token trên 48 câu). Qwen3-14B trên back-door 150 câu: bộ đọc 96,7% [94,0; 99,3], CoT 60,0% [52,0; 68,0], hiệu +36,7 [+29,3; +44,7]; nửa CEI-B của kernel bị hết bộ nhớ GPU và chạy lại.

Thinking 8000 token (24 câu mỗi họ, Round 101): CEI-B 50,0% (ở mức ngẫu nhiên), back-door 66,7% (tăng từ 24,0 chủ yếu vì ít bị cắt cụt hơn, 67% vẫn dùng hết ngân sách); bộ đọc 99,2% và 97,7% với khoảng 176 token mỗi câu. Khoảng cách 49 và 31 điểm, tuyên bố baseline thinking được củng cố cho ngân sách đến 8000 token, khoảng tin cậy khoảng ±15.

Qwen3-14B (Round 101): CEI-B 100 câu bộ đọc 100,0% và CoT 51,0% (+49,0); back-door 150 câu bộ đọc 96,7% [94,0; 99,3] và CoT 60,0% [52,0; 68,0] (+36,7 [+29,3; +44,7]). Khoảng cách không đóng ở cỡ 14B trên cả hai họ; tuyên bố bao gồm 8B và 14B (một lần chạy, tập con 100 và 150 câu).
