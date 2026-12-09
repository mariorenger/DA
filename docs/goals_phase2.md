# Mục tiêu giai đoạn 2 (ghi ngày 05/12/2026 theo yêu cầu của người dùng)

## 1. Mục tiêu bắt buộc
1. **Mô hình lớn hơn 7B.** Mọi thí nghiệm mới và mọi kết luận chỉ dùng mô hình 8B, 14B, 32B (Qwen3-8B, Qwen3-14B, Qwen2.5-14B-Instruct, Qwen2.5-32B ở NF4 nếu vừa bộ nhớ). Không dùng 0.5B đến 7B.
2. **Causal LLM.** Đề tài nằm trong suy luận nhân quả với mô hình ngôn ngữ: hoặc mô hình trả lời câu hỏi nhân quả (CLadder, Corr2Cause, các câu hỏi can thiệp và phản thực), hoặc mô hình dùng tri thức nhân quả (đồ thị, bảng, engine do-calculus) để trả lời tốt hơn, hoặc phân tích can thiệp trên chuỗi suy luận làm nền cho phương pháp.
3. **Ứng dụng thực tế, có mức cải thiện đo được.** Kết quả cuối là một phương pháp làm mô hình tốt hơn trên một tác vụ thật, đo bằng độ đúng với khoảng tin cậy, so với baseline mạnh cùng chi phí. Hai dạng được ưu tiên: (a) cải thiện mô hình bằng tri thức phụ (RAG, đồ thị tri thức, bảng luật, engine ngoài); (b) suy luận nhân quả trên dữ liệu bảng (causal tabular: mô hình đọc bảng số liệu và trả lời câu hỏi nhân quả, có engine thống kê hỗ trợ).
4. **Ưu tiên chạy thứ mang lại cải thiện.** Không chạy thêm thí nghiệm chỉ để chứng minh một hiện tượng đã có. Phần chẩn đoán (round 1 đến 60a) đã đủ làm nền.

## 2. Tài nguyên
Kaggle 2×T4 (16 GB mỗi GPU), phiên tối đa 12 giờ, quota 30 giờ GPU mỗi tuần mỗi tài khoản. Bốn tài khoản; ưu tiên m81extend và mario123475, sau đó nguyenpn và ngpnguyen. Token chỉ truyền qua biến môi trường trên dòng lệnh, không ghi vào file.

## 3. Quy trình
1. Khảo sát paper A* (ba agent song song), đề xuất phương án cải tiến có số liệu nền.
2. Một agent đánh giá tính phù hợp với mục 1 trước khi chạy.
3. Đăng ký giả thuyết và ngưỡng trong REVIEW.md trước khi chạy GPU.
4. Chạy, ghi verdict, lặp lại cho tới khi agent đánh giá kết luận mục tiêu đã đạt.
5. Viết lại bộ slide luận văn: từ đầu tới cuối, công thức, minh họa can thiệp, số liệu; văn phong nghiên cứu, không dùng ngoặc đơn chú thích và gạch đầu dòng kiểu văn bản máy sinh.

## 4. Kết quả nền đã có (tóm tắt, chi tiết trong REVIEW.md)
- Chuỗi suy luận là chất trung gian nhân quả của đáp án: propagate 75.4% (Qwen3-8B), 67 đến 69% (Qwen2.5-14B, ba lần chạy); một câu nhắc tính lại chuyển propagate thành repair (85.6% ở 8B, 88 đến 96% ở 14B).
- Các hướng cải thiện đã thử ở mô hình ≥ 8B và không đạt: detector hidden state (R52), bỏ phiếu có trọng số theo probe (R53) và theo log-prob ở N = 16 (R59: +0.48 [−0.44, +1.47] so với majority 87.6% ở 14B).
- Round 54 đến 56 (LLM dịch câu hỏi CLadder cho engine nhân quả) đã chạy trên prompt thiếu câu hỏi do lỗi của file test trên HF; các số của bước dịch và baseline đã bị rút lại (REVIEW.md, 05/12/2026). Trần của engine trên parse vàng vẫn đúng: trả lời 84% item anticommonsense, đúng 98.8%. Round 61 chạy lại hướng này trên dữ liệu có câu hỏi.
- Đang chạy: R58, tự huấn luyện Qwen3-8B (rft, dpo) trên chuỗi của chính nó.

## 5. Cập nhật 09/12/2026: trạng thái mục tiêu và phương pháp
- Trên CLadder (tổng hợp), mục tiêu đã đạt: engine hơn thinking +11.1 (tập báo cáo, 8B), +7.0 (kiểm chứng chéo, 17 câu chuyện khác), +11.4 so với baseline mạnh nhất ở 14B, với 0.34 đến 0.52 lần token; engine là nguồn của mức tăng (hơn lời giải mẫu văn bản +9.6 đến +17.2). Hệ cần khoảng hai lời giải mẫu có chú thích; không chạy chỉ từ lược đồ (Round 65).
- Hướng tiếp theo: kiểm chứng đặc tả định danh bằng công cụ dữ liệu trên CRB (126 mục chấm được sau khi loại 3 mục vàng không nhất quán), có cổng CPU G3, G2, G0 và pilot GPU tối đa 1 giờ; bộ thật thứ hai là CauSciBench tổng hợp cộng QRData-CI.
- Phương pháp: sinh một lần, lưu, xếp hạng nhiều lần trên CPU (CLAUDE.md mục 3e); báo cáo kèm sàn, công suất và tách theo chiến lược.
