# Đối chiếu hướng nghiên cứu với các bài 2026 (1/12/2026)

Nguồn: hai lượt tìm kiếm mở rộng ngày 1/12/2026. Các nhận định dưới đây lấy từ phần tóm tắt trong kết quả tìm kiếm, chưa đọc toàn văn; cần đọc lại trước khi trích trong luận văn.

## Hướng 2 (LLM cộng engine nhân quả, Round 54 và 55)
- DoVerifier, EACL 2026 (https://aclanthology.org/2026.eacl-long.56.pdf, https://arxiv.org/html/2601.21210): bộ kiểm chứng ký hiệu xét biểu thức nhân quả của mô hình có tương đương ngữ nghĩa với suy diễn do-calculus không, và phản hồi lúc suy luận để sửa biểu thức. Phản hồi chỉ dựa trên đồ thị dự đoán và đầu ra của mô hình, nhắm vào lỗi áp dụng sai ngữ nghĩa do-calculus, không nhắm vào lỗi hiểu câu hỏi hay dựng đồ thị. Bài báo cáo phần lớn lỗi đến từ áp dụng sai ngữ nghĩa nhân quả. Khác biệt với luận văn: Round 54 và 55 giao toàn bộ định danh và tính toán cho engine, và Round 54 cho thấy ở Qwen3-8B lỗi chính lại ở bước hiểu câu hỏi (loại truy vấn đúng 16%). Đây là điểm đối chiếu trực tiếp cần trình bày.
- Đánh giá suy luận nhân quả trên dữ liệu sinh tự động (https://www.researchgate.net/publication/417181988): lập luận rằng điểm cao trên CLadder có thể giải thích bằng đặc trưng bề mặt đơn giản. Hệ quả cho luận văn: báo cáo kết quả trên tập anticommonsense (đã làm), kiểm tra baseline theo loại truy vấn, và nêu rõ mức ngẫu nhiên.
- Bài gốc CLadder (NeurIPS 2023) dựng dữ liệu bằng chính một engine nhân quả oracle; luận văn dùng engine tổng quát độc lập và cổng CPU 99.5%.

## Hướng 1 và phát hiện phương pháp luận (Round 52, 53)
- Correctness Conditioning as Selection, 2026 (https://arxiv.org/html/2610.37070): mô hình nhân quả cấu trúc bảy biến cho thấy chỉ đánh giá trên các trường hợp trả lời đúng gây thiên lệch chọn mẫu; 42.8% khoảng chênh plus 7.4 điểm đến từ biến thiên giữa các tầng. Cùng họ với phát hiện của Round 53 (AUROC gộp của probe đến từ độ khó câu hỏi, biến thiên giữa các câu) và Round 52 (đánh giá bằng can thiệp lẫn khác biệt on-policy và off-policy). Cần trích và định vị.
- Two Regimes of Chain-of-Thought Unfaithfulness, 2026 (https://arxiv.org/pdf/2607.23458): phát hiện không trung thành bằng thước đo thất bại ở chỗ mô hình sai. Liên quan đến kết quả Round 52 (bộ phát hiện không bắt được lỗi tự nhiên).
- Learning to Be Monitored, 2026 (https://arxiv.org/pdf/2610.31733): cặp nhiệm vụ đối chứng và can thiệp, so sánh huấn luyện off-policy và on-policy. Gần với góc on-policy và off-policy của Round 52.
- On the Generalization of Steering Vectors for CoT, 2026 (https://arxiv.org/pdf/2607.29062): steering off-policy bằng trace tổng hợp tương đương on-policy. Điểm tương phản với Round 52, nơi khác biệt on-policy và off-policy chi phối đánh giá phát hiện lỗi.
- Các bài khác cần đọc: FACT-E (https://arxiv.org/pdf/2604.10693), From Concept Alignment to Causal Grounding (https://arxiv.org/html/2609.23065), Faithfulness as Information Flow (https://arxiv.org/html/2605.24286v1), CASE (https://arxiv.org/pdf/2607.18820).

## Kết luận đối chiếu
- Hướng 2 nằm đúng dòng neuro-symbolic cho suy luận nhân quả năm 2026; khác biệt có thể bảo vệ là giao toàn bộ phần tính cho engine tổng quát và đo phân rã lỗi theo bước dịch ở mô hình mở 8B, trong khi DoVerifier kiểm chứng biểu thức do mô hình viết.
- Phát hiện phương pháp luận của Round 52 và 53 nằm trong một mối quan tâm đang lên năm 2026 về thiên lệch chọn mẫu và nhiễu trong đánh giá tính trung thành; cần trích các bài trên để không tuyên bố quá tính mới.
