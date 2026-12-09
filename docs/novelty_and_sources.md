# Khung thống nhất, nguồn và tính mới (ghi 09/12/2026 theo yêu cầu của người dùng)

## Khung đề xuất
Đề xuất, kiểm chứng, chọn, sửa, chưng cất. LLM sinh K đặc tả hình thức cho mỗi mục và ta lưu nguyên văn; bộ kiểm không dùng LLM chấm từng ứng viên (engine y0 trên CLadder, công cụ dữ liệu trên CRB); chọn ứng viên có điểm vi phạm thấp nhất (CPU, trên ứng viên đã lưu); vòng sửa có phản hồi của bộ kiểm (cần GPU); chưng cất bằng expert iteration trên ứng viên đã được chấp nhận. Mỗi giai đoạn chỉ thêm khi giai đoạn trước qua cổng đã đăng ký trong REVIEW.md. Giai đoạn 1 đến 3 là hướng CRB đã chọn; giai đoạn 4 và 5 chỉ làm khi 1 đến 3 cho tín hiệu. Các thành phần của A và B được thử trên CLadder (1620 câu kiểm chứng chéo, đủ công suất cho +2 điểm); CRB (126 mục chấm được) chỉ dùng để kiểm bộ kiểm dữ liệu thật vì công suất cho +8 chỉ khoảng 50%.

## Nguồn của từng thành phần: không phải tất cả đều là bài A*
Các thành phần đều đã có tiền lệ; luận văn không được tuyên bố chúng là phương pháp mới.
- Dịch ngôn ngữ sang biểu diễn hình thức rồi dùng solver: Logic-LM, LINC, SatLM, CausalCoT (CLadder, NeurIPS 2023). Một số hậu duệ (Logic-LM++, Faithful CoT, DoVerifier) không phải A* theo agent khảo sát A.
- Kiểm chứng, lọc và học từ phần thưởng kiểm chứng được: STaR, ReST, RAFT, RLVR và GRPO kiểu DeepSeek-R1, ToolRL, FormaRL (khảo sát B; các số liệu trong báo cáo B đã được agent đọc nguồn, mục chưa kiểm liệt kê ở mục 6 của báo cáo).
- LLM với công cụ nhân quả trên dữ liệu bảng: AutoElicit (ICML 2025) và CauSciBench (ICML 2026) xác nhận được; QRData chỉ là ACL Findings; CausalPFN, DataMind, LLM-Lasso, LLM-Select, ILS-CSL và điểm Sachs của Qwen3 mới thấy qua đoạn trích, ghi "chưa kiểm" (khảo sát C mục 7). Không trích chúng vào luận văn trước khi mở nguồn.
- Đồng thời, ba báo cáo E chạy bằng mô hình mặc định trước quy tắc haiku; mọi trích dẫn phải được kiểm lại bằng cách mở nguồn trước khi vào luận văn hoặc slide.

## Tính mới có thể tuyên bố một cách trung thực (đóng góp thực nghiệm, không phải thuật toán)
1. Đối chứng có kiểm soát phần nào của hệ neuro-symbolic mang lại mức tăng: cùng truy hồi và cùng lời giải mẫu, chỉ khác có engine hay không (CLadder, 8B và 14B, kiểm chứng chéo theo câu chuyện). Phần này có số liệu.
2. Đo mức phụ thuộc chú thích: cần khoảng hai lời giải mẫu có chú thích, không chạy từ lược đồ (Round 65).
3. Giao thức chẩn đoán can thiệp trên chuỗi suy luận của chính mô hình (giai đoạn một của nghiên cứu), kèm các kết quả âm có công suất.
4. Điểm nền của Qwen3 8B và 14B trên CausalReasoningBenchmark và kiểm chứng đặc tả định danh bằng công cụ dữ liệu có placebo. Khoảng trống này theo khảo sát C: chưa thấy bài nào báo điểm nền cho mô hình 7B đến 14B trên CRB. Lưu ý: "không tìm thấy" qua công cụ tìm kiếm không phải là "không tồn tại"; phải tìm lại trước khi viết vào luận văn.
5. Chưa thấy bài nào dùng engine nhân quả làm solver trong vòng huấn luyện LLM (khảo sát B); cùng lưu ý như trên.
Không tuyên bố: phương pháp mới về thuật toán, tổng quát cho mọi miền, hay vượt SOTA.
