# Đề xuất xếp hạng sau bốn khảo sát (30/11/2026)

Nguồn: `mechanistic_causal.md`, `external_knowledge_causal.md`, `training_faithfulness.md`, `testtime_internal.md` trong thư mục này. Mọi đề xuất đều đã được lọc theo ba ràng buộc của người dùng (`docs/research_constraints.md`): chỉ mô hình lớn hơn 7B, phương pháp tổng quát không viết tay theo miền, áp dụng được như LLM thường hoặc có tri thức phụ. Các ngõ cụt đã biết bị loại: sửa từng bước lỗi tự nhiên bằng câu nhắc tính lại (ba lần thất bại), mô hình nhỏ, mã viết tay theo miền, bảng luật làm bộ kiểm tra bước trên CLUTRR.

Ngân sách GPU: người dùng nêu tổng 14 giờ. Trước Round 53 đã dùng khoảng 6.5 giờ (Round 52 khoảng 5.3 giờ, kernel Round 50 bị xóa khoảng 1 giờ). Round 53 ước lượng 5 đến 6 giờ cho hai mô hình, nên sau Round 53 còn khoảng 1.5 đến 2.5 giờ. Chỉ đề xuất hạng 1 chắc chắn vừa; các đề xuất khác cần người dùng cho thêm giờ.

## Tiêu chí xếp hạng
Khả năng có kết quả dương đo được, mức khớp với ràng buộc và với ý của thầy hướng dẫn (LLM cần thông tin phụ để suy luận nhân quả), chi phí GPU, rủi ro trùng với công trình đã có, và góc nhân quả.

| Hạng | Đề xuất | Nguồn | GPU | Khả năng dương | Rủi ro trùng | Góc nhân quả |
|---|---|---|---|---|---|---|
| 1 | Phân tích lại Round 53 trong phạm vi từng câu hỏi (chỉ các câu có cả mẫu đúng và sai), khoảng tin cậy bootstrap | testtime E0, mechanistic B | 0 giờ (điểm từng chuỗi đã lưu) | Quyết định, không phải phương pháp | Thấp | Gián tiếp |
| 2 | CLadder: LLM đọc đồ thị, viết truy vấn Pearl, trích xác suất; một engine nhân quả tổng quát (y0 hoặc pgmpy) làm bước định danh và tính toán; một nhánh thư viện luật tự quy nạp kiểu HtT | external A | 2.5 đến 3 giờ | Trung bình đến cao: trong bài CLadder bước estimand chỉ khoảng 53 trong khi đọc đồ thị và số học gần hoàn hảo | Trung bình | Trực tiếp, đúng ý thầy hướng dẫn |
| 3 | Bộ chuẩn can thiệp được ghép cặp: chuỗi bị sửa và chuỗi nguyên vẹn cùng lấy từ một quá trình lấy mẫu, ghép theo log-prob và thứ hạng token bị sửa; bộ dò phải thắng log-prob trung bình, nhỏ nhất và thứ hạng | mechanistic A | 2.5 đến 3 giờ | Kết quả phương pháp luận, dương hay âm đều có giá trị | Trung bình (Thought Branches có ý chung) | Trực tiếp |
| 4 | DPO cộng NLL trên chuỗi đúng và sai của chính Qwen3-8B, chỉ ở các câu lúc đúng lúc sai; đo thêm propagate và repair chính xác sau huấn luyện | training P1 | khoảng 3 giờ | Thấp đến trung bình (Step-DPO ở 7B tăng 0 đến 1.5 điểm) | Trung bình; phần đo propagate sau huấn luyện chưa thấy ai làm | Có (đo nhân quả sau huấn luyện) |
| 5 | Activation patching và attention knockout ở 8B và 14B: nơi mô hình đọc số bị sửa; hiệu ứng từng mục có dự đoán propagate hay repair không | mechanistic C | 2 đến 2.5 giờ mỗi mô hình | Kết quả chẩn đoán | Trung bình | Trực tiếp |
| 6 | Lấy thêm mẫu cho câu khó theo điểm bộ dò, P(True) hoặc surprisal, so với self-consistency cùng số token | testtime E1 | khoảng 2.7 giờ | Thấp (power khoảng 35% ở biên 1.5 điểm) | Cao (LiLaVe, ESC) | Gián tiếp |
| 7 | Đồ thị nhân quả dựng tự động từ bài báo (ReCITE, 60 bài Engineering and Technology), trả lời câu hỏi cạnh và đường | external C | khoảng 2 giờ | Thấp: pilot trên đồ thị do tác giả công bố cho recall cạnh 0.12 (Llama 3.1 8B) và 0.18 (Qwen 2.5 32B), balanced accuracy 0.52 đến 0.56 | Thấp | Trực tiếp, đúng gợi ý paper CNTT của thầy |
| 8 | ProverQA: nhiều bản dịch sang logic bậc nhất cộng solver và bỏ phiếu | external B | khoảng 2 giờ | Cao | Cao (LINC, Logic-LM); không phải nhân quả | Không |

Bị loại sau khảo sát: vector lái thay cho câu nhắc tính lại (lặp lại ngõ cụt), lái theo hướng đúng trừ sai (ALS làm giảm GSM8K, 2605.09502 cho kết quả yếu ở 3B và 7B), semantic entropy với đáp án số (quy về bỏ phiếu đa số), contrastive decoding và DoLa, lặp lớp lúc suy luận (chỉ có lợi ở oracle), các phương pháp tự sửa cần GPT-4 làm thầy hoặc RL trực tuyến (vượt xa 2 T4), Corr2Cause với PC (đã có A-CBO và Externalized CPDAG).

## Đề xuất cụ thể cho bước tiếp theo
1. Khi Round 53 xong: làm hạng 1 ngay, không tốn GPU.
2. Hạng 2 là ứng viên duy nhất vừa có góc nhân quả trực tiếp vừa có khả năng cho mức tăng độ chính xác thật, và đúng giả thuyết của thầy hướng dẫn rằng LLM cần công cụ ngoài. Bước đầu chạy trên CPU: engine phải tái tạo ít nhất 98% nhãn từ bản phân tích chuẩn của CLadder, trước khi tốn GPU.
3. Nếu người dùng cho thêm giờ GPU: hạng 3 (củng cố phát hiện phương pháp luận của Round 52) rồi hạng 4.

## Sửa trích dẫn cần làm ở các tài liệu khác (từ khảo sát cơ chế)
- 2602.03994 là bài workshop ICLR 2026, không phải hội nghị chính.
- Tiêu đề hiện tại của 2509.13334 là LIFT, bản v2 tháng 10/2026.
- Mâu thuẫn cần ghi trong luận văn: Thought Branches (2510.27484) báo cáo chỉnh sửa bị ghi đè, ngược với tỷ lệ propagate 62 đến 79% của Round 44; 2603.20620 cùng chiều với luận văn. Khác biệt khả dĩ: Round 44 sửa đúng kết quả số của một phương trình có hệ quả xác định.

## Cập nhật sau Round 53 và Round 54 (1/12/2026)
- Hạng 1 (phân tích trong từng câu hỏi) đã làm: ở 8B probe hidden state không phân biệt mẫu đúng với mẫu sai của cùng câu (0.503) và AUROC gộp của nó đến từ độ khó câu hỏi; ở 14B cả probe (0.688) và surprisal (0.672) có tín hiệu trong từng câu, probe không hơn surprisal. Bỏ phiếu có trọng số không có mức tăng phát hiện được ở N = 4 (tối đa plus 1.2 điểm, khoảng tin cậy chứa 0). Các đề xuất dùng probe hidden state cho chọn chuỗi (testtime E1, mechanistic D) bị hạ hạng; nếu làm tiếp hướng này thì dùng surprisal không nhãn và tăng số mẫu mỗi câu, không làm probe tốt hơn.
- Hạng 2 (CLadder, LLM dịch cộng engine) đã chạy một lần: engine với bản phân tích chuẩn đúng 99.5%, nhưng Qwen3-8B chỉ phân loại đúng loại truy vấn ở 16% (chép loại của ví dụ mẫu), và baseline plain bị cắt ở 700 token. Hướng này vẫn là hướng có khả năng cho kết quả dương lớn nhất vì toàn bộ khoảng cách nằm ở một bước dịch được định vị rõ.

## Round 55 đề xuất (chưa đăng ký, cần thêm giờ GPU; khoảng 2 giờ trên Qwen3-8B)
Phép thử công bằng cho hạng 2. Thay đổi so với Round 54, tất cả đều tổng quát: (1) một ví dụ mẫu cho mỗi loại truy vấn (10 ví dụ ngắn, lấy từ câu chuyện ngoài tập đánh giá), hoặc một bước phân loại loại truy vấn riêng trước bước trích xác suất; (2) baseline plain buộc kết thúc bằng Answer: yes hoặc no (giới hạn 1500 token, nếu không có thì thêm lượt hỏi chỉ đáp án); (3) cùng 300 câu anticommonsense để so với Round 54; (4) nhánh plain có thinking của Qwen3 làm đối chứng mạnh. Ngưỡng dự kiến: engine hơn plain ít nhất 5 điểm với khoảng tin cậy không chứa 0, và độ đúng của loại truy vấn ít nhất 70%. Cổng CPU: kiểm tra trên 20 câu bằng bản phân tích chuẩn rằng các ví dụ mẫu mới không làm hỏng engine.
