# Khảo sát M: ý tưởng từ miền khác cho LLM tự suy luận nhân quả (24/12/2026)

Bệnh cần chữa, đo ở Round 110 phần chẩn đoán: mô hình viết đúng danh sách cạnh rồi đọc thuộc dòng tiếp theo, không dùng trạng thái chính nó vừa viết.
Phạm vi đọc: đã mở PDF và đọc phần tóm tắt cùng các đoạn phương pháp liên quan của các bài có dấu *; các bài khác chỉ thấy qua kết quả tìm kiếm.

| Miền | Bài | Cơ chế | Dùng được gì, cảnh báo |
|---|---|---|---|
| Bộ nhớ ghi đè | MemAgent* (2507.02259, ICLR 2026, 7B và 14B) | Đọc từng đoạn, ghi đè bộ nhớ cố định, học bằng RL; từ ngữ cảnh 8K lên 3,5 triệu token giảm dưới 10% | Buộc suy luận đi qua bộ nhớ thì khái quát theo độ dài. RL trực tuyến quá đắt cho 2 T4 |
| Bộ nhớ ghi đè | Markovian Thinker* (2510.06557) | Xóa ngữ cảnh ở mỗi đoạn, chỉ mang theo trạng thái ngắn | Cùng nguyên lý, mô hình chính 1,5B, dùng RL |
| Học thuật toán | Inductive scratchpad* (2406.06467, NeurIPS 2024) | Che attention và đánh lại vị trí để bước sau chỉ thấy trạng thái trước; khái quát độ dài tới 6 lần ở số học | Bằng chứng trực tiếp nhất cho ý A, nhưng transformer nhỏ học từ đầu |
| Chuỗi có cấu trúc | Structured Thoughts* (2607.10386) | SFT với mặt nạ che phần nháp đã xong | Tiền lệ gần của ý A ở LLM. Khi cắt ngữ cảnh, độ đúng giảm 8,67%, nên mặt nạ có thể gây hại |
| Trung thực của CoT | CASE* (2607.18820, Llama-3.1-8B, Qwen3-8B) | SFT với CoT phản thực, che đường từ đề bài tới đáp án lúc suy luận | Tiền lệ gần của ý B, ở mức đáp án chứ không ở từng bước |
| Trung thực của CoT | CausalCoT* (2610.31639) | Mỗi bước chạy trong ngữ cảnh chỉ có các bước cha, không huấn luyện | Tiền lệ của cô lập ngữ cảnh, dựa vào prompting |
| Trung thực của CoT | LIFT* (2509.13334, có Qwen3-8B) | Thay một bước rồi đo mức giảm xác suất đáp án, huấn luyện trên chuỗi điểm cao | Cho cách đo; độ đúng chỉ ngang SFT |
| Học bắt chước | DAgger cho agent LLM* (2605.12913, 4B và 8B) | Thầy gán nhãn trên trạng thái do trò đi tới; hơn baseline mạnh nhất 3,6 điểm ở 8B | Tiền lệ của ý C. Ở bài toán này thầy là engine, chính xác và miễn phí |
| Chưng cất theo bước | SOD* (2605.07725), OPSD* (2601.18734) | Chưng cất trên chuỗi của trò, giảm trọng số ở bước lệch nhiều | Cần log-xác suất của thầy LLM, không hợp với thầy là engine |
| Tự sửa lỗi | Synthetic error injection* (2512.02389) | Chèn lỗi giả rồi dạy sửa | Kết quả âm: lỗi giả khác lỗi thật. Không chèn lỗi giả, phải lấy lỗi của chính mô hình |

## Đề xuất: ba thành phần, mỗi thành phần chữa một lỗi đo được
**A. Học qua bộ nhớ.** Mỗi dòng chỉ được nhìn các dòng tiền đề của nó. Với chuỗi do engine viết, tập tiền đề của từng dòng biết chính xác, không phải đoán. Cài bằng mặt nạ attention lúc huấn luyện. Đối chứng: mặt nạ ngẫu nhiên cùng số token bị che.
**B. Phản thực trên trạng thái.** Giữ nguyên đề bài, thay dòng cạnh bằng dòng cạnh của đồ thị đổi một cạnh, chỉ tính loss trên các dòng sau. Mô hình phải theo trạng thái đã viết. Có mặt nạ A chặt thì B thừa, nên A và B là hai cách thay thế nhau, so với nhau chứ không cộng mặc định.
**C. Thầy chính xác trên lỗi thật.** Cho mô hình tự sinh, bộ dò tìm dòng sai đầu tiên, engine viết đúng dòng đó và phần còn lại, học trên trạng thái mô hình thật sự đi tới. Đối chứng: cùng số token dữ liệu vàng thêm, không lấy từ lỗi của mô hình.

Phép đo chung, gọi là tỷ lệ theo trạng thái: thay dòng cạnh lúc suy luận và đếm số lời giải đi theo đồ thị đã thay. Đo được cho mọi mô hình viết cạnh, trước và sau huấn luyện.

## Có nên làm dày không
Chỉ thêm thành phần khi còn khoảng trống và ablation cho thấy nó có ích. Round 110 quyết định:
- dạng local đã đạt ngưỡng ở cả hai tập: không thêm A, B, C cho back-door; dùng công cho Llama, thinking dài và loại câu khác. Phép đo tỷ lệ theo trạng thái vẫn làm vì nó giải thích vì sao;
- dạng local tốt trên E4a, hỏng trên đồ thị lớn: thử A trước;
- dòng sai rải rác hoặc cụm vào vài loại dòng: thử C trước, vì chỉ cần thêm một vòng sinh;
- cả hai dạng không quá 81: đóng theo luật đã đăng ký, không dùng A, B, C để cứu.

## Tính mới, nói ở mức nào
Từng thành phần đều có tiền lệ. Trong các tìm kiếm của lượt này chưa thấy bài nào ghép tập tiền đề chính xác theo từng bước với thầy là engine cho suy luận nhân quả ở LLM. Đây là phạm vi tìm hẹp, chưa đủ để tuyên bố tính mới.
