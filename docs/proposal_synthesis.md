# Tổng hợp ba góc đề xuất thành một phương pháp (17/12/2026)

Nguồn: `docs/survey/phase2/I1_architecture_proposals.md` (kiến trúc và tham số nội tại), `I2_training_signal_proposals.md` (tín hiệu huấn luyện và bộ kiểm), `I3_evaluation_and_mechanism.md` (đánh giá và cơ chế), cộng `docs/proposal_r85_architecture.md` và các Rounds 82 đến 84. Các agent khảo sát đã mở trang arXiv cho phần lớn bài (I1: 29 trang, I3: hơn 45 bài); mục nào ghi "chưa kiểm" trong các file đó phải mở lại nguồn trước khi trích vào REVIEW hay slide. Trạng thái: chưa đăng ký giả thuyết, chưa chạy GPU.

## 1. Điểm ba góc cùng chỉ ra

1. Chưa đủ dữ kiện để nói mô hình học suy luận. Ở Llama đối chứng ans cũng chuyển giao; đầu phụ trace_aux rỗng; sàn bề mặt trên CLadder là ate 90,9 và backadj 50,4, nên chỉ backadj đo được suy luận (I2).
2. Bước đọc cấu trúc là điểm yếu thật. Chỉ 41,7% (Qwen3-8B) và 61,5% (Llama) chuỗi backadj đọc đúng hoàn toàn danh sách cạnh; phần lớn lỗi cạnh vô hại, nhưng lỗi làm đổi đường back-door chiếm 19 đến 22% chuỗi và khi đó độ đúng chỉ 29,2% và 49,0% (I2). Số đo của mình ngày 17/12 (khớp tập cạnh 32 đến 54%) cùng hướng. Đáp án đi theo đồ thị mô hình tự đọc, nên chuỗi không phải trang trí.
3. Thước đo chính phải là cặp đổi một cạnh với cùng văn bản bề mặt, và một bộ văn bản thứ hai có mẫu câu khác (I2 và I3). CLadder có 1580 câu backadj cân bằng 790/790, đủ dựng cặp đổi cạnh từ chính văn bản CLadder.
4. Phải có một bậc SFT trên bộ sinh v3 (câu ghép, nhiều cách diễn đạt) làm baseline bắt buộc. Nếu SFT v3 đã sửa độ phủ (cạnh đọc đúng từ 95% và cặp đảo cạnh từ 90%) thì mọi thành phần phức tạp hơn phải đo trên phần dư còn lại, và đó là kết quả âm hợp lệ (I2).
5. Bài loại ngay vì ràng buộc cứng: cần đồ thị ở đầu vào lúc suy luận (graph encoder, hypernetwork), cần tiền huấn luyện (Huginn, memory layers, Titans), hoặc chỉ chứng minh ở cỡ 1B (I1). Coconut ở 8B gần như không cải thiện (43,6 so với 42,2), nên chỉ làm bậc phụ.
6. Tính mới còn lại, nói thận trọng: đồ thị chưa thấy, đối chứng ans, đo quên theo loại, bằng chứng cơ chế (I3). Đối thủ trực tiếp là CauGym, CauSim và "Controlled Synthetic Worlds".

## 2. Phương pháp hợp nhất: Verified Interchange Distillation

Bài toán: LLM 8B dùng như bình thường (không engine, không JSON, không đồ thị dựng sẵn khi suy luận), nhưng tính toán bên trong một thuật toán định danh nhân quả có thể kiểm chứng. Engine là giáo viên và bộ kiểm, không có mặt lúc suy luận. Phương pháp có ba tín hiệu bổ sung nhau, mỗi tín hiệu có đối chứng riêng.

| Tầng | Nội dung | Nguồn | Đối chứng bắt buộc |
|---|---|---|---|
| T0 Dữ liệu | Bộ sinh v3: câu ghép, bị động, tên thật và vô nghĩa, đồ thị 4 đến 7 nút, bước đọc cạnh tường minh trong chuỗi | I2, chẩn đoán 17/12 | SFT trên v3 (R2) là baseline, đồng thời là cổng đóng |
| T1 Bước | Exact-Step Preference: engine chấm từng bước, tìm bước sai có hậu quả đầu tiên (bước đổi đường back-door), cặp DPO theo bước cộng NLL | I2 phương án A | DPO cấp chuỗi, SFT cùng số bước |
| T2 Nội tại | Interchange Intervention Training: mô hình nhân quả cấp cao do engine cung cấp với hai biến V1 (có đường back-door mở) và V2 (tập hiệu chỉnh hợp lệ); cặp phản thực tế khác đúng một cạnh; không gian con kiểu DAS; mục tiêu L = LM + lambda IIT | I1 phương án A | cùng dữ liệu không có IIT; IIT giả (nhãn xáo); đầu phụ trace_aux (đã rỗng) |
| T3 Dùng | Chuyên gia tự gọi (aLoRA, mô hình tự sinh token kích hoạt, LoRA chỉ bật sau token đó) để không quên theo cấu tạo | I1 phương án B, I2 | LoRA đơn, định tuyến oracle; chỉ làm sau khi T1 hoặc T2 cho chuyên gia đáng tin |

Các tầng chạy theo thứ tự T0, T1, T2, T3 và mỗi tầng chỉ mở khi tầng trước có phần dư để cải thiện.

## 3. Giao thức đánh giá (I3)

1. Thước chính: độ đúng trên cặp đổi một cạnh (cùng văn bản bề mặt, đáp án đổi), dựng từ văn bản CLadder và từ bộ sinh; độ chính xác đọc cạnh báo riêng; sàn bề mặt báo kèm.
2. Bộ văn bản thứ hai: CaLM Lite nhánh BAS và ATE (Apache-2.0, ứng viên chính; số câu chưa kiểm); bộ thứ ba tự dựng (bản kể chuyện, tên biến giữ chỗ). CounterBench, CausalProbe-2024, CRASS, e-CARE chỉ đo độ rộng và sự quên.
3. Cơ chế: control task kiểu Hewitt, interchange intervention trên cặp đổi cạnh, kiểm subspace chống ảo giác, sửa dòng tập hiệu chỉnh trong chuỗi suy luận; probe phải hơn bộ phân loại khuôn mẫu 75,4%.
4. Bằng chứng nhân bản: hai họ mô hình (Qwen3-8B, Llama-3.1-8B), ba hạt giống, khoảng tin cậy theo cụm câu chuyện.
5. Điều kiện loại khỏi A*: gain trên bộ khớp loại dưới khoảng +5 điểm hoặc khoảng tin cậy chứa 0; độ đúng cặp đổi cạnh của trace không hơn cả mô hình gốc lẫn ans; probe hoặc patching không hơn đối chứng khuôn mẫu; chỉ một họ mô hình; gain mất khi đổi mẫu câu hay tên biến.

## 4. Cổng và ngân sách

CPU trước GPU: nhãn bộ sinh khớp CLadder (đã đạt 1580/1580); bộ sinh v3 đủ biến thể và bộ phân loại bề mặt không vượt 55%; dựng bộ cặp đổi cạnh từ CLadder; mốc `--arm base` cùng harness; phiên bản PEFT trên Kaggle có aLoRA không (chưa kiểm); vị trí can thiệp IIT khả thi không (chưa kiểm).
GPU: pilot T0 (SFT v3) tối đa 2 giờ, đo hai chỉ số cổng; pilot T2 tối đa 2 giờ, đi tiếp nếu loss IIT giảm và độ chính xác can thiệp (IIA) vượt 0,5, đóng nếu hỏng ở hai lần thử cấu hình. Tổng ước lượng của các agent: T1 khoảng 16 đến 23 giờ cho Qwen3-8B (chưa đo, giả định vLLM đa adapter), T2 khoảng 23 giờ cộng 10 giờ nhân bản Llama, T3 khoảng 12 giờ. Tổng quá một tài khoản một tuần, nên chia hai tuần và hai tài khoản (nguyenpn và ngpnguyen còn khoảng 27 giờ mỗi tài khoản trong tuần này; mario123475 và m81extend hết quota). GRPO trực tuyến chỉ là pilot một giờ có luật dừng.

## 5. Rủi ro tự nêu

- T2 có thể rỗng như trace_aux và khi đó chỉ còn là tăng cường dữ liệu (agent I1 ước khả năng giả thuyết chính đạt khoảng một nửa).
- Khả năng học khuôn mẫu của bộ sinh; cách đo là cặp đổi cạnh, mẫu câu chưa thấy và đối chứng IIT giả.
- Chưa có bài nào được tìm thấy dùng IIT để chưng cất thuật toán định danh vào LLM 8B; đây là kết quả của một lượt tìm kiếm, không phải kết luận khảo sát.
- Mọi kết quả hiện nay còn trên CLadder; nếu bộ văn bản thứ hai không giữ gain thì kết luận là học khuôn mẫu và bài đi hướng phân tích.
