# Đề xuất kiến trúc cho bài báo: một LLM dùng như bình thường nhưng suy luận nhân quả trong trọng số (17/12/2026)

Trạng thái: đề xuất, chưa đăng ký giả thuyết trong REVIEW.md, chưa chạy GPU. Theo quy trình CLAUDE.md mục 3, cần một agent sonnet hoặc opus đánh giá tính phù hợp, rồi đăng ký ngưỡng, rồi mới chạy.

## 1. Kết quả nền quyết định thiết kế (Rounds 82 đến 84)

1. Dữ liệu sinh từ engine là thành phần có tác dụng. Mô hình ans (chỉ học đáp án) chuyển giao backadj sang CLadder ở Llama (78,2 so với 46,7 chưa huấn luyện), không chuyển giao ở Qwen3-8B (57,0 so với 49,9, một hạt giống). Chuỗi suy diễn cộng thêm 3 đến 11 điểm trên backadj ở Llama, không có ý nghĩa ở mọi hạt giống.
2. Thêm tham số chưa cho tín hiệu. Đầu phụ trên hidden state (trace_aux) nằm trong biên của ba hạt giống trace. Một kiến trúc phức tạp mà ablation không ủng hộ sẽ bị phản biện đầu tiên.
3. Quên là tính chất của mô hình. Qwen3-8B mất khoảng 8 đến 10 điểm độ đúng tổng khi một LoRA học bốn loại truy vấn, Llama không mất (+2,8 đến +3,8). Định tuyến theo loại (post hoc) trên Qwen3-8B cho +4,8 đến +6,1 điểm tổng và loại sự quên theo cấu tạo.
4. Chẩn đoán lỗi ngày 17/12 (CPU, xem worklog): các đồ thị confounding và diamondcut sai gần như chắc chắn (backadj 0 đến 36%) vì bước đọc đồ thị từ câu văn. CLadder viết "Gender has a direct effect on treatment and recovery" (một câu, hai cạnh). Bộ sinh v2 viết mỗi cạnh một câu. Mô hình chép chuỗi `V1->X,X->Y` và bỏ cạnh `V1->Y`, rồi kết luận không có đường back-door. Đây là thiếu phủ mẫu câu của bộ sinh, không phải lỗi lập luận.

## 2. Kiến trúc đề xuất: Routed Causal Experts với huấn luyện đóng vòng bằng bộ kiểm

Mục tiêu sử dụng: một mô hình trò chuyện bình thường, không JSON, không engine, không đồ thị dựng sẵn khi suy luận. Câu hỏi nhân quả được xử lý bởi chuyên gia nhân quả trong trọng số; câu hỏi khác đi qua mô hình gốc.

Thành phần.
1. Mô hình gốc đông lạnh (NF4, Qwen3-8B hoặc Llama-3.1-8B).
2. K chuyên gia LoRA nhỏ gắn vào các lớp attention và MLP, mỗi chuyên gia một họ truy vấn: định danh (backadj, ate, ett), trung gian (nde, nie), chọn mẫu (collider, explaining away), phản thực tế tất định và số học xác suất (marginal, correlation). Có một chuyên gia rỗng, tức mô hình gốc, cho mọi câu không nhân quả.
3. Bộ định tuyến học được: một đầu tuyến tính nhỏ đọc hidden state của lớp giữa tại token cuối của prompt, chọn một chuyên gia (top-1, có ngưỡng về chuyên gia rỗng). Định tuyến một lần theo prompt, không theo token, nên chi phí suy luận bằng mô hình gốc cộng một LoRA.
4. Bộ kiểm hình thức là engine (đã có): không chạy lúc suy luận, chỉ dùng trong huấn luyện.

Huấn luyện ba giai đoạn.
1. Chưng cất có cấu trúc: dữ liệu bộ sinh v3 trên đồ thị ngẫu nhiên, nhiều cách diễn đạt (câu ghép "A có tác động trực tiếp lên B và C", một cạnh một câu, bị động, tên biến thật và vô nghĩa), chuỗi suy diễn có bước đọc cạnh tường minh. Mỗi chuyên gia học trên họ của nó. Bộ định tuyến học đồng thời trên nhãn họ.
2. Huấn luyện đóng vòng bằng bộ kiểm: mô hình sinh K lời giải cho các câu mới (paraphrase do LLM viết từ cấu trúc đã biết đáp án, đồ thị ngẫu nhiên lớn hơn), engine kiểm đáp án, giữ lời giải đúng và đa dạng (kiểu STaR, rejection sampling), huấn luyện lại. Đây là chỗ engine là tri thức phụ và là tín hiệu thưởng chứ không phải thành phần suy luận. GRPO không thực tế trên 2 T4, nên dùng rejection sampling.
3. Bảo toàn khả năng chung: trộn một phần nhỏ dữ liệu hội thoại thường (do chính mô hình gốc sinh, tự chưng cất) để mô hình không lệch.

## 3. Thang ablation (mỗi bậc là một câu hỏi của bài)

| Bậc | Cấu hình | Câu hỏi |
|---|---|---|
| 0 | Mô hình gốc, cùng harness (`--arm base`) | Mốc sạch, thay cho mốc vLLM khác prompt |
| 1 | Một LoRA, bốn loại (đã có, R83, R84) | Mức chuyển giao của chưng cất |
| 2 | Một LoRA, mọi loại, bộ sinh v3 | Quên có giảm khi phủ đủ loại không |
| 3 | K chuyên gia, định tuyến học | Định tuyến có giữ được độ đúng ngoài họ nhân quả |
| 4 | K chuyên gia, định tuyến oracle | Trần của định tuyến |
| 5 | Bậc 3 cộng huấn luyện đóng vòng bằng bộ kiểm | Bộ kiểm có đưa mô hình vượt khuôn mẫu của bộ sinh |
| 6 | Bậc 3 không có chuỗi suy diễn (ans) | Chuỗi suy diễn có cần thiết |

Đối chứng chi phí: mô hình huấn luyện cùng số bước trên dữ liệu không nhân quả cùng định dạng, và RAG tự nhất quán cùng token.

## 4. Cổng CPU trước khi chạy GPU

1. Cổng bộ sinh v3 (đã xác định lỗi): viết lại cách nêu cạnh (câu ghép, bị động), chạy `backdoor_valid` trên chính các câu backadj của CLadder để kiểm nhãn bộ sinh khớp nhãn vàng (kỳ vọng 100% trên 1580 câu); đo bộ phân loại bề mặt không vượt 55%.
2. Cổng bộ định tuyến: huấn luyện bộ phân loại loại truy vấn trên dữ liệu sinh, đo trên CLadder (kỳ vọng từ 90%); nếu thấp thì bậc 3 không có trần để đạt.
3. Mốc `--arm base` cho Qwen3-8B và Llama trên 1100 câu, cùng harness với các arm huấn luyện.

## 5. Giả thuyết dự kiến (chưa đăng ký)

- H-A1: bậc 3 có độ đúng tổng trên 1100 câu CLadder hơn mô hình gốc ít nhất +8 với cận dưới khoảng tin cậy theo cụm câu chuyện lớn hơn 0, ở hai họ mô hình.
- H-A2: độ đúng trên bộ hội thoại chung (tập con không nhân quả) của bậc 3 không thấp hơn mô hình gốc quá 1 điểm.
- H-A3: bậc 5 hơn bậc 3 ít nhất +3 trên một bộ văn bản thứ hai có mẫu câu khác (xem mục 6).
- H-A4: bậc 3 hơn bậc 2 ở độ đúng tổng, hoặc bằng bậc 2 với ít quên hơn.

## 6. Điều bài báo A* cần mà kiến trúc không tự tạo ra

Mọi kết quả hiện nay chấm trên CLadder, một bộ tổng hợp và khuôn mẫu. Mô hình chưng cất không cần lược đồ theo miền, nên có thể chấm trực tiếp trên bộ văn bản thứ hai có mẫu câu khác (ứng viên: các bản nhiễu loạn/paraphrase của Corr2Cause cho trục cấu trúc, hoặc câu hỏi nhân quả viết tay cộng CauSciBench phần văn bản). Chính phép thử này, không phải độ phức tạp của kiến trúc, quyết định bài có đủ tổng quát. Nếu mô hình chưng cất chỉ giữ gain trên CLadder và mất trên bộ thứ hai, kết luận là "học khuôn mẫu", và nên viết thành bài phân tích ở hội nghị nhỏ hơn.

## 7. Ngân sách

Chỉ nguyenpn và ngpnguyen còn quota tuần này (khoảng 27 giờ mỗi tài khoản). Giai đoạn 1 cho bậc 2 và 3 trên một mô hình khoảng 6 đến 8 giờ GPU; vòng bộ kiểm (giai đoạn 2) khoảng 6 giờ cho một mô hình. Pilot tối đa 2 giờ trước khi chạy lớn.
