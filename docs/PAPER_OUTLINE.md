# Khung bài báo (18/12/2026)

Trạng thái: khung và bảng số liệu lấy từ `REVIEW.md` Rounds 61 đến 95. Chưa viết bản thảo. Số liệu nào cũng là một hạt giống, 100 đến 500 mục mỗi ô, nên khoảng tin cậy đi kèm mọi con số. Điều kiện loại khỏi A* và danh sách còn thiếu ở `docs/HUONG_DOT_PHA.md`.

## 1. Luận điểm

Độ đúng trên các bộ câu hỏi nhân quả dạng khuôn mẫu không đo được việc mô hình đọc cấu trúc đồ thị. Trên cặp câu hỏi khác nhau đúng một cạnh với câu chữ giữ nguyên, chuỗi suy luận thường (CoT) và mô hình tinh chỉnh đầu cuối thất bại, trong khi một mô hình ngôn ngữ chỉ làm việc đọc cấu trúc cộng một luật định danh tất định thì giải được, không cần huấn luyện và với một đến ba ví dụ mẫu mỗi họ câu hỏi.

## 2. Đóng góp được phép tuyên bố

Một, thước đo cặp đổi một cạnh (E4a, 1415 cặp dựng từ chính văn bản CLadder, nhãn tính bằng back-door rule khớp 1580 trên 1580 câu vàng) và giao thức niêm phong. Hai, bằng chứng rằng độ đúng CLadder của mô hình đầu cuối đã tinh chỉnh (86 đến 96%) che khoảng cách với hệ đọc cộng rule (cặp 59 đến 64% so với 98 đến 100%). Ba, kết quả chuyển sang bộ thứ hai khác định dạng (CaLM Lite, ba họ định danh) ở hai mô hình, với giới hạn đã ghi. Bốn, phân tích âm có công suất: can thiệp trên trạng thái ẩn (IIT) không học được, dữ liệu cặp đối lập giúp một mô hình và không nhân bản ở mô hình thứ hai.

Không được tuyên bố: tính mới về thuật toán, khả năng tổng quát cho mọi miền, kết quả trên dữ liệu thật (ba cổng dữ liệu thật đã thất bại, `docs/KET_QUA_TONG_HOP.md`), ưu thế trên mô hình dưới 8B.

## 3. Cấu trúc

1. Mở đầu và câu hỏi: vì sao độ đúng CLadder không đủ.
2. Hệ thống: bộ đọc (LLM, không huấn luyện) viết đặc tả gồm biến điều trị, biến kết quả, cạnh, các lựa chọn và loại câu hỏi; luật tất định chọn đáp án; LLM viết lời giải thích từ báo cáo của luật. Định nghĩa can thiệp, công thức back-door, front-door và biến công cụ.
3. Thước đo: dựng cặp, kiểm nhãn, sàn bề mặt (một mô hình trả cùng đáp án cho cả cặp được 0, ngẫu nhiên được 25), niêm phong cặp 1000 đến 1414, thống kê (bootstrap theo cụm câu chuyện, theo cặp từng mục).
4. Kết quả chính trên CLadder: Bảng 1 (cặp: bộ đọc 98,4 đến 99,7; CoT 9 đến 10; đầu cuối 59 đến 64), Bảng 2 (bộ đọc trên ba cách diễn đạt viết lại: 94,4 và 96,8).
5. Bộ thứ hai: Bảng 3 (CaLM Lite, ba họ, hai mô hình, sáu ô bộ đọc so với CoT, hiệu từ +16 đến +60).
6. Huấn luyện đầu cuối: dữ liệu cặp (64 lên 81 ở Qwen3-8B, +4,8 ở Llama không có ý nghĩa), IIT (hai lần thử thất bại), tinh chỉnh bộ đọc (không hơn prompting), hiện tượng sụp về mức ngẫu nhiên ở một số lần chạy.
7. Phân tích lỗi: lỗi đọc lựa chọn của Llama ở front-door và biến công cụ, chỗ yếu theo đồ thị (collision, IV), cắt cụt đầu ra như một nguồn sai đo.
8. Giới hạn và công việc sau: một họ benchmark tổng hợp, ba họ định danh, hai mô hình, không có dữ liệu thật, chưa đo quên, các cách diễn đạt viết lại do tác giả viết bằng luật.

## 4. Bảng chính (số đã có, một hạt giống)

| Ô | Bộ đọc + rule | CoT thường | Đầu cuối tinh chỉnh |
|---|---|---|---|
| CLadder backadj, cặp E4a | 98,4 đến 99,7 | 9 đến 10 | 59 đến 64 (82 và 80 với dữ liệu cặp, Qwen3-8B) |
| CLadder cặp, ba cách diễn đạt | 94,4 (Qwen3-8B), 96,8 (Llama) | chưa đo | chưa đo |
| CaLM back-door, 300 câu | 97,7 và 95,3 | 50,3 và 35,7 | không áp dụng |
| CaLM front-door, 100 câu | 98,0 và 74,0 | 60,0 và 46,0 | không áp dụng |
| CaLM biến công cụ, 100 câu | 94,0 và 73,0 | 78,0 và 45,0 | không áp dụng |

## 5. Rủi ro khi nộp A*

Phản biện chắc chắn: bộ đọc đọc văn bản mà phần lớn chỉ cần sao chép cạnh, nên việc giải được là hiển nhiên; bộ dữ liệu đều tổng hợp; đối thủ trực tiếp (CauGym, CauSim) chưa được so; một hạt giống. Trả lời trung thực: thước đo và việc tách ba loại hệ thống là đóng góp, kết quả hệ thống là minh họa; hai nửa của luận điểm đều có đối chứng; giới hạn nêu ngay trong tóm tắt. Nếu hội nghị đòi dữ liệu thật hoặc họ câu hỏi ngoài định danh bằng đồ thị thì bài hợp với hội thảo hoặc hội nghị chuyên đề hơn là A*.

## 6. Việc còn lại trước khi viết bản thảo

Hạt giống thứ hai cho các ô chính của Bảng 1 và 3; cặp niêm phong 1000 đến 1414 cho kết luận cuối của Bảng 1; so sánh với dữ liệu của đối thủ trực tiếp (mục 5); phép đo quên cho hướng đầu cuối nếu giữ lại mục 6 của cấu trúc; nếu có thể, một họ câu hỏi ngoài định danh (ATE xác suất, CEI) hoặc một bộ dữ liệu thật.
