# Sổ ý tưởng

Quy ước: mỗi ý tưởng một dòng, không xóa dòng đã bỏ. Cột "Nguồn" ghi nơi ý tưởng xuất hiện lần đầu.

| Mã | Ngày | Ý tưởng | Nguồn | Cổng hoặc phép thử | Kết cục |
|---|---|---|---|---|---|
| A1 | 09/12 | Dùng tương quan với biến xử lý để loại biến kiểm soát xấu | Nhánh cũ, cổng G2 | AUC 0,513 trên 17 câu, ngưỡng 0,70 | Bỏ. Nhánh antigravity đo độc lập được 0,444 |
| A2 | 21/12 | Chấm đặc tả bằng hợp lý bác bỏ rồi cho mô hình sửa (BayesFalsify) | antigravity | Pilot 47 câu, hai mô hình | Thua baseline: 21,3 so với 29,8 và 8,5 so với 19,1 |
| A3 | 21/12 | Huấn luyện DPO từ cặp do kiểm định sinh ra | antigravity | Độ tốt của cặp | 0 trên 11 cặp có bản được chọn tốt hơn. Chưa có tín hiệu để huấn luyện |
| A4 | 22/12 | Mô hình viết đặc tả, bộ ước lượng cố định tính | Nhánh cũ (CLadder); antigravity dùng lại với DML | Trần với đặc tả vàng 70,2% | Giữ kiến trúc. Bỏ DML: thấp hơn chênh lệch trung bình thô |
| A5 | 22/12 | BayesFalsify v2: prompt phân vai biến mới, khóa đặc tả khi sửa mã | antigravity 4a30293 | Đối chiếu dữ liệu thô, 47 câu phát triển | Qwen3-8B 34,0 so với 25,5, khoảng tin cậy chứa 0; Llama 14,9 so với 19,1. Trên Qwen3-8B câu trả lời đầu tiên đã đạt 34,0, phần bác bỏ góp 0,0 |
| B1 | 22/12 | Đặc tả đúng đã có trong các ứng viên, bài toán là chọn | Đối chiếu dữ liệu thô của A2 | Có ít nhất một bản đúng: 51,1% và 40,4% | Đi tiếp |
| B2 | 22/12 | Chọn bằng đồng thuận theo từng trường | Nhánh này | Round 107, so với bầu đa số | 0,0 và -2,1. Không có tác dụng |
| B3 | 22/12 | Loại đặc tả mâu thuẫn với dữ liệu, chỉ so trong cùng một chiến lược | Nhánh này. Tránh thiên lệch về CE thấy ở A2 | Round 107 | +12,8 và +8,5 so với bầu đa số. Đi tiếp |
| B4 | 22/12 | Kiểm định của B3 có hơn việc chỉ kiểm tên cột và trường bắt buộc không | Tự phản biện B3 | Khám phá trên tập phát triển | +6,4 ở cả hai, cận dưới bằng 0. Niêm phong: +10,5 [0,0; +23,9] và +4,8 [+0,7; +11,2], đạt về hình thức nhưng không dùng riêng được khi B5 hỏng |
| B5 | 22/12 | B3 trên ứng viên mới và 124 câu niêm phong | Luật đọc Round 107 | Round 108 | **Không xác nhận.** Qwen +12,1 [+0,9; +25,4], Llama +3,2 [-2,4; +9,8]. 12 trong 15 câu thắng của Qwen là IHDP. Đóng hướng |

## Ý tưởng chờ, chỉ mở khi B5 qua (B5 không qua ngày 22/12/2026, nên cả ba không mở)
| Mã | Ý tưởng | Vì sao | Cổng trước khi tốn GPU |
|---|---|---|---|
| C1 | Trả lỗi kiểm định cho mô hình để sinh lại đúng trường bị bác bỏ, khóa các trường còn lại | Khoảng một nửa số câu không có ứng viên nào đúng, nên chỉ chọn thì chạm trần | Đếm số câu trượt vì đúng một trường mà kiểm định chỉ ra được |
| C2 | Phân loại biến đo trước hay sau can thiệp để chọn biến kiểm soát | Nhóm CE không nhúc nhích ở B3 | Đo độ đúng của phân loại trên 47 câu phát triển |
| C3 | Lặp lại trên mô hình 14B và một bộ dữ liệu thật thứ hai | Điều kiện của mức 3 | Trần với đặc tả vàng từ 70% |
