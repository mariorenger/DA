# Quy trình đánh giá và báo cáo thống nhất

Chốt ngày 28/12/2026, trước khi đọc đầu ra nào của Round 118. Báo cáo và slide chỉ dùng số liệu sinh theo quy trình này. Muốn đổi một mục thì ghi lý do và ngày vào phần cuối, không sửa lặng lẽ.

## 1. Câu hỏi chung và ba bước

Câu hỏi chung của luận văn: khi trả lời câu hỏi nhân quả, mô hình ngôn ngữ có dùng chiều của mũi tên để chọn công thức hay không, và nếu không thì nên đặt bước chọn công thức ở đâu.

Mọi chương dùng chung ba bước: đọc đề, chọn công thức, tính toán.

| Giai đoạn | Việc làm | Bước chọn công thức do ai làm |
|---|---|---|
| 1. Chẩn đoán | Đo mô hình chưa huấn luyện, xác định bước hỏng | Mô hình, ngầm trong chuỗi suy luận |
| 2. Công cụ | Mô hình đọc đề, chương trình chọn và tính | Chương trình |
| 3. Mô hình tự suy luận | Mô hình được huấn luyện để viết ra phép tìm kiếm trên đồ thị | Mô hình, viết ra từng bước |

## 2. Mô hình cố định

Qwen3-8B và Llama-3.1-8B-Instruct ở mọi bảng chính. Qwen3-14B và Qwen3-32B chỉ dùng làm bằng chứng về cỡ mô hình trong giai đoạn 1. Kết quả của mô hình dưới 7B không vào bảng nào.

## 3. Bộ dữ liệu cố định

| Bộ | Số câu | Độ đo | Vai trò |
|---|---|---|---|
| Cặp song sinh, tập chính và tập khó (Round 117) | 100 và 100 cặp | Tỷ lệ cặp đúng cả hai câu | Độ đo chính của luận văn |
| Câu đồng thuận (Round 117) | 75 câu | Tỷ lệ câu đúng | Kiểm tra mô hình không chỉ đảo dấu |
| CLADDER 660 | 660 câu, mười loại | Tỷ lệ câu đúng, khoảng tin cậy theo cụm câu chuyện | Độ đo phụ, câu chữ khác bộ sinh |

CLADDER 660 là phần còn lại của 1.100 câu sau khi bỏ 440 câu đã dùng lúc phát triển. CLADDER không có cặp nên không gộp hai độ đo.

Bằng chứng bổ trợ, để riêng: E4a và CaLM thuộc giai đoạn 1; CauSciBench 111 câu và CRB 124 câu là phần ứng dụng của giai đoạn 2, có độ đo riêng và không đưa vào ma trận chính.

## 4. Phương pháp cố định và tên gọi

| Mã | Tên trong báo cáo | Giai đoạn | Mô tả |
|---|---|---|---|
| `cot` | Suy luận từng bước, chưa huấn luyện | 1 | Câu hỏi kèm yêu cầu suy nghĩ từng bước |
| `tool` | Đọc đề kèm chương trình | 2 | Mô hình chỉ ghi đồ thị và số liệu, chương trình chọn công thức và tính |
| `ans` | Huấn luyện chỉ đáp án | 3 | Học từ câu hỏi và đáp án |
| `direct3` | Huấn luyện nêu thẳng công thức | 3 | 6.300 câu, gấp ba lần `local` |
| `local` | Huấn luyện viết tìm kiếm | 3 | 2.100 câu, phương pháp đề xuất |

Mỗi hàng dùng đúng một adapter cho mọi cột của cùng một mô hình. `localbal`, `direct` với 2.100 câu, `hint`, `icl_direct`, `icl_local` và `think` là phân tích thành phần, nằm ở bảng riêng.

## 5. Quy tắc tính

1. Câu không cho đáp án tính là sai và tỷ lệ trả lời được báo cáo kèm.
2. Khoảng tin cậy 95% bằng bootstrap 4.000 lần, lấy mẫu theo cặp ở bộ song sinh và theo câu chuyện ở CLADDER.
3. So sánh hai phương pháp luôn ghép theo cùng câu hỏi và báo cáo hiệu kèm khoảng tin cậy.
4. Số token sinh trung bình được báo cáo kèm độ đúng khi có.
5. Mọi con số trong báo cáo và slide lấy từ `tools/master_table.py`, đọc bản kê `results/manifest.csv`. Không gõ tay số liệu.

## 6. Bản kê

Mỗi dòng của `results/manifest.csv` là một ô của ma trận: mô hình, phương pháp, bộ dữ liệu, file, mã băm, round, hạt giống, độ chính xác số học, giới hạn token, trạng thái niêm phong. Ô thiếu file hiện là "chưa có", không được điền từ tập khác.

## 7. Điểm không đồng nhất phải nêu trong báo cáo

1. Hàng `tool` trên cặp song sinh dùng bốn ví dụ cố định; trên CLADDER là bộ dịch truy hồi ví dụ của các vòng trước. Cùng nguyên lý, không phải cùng một bộ lời nhắc.
2. Các mô hình đã huấn luyện chạy 4 bit; mô hình chưa huấn luyện chạy nửa độ chính xác trên vLLM.
3. Đầu ra dừng ngay sau phần số liệu được nối tiếp bằng cùng một quy tắc cho `local` và `direct3`; quy tắc này chỉ có lợi cho `direct3`.
4. Trên CLADDER, hàng `cot` được ép trả lời khi chuỗi không có đáp án, còn trên cặp song sinh thì tính sai.
5. Bộ Round 117 đã mở ngày 26/12, nên các hàng `cot`, `tool`, `ans` là đường cơ sở bổ sung trên tập đã biết.
6. Hàng tự viết chương trình trên CLADDER lấy từ Round 80 và chấm lại: chương trình hỏng tính là sai. Báo cáo cũ cho câu hỏng dùng lại đáp án suy luận từng bước nên cao hơn (77,5 ở Qwen3-8B trên 1.100 câu). Báo cáo mới nêu cả hai cách chấm, vì cách chấm mới bất lợi cho đường cơ sở.
7. Hàng `ans` của Qwen3-8B trên cặp song sinh dùng hạt giống 1, các hàng huấn luyện khác dùng hạt giống 0.

## 8. Trình tự hoàn thiện

1. Round 118: `cot`, `tool` và các phân tích thành phần trên cặp song sinh.
2. Round 119: lấp các ô còn trống, chỉ suy luận, không có giả thuyết mới.
3. Chạy `tools/master_table.py`, kiểm tra không còn ô trống, rồi viết lại báo cáo và slide một lần.
4. Mở rộng sang hai biến hiệu chỉnh, đánh giá bằng đúng quy trình này.

## 9. Thay đổi sau khi chốt

28/12/2026, trước khi đọc đầu ra nào của Round 118 đến 120, theo yêu cầu của người dùng về một mặt bằng chung cho cả ba phần. Thêm hàng `pot` (mô hình tự viết chương trình, đường cơ sở mạnh của giai đoạn 2; `pot_demo` ở bảng thành phần). Thêm phép thay công thức `own` và `swap` ở giai đoạn 1 và trên mô hình đã huấn luyện. Qwen3-14B và Qwen3-32B chạy trên tập chính của cặp song sinh thay vì chỉ dựa vào bộ bổ trợ. Cùng ngày, thêm `end_own` và `end_swap` (công thức đúng, kết quả ghi sẵn đúng hoặc sai).
