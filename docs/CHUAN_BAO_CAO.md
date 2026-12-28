# Chuẩn nghiên cứu và báo cáo

Đây là file chuẩn duy nhất cho nội dung báo cáo và slide. Chốt ngày 28/12/2026. Trước khi viết hay sửa báo cáo, đọc file này; viết xong chạy `python3 tools/check_report.py <file.tex>` và chỉ gửi khi không còn lỗi. Cách đánh giá chi tiết: `docs/quy_trinh_danh_gia.md`. Muốn đổi mục nào thì sửa ở đây trước và ghi vào mục 7.

## 1. Câu hỏi và luận điểm

Câu hỏi: khi trả lời câu hỏi nhân quả, mô hình ngôn ngữ có suy luận từ đồ thị nhân quả hay chỉ đọc lại những gì có sẵn, và làm thế nào để nó suy luận được từ đồ thị.

Khung chung của ba giai đoạn là một chuỗi:

    đồ thị trong đề -> công thức viết ra -> kết quả tính -> đáp án

## 2. Ba giai đoạn

| | Giai đoạn 1: chẩn đoán | Giai đoạn 2: công cụ | Giai đoạn 3: mô hình tự suy luận |
|---|---|---|---|
| Việc cần làm | Cho thấy mô hình chưa huấn luyện không dùng đồ thị, đáp án chỉ đi theo phần đã viết | Giao bước chọn công thức cho chương trình | Dạy mô hình viết ra phép tìm kiếm trên đồ thị rồi tự chọn công thức |
| Ai chọn công thức | Mô hình, không kiểm tra | Chương trình | Mô hình, có viết từng bước |
| Phép thử | T1, T2, T3, T4 | T1, T5, T6 | T1, T2, T4, T6 |
| Đối chứng | Công thức đúng, kết quả đúng | Mô hình tự viết chương trình | Chỉ đáp án; nêu thẳng công thức với gấp ba dữ liệu |
| Vai trò | Nêu vấn đề | Đường cơ sở mạnh và ứng dụng | Đóng góp chính |
| Câu nối sang giai đoạn sau | Mắt xích hỏng nằm ở bước chọn công thức, nên thay hoặc dạy đúng bước đó | Chương trình làm được, nhưng suy luận nằm ngoài mô hình | Kết luận và hướng tiếp |

Kết luận của giai đoạn 1 cần hai bằng chứng, thiếu một thì không đủ. Chỉ thấy đáp án đi theo chuỗi thì có hai cách hiểu: mô hình tính trung thực theo điều đã viết, hoặc chỉ chép. Vì vậy phải có thêm T1, đáp án không đổi khi đồ thị đổi, và T3, đáp án đi theo kết quả ghi sẵn dù công thức và số liệu nói ngược lại.

## 3. Bộ phép thử chuẩn

Mọi phép thử T1 đến T5 dùng cùng 200 cặp câu song sinh (tập chính và tập khó, mỗi tập 100 cặp).

| Mã | Can thiệp | Độ đo | Đoán ngẫu nhiên | Luôn trả lời theo con số | Mã trong code |
|---|---|---|---|---|---|
| T1 đảo mũi tên | Đảo một mũi tên trong đề, giữ mọi con số | Tỷ lệ cặp đúng cả hai câu | 25 | 0 | `cot` và mọi hàng ma trận |
| T2 thay công thức | Bắt đầu bài làm bằng công thức của câu song sinh | Tỷ lệ câu mà đáp án đổi đúng theo công thức | 25 | 0 | `own`, `swap` |
| T3 ghi sẵn kết quả sai | Công thức đúng, kết quả ghi sẵn là của câu song sinh | Tỷ lệ câu mà đáp án đổi đúng theo kết quả ghi sẵn | 25 | 0 | `end_own`, `end_swap` |
| T4 tách ba bước | Không can thiệp, đọc bài làm | Tỷ lệ đúng của đọc đề, chọn công thức, tính toán | không có | không có | `tools/r118_steps.py` |
| T5 tự viết chương trình | Mô hình viết mã Python | Như T1 | 25 | 0 | `pot`, `pot_demo` |
| T6 câu chữ khác | CLADDER 660 câu, mười loại | Tỷ lệ câu đúng | 50 | không có | cột `cl660` |

Bằng chứng bổ trợ của giai đoạn 1: bộ E4a, bộ CaLM ở 8B, 14B, 32B, và kết quả cũ trên toán GSM8K rằng mô hình đi theo kết quả sai ghi ở cuối chuỗi (66,0% ở Qwen2.5-14B, 76,7% ở Qwen2.5-32B). Ứng dụng của giai đoạn 2: CauSciBench, CausalReasoningBenchmark.

## 4. Dàn ý bắt buộc

Trong file `.tex`, đầu mỗi mục đặt dòng chú thích `%% MUC <mã>`. Công cụ kiểm tra đọc bảng dưới đây để biết mục nào còn thiếu và có đúng thứ tự hay không. Cột cuối cho biết mục đó có bắt buộc trong slide hay không.

| Mã | Mục | Nội dung phải có | Slide |
|---|---|---|---|
| 0.1 | Tóm tắt | Vấn đề, ba giai đoạn, hai con số chính kèm khoảng tin cậy, giới hạn lớn nhất | không |
| 1.1 | Bài toán | Ví dụ sỏi thận, công thức hiệu chỉnh, vì sao phải biết chiều mũi tên | có |
| 1.2 | Câu hỏi nghiên cứu và chuỗi suy luận | Hình chuỗi đồ thị, công thức, kết quả, đáp án; bảng ba giai đoạn | có |
| 1.3 | Đóng góp | Ba đóng góp, phần nào có sẵn, phần nào mới | có |
| 2.1 | Cơ sở lý thuyết | Đồ thị nhân quả, can thiệp, tiêu chuẩn cửa sau | có |
| 2.2 | Công trình liên quan | Đánh giá suy luận nhân quả của LLM, can thiệp lên chuỗi suy luận, công cụ, huấn luyện | có |
| 3.1 | Cặp câu song sinh | Cách dựng, mệnh đề cùng phân phối, ví dụ chạy suốt | có |
| 3.2 | Bộ dữ liệu và mô hình | Bảng bộ dữ liệu, bảng mô hình | có |
| 3.3 | Phép thử và thống kê | Bảng T1 đến T6, mức đoán ngẫu nhiên, bootstrap, đăng ký trước | có |
| 4.1 | Giai đoạn 1: thiết kế can thiệp | T1, T2, T3 trên ví dụ chạy suốt | có |
| 4.2 | Giai đoạn 1: kết quả | Bảng T1, T2, T3 ở 8B, 14B, 32B kèm khoảng tin cậy | có |
| 4.3 | Giai đoạn 1: bước hỏng | Bảng T4, bằng chứng bổ trợ, câu nối sang giai đoạn 2 | có |
| 5.1 | Giai đoạn 2: phương pháp | Kiến trúc, thuật toán của chương trình, ví dụ chạy suốt | có |
| 5.2 | Giai đoạn 2: kết quả | So với T5 trên bốn cột | có |
| 5.3 | Giai đoạn 2: ứng dụng trên bảng số liệu | Kiểm phiếu, CauSciBench, giới hạn trên nghiên cứu thật, câu nối sang giai đoạn 3 | có |
| 6.1 | Giai đoạn 3: phương pháp | Thuật toán tìm kiếm, mệnh đề đúng đắn, bài làm mẫu | có |
| 6.2 | Giai đoạn 3: huấn luyện và đối chứng | Dữ liệu, hàm mất mát, hai đối chứng | có |
| 6.3 | Giai đoạn 3: kết quả | T1 với hai đối chứng, T4 | có |
| 7.1 | Tổng hợp ba giai đoạn | Một bảng ma trận duy nhất, sinh tự động | có |
| 7.2 | Giới hạn | Dữ liệu tổng hợp, một lần huấn luyện trên tập niêm phong, mẹo đơn giản, điểm không đồng nhất | có |
| 7.3 | Hướng tiếp theo | Hiệu chỉnh hai biến, dữ liệu thật | có |
| 8.1 | Tài liệu tham khảo | APA 7 | không |
| 9.1 | Phụ lục | Chứng minh, công thức, cấu hình, kết quả âm | không |

## 5. Quy tắc viết

Quy tắc có dấu (máy) do `tools/check_report.py` kiểm tra, quy tắc còn lại tự soát.

1. (máy) Đủ mục và đúng thứ tự của bảng ở mục 4.
2. (máy) Tiêu đề và chú thích bảng, hình là câu khẳng định, không phải câu hỏi.
3. (máy) Không có gạch ngang dài trong văn xuôi, trừ tài liệu tham khảo.
4. (máy) Bảng ma trận lấy bằng `\input` từ `tab_master.tex`, không gõ tay.
5. (máy) Số liệu có phần thập phân phải có trong `results/master.csv` hoặc `docs/bao_cao_huong/so_lieu.csv` kèm nguồn.
6. (máy) Bảng không chứa mô hình dưới 7B.
7. (máy) Không dùng các cụm: LLM không nhân quả, LLM không có khả năng nhân quả, đột phá, vượt trội, chứng minh được rằng mô hình.
8. (máy) Mỗi bảng, hình có chú thích.
9. Tên phương pháp giống nhau ở mọi chương, theo `docs/quy_trinh_danh_gia.md` mục 4.
10. Mỗi chương 4 đến 6 mở đầu bằng vấn đề còn lại của chương trước, dùng cùng ví dụ, kết thúc bằng câu nối.
11. Kết quả âm và ngưỡng không đạt phải nêu, không gộp để che.
12. Thuật ngữ được giải thích bằng lời thường ở lần đầu, công thức đi sau ví dụ.

## 6. Cách phát biểu được phép

| Được viết khi số liệu đạt | Không được viết |
|---|---|
| Trên bộ câu hỏi này, đáp án của mô hình chưa huấn luyện không đổi theo chiều mũi tên | Mô hình ngôn ngữ không thể suy luận nhân quả |
| Đáp án đi theo công thức hoặc kết quả đã viết sẵn | Mô hình không có khả năng phát hiện lỗi |
| Việc viết ra phép tìm kiếm giúp mô hình chọn đúng công thức trên đồ thị lớn hơn lúc huấn luyện | Mô hình suy luận giỏi hơn chương trình |
| Kết quả đúng trên dữ liệu tổng hợp | Phương pháp tổng quát cho mọi miền |

Nếu một ngưỡng đã đăng ký ở `REVIEW.md` không đạt thì câu tương ứng ở cột trái phải bỏ hoặc thu hẹp, dàn ý giữ nguyên.

## 7. Thay đổi sau khi chốt

Chưa có.
