# Kế hoạch hoàn thiện luận văn thành một mạch thống nhất

Viết ngày 28/12/2026 sau khi đọc lại toàn bộ slide Hướng 1 (`slides/slides_huong1_chandoan.tex`), slide Hướng 2 cũ (`slides/slides_huong2_caithien.tex`), báo cáo hai hướng (`docs/bao_cao_huong/bao_cao_hai_huong.tex`) và quy trình `docs/quy_trinh_danh_gia.md`.

## 1. Vì sao ba phần hiện chưa liền mạch

| Phần | Hỏi điều gì | Dữ liệu | Mô hình | Độ đo |
|---|---|---|---|---|
| 1. Chuỗi suy luận có phải nguyên nhân của đáp án | Đáp án có đi theo giá trị bị sửa trong chuỗi | GSM8K, CLUTRR, tác vụ tổng hợp: đều không phải câu hỏi nhân quả | 1.5B đến 4B là chủ yếu, một phần ở Qwen2.5-7B và 14B | propagate, repair |
| 2. Mô hình đọc, công cụ tính | Hệ có trả lời đúng hơn | CauSciBench, CLADDER, CRB | Qwen3-8B, 14B, Llama, Granite, Nemo | tỷ lệ câu đúng |
| 3. Mô hình tự suy luận | Mô hình có học được cách chọn công thức | cặp song sinh, CLADDER | Qwen3-8B, Llama-3.1-8B | tỷ lệ cặp đúng |

Ba phần khác nhau ở cả ba cột. Kết luận của phần 1 cũng không dẫn tới phần 2: slide cũ dừng ở vấn đề phát hiện bước sai trên toán, còn phần 2 chuyển sang phiếu đặc tả.

## 2. Mạch chung

Cả luận văn xét một chuỗi nhân quả ba mắt xích trong chính mô hình ngôn ngữ:

    đồ thị trong đề  ->  công thức mô hình viết ra  ->  đáp án

| Mắt xích | Can thiệp | Đo gì | Mã thí nghiệm |
|---|---|---|---|
| Công thức -> đáp án | Thay công thức mô hình sắp dùng bằng công thức của câu song sinh | Cùng đồ thị, hai công thức: tỷ lệ câu mà đáp án đổi đúng theo công thức (đoán ngẫu nhiên 25%, luôn trả lời một kiểu 0%) | `own`, `swap` |
| Đồ thị -> công thức | Đảo một mũi tên trong đề, giữ nguyên mọi con số | Công thức viết ra có đổi theo hay không, đọc bằng bộ phân tích `tools/r118_steps.py` | `icl_direct`, `direct3`, `local` |
| Đồ thị -> đáp án, cả hai mắt xích | Như trên | Tỷ lệ cặp đúng | `cot` và mọi hàng của ma trận |

Phần 1 đo các mắt xích này trên mô hình chưa huấn luyện. Luận điểm dự kiến, chưa phải kết quả: mắt xích sau còn nguyên, mắt xích đầu bị đứt. Đây là ý tưởng can thiệp của phần 1 cũ, chuyển nguyên phương pháp sang đúng câu hỏi nhân quả và mô hình từ 8B.

Từ đó phần 2 và phần 3 là hai cách nối lại mắt xích bị đứt. Phần 2 để chương trình chọn công thức. Phần 3 huấn luyện mô hình viết ra phép tìm kiếm trên đồ thị, và vì đáp án đi theo chuỗi nên viết đúng chuỗi sẽ kéo theo đáp án đúng. Đo lại đúng hai mắt xích trên mô hình đã huấn luyện để khép vòng.

## 3. Mặt bằng chung

Hai mô hình chính Qwen3-8B và Llama-3.1-8B; Qwen3-14B và Qwen3-32B kiểm tra cỡ mô hình ở phần 1. Bốn cột dữ liệu: tập chính, tập khó, câu đồng thuận, CLADDER 660. Độ đo chính: tỷ lệ cặp đúng. Số liệu chỉ lấy từ `tools/master_table.py`.

| Hàng | Phần | Trạng thái |
|---|---|---|
| Suy luận từng bước (`cot`) | 1 | Round 118 đang chạy; 14B và 32B ở Round 120 |
| Thay công thức (`own`, `swap`) | 1 | Round 120 |
| Tự viết chương trình (`pot`, `pot_demo`) | 2, đường cơ sở | Round 120; CLADDER đã có từ Round 80 |
| Đọc đề kèm chương trình (`tool`) | 2 | Round 118 đang chạy; CLADDER đã có |
| Chỉ đáp án (`ans`) | 3, đối chứng | Round 119 |
| Nêu thẳng công thức (`direct3`) | 3, đối chứng | Đã có; CLADDER ở Round 119 |
| Viết tìm kiếm (`local`) | 3, đề xuất | Đã có đủ bốn cột |
| Thay công thức trên mô hình đã huấn luyện | 3, khép vòng | Round 121, chỉ suy luận |

## 4. Số phận các kết quả cũ

1. Phần 1 cũ trên GSM8K: một đoạn trong phần công trình liên quan của chính luận văn, nêu hai số ở Qwen2.5-7B và 14B (propagate 78,6 và 68,8). Số liệu dưới 7B chỉ được nhắc bằng một câu, không có bảng.
2. Slide Hướng 2 cũ (câu nhắc, bộ phát hiện, bỏ phiếu): không vào mạch chính, một bảng kết quả âm trong phụ lục.
3. E4a và CaLM: bằng chứng bổ trợ của phần 1, bộ dữ liệu độc lập, có 14B và 32B.
4. CauSciBench và CRB: mục ứng dụng của phần 2, có độ đo riêng. Round 119_c thêm Llama để cùng hai mô hình.

## 5. Trình tự

1. Round 118, 119, 120 chạy song song trên bốn tài khoản, tất cả chỉ suy luận.
2. Round 121 thay công thức trên mô hình đã huấn luyện, thêm vào nếu kịp, không chặn việc viết báo cáo.
3. Chạy `tools/master_table.py`, không còn ô trống, ghi verdict.
4. Viết lại báo cáo và slide một lần theo mục 6.
5. Tiếp hướng mô hình tự suy luận: bài cần hiệu chỉnh hai biến cùng lúc, bộ sinh `hgcd/twopair.py` đã có, đánh giá theo cùng quy trình.

## 6. Khung báo cáo

1. Bài toán: ví dụ sỏi thận, công thức hiệu chỉnh, chuỗi ba mắt xích.
2. Cơ sở và công trình liên quan.
3. Thiết kế nghiên cứu: cặp song sinh, Mệnh đề 1, bộ dữ liệu, mô hình, độ đo, cách thống kê. Viết một lần, dùng cho cả ba chương sau.
4. Phần 1, chẩn đoán: hai can thiệp, kết quả ở 8B, 14B, 32B, bước hỏng, bộ bổ trợ.
5. Phần 2, để chương trình chọn công thức: kiến trúc, so với tự viết chương trình, ứng dụng trên bảng số liệu.
6. Phần 3, dạy mô hình tự chọn công thức: thuật toán tìm kiếm, huấn luyện, đối chứng, đo lại hai mắt xích.
7. Tổng hợp: một bảng ma trận duy nhất, bàn luận, giới hạn, hướng tiếp.

Mỗi chương 4 đến 6 mở đầu bằng câu hỏi còn lại của chương trước, dùng cùng ví dụ `twin117001_75`, và kết thúc bằng một dòng của bảng ma trận.
