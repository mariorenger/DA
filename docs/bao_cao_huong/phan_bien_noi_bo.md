# Phản biện nội bộ bản báo cáo hai hướng, 28/12/2026

Đối tượng: `bao_cao_hai_huong.tex`, bản viết trước khi có chuẩn. Cách làm theo vai phản biện và vai kiểm tra phương pháp của bộ Academic Research Skills. Người soi cũng là người viết, nên đây không phải đánh giá độc lập.

| Mức | Vấn đề | Chỗ | Cách sửa |
|---|---|---|---|
| Nghiêm trọng | Chưa có phần cho thấy vấn đề tồn tại: báo cáo đi thẳng vào giải pháp | Mục 1.3 | Chương giai đoạn 1, chờ Rounds 118 và 120 |
| Lớn | Hai hướng dùng dữ liệu và thước đo khác nhau nên không so được, trừ CLadder | Mục 2, 3 | Ma trận chung, bốn bộ câu hỏi |
| Lớn | Không có đối chứng "mô hình yếu nói chung" | Mục 3 | Báo cáo tập đồng thuận cho mọi hàng, kể cả mô hình chưa huấn luyện |
| Lớn | Không trích Lanham et al. (2023) và Zečević et al. (2023), dễ bị hiểu là nhận ý tưởng đã có | Mục 5.1 | Đã thêm vào `tai_lieu.tex`, bắt buộc nêu ở mục 2.2 |
| Lớn | Ưu thế trước mẹo đơn giản ở Qwen3-8B chưa rõ: 8,5 [-2,5; 19,4] trên cặp chính | Mục 5.2 | Đã nêu ở giới hạn, phải nêu cả ở chương kết quả |
| Nhỏ | Khoảng tin cậy lệch 0,1 đến 1,0 điểm so với bảng tự động, do lấy mẫu lại khác nhau, ví dụ [31,0; 55,0] và [31,0; 54,0] | Mục 3.7, 4 | Chỉ lấy từ `tools/master_table.py` |
| Nhỏ | Ba bài đã đăng chính thức bị trích dưới dạng arXiv | Danh mục | Đã sửa trong `tai_lieu.tex` |

Kiểm tra trích dẫn: 16 mục, 15 mục khớp tên bài, tác giả, năm với arXiv, Crossref, PMLR hoặc JMLR. Pearl (2009) là sách, chưa đối chiếu trực tuyến. Số trang của ba bài UAI chưa đối chiếu. Không có trích dẫn bịa, không có mục thừa hay thiếu.
