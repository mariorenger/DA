# Thay số giai đoạn 3 sau khi huấn luyện lại

Dùng khi `results/r126` và `results/r128` đã đủ. Lập ngày 02/01/2027, trước khi có đầu ra nào. Số dòng theo `docs/bao_cao_huong/bao_cao.tex` ở commit d7371b2.

## Thứ tự làm
1. Chép đầu ra vào `results/r126`, `results/r128`, không chép adapter. `python3 tools/stage3_runs.py new` phải báo đủ 86 tệp (24 tệp T2 của các lần huấn luyện khác lần 1 không có và không cần).
2. Sinh cặp để khớp bộ chọn học được (lệnh ở đầu `tools/r117_learned.py`), rồi `bash tools/stage3_all.sh <cặp1>,<cặp2>`. Nhật ký nằm ở `results/stage3_new`.
3. Ghi verdict H-126a, b, c, năm cách đọc đã ghi trước, H-128a, b vào `REVIEW.md`.
4. `echo new > results/STAGE3` để mọi công cụ mặc định đọc lần huấn luyện đã sửa.
5. Xóa khỏi `docs/bao_cao_huong/so_lieu.csv` các dòng có nguồn là r117 (trừ giai đoạn 1 và 2), r119 `cl660`, r121, r123, cl660 `local`. Dòng của Round 124 giữ lại cho phụ lục. Chạy `tools/check_report.py`, mỗi số còn cũ sẽ bị báo là chưa có nguồn. Lần thử với số giả báo 78 số ở báo cáo và 76 số ở slide.
6. Số nguyên không được công cụ kiểm, nên phải rà tay theo bảng dưới.

## Chỗ phải sửa trong báo cáo
| Dòng | Nội dung | Lấy từ |
|---|---|---|
| 65 | Tóm tắt: trung bình 75 cặp, hơn ít nhất 27 điểm, câu "chưa phải con số cuối" | `sealed_table.txt`, `analyze_r126.txt` |
| 75 | Đối chứng đúng 97,3% câu đồng thuận nhưng 24 trên 100 cặp | `master_table.txt` hoặc `sealed_table.txt` |
| 95 | Từ 55 đến 87 cặp, đối chứng nhiều nhất 28 | `sealed_table.txt` |
| 252 đến 253 | Hai dòng mô hình đã huấn luyện trong bảng trùng hiệu thô | `tools/raw_comparison.py <tệp main mới>` |
| 283 | Đọc và tính đúng ít nhất 97,9%, sai từ 72 đến 90 cặp | `r118_steps.txt` |
| 477 đến 484 | Đoạn kết quả chính, Hình `fig:kq` và ghi chú | `sealed_table.txt`, hình tự sinh lại, thêm Bảng `tab_sealed` |
| 486, 488 đến 512 | Ba bước, Bảng `tab:bailam` (lấy một bài mới từ lần huấn luyện đã sửa) | `r118_steps.txt` |
| 514, 516 | T2, 96,0% và 98,7%, 73 trong 400 câu bỏ qua phần tìm kiếm | `analyze_r128.txt`, `r117_search_lines.txt` |
| 518 đến 542 | Bảng `tab:loaitru`, luật một bước, bộ chọn, đoạn lỗi cắt ký tự | `analyze_r126.txt`, `r123_rule.txt`, `r123_reference.txt` |
| 544 đến 562 | Hai cách ghi, Bảng `tab:cachghi` | giữ số Round 124, chuyển sang phụ lục, ghi rõ cả hai nhánh dùng dữ liệu chưa sửa |
| 564 đến 586 | CLADDER, Bảng `tab:ctloai`, 4 và 3 trên 15 câu collider | `analyze_r128.txt`, `cl660_types.txt`; H-128a hỏng ở mô hình nào thì bỏ câu đó |
| 599 | Bảng ma trận | tự sinh lại |
| 605 | Chương trình chạy trên phần đọc của mô hình, 95 đến 98 cặp, 11 đến 43 điểm | `r123_reference.txt` |
| 619 | MATH-500 | `tools/score_math500.py` với cả 500 câu và hai mô hình |
| 621, 623 | Dao động 55 đến 87, lỗi cắt ký tự, số lần huấn luyện của từng phép thử | tất cả các tệp trên |
| 627 | Hướng tiếp theo: câu đầu đã làm xong thì bỏ | |
| 760 | Thời gian huấn luyện | nhật ký Round 126 |
| 765 | Quy tắc viết tiếp: 193 trên 200, 67,0 và 43,0 điểm | cột `continued`, `pred_first` |

Slide: các dòng 108, 293, 468, 469, 507, 508, 524 đến 530, 540 đến 546, 560 đến 565. Tài liệu giảng giải: các mục 6.8, 6.9, 9 và dòng 217, 632 đến 636, 686, 698, 720. Email: phần kết quả giai đoạn 3.

## Nguyên tắc
Kết luận của giai đoạn 3 dựa trên các cặp niêm phong mới. Các cặp của Round 117 và CLADDER chỉ dùng để so ba giai đoạn. Không đặt số trước khi sửa cạnh số sau khi sửa trong cùng một bảng. Mỗi kết quả là trung bình theo lần huấn luyện, kèm từng lần.
