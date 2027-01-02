# Thay số giai đoạn 3 sau khi huấn luyện lại

Đã làm xong lúc 15:03 UTC ngày 02/01/2027: bốn bản nháp đã thay vào bản chính, các tệp `_moi` không còn. Phần dưới giữ lại để tra cứu.

Dùng khi `results/r126` và `results/r128` đã đủ. Lập ngày 02/01/2027, trước khi có đầu ra nào. Số dòng theo `docs/bao_cao_huong/bao_cao.tex` ở commit d7371b2.

## Thứ tự làm
1. Chép đầu ra vào `results/r126`, `results/r128`, không chép adapter. `python3 tools/stage3_runs.py new` phải in `complete` với 92 tệp, gồm cả đối chứng chỉ đáp án trên cặp mới.
2. Sinh cặp để khớp bộ chọn học được (lệnh ở đầu `tools/r117_learned.py`), rồi `bash tools/stage3_all.sh <cặp1>,<cặp2>`. Nhật ký nằm ở `results/stage3_new`.
3. Ghi verdict H-126a, b, c, năm cách đọc đã ghi trước, H-128a, b vào `REVIEW.md`.
4. `echo new > results/STAGE3` để mọi công cụ mặc định đọc lần huấn luyện đã sửa.
5. Xóa khỏi `docs/bao_cao_huong/so_lieu.csv` các dòng có nguồn là r117 (trừ giai đoạn 1 và 2), r119 `cl660`, r121, r123, cl660 `local`. Dòng của Round 124 giữ lại cho phụ lục.
6. `tools/check_report.py` chỉ hỏi một số có nguồn hay không. Số cũ vẫn lọt nếu một bảng mới tình cờ có cùng giá trị, nên công cụ này không đủ để tìm số cũ. Dùng thêm `python3 tools/stale_stage3.py`: nó in mọi dòng còn chứa một giá trị của lần huấn luyện chưa sửa, kể cả số nguyên, theo danh sách 208 giá trị chốt ngày 02/01 ở `results/stage3_old_values.json`. Hiện có 217 dòng trong bốn văn bản, phần nhiều trùng giá trị với giai đoạn 1 và 2. Phải đối chiếu từng dòng với nhật ký rồi mới coi là xong.

## Tên hai bộ cặp
Giai đoạn 3 được chấm trên hai bộ cặp, nên cùng một lần huấn luyện có hai điểm "cặp chính". Trong mọi văn bản, bảng và hình dùng hai tên:
- **bộ so sánh**: 275 mục của Round 117, mọi phương pháp của ba giai đoạn đều có điểm. Dùng cho bảng ma trận và mọi phép so giữa các giai đoạn.
- **bộ xác nhận**: 275 mục của Round 126, chỉ mở sau khi huấn luyện lại. Dùng cho Bảng `tab_sealed`, Hình `fig:kq` và kết luận của giai đoạn 3.

Hai tên được định nghĩa ở mục 3.1 và Bảng bộ dữ liệu (dòng 155 đến 170), kèm câu cho biết vì sao cần bộ thứ hai. Tiêu đề Bảng ma trận ghi "bộ so sánh".

Bộ chọn học được: trên bộ xác nhận chỉ dùng giá trị đã lưu trước ở `results/synth/r126_refs.json`, không dùng bản khớp lại.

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
| đoạn collider | Nêu nguyên nhân: chép đúng đồ thị và danh sách hậu duệ nhưng dòng cuối vẫn kết luận X gây ra Y; 30 trên 2100 câu huấn luyện thuộc loại này, 20 câu có X gây ra Y | `worklog.md` 08:18 UTC 02/01, `results/r128/alltrace_c128_*` |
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

## MATH-500 (verdict 02/01, REVIEW.md)
Thay 84,0 → 67,2, giảm 16,8 trên 256 câu bằng số cuối: Qwen3-8B 82,0 → 63,4, giảm 18,6 [14,6; 22,6] trên 500 câu, độ dài 779 → 543 token; Llama 48,0 → 22,2, giảm 25,8 [21,4; 30,4] trên 500 câu, số cuối; mở đầu bằng "Let X" 68% (Qwen3-8B) và 71% (Llama). Viết một lần cùng lúc với kết quả Round 129.
- `docs/bao_cao_huong/bao_cao.tex`: dòng 617
- `slides/slides_bao_cao.tex`: dòng 621
- `docs/giai_thich/giai_thich.tex`: dòng 714
- `docs/email_tien_do.md`: dòng 127

## Câu bắt buộc theo verdict Round 126 (02/01/2027)
1. Được viết rằng số đếm trên đồ thị không giải thích kết quả của `local`, dựa trên cặp khó (+13,3 [2,0; 24,7] và +17,0 [6,3; 27,7]). Câu liền sau phải nói ở cặp chính bộ chọn ngang `local` (+0,7 và +4,7, hai khoảng đều chứa 0).
2. Ở cặp chính, `local` hơn quy tắc đơn giản tốt nhất 12,7 [3,0; 22,3] với Llama-3.1-8B, và chưa hơn rõ với Qwen3-8B, 8,7 [-1,3; 19,3].
3. Hai bộ đếm chữ thừa khác nhau ở một lần chạy của Qwen3-8B, 2,5% theo bộ đếm đầu, 0 theo bộ đếm đã sửa. Ghi ở phụ lục.
4. Khoảng tin cậy trong báo cáo và slide lấy từ `results/sealed_r126.csv` (cùng cách lấy mẫu lại với mọi bảng khác), không lấy từ `analyze_r126.txt`. Hai công cụ dùng số ngẫu nhiên khác nhau nên đầu khoảng lệch nhau tối đa 1 điểm, giá trị giữa trùng nhau. Ví dụ hiệu ở Llama là 55,2 [47,0; 62,7] trong bảng, 55,2 [47,2; 63,0] trong REVIEW.md.

## Chạy thử trước khi có Round 128 (02/01/2027, 10:30 UTC)
`sealed_table.py`, `r123_rule.py`, `r118_steps.py`, `r117_search_lines.py`, `make_figs.py` chạy được trên đầu ra thật của Round 126; hình `fig_c_ketqua`, `fig_c_babuoc` và bảng `tab_sealed` đã biên dịch thử và xem bằng mắt. Sửa hai lỗi: thứ tự 75 câu đồng thuận, và một bài viết tên biến dạng "V8 = y = xerizu" (tính là đọc sai). `r126_artifact.py`, `r123_reference.py`, `cl660_types.py` còn chờ tệp của Round 128. Cặp để khớp bộ chọn đã có sẵn: `L1.jsonl` đến `L4.jsonl`, sinh lại bằng lệnh ở đầu `tools/r126_refs.py`. Bảng được nạp bằng `\dongbang\input{tab_sealed}`. Khi biên dịch thử không chuyển hướng nhật ký vào `<tên>.out`, vì hyperref dùng tên đó.

## Bản nháp đã viết sẵn (02/01/2027)
`docs/bao_cao_huong/bao_cao_moi.tex` là báo cáo với giai đoạn 3 viết lại theo lần huấn luyện đã sửa. Mọi số của bộ xác nhận, ba bước, phần tìm kiếm, hai cách chọn không cần tìm kiếm và MATH-500 đã là số cuối. Chỗ còn chờ nằm trong lệnh `\cho{...}`, in chữ đỏ; `grep -c 'cho{' bao_cao_moi.tex` cho biết còn bao nhiêu. Từ giờ chỉ sửa `bao_cao_moi.tex`, không sửa `bao_cao.tex`. Khi đủ tệp của Round 128:
1. Chạy `stage3_all.sh` (tự sinh `tab_ctloai.tex`, `tab_master.tex`, hình), điền các chỗ `\cho`, bỏ lệnh `\cho` khỏi phần đầu tệp.
2. `git mv -f bao_cao_moi.tex bao_cao.tex`, biên dịch, `check_report.py`, `style_report.py`, `stale_stage3.py`, xem ảnh từng trang.
3. Các số mới đã có nguồn ở cuối `so_lieu.csv`.

`slides/slides_moi.tex` là slide tương ứng, cũng dùng `\cho{...}`, nạp `figs/tab_ref`, `figs/tab_ctloai` và `figs/tab_master_*`. Từ giờ sửa thẳng hai tệp `_moi`, không sinh lại bằng script. Khi thay xong: `git mv -f slides/slides_moi.tex slides/slides_bao_cao.tex`.

`docs/giai_thich/giai_thich_moi.tex` và `docs/email_tien_do_moi.md` cũng đã soạn sẵn, cùng cách đánh dấu chỗ chờ. Kiểm tài liệu giảng giải bằng `TEX=giai_thich_moi.tex python3 docs/giai_thich/kiem_so.py`.

Diễn tập lúc 14:55 UTC 02/01 trong một bản sao, ba tệp còn thiếu thế tạm bằng lần huấn luyện thứ hai: `stage3_all.sh` chạy trọn trong dưới hai phút, bốn bản nháp thay vào bản chính biên dịch sạch. Khi thay thật phải đổi ngày trên báo cáo và slide, và xem lại câu "ở Qwen3-8B hai cách chưa khác nhau rõ" trên cả 660 câu.

Ba điều phải xem lại lúc thay số:
- `master_table.py` phải chạy với `--write` khi đổi `STAGE3`. Từ 02/01 công cụ dừng lại nếu manifest không khớp, vì trước đó nó in số cũ dưới tên của lần huấn luyện mới.
- Câu "cao nhất là 32,5 cặp chính" (báo cáo 7.1, slide "Chương trình vẫn là mức trần") so với mọi ô của bảng ma trận mới, và câu về mức ngẫu nhiên ở cặp khó khi có điểm của `direct3` Qwen3-8B.
- Nếu Round 127 vào báo cáo thì bộ xác nhận không còn là bộ "chỉ dùng để kiểm tra lại": nêu ở mục 3.1 và ghi chú của slide bộ dữ liệu rằng nó được dùng lần thứ hai cho Round 127, với hai tệp huấn luyện đã cố định từ 29/12.
