# Kết quả

Chỉ số chính là tỉ lệ câu có đặc tả đúng toàn bộ theo bộ chấm gốc. Khoảng tin cậy 95% lấy bằng bootstrap theo cụm bài báo, mọi câu IHDP là một cụm.

## 1. Pilot của nhánh antigravity, 47 câu phát triển (số của họ, đã đối chiếu)
| | PoT một lượt | Bầu ba mẫu | Tự phản biện | BayesFalsify |
|---|---|---|---|---|
| Qwen3-8B | 27,7 | 29,8 | 29,8 | 21,3 |
| Llama-3.1-8B | 19,1 | 12,8 | 14,9 | 8,5 |

## 2. Mức sàn và mức trần, 47 câu phát triển
| Phép đo | Giá trị |
|---|---|
| Ước lượng rơi vào khoảng tin cậy vàng khi luôn đoán 0 | 34,0 |
| Như trên, chênh lệch trung bình thô trên biến do mô hình chọn | 48,9 đến 55,3 |
| Như trên, DML trên đặc tả của mô hình | 25,5 đến 42,6 |
| Như trên, đặc tả vàng cộng bộ ước lượng cố định | 70,2 |
| Có ít nhất một ứng viên đúng, Qwen và Llama | 51,1 và 40,4 |

Chỉ số ước lượng có sàn cao nên không được dùng làm kết quả chính.

## 3. Round 107, chọn trên ứng viên đã lưu, 47 câu phát triển
| Cách chọn | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Ngẫu nhiên | 25,6 | 12,8 |
| Bầu đa số | 29,8 | 19,1 |
| Đồng thuận theo trường | 29,8 | 17,0 |
| Giả dược, xáo kết quả kiểm định | 31,0 | 19,6 |
| **Bộ chọn** | **42,6** | **27,7** |
| Trần | 51,1 | 40,4 |

Bộ chọn trừ bầu đa số: +12,8 [+4,3; +23,3] và +8,5 [+2,0; +17,1]. Có 10 lượt đổi, tất cả từ sai sang đúng, 8 bài báo. Mức tăng chỉ ở DiD và RDD. Nhóm hiệu chỉnh biến và biến công cụ không đổi.

Tách nguồn mức tăng, khám phá sau verdict: chỉ kiểm định thống kê +6,4 và +4,3; chỉ kiểm tên cột và trường bắt buộc +6,4 và +2,1.

## 4. Round 108, 124 câu niêm phong, một lần chấm
Diễn tập trên 47 câu phát triển trước khi mở: đọc được 99,8% và 96,8% số mẫu; bộ chọn trừ bầu đa số +4,3 [-16,3; +24,6] và +8,5 [0,0; +18,2]. Không có thay đổi nào sau bước này.

| Cách chọn, 124 câu niêm phong | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Bầu đa số | 29,0 | 13,7 |
| Đồng thuận theo trường | 28,2 | 13,7 |
| Chỉ kiểm tên cột và trường bắt buộc | 30,6 | 12,1 |
| Chỉ kiểm định thống kê | 39,5 | 18,5 |
| Giả dược | 30,5 | 14,3 |
| Một lượt greedy | 30,6 | 12,9 |
| Một lượt thinking, 1.455 token | 29,8 | |
| **Bộ chọn** | **41,1** | **16,9** |
| Trần | 47,6 | 24,2 |

| Bộ chọn trừ | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Bầu đa số | +12,1 [+0,9; +25,4] | +3,2 [-2,4; +9,8] |
| Bầu đa số, bỏ IHDP | +2,9 [0,0; +6,7] | +3,9 [-2,9; +11,4] |
| Chỉ kiểm tên cột và trường | +10,5 [0,0; +23,9] | +4,8 [+0,7; +11,2] |
| Giả dược | +10,6 [0,0; +23,5] | +2,6 [-1,6; +7,8] |
| Greedy | +10,5 [+0,9; +19,3] | +4,0 [-3,5; +12,7] |
| Thinking | +11,3 [0,0; +20,5] | |

| Số câu đúng theo chiến lược, bầu đa số và bộ chọn | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Hiệu chỉnh biến, 28 câu, gồm 21 câu IHDP | 6 và 18 | 3 và 4 |
| DiD, 48 câu | 21 và 22 | 4 và 10 |
| Biến công cụ, 15 câu | 1 và 2 | 0 và 0 |
| RDD, 32 câu | 7 và 8 | 9 và 6 |
| RCT, 1 câu | 1 và 1 | 1 và 1 |

**Verdict: H-108a không đạt, H-108b đạt về hình thức, H-108c không đạt. Mức 0.**

Nguồn của mức tăng. Ở Qwen3-8B, 12 trong 15 câu thắng thuộc bộ IHDP với cùng một kiểu sửa: bầu đa số gọi nghiên cứu là thử nghiệm ngẫu nhiên, phép kiểm cân bằng bác bỏ, bộ chọn chuyển sang hiệu chỉnh biến. Đó là một quyết định đúng được đếm 12 lần. Ngoài IHDP chỉ có 3 câu thắng trên 103 câu. Ở Llama, 4 trong 7 câu thắng đến từ phép kiểm biến xử lý của DiD bị hiệu ứng cố định hấp thụ; 3 câu thua đều là RDD.

Trần chỉ 47,6 và 24,2, nên phần lớn lỗi là đặc tả đúng chưa từng được viết ra. Khoảng tin cậy của Llama chạm +9,8, nên phép thử không loại trừ một mức tăng nhỏ; nó chỉ không xác nhận mức đã đăng ký.

File số liệu: `results/reader/r107.json`, `results/reader/r108_qwen3_8b.json`, `results/reader/r108_llama31_8b.json`; ứng viên thô: `results/crb_candidates/`; mã đối chiếu nhánh antigravity: `tools/case_study/review_antigravity/`, cần biến môi trường `REVIEW_WORK` trỏ tới thư mục chứa `crb_raw`, `ecav` và `ecavwt`.
