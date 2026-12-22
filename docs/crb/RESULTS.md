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
Chưa có kết quả.

File số liệu: `results/reader/r107.json`; ứng viên thô: `results/crb_candidates/`; mã đối chiếu nhánh antigravity: `tools/case_study/review_antigravity/`, cần biến môi trường `REVIEW_WORK` trỏ tới thư mục chứa `crb_raw`, `ecav` và `ecavwt`.
