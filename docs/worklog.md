# Nhật ký công việc giai đoạn 2 (mọi kết quả, kể cả kiểm tra CPU)

| Thời điểm (UTC) | Việc | Kết quả | File |
|---|---|---|---|
| 05/12 | Thu kết quả R59 (14B, N = 16) | H-C1 không đạt (+0.48 [−0.44, +1.47]); H-C5 đạt (AUROC 0.604) | `results/vote2/q25-14b/` |
| 05/12 | Ba agent khảo sát A, B, C | Đề xuất xếp hạng; phát hiện file test CLadder thiếu câu hỏi | `docs/survey/phase2/` |
| 05/12 | Kiểm tra lỗi CLadder (CPU) | 0% prompt test có dấu "?", 100% ở file full; id hai file không cùng item (cùng loại truy vấn 12%, cùng nhãn 49%) | REVIEW.md, mục Correction |
| 05/12 | Agent đánh giá EVAL_1 | P1 GO có cổng pilot; P2, P3 NO-GO; tiêu chí đạt mục tiêu | `docs/survey/phase2/EVAL_1.md` |
| 05/12 | Tập R61 và trần engine (CPU) | R 1319 item, 18 story; pool 5444 demo; trần: trả lời 84.0%, đúng 98.8%; demo top-1 cùng loại truy vấn 95.5% | `hgcd/cladder4.py` |
| 05/12 | Smoke test cladder4 (CPU, 0.5B) | Mọi arm chạy hết, không lỗi; chỉ kiểm tra code | scratchpad |
| 05/12 | Push R58 rft, dpo (m81extend); R61 pilot (mario123475) | đang chạy | `docs/gpu_budget.md` |
| 05/12 | Trần engine R61 trên R, cài thêm y0 (CPU) | Không có y0 trần chỉ 84.0%; có y0: trả lời 87.1%, đúng 98.9% |  |
| 05/12 | Mở rộng engine (engine4, demo_json4): collider_bias = hiệu ứng 0 khi không có đường có hướng; exp_away theo định nghĩa CLadder | Trần: trả lời 93.6%, đúng 98.9% khi trả lời; trần kể cả đoán ngẫu nhiên phần còn lại 95.8%. Còn thiếu nde/nie trên arrowhead (70) và ett trên confounding (14): reasoning vàng dùng công thức không hợp lệ (ví dụ arrowhead có phép tính sai số học), để nguyên | `hgcd/cladder4.py` |
| 05/12 | Code Stage 2 (hgcd/cltrain.py): QLoRA bộ dịch so với SFT đầu cuối, đồ thị giữ lại IV, frontdoor, diamondcut | Smoke CPU 0.5B hai arm chạy hết (train 2 bước, lưu adapter, đánh giá); chỉ kiểm tra code | `hgcd/cltrain.py` |
| 05/12 | Bản nháp slide luận văn (slides/slides_luanvan.tex) | 18 trang: khung hình thức, minh họa can thiệp, giai đoạn chẩn đoán, phát hiện đánh giá, lỗi dữ liệu CLadder, phương pháp engine, thiết kế R61; phần kết quả R61 để trống | `slides/slides_luanvan.pdf` |
| 05/12 | Bộ slide báo cáo mới (slides/slides_baocao.tex), thay bản nháp slides_luanvan | 33 trang, một mạch: vấn đề, phương pháp đo với ví dụ GSM8K thật, kết quả chẩn đoán, phương pháp engine với ví dụ CLadder thật đi từng bước, thiết kế đánh giá, trần engine; trang kết quả để trống chờ số liệu | `slides/slides_baocao.pdf` |
| 05/12 | Agent khảo sát D: case study dữ liệu thật | Chọn CausalReasoningBenchmark (174 câu từ 73 paper, DiD 67, RDD 44, CE 40, IV 22). Trần engine trên spec vàng (CPU): 90/174 trong CI vàng nhưng chỉ 34/174 sai số dưới 5%; luôn trả 0 đã đạt 50/174 trong CI, nên cần chỉ số chặt hơn. Chỉ làm sau khi R61 có kết quả; cổng CPU: trần engine từ 70% | `docs/survey/phase2/D_case_study.md`, `tools/case_study/` |
| 05/12 | Viết lại slide báo cáo lần 2 theo góp ý: tiêu đề học thuật, chương lý thuyết, quy trình 6 bước, hai thuật toán, bảng thiết lập và kết quả có CI bootstrap theo câu hỏi tính lại từ dữ liệu gốc | 35 trang | `slides/slides_baocao.pdf` |
| 05/12 | Câu hỏi của người dùng: CLadder có tổng quát không | Kết luận: CLadder là tổng hợp, nhị phân, khuôn mẫu; các paper khác báo nhiều benchmark theo ba trục (hình thức, khám phá cấu trúc, dữ liệu thật). Quyết định: thêm CausalReasoningBenchmark làm thí nghiệm thứ hai (sau pilot CLadder, cổng CPU trần engine từ 70%), Corr2Cause nếu còn quota; viết bộ ước lượng DiD, RDD, IV, CE trên CPU trong lúc chờ | `docs/survey/phase2/D_case_study.md` |
| 05/12 | Ghi toàn bộ các trục đánh giá vào bộ nhớ dự án | Năm trục, trạng thái, cổng CPU, thứ tự chạy; CLAUDE.md trỏ tới file | `docs/benchmark_axes.md` |
| 05/12 | Theo góp ý của cố vấn: sửa script phân tích R61 (không loại item khi một hệ không parse được đáp án; ghi unparsed tính sai), cập nhật lịch hằng giờ (báo người dùng gửi lại token nếu mất; kiểm tra số phiên trống), ghi cây quyết định pilot vào REVIEW.md | smoke với 2 item unparsed: giữ 40/40 item, 2 item tính sai | `tools/analyze_r61.py`, `hgcd/cladder4.py` |
| 05/12 | Kiểm tra CPU Corr2Cause (theo gợi ý cố vấn) | Ngôn ngữ khuôn mẫu (3 kiểu phát biểu, 6 mẫu giả thuyết), biểu thức chính quy cộng lớp tương đương Markov giải được mà không cần LLM; hạ ưu tiên, chỉ chạy trên tập paraphrase hoặc refactorization nếu regex parse dưới 80% | `docs/benchmark_axes.md` |
