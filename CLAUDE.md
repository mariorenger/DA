# Chỉ dẫn cho mọi phiên làm việc trên repo này

Đọc file này trước tiên, sau đó đọc `docs/goals_phase2.md`, `docs/research_constraints.md` và phần cuối của `REVIEW.md` (round mới nhất và mục "Phase 2"). Hướng đột phá đang theo, mức sẵn sàng A* và điều kiện đóng nằm ở `docs/HUONG_DOT_PHA.md`; cập nhật file đó sau mỗi round.

## 1. Người dùng và ngôn ngữ
Luận văn thạc sĩ của Nguyễn Nam Hán, GVHD PGS.TS. Nguyễn Thị Kim Anh. Trả lời bằng tiếng Việt, giữ thuật ngữ tiếng Anh. Làm việc trên nhánh `claude/funny-cori-rt5wrv`; không tạo PR nếu không được yêu cầu.

## 2. Mục tiêu giai đoạn 2 (người dùng đặt ngày 05/12/2026)
1. Chỉ dùng mô hình lớn hơn 7B (8B, 14B, 32B). Không chạy hay kết luận gì mới với mô hình 0.5B đến 7B.
2. Đề tài là causal LLM: mô hình trả lời câu hỏi nhân quả, hoặc dùng tri thức nhân quả (đồ thị, bảng, engine) để trả lời tốt hơn.
3. Cần một ứng dụng thực tế có mức cải thiện đo được so với baseline mạnh cùng chi phí. Hai dạng ưu tiên: cải thiện mô hình bằng tri thức phụ, hoặc suy luận nhân quả trên dữ liệu bảng (causal tabular).
4. Đây là giai đoạn sau của nghiên cứu: người dùng cần kết quả. Ưu tiên chạy những thí nghiệm mang lại cải thiện mô hình. Không chạy thí nghiệm thừa chỉ để chứng minh một hiện tượng đã có.

## 3. Quy trình bắt buộc
1. Khảo sát paper A* bằng ba agent song song (kết quả ở `docs/survey/phase2/`), rồi đề xuất phương án cải tiến có số liệu nền.
2. Một agent đánh giá tính phù hợp của đề xuất với mục 2 trước khi chạy Kaggle.
3. Đăng ký giả thuyết và ngưỡng trong `REVIEW.md` trước khi chạy GPU; ghi verdict sau khi chạy.
4. Nghiên cứu liên tục, tự chủ, không hỏi lại người dùng, cho tới khi một agent đánh giá kết luận mục tiêu đã đạt. Hết quota hoặc hết token thì dừng, ghi trạng thái, và chạy tiếp khi người dùng đưa token mới.
5. Khi đạt mục tiêu, viết lại bộ slide luận văn (mục 4).

## 3b. Nhịp làm việc (người dùng yêu cầu 05/12/2026)
- Làm gối nhau, không ngồi chờ kernel: trong lúc GPU chạy, làm việc CPU có ích (kiểm tra code, mở rộng engine, phân tích, chuẩn bị notebook kế tiếp, viết slide).
- Ghi mọi kết quả, kể cả kiểm tra CPU và kết quả âm, vào `docs/worklog.md` (ngày giờ, việc, số liệu, file).
- Khảo sát: bình thường tối đa 3 agent song song; khi giới hạn sử dụng Claude sắp hết thì giảm còn 1 đến 2 agent.
- Chọn mô hình cho agent (người dùng yêu cầu 09/12/2026): agent khảo sát tài liệu dùng haiku (tham số `model: "haiku"` của công cụ Agent) vì chỉ đọc và tóm tắt, không cần suy luận sâu. Khi đề xuất phương pháp, thiết kế thí nghiệm hay đánh giá mục tiêu thì dùng sonnet hoặc opus. Trích dẫn từ agent haiku phải kiểm lại nguồn trước khi đưa vào REVIEW.md hoặc slide.

## 3c. Chọn hướng (người dùng yêu cầu 05/12/2026)
- Được phép và nên rẽ sang hướng khác tốt hơn khi hướng hiện tại không phù hợp mục tiêu; không đào sâu mãi một kết quả không khả thi.
- Không theo đuổi các cải thiện quá dễ, quá đơn giản và không mang tính khoa học (ví dụ chỉ viết prompt tốt hơn). Một phương pháp phải có nội dung nghiên cứu: cơ chế, thành phần kiểm chứng được bằng ablation, đối chứng cùng chi phí.
- Mỗi khi một pilot hoặc verdict cho thấy hướng khó đạt, ghi lý do vào `docs/worklog.md` và chuyển hướng ngay, không chờ người dùng.

## 3d. Tính tổng quát (người dùng hỏi 05/12/2026)
- CLadder là dữ liệu tổng hợp, nhị phân, khuôn mẫu; không được tuyên bố phương pháp đúng cho mọi miền chỉ dựa trên nó.
- Danh sách đầy đủ các trục dữ liệu cần chạy (hình thức, khám phá cấu trúc, dữ liệu thật, hỏi đáp nhiều bước dự phòng), trạng thái và thứ tự: `docs/benchmark_axes.md`. Phải chạy đủ các trục có pilot, vì kết quả tốt có thể nằm ở một lĩnh vực chưa đoán trước.
- Cần ít nhất một bộ thứ hai trên dữ liệu thật (CausalReasoningBenchmark, xem `docs/survey/phase2/D_case_study.md`), sau đó có thể thêm Corr2Cause cho trục khám phá cấu trúc. Phần tổng quát là kiến trúc (dịch sang biểu diễn hình thức, engine định danh); phần đổi theo miền là lược đồ biểu diễn và bộ ước lượng.

## 3e. Phương pháp nghiên cứu và trạng thái mục tiêu (người dùng yêu cầu 09/12/2026)
- Mục tiêu giai đoạn 2 trên CLadder đã được agent đánh giá kết luận là đạt (Qwen3-8B và 14B, số liệu ở REVIEW.md Round 61, 62, 64, 65). Người dùng muốn nâng độ phức tạp và tính khoa học, nên hướng hiện tại là kiểm chứng đặc tả định danh bằng công cụ dữ liệu trên dữ liệu bảng thật (CausalReasoningBenchmark, tập con DiD, IV, hiệu chỉnh), rồi một bộ thật thứ hai (CauSciBench phần tổng hợp cộng QRData-CI). Quyết định, cổng CPU và phương án rẽ nhánh nằm ở REVIEW.md mục "Direction decision after survey E".
- Chạy một lần, lưu, dùng lại: khi một thí nghiệm sinh nhiều ứng viên (đặc tả, bản dịch, chuỗi), sinh K ứng viên một lần trên GPU, lưu nguyên văn kèm prompt và mô hình (nén `.gz`, dưới vài chục MB, commit), rồi mọi biến thể bộ kiểm, ablation, placebo, bộ chọn chạy trên CPU với ứng viên đã lưu. Chỉ vòng sửa có phản hồi mới cần sinh lại. Trước khi xin quota, kiểm tra `docs/gpu_budget.md` mục "đầu ra đã lưu" xem đã có ứng viên dùng lại được chưa. Gộp nhiều arm vào một kernel để tránh khởi động vLLM nhiều lần.
- Cổng CPU trước GPU: mọi hướng mới phải qua cổng đo trần hoặc đo phân biệt bằng CPU và đăng ký ngưỡng trước; cổng hỏng thì rẽ nhánh ngay (mục 3c).
- Báo cáo trung thực: mỗi kết quả kèm sàn của chỉ số, công suất thống kê, và tách theo chiến lược hoặc nhóm tương quan; không gộp để che sự biến thiên.
- Khung thống nhất (đề xuất, kiểm chứng, chọn, sửa, chưng cất), nguồn của từng thành phần và phạm vi tính mới được phép tuyên bố: `docs/novelty_and_sources.md`. Các thành phần đều có tiền lệ, không phải tất cả đều là bài A*; không tuyên bố tính mới về thuật toán.
- Số bộ dữ liệu: CLadder là tổng hợp, CRB là thật; chỉ tuyên bố tổng quát khi có bộ thật thứ hai. Phụ thuộc vào chú thích: hệ cần khoảng hai lời giải mẫu có chú thích cấu trúc cho mỗi miền mới (Round 65).

## 4. Yêu cầu bộ slide cuối
- Chuẩn bắt buộc cho mọi báo cáo và slide (ba giai đoạn, bộ phép thử, dàn ý, quy tắc viết): `docs/CHUAN_BAO_CAO.md`. Đọc trước khi viết, chạy `python3 tools/check_report.py <file.tex>` trước khi gửi.
- Trình bày từ đầu tới cuối toàn bộ nghiên cứu, chuẩn báo cáo paper nhưng đủ cho luận văn thạc sĩ.
- Khoa học và chi tiết kỹ thuật: công thức, định nghĩa can thiệp, hình minh họa can thiệp trên chuỗi, bảng số liệu có khoảng tin cậy.
- Thuyết phục, có số liệu từ `REVIEW.md`.
- Văn phong nghiên cứu chuẩn. Không dùng kiểu viết máy sinh: không chú thích trong ngoặc đơn, không gạch ngang chèn ý, không danh sách gạch đầu dòng vụn.

## 5. Kaggle
- Bốn tài khoản, mỗi tài khoản 2 phiên GPU và quota 30 giờ GPU mỗi tuần. Ưu tiên m81extend và mario123475; chỉ dùng nguyenpn và ngpnguyen sau khi hai tài khoản đầu hết quota.
- Token chỉ do người dùng đưa trong hội thoại, chỉ truyền qua biến môi trường `KAGGLE_API_TOKEN` trên dòng lệnh. Không ghi token vào file, commit, prompt của agent hay lịch hẹn.
- Ngân sách GPU: theo `docs/gpu_budget.md`. Ước lượng giờ kernel và ghi sổ trước mỗi lần push; chia quota tuần theo ngày, giữ 20% dự phòng; pilot tối đa 2 giờ trước mỗi lần chạy lớn; không để quota tuần trống cuối tuần.
- Khảo sát: phiên chính tự tìm tài liệu có mục tiêu; chỉ sinh agent khảo sát mới khi mở hướng mới, để không tốn token hội thoại.
- Notebook được sinh bởi `tools/build_notebook.py`; kernel nhận kết quả của kernel khác qua `kernel_sources` trong `kernel-metadata.json`.

## 6. Commit
Commit và push kết quả sau mỗi bước có ý nghĩa. Không commit file lớn hơn vài chục MB; nén `tokens.jsonl` thành `.gz`.
