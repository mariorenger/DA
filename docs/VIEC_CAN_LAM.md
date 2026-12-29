# Việc cần làm, theo thứ tự

Người dùng giao ngày 28/12/2026: chạy liên tục, không hỏi lại; viết xong báo cáo theo `docs/CHUAN_BAO_CAO.md` (mục 5b, 5c, 5d đã ghi cách viết và cách vẽ lấy từ các bộ skill), sau đó tiếp tục hướng mô hình tự suy luận. Cập nhật file này khi xong mỗi việc.

## A. Hoàn thiện báo cáo và slide
Điều kiện để chốt là đủ số liệu của hai mô hình 8B: R118_a, R120_a, R119_c, R119_d, R121 (hai lượt). Không chờ R120_b và R120_c; hai mô hình 14B và 32B thêm vào sau như phần kiểm tra theo cỡ mô hình.
0. [x] 28/12 10:30 UTC: R118_a chạy chậm và có thể chạm 12 giờ, nên `cot`, `read`, `icl_direct` được tách thành R118_b (ngpnguyen) và R118_c (m81extend). Kernel nào xong trước thì dùng kernel đó. R120_a và R120_c đã có verdict: cho sẵn công thức đúng, mô hình 8B chưa huấn luyện vẫn sai một phần ba đến một nửa, nên mục 4.3 không được viết rằng chỉ có bước chọn công thức bị hỏng.
1. [x] R119_d xong, đã vào báo cáo và slide mục 6.3 (28/12). R121 đã có verdict, đạt.
2. [x] Tải kết quả, chạy bộ phân tích viết sẵn, ghi verdict vào REVIEW.md.
3. [x] Mục 4.2 và 4.3: T1, T2, T3 (H-120d không đạt, nêu rõ), thêm mắt xích từ kết quả tới đáp án, tách theo loại câu.
4. [x] Mục 5.2 thêm cặp song sinh; 6.3 thêm Llama trên CLADDER; 7.1 bảng chung; 7.4, 8.2 và 0.1 viết sau cùng.
5. [x] Câu về việc học trên đồ thị nhỏ rồi dùng cho đồ thị lớn (sau Mệnh đề 2) ghi rõ là giả thuyết chưa kiểm chứng.
6. [ ] `tools/check_report.py` sạch, xem từng trang, hỏi advisor, gửi hai PDF.

## B. Hướng mô hình tự suy luận
1. [x] Round 123: thêm seed cho `local` và `direct3` ở hai mô hình 8B. Qwen3-8B đã đẩy (m81extend); Llama chờ chỗ trống ở nguyenpn (`scratchpad/k123l`).
2. [x] Round 122: pilot 1 không đạt (local 30,0% số cặp, ngưỡng 50), nguyên nhân là một loại bước tìm kiếm gần như không có trong dữ liệu huấn luyện. Pilot 2 đã đăng ký (`scratchpad/k122q`, ngpnguyen, cần dataset riêng tư ngpnguyen/llm-causal-adapters-llama). Từ 50% số cặp trở lên thì đăng ký vòng đầy đủ; dưới ngưỡng thì dừng và báo cáo là giới hạn. Cổng đã đổi định nghĩa sau khi trượt, phải nêu khi báo cáo.
3. [x] So hai cách viết phép tìm kiếm: đã có trong Round 111 (H-111c đạt, +29,3 [20,0; 38,7] trên đồ thị 7 đến 10 biến), đưa vào báo cáo mục 6.3 ngày 28/12. Còn thiếu cho một bài báo: lặp lại ở Llama, thêm seed, và trên câu có tính toán. Round 124 đang chạy phần Llama và câu có tính toán (ngpnguyen, llm-causal-r124, đẩy 28/12 19:26 UTC, phân tích bằng `tools/analyze_r124.py`).
4. [ ] Đối chứng học theo đáp án cuối: thử GRPO trên hai T4; nếu không được thì huấn luyện trên lời giải đúng do mô hình tự viết, và không gọi đó là so sánh với Lu et al. (2026). Cổng CPU 28/12 (`tools/raw_comparison.py`): lời giải tự do của 14B ở câu cần hiệu chỉnh đúng đáp án 40 trên 200 câu và không câu nào đúng con số, nên phải lấy mẫu với phần định nghĩa trong đề và so hai cách lọc trên cùng ứng viên. Chờ quota tuần mới (thứ Bảy 02/01). Mã đã sẵn sàng: `hgcd/selfsample.py` lấy mẫu, `tools/r125_select.py` lọc, `alltrace --fmt self --items_file` huấn luyện. Còn phải dựng notebook, đăng ký ngưỡng và chạy pilot đo tốc độ (`--first 100`).
5. [ ] Đọc đồ thị từ mô tả bằng lời, rồi dữ liệu thật.

## C. Cập nhật 29/12/2026
1. [x] Dữ liệu 8B đã đủ, verdict Round 118, 122 (dừng ở pilot), 123 (đạt cả bốn so sánh) đã ghi. Báo cáo và slide đủ mọi mục.
2. [x] Round 124 xong 29/12: ba giả thuyết không đạt, chưa có bằng chứng cách ghi trạng thái tốt hơn liệt kê từng đường; cả hai cách hơn đối chứng 56 đến 60 điểm. Báo cáo 6.1, 6.3 và slide đã sửa.
3. [ ] Round 126, chạy từ thứ Bảy 02/01 khi quota mới: sửa lỗi cắt ký tự xuống dòng ở 400 câu chỉ đọc đề, huấn luyện lại `local` và `direct3` cho hai mô hình 8B, chấm trên bộ cặp giữ kín sinh mới. Đăng ký, cổng CPU, bộ cặp giữ kín, bộ phân tích và sáu notebook đã xong ngày 29/12. Thứ tự đẩy: R126A của Qwen3-8B lên nguyenpn ngay ngày 29/12 bằng quota còn dư, R126A của Llama lên ngpnguyen sau khi Round 124 xong và chỉ khi tổng giờ không quá 24. Đạt điều kiện câu thừa dưới 5% thì sau khi quota đặt lại đẩy R126B lên cùng tài khoản đó (cần kernel_sources là R126A), R126C của Qwen3-8B lên m81extend và của Llama lên mario123475. Dùng đúng notebook ở commit 0022bd3, không dựng lại. Kết quả nào cũng phải thay vào báo cáo mục 6.3, 7.1, 7.2.
   Giai đoạn A của Qwen3-8B xong 29/12 04:05 UTC, được đi tiếp: 0 trên 120 câu có chữ thừa sau khi sửa bộ đếm, 4,2% theo bộ đếm cũ. Còn lại từ 02/01: Llama giai đoạn A, rồi B và C.
4. [ ] Round 125 chỉ chạy sau Round 126, với `local` đã sửa làm mốc. Bước 0, đo tỉ lệ tự giải đúng của mô hình chưa huấn luyện, đẩy lên mario123475 ngày 29/12 (`llm-causal-r125p`); đã xong, cổng trượt ở cả hai mô hình: con số đúng không vượt mức ngẫu nhiên. Chỉ còn bộ lọc theo đáp án, có chạy hay không thì quyết sau Round 126.
5. [ ] Đo ảnh hưởng của fine-tune tới năng lực chung, người dùng hỏi ngày 29/12. Chỉ suy luận, so mô hình gốc với mô hình có adapter `local` đã sửa của Round 126, hai mô hình 8B: MMLU có nhóm nhân văn, GSM8K, IFEval. Đăng ký ngưỡng trong REVIEW.md và ước lượng giờ trước khi đẩy, tối đa 2 giờ mỗi mô hình, đẩy sau khi Round 126 đủ kết quả. Đã biết từ trước: collider bias giảm từ 60,0 xuống 26,7 và từ 46,7 xuống 20,0 trên 15 câu CLADDER sau fine-tune (Round 116), cân bằng lại dữ liệu huấn luyện thì hết giảm (H-117c). Nếu giảm rõ: thêm câu hỏi thường vào dữ liệu huấn luyện, hoặc chỉ bật adapter cho câu hỏi nhân quả. Ghi vào mục hạn chế của báo cáo.
