# Việc cần làm, theo thứ tự

Người dùng giao ngày 28/12/2026: chạy liên tục, không hỏi lại; viết xong báo cáo theo `docs/CHUAN_BAO_CAO.md` (mục 5b, 5c, 5d đã ghi cách viết và cách vẽ lấy từ các bộ skill), sau đó tiếp tục hướng mô hình tự suy luận. Cập nhật file này khi xong mỗi việc.

## A. Hoàn thiện báo cáo và slide
Điều kiện để chốt là đủ số liệu của hai mô hình 8B: R118_a, R120_a, R119_c, R119_d, R121 (hai lượt). Không chờ R120_b và R120_c; hai mô hình 14B và 32B thêm vào sau như phần kiểm tra theo cỡ mô hình.
1. [x] Đẩy R119_d (mario123475, 28/12). R121 đã có verdict, đạt.
2. [ ] Tải kết quả, chạy bộ phân tích viết sẵn, ghi verdict vào REVIEW.md.
3. [ ] Mục 4.2 và 4.3: T1, T2, T3 (H-120d không đạt, nêu rõ), thêm mắt xích từ kết quả tới đáp án, tách theo loại câu.
4. [ ] Mục 5.2 thêm cặp song sinh; 6.3 thêm Llama trên CLADDER; 7.1 bảng chung; 7.4, 8.2 và 0.1 viết sau cùng.
5. [x] Câu về việc học trên đồ thị nhỏ rồi dùng cho đồ thị lớn (sau Mệnh đề 2) ghi rõ là giả thuyết chưa kiểm chứng.
6. [ ] `tools/check_report.py` sạch, xem từng trang, hỏi advisor, gửi hai PDF.

## B. Hướng mô hình tự suy luận
1. [ ] Round 123: thêm seed cho `local` và `direct3` ở hai mô hình 8B. Qwen3-8B đã đẩy (m81extend); Llama chờ chỗ trống ở nguyenpn (`scratchpad/k123l`).
2. [ ] Round 122: bộ sinh đảo nhiều cạnh (`tools/twin_walk.py`). Cổng mới, đổi sau khi cổng cũ trượt: bộ chọn chỉ dùng số đếm mũi tên trực tiếp đúng tối đa 60% số cặp, đã đạt trên 191 cặp đủ số liệu và câu chữ (8,4 đến 51,3). Còn phải đếm token, dựng dữ liệu huấn luyện 5 đến 6 biến, chọn đối chứng, rồi mới đăng ký.
3. [ ] So hai cách viết phép tìm kiếm: trạng thái từng dòng và liệt kê đường đi.
4. [ ] Đối chứng học theo đáp án cuối: thử GRPO trên hai T4; nếu không được thì huấn luyện trên lời giải đúng do mô hình tự viết, và không gọi đó là so sánh với Lu et al. (2026).
5. [ ] Đọc đồ thị từ mô tả bằng lời, rồi dữ liệu thật.
