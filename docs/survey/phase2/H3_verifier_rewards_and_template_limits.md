# Survey H3, giai đoạn 2: huấn luyện bằng phần thưởng kiểm chứng được, và giới hạn của dữ liệu khuôn mẫu

Ngày viết: 16/12/2026. Bổ sung cho `E_solver_reward.md` và `E_verify_translation.md`, không lặp lại bài đã có ở đó. "Đã mở abs" nghĩa là đã tải trang arXiv abstract trong phiên này; số liệu chỉ lấy từ abstract.

## 1. Nền tảng RLVR và rejection sampling

1. DeepSeekMath, arXiv 2402.03300, 2024, không có venue trên trang. Đã mở abs. Nơi GRPO được định nghĩa. Mô hình 7B. Abstract: MATH 51.7 phần trăm, 60.9 phần trăm với self-consistency 64 mẫu.
2. DeepSeek-R1, arXiv 2501.12948, Nature tập 645, 2025. Đã mở abs. Abstract không có số benchmark, chỉ nói hiệu năng tăng trên tác vụ kiểm chứng được. Không báo phần cứng. Chỉ dùng làm nguồn cho RLVR nói chung.
3. Tulu 3, arXiv 2411.15124, 2024, không có venue trên trang. Đã mở abs. RLVR là một giai đoạn post-training trên Llama 3.1. Abstract không có số, chỉ nói vượt bản instruct của Llama 3.1, Qwen 2.5 và Mistral. Không báo GPU.
4. STaR, arXiv 2203.14465, NeurIPS 2022 theo trang proceedings, trang arXiv không ghi venue. Đã mở abs. Abstract: ngang bản tinh chỉnh mô hình lớn gấp 30 lần trên CommonsenseQA. Kết luận của bài ghi hai giới hạn: mô hình gốc phải có khả năng suy luận, và tác vụ nhị phân sinh nhiều lý giải kém. Giới hạn thứ hai áp dụng trực tiếp cho CLadder.
5. ReST, arXiv 2308.08998, 2023, không có venue trên trang. Đã mở abs. Sinh mẫu từ policy, lọc, rồi huấn luyện. Abstract không có số.
6. ReST-EM, arXiv 2312.06585, TMLR 2024 theo E_solver_reward.md. Chưa mở abs trong phiên này. Số liệu MATH và APPS lấy từ E, chưa xác minh lại.
7. Let's Verify Step by Step, arXiv 2305.20050, 2023, venue ICLR 2024 chưa thấy trên trang. Đã mở abs. Process supervision đạt 78 phần trăm trên tập con MATH, kèm 800000 nhãn bước PRM800K.
8. ToolRL, arXiv 2504.13958, 2025, không có venue trên trang. Đã mở abs. Abstract: cải thiện 17 phần trăm so với mô hình gốc và 15 phần trăm so với SFT. Số BFCL trong E chưa xác minh lại.
9. Reasoning Gym, arXiv 2505.24760, NeurIPS 2025 Spotlight theo trang arXiv. Đã mở abs. Hơn 100 bộ sinh dữ liệu kèm bộ kiểm, đúng mẫu RLVR với solver làm bộ chấm.
10. Enigmata, arXiv 2505.19914, 2025, không có venue trên trang. Đã mở abs. 36 tác vụ trong bảy nhóm, mỗi tác vụ có bộ sinh với độ khó điều khiển được và bộ kiểm theo luật.
## 2. Cấu trúc nhân quả: bộ kiểm và dữ liệu tổng hợp

11. CLadder, arXiv 2312.04350, NeurIPS 2023 theo trường comments. Đã mở abs. 10000 mẫu, đáp án do engine symbolic sinh rồi dịch sang ngôn ngữ tự nhiên. Abstract không có độ chính xác.
12. DoVerifier, arXiv 2601.21210, EACL 2026 main. Đã mở abs. Kiểm đáp án bằng do-calculus và luật xác suất; mô tả chi tiết ở E_verify_translation.md.
13. Axiomatic training, arXiv 2407.07612, không có venue trên trang. Đã mở abs. Mô hình 67M huấn luyện từ đầu trên tiên đề transitivity và d-separation. Llama-3-8B-Instruct tinh chỉnh trên dữ liệu này tăng điểm Corr2Cause và CLEAR; abstract nói có trường hợp đạt kết quả vượt GPT-4. Bằng chứng gần nhất cho dữ liệu tổng hợp đa dạng ở 8B.
14. CausalPFN, arXiv 2506.07918, NeurIPS 2025 theo kết quả tìm kiếm. Đã mở abs. Huấn luyện một lần trên quá trình sinh dữ liệu mô phỏng thỏa ignorability. Abstract không mô tả cách lấy mẫu SCM và không có số.
15. Do-PFN, arXiv 2506.06039, NeurIPS 2025 theo trường comments. Đã mở abs. Tiền huấn luyện trên dữ liệu tổng hợp có nhiều cấu trúc nhân quả kể cả can thiệp. Abstract không có số.

## 3. Giới hạn của dữ liệu khuôn mẫu

16. Caliper, arXiv 2606.04915, 2026, không có venue trên trang. Đã mở abs. Yu và Zhou thay tên biến CLadder bằng placeholder và giữ nguyên đồ thị. Chín LLM từ 3.8B đến 671B; trên mô hình cục bộ 3.8B đến 14B độ giảm là +7.6, +27.0 và +11.1 điểm trên ba benchmark. 39 trên 40 ô có gap dương, và gap giảm 17 lần trên tập pseudoword của CLadder. Bài không nói về fine-tune.
17. Vernier, arXiv 2606.15733, 2026. Đã mở abs. Trên Qwen-7B, Qwen-14B và Llama-3.1-8B, biểu diễn vẫn giữ đáp án khi đổi tên biến. Abstract không đề cập CLadder và không có số.
18. Procedural generation, arXiv 2610.38100, Clarke và cộng sự, 2026, chưa có venue. Đã mở abs. Bộ sinh CLadder tạo khuôn mẫu bề mặt có thể dự đoán; random forest học tốt trên dữ liệu sinh; nhiều LLM thương mại gần như không đổi khi bỏ đoạn văn quan trọng. Bài kết luận mọi claim về suy luận phức tạp phải loại trừ giả thuyết khuôn mẫu. Abstract không có số.

Khoảng trống: chưa tìm được bài đã xác minh nào tinh chỉnh một LLM trên CLadder rồi đo lại sau khi đổi tên biến hoặc đổi cấu trúc đồ thị. Các bằng chứng ở mục 3 đo trên mô hình zero-shot hoặc trên bộ sinh, nên đủ để yêu cầu bộ kiểm có đổi tên và đổi cấu trúc, nhưng chưa đủ để kết luận SFT trên CLadder chỉ học khuôn mẫu ở 8B.

## 4. Phương án RL hoặc rejection sampling với engine làm bộ chấm có chạy được trên hai T4 16 GB với mô hình 8B không

T4 có fp16 nhưng không có bf16 và không có FlashAttention 2. Trọng số 8B ở fp16 đã cần khoảng 16 GB, nên full fine-tune không chạy; chỉ QLoRA bốn bit là khả thi, và chưa đo trên T4 với 8B. GRPO trực tuyến cần sinh và huấn luyện xen kẽ, và E_solver_reward.md ước lượng chỉ 40 đến 60 bước trong ngân sách, nên không đưa vào thiết kế tối thiểu.

Thiết kế tối thiểu: một kernel vLLM sinh K = 4 bản dịch mỗi câu từ M1 cho khoảng 4000 câu, lưu nguyên văn dạng gz. CPU chạy engine và lọc theo đặc tả cấu trúc, không chỉ theo đáp án. QLoRA SFT trên các bản còn lại, mỗi arm một T4. Đối chứng cùng chi phí là lọc ngẫu nhiên với cùng số mẫu.

Rủi ro: đáp án nhị phân cho sàn đoán mò 50 phần trăm, nên phải lọc theo cấu trúc; STaR cho thấy tác vụ nhị phân sinh lý giải kém; khuôn mẫu có thể được học thay cho suy luận, nên cần tập đổi tên và đổi cấu trúc; thời gian mỗi bước chưa đo; quota 30 giờ GPU mỗi tuần, nên pilot trước.
