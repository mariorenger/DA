# Survey giai đoạn 2, chủ đề H1: đưa thuật toán của bộ giải vào tham số LLM

Ngày viết: 16/12/2026. Phạm vi: huấn luyện LLM để mô hình tự thực thi thuật toán hoặc vết thực thi của bộ giải, thay vì gọi bộ giải lúc suy luận. Quy ước: "đã kiểm" nghĩa là đã mở trang arXiv abstract trong phiên này. Mọi nội dung chỉ thấy qua kết quả tìm kiếm ghi "chưa xác minh". Agent khảo sát dùng haiku, các trích dẫn số liệu đã được đối chiếu với trang abstract.

## 1. Kết luận ngắn

Các bài đã kiểm cho thấy việc huấn luyện trên vết thực thi, như scratchpad và Teaching Arithmetic, cải thiện độ chính xác trong phân phối huấn luyện. CLRS-Text là bộ dữ liệu, chưa có kết quả cải thiện trong abstract. Bằng chứng về tổng quát sang cấu trúc chưa thấy yếu hơn nhiều. Chỉ looped transformer và TransNAR báo cáo tổng quát length hoặc out-of-distribution, và abstract của cả hai không có số. Bằng chứng âm trực tiếp nhất là Lost in Serialization: fine-tuning không cải thiện nhất quán trên tác vụ chưa thấy và làm tăng độ nhạy với thay đổi cấu trúc. Trong nhánh causal, CauGym có số lớn nhất nhưng không nêu đồ thị chưa thấy.

## 2. Bảng bằng chứng đã kiểm

| Bài | Nơi công bố | arXiv | Kỹ thuật | Số trong abstract | Tổng quát cấu trúc chưa thấy |
|---|---|---|---|---|---|
| Laskin và cộng sự, Algorithm Distillation | arXiv 2022; ICLR 2023 oral theo kết quả tìm kiếm, chưa mở trang hội nghị | 2210.14215 | Causal transformer học lịch sử học của RL, không adapter | Không | Abstract không nêu held-out task |
| Lee và cộng sự, Teaching Arithmetic | ICLR 2024 theo kết quả tìm kiếm | 2307.03381 | Huấn luyện từ đầu, next-token, dữ liệu có bước trung gian | Không | Có thảo luận length generalization, không có kết quả trong abstract |
| Nye và cộng sự, Scratchpads | arXiv 2021; nơi công bố chưa xác minh | 2112.00114 | Token scratchpad, SFT từ đầu | Không | Không nêu |
| Markeeva và cộng sự, CLRS-Text | arXiv 2024, preprint under review | 2406.04229 | Sinh vết thực thi dạng text cho 30 tác vụ, fine-tune LM | Chỉ có số 30 tác vụ | Không có kết quả OOD tự làm |
| Bounsi và cộng sự, TransNAR | CVPR 2024 workshop MAR | 2406.09308 | Cross-attention từ token LM sang embedding của GNN NAR, loss không nêu | Không | Nêu "significant gains" in và out of distribution |
| Fan và cộng sự, Looped Transformers | ICLR 2025 | 2409.15647 | Looped transformer với số bước thích ứng, supervision ở đáp án cuối | Không | Nêu length generalization |
| Chen và cộng sự, CauGym | arXiv 2026; venue chưa xác minh | 2602.06337 | SFT khởi động rồi so SFT, DPO, KTO, PPO, GRPO, mô hình 14B | 14B đạt 93,5 phần trăm trên CaLM, o3 đạt 55,4 phần trăm | Nêu distribution shift và dữ liệu nhiễu, không nêu cấu trúc đồ thị chưa thấy |
| Lu và cộng sự, RLVR causal | arXiv 2025 | 2512.20760 | So RLVR với SFT trên Qwen2.5 từ 3B đến 32B | Không | Tổng quát across-level tốt hơn SFT chỉ với một số cặp kích thước và mức câu hỏi |
| Astorga và cộng sự, CauSim | arXiv 2026 | 2605.09079 | Curriculum trên SCM khả thi, chuyển sang ngôn ngữ tự nhiên | Không | Claim "generalization across representations" chưa có số |
| Hüyük và cộng sự, Counterfactual feedback | ICLR 2025 | 2410.03767 | Fine-tuning với metric cân bằng factual và counterfactual | Không | Kết quả inductive và deductive chưa xác minh |
| Jin và cộng sự, CLadder | NeurIPS 2023 theo trường Comments | 2312.04350 | Benchmark và CausalCoT, prompting, không fine-tuning trong abstract | Không | Không nêu |

## 3. Bằng chứng âm và điểm loại trừ

- Lost in Serialization, arXiv 2511.10234, workshop ICML 2026: fine-tuning giảm nhạy với hoán vị nhãn nút, nhưng tăng nhạy với thay đổi cấu trúc và định dạng, và không cải thiện nhất quán trên tác vụ chưa thấy. Đây là bằng chứng âm trực tiếp nhất, nhưng abstract không có số.
- Structured Thinking, arXiv 2505.18034: tìm kiếm cho rằng fine-tuning không tổng quát sang cấu trúc mới. Trang abstract không có nhận định này, và bài thực ra là prompting trên Qwen3-32B, F1 Corr2Cause tăng từ 32,71 lên 48,26. Claim âm chưa xác minh, chỉ số prompting được ghi nhận.
- CausalBN-Bench, arXiv 2404.06349: tìm kiếm mô tả có fine-tuning OOD. Abstract không có fine-tuning, nên loại khỏi nhóm huấn luyện.
- Podstawski, arXiv 2604.18092: mô hình nhỏ fine-tuned giữ thứ tự cấu trúc trên họ đồ thị và kích thước lớn hơn huấn luyện. Abstract không có số và không nêu kích thước mô hình.
- Less is More, arXiv 2508.10115: SFT trên CoT cho đếm, degree và BFS/DFS. Abstract không có số. Con số 88 phần trăm trên đồ thị gấp đôi là từ tìm kiếm, chưa xác minh.

## 4. Khoảng trống

Chưa tìm được bài A* hoặc A nào fine-tune LLM để thực thi thuật toán và đo tổng quát sang đồ thị chưa thấy với số liệu có khoảng tin cậy. Các bài nhân quả dùng backdoor hoặc front-door chủ yếu là prompting, arXiv 2508.16910 và 2601.08108, abstract chưa mở. Attuned to Change, arXiv 2410.14375, đặt fine-tuning như bài toán identification, chưa mở abstract.

## 5. Điều có thể làm với mô hình 8B đến 14B trên hai GPU T4 16 GB bằng QLoRA, và rủi ro lớn nhất

Với QLoRA 4-bit, mô hình 8B và 14B có thể nạp trên một T4 với ngữ cảnh ngắn, theo ước lượng chưa đo. Lợi thế của dự án là bộ giải engine sinh vết thực thi miễn phí trên CPU, nên có thể huấn luyện trên scratchpad có cấu trúc đúng với nhiều đồ thị và độ dài khác nhau, với adapter LoRA trên các lớp attention và MLP. Hàm mất mát là cross-entropy trên token đáp án và vết trung gian. Thí nghiệm then chốt là chia train và test theo cấu trúc đồ thị, không theo mẫu ngẫu nhiên, và có đối chứng cùng chi phí với engine gọi lúc suy luận.

Rủi ro lớn nhất là bằng chứng âm đã có: fine-tuning có thể học khuôn mẫu bề mặt và giảm tổng quát khi cấu trúc hoặc định dạng đổi, như Lost in Serialization cho thấy. CLadder là tổng hợp khuôn mẫu, nên kết quả trên đó không đủ để tuyên bố tổng quát. Rủi ro thứ hai là T4 không hỗ trợ bf16, cần kiểm fp16 ổn định. Rủi ro thứ ba là hầu hết số liệu trong bảng là tự báo cáo và chưa tái lập.
