# Khảo sát I2 (giai đoạn 2): tín hiệu huấn luyện và bộ kiểm cho "LLM suy luận nhân quả trong trọng số"

Ngày viết: 17/12/2026. Góc: huấn luyện với phần thưởng kiểm chứng được, dữ liệu tổng hợp, chống học khuôn mẫu. Không chạy GPU, không dùng token. Bối cảnh đọc: `CLAUDE.md`, `docs/proposal_r85_architecture.md`, `docs/KET_QUA_TONG_HOP.md`, REVIEW.md Round 82 đến 84, `docs/survey/phase2/E_solver_reward.md` và `H3_verifier_rewards_and_template_limits.md`.

Quy ước nguồn. "Đã mở" nghĩa là trang `arxiv.org/abs` được tải trong phiên này; venue chỉ ghi khi trang đó hiển thị. "Theo H3/E" nghĩa là chỉ có trong khảo sát haiku trước, tôi không mở lại, phải kiểm trước khi đưa vào REVIEW.md hay slide. "Chưa kiểm" là kiến thức nền, không có trang đã mở.

## 0. Tóm tắt

1. Phép đo CPU mới (mục 1) cho thấy trong các chuỗi suy diễn đã lưu của R83 và R84, chỉ khoảng một nửa số chuỗi backadj đọc đúng toàn bộ danh sách cạnh của đồ thị CLadder (51,2% trên các chuỗi parse được), và 31% (Llama) đến 55% (Qwen3-8B) số câu trả lời đúng đi kèm danh sách cạnh sai. Phần lớn lỗi cạnh vô hại (độ đúng 98 đến 100% khi cạnh sai nhưng không đổi sự tồn tại của đường back-door), còn khi lỗi cạnh làm đổi sự tồn tại đường back-door (19 đến 22% số chuỗi backadj) độ đúng rơi xuống 29,2% ở Qwen3-8B (dưới mức đoán mò) và 49,0% ở Llama; đáp án theo đồ thị mô hình tự đọc, tức chuỗi không phải trang trí ở backadj. Vậy bộ kiểm cấp bước có thông tin mà bộ kiểm cấp đáp án bỏ sót, nhưng phải kiểm theo hậu quả của lỗi (consequence-aware), không phạt mọi sai lệch cạnh.
2. Hai phương án: A, "Exact-Step Preference" (DPO có nội dung từ bộ kiểm cấp bước chính xác của engine, định vị lỗi đầu tiên); B, "Twin-Consistent Frontier Expert Iteration" (vòng lặp expert iteration với phần thưởng theo cặp đối ngẫu đổi nhãn và chương trình học theo ngưỡng khả học). Cả hai chạy offline theo nhịp một lần sinh GPU, kiểm CPU, huấn luyện T4.
3. Khuyến nghị: làm A trước, có điều kiện vào hai cổng (cổng 2: sau SFT trên bộ sinh v3 còn lỗi đọc hay áp quy tắc; cổng faithfulness: bước sai làm đổi đáp án), dùng bộ đo cặp đổi cạnh dựng từ chính văn bản CLadder làm thước chính; B chỉ mở nếu A đạt cổng và còn ngân sách. Điều kiện sống còn: bậc "SFT trên bộ sinh v3" phải là baseline mà tín hiệu mới vượt, vì sửa độ phủ câu của bộ sinh một mình có thể đã đủ (CLAUDE.md mục 3c coi đó là quá dễ để làm đóng góp).

## 1. Cổng 0 (CPU, đã chạy trong phiên này): tỷ lệ câu đúng nhưng bước đọc cạnh sai

Phương pháp. Với 1100 câu CLadder của các run `results/kaggle_out_R83_a`, `R83_b`, `R83_d` (Qwen3-8B, trace hạt giống 1, 2, 0) và `R84_a`, `R84_b` (Llama-3.1-8B, trace hạt giống 0, 1, 2), lấy các câu loại backadj (165) và ate (133). Dòng thứ hai của chuỗi suy diễn là danh sách cạnh `V1->X,...`; đặc tả vàng lấy từ `hgcd.cladder4.demo_json4`, bỏ cạnh chạm biến không quan sát (cùng quy ước với `hgcd/synth._cladder_graphs`). So đồ thị đọc được với đồ thị vàng bằng đẳng cấu có nhãn vai trò (X, Y cố định, các V hoán đổi được), nên cách đo khoan dung: nếu có sai thì sai thật. "Danh sách cạnh sai" không chắc làm đổi đáp án (ví dụ thiếu một cạnh không nằm trên đường back-door), nên tỷ lệ dưới đây là cận trên của "đúng do may", không phải số đúng do may. Mã đo nằm ở thư mục tạm của phiên (`/tmp/claude-0/s/820112132341/scratchpad/gate0.py`, kết quả `gate0.csv`), chưa đưa vào repo vì nhiệm vụ không cho sửa file khác; nên chuyển thành `tools/gate0_steps.py` khi triển khai.

Kết quả (chỉ các chuỗi parse được; % của số chuỗi hoặc số câu đúng).

| Mô hình, loại | Chuỗi parse được | Danh sách cạnh đúng hoàn toàn | Câu đúng có danh sách cạnh sai | Độ đúng khi cạnh đúng / khi cạnh sai |
|---|---|---|---|---|
| Qwen3-8B backadj | 472 | 41,7 | 55,0 | 86,8 / 76,0 |
| Qwen3-8B ate | 369 | 38,5 | 63,1 | 82,4 / 88,1 |
| Llama backadj | 431 | 61,5 | 31,1 | 97,7 / 70,5 |
| Llama ate | 386 | 46,1 | 49,1 | 94,4 / 77,9 |

Theo đồ thị CLadder, loại backadj, gộp hai họ (n chuỗi parse được trong ngoặc): IV (120) cạnh đúng chỉ 7,5%, vì mô hình bỏ cạnh V1->Y như đã thấy ở chẩn đoán 17/12; confounding (65) 26,2% và độ đúng 52,9% ngay cả khi cạnh đúng (so với 14,6% khi cạnh sai); diamondcut (64) cạnh đúng 59,4% nhưng độ đúng chỉ 52,6% khi cạnh đúng. Hai đồ thị này còn lỗi thứ hai ngoài bước đọc: bước áp quy tắc cuối (thứ tự hai phương pháp, như diagnosis R82). Các đồ thị fork, chain, frontdoor, mediation, arrowhead độ đúng 97 đến 100% dù danh sách cạnh đúng chỉ 55 đến 74%, tức đáp án đúng không đòi hỏi đọc đúng toàn đồ thị.

Kiểm tra faithfulness (cùng dữ liệu, chỉ backadj, đo phụ). Định nghĩa lỗi có hậu quả: đồ thị mô hình tự đọc và đồ thị vàng khác nhau về việc có tồn tại đường back-door từ X tới Y (đường vô hướng có cạnh đầu đi vào X). Đây là một xấp xỉ của "lỗi đổi đáp án", không phải kết quả engine chạy trên đồ thị tự đọc (làm đúng cần ánh xạ tên biến giữa chuỗi mô hình và đặc tả vàng, chưa làm; xem cổng faithfulness ở mục 5.5).

| Mô hình | Cạnh đúng (đẳng cấu), n | Cạnh sai, không đổi sự tồn tại back-door, n | Cạnh sai, đổi sự tồn tại back-door, n |
|---|---|---|---|
| Qwen3-8B backadj | 86,8% (197) | 98,4% (186) | 29,2% (89) |
| Llama backadj | 97,7% (265) | 100,0% (70) | 49,0% (96) |

Theo đồ thị, lỗi có hậu quả tập trung ở confounding (độ đúng 12,8%, n = 47), diamondcut (11,5%, n = 26) và IV (53,8%, n = 104). Độ đúng thấp hơn xa 50% khi lỗi có hậu quả nghĩa là đáp án đi theo đồ thị sai mà mô hình tự viết (hệ quả có hệ thống), không phải đoán: chuỗi suy diễn ở backadj được dùng, không trang trí. Ở ate điều này không kiểm được bằng phép đo này (Qwen3-8B đạt 88,1% khi cạnh sai), phù hợp với việc ate có sàn bề mặt 90,9% trên CLadder. Hệ quả cho thiết kế: bộ kiểm cấp bước phải phân biệt lỗi có hậu quả với lỗi vô hại, nếu không cặp ưa thích sẽ phạt hành vi đúng; và trọng tâm đo là backadj, không phải ate.

Đọc kết quả. Cổng 0 đạt theo nghĩa bộ kiểm cấp bước có tín hiệu để khai thác: nửa số chuỗi có danh sách cạnh khác vàng (phần lớn vô hại), một phần năm số chuỗi có lỗi cạnh làm đổi đường back-door mà trong đó 29 đến 49% câu vẫn đúng (khớp mức đoán mò, nên nhãn đáp án không phân biệt được chuỗi đúng thật với chuỗi đúng do may), và hai đồ thị (confounding, diamondcut) có lỗi ở hai bước độc lập mà chỉ bộ kiểm cấp bước phân biệt được. Hạn chế: số đã gồm chuỗi từ mô hình huấn luyện trên bộ sinh v1/v2 (một cạnh một câu), tức phần lớn sai số đọc cạnh có thể biến mất sau khi bộ sinh v3 phủ câu ghép. Cổng đo lại này là cổng 1 của mục 5.5 và 6.5.

Số tham chiếu cho bài toán khuôn mẫu (từ REVIEW.md, dòng 2171, cổng probe Round 71): bộ phân loại bề mặt (số liệu, cách viết, loại câu, đồ thị; không có mô hình ngôn ngữ) trên tập kiểm chứng chéo 1620 câu đạt tổng 75,4%, trong đó ate 90,9, ett 95,4, collider_bias 100, marginal 86,0, correlation 80,1, nde 72,1, nie 69,1, exp_away 71,4, backadj 50,4, det-counterfactual 46,7. Hệ quả: trên CLadder chỉ backadj và phản thực tất định là thước đo không bị lối tắt khuôn mẫu; mọi tăng trên ate, ett, collider_bias không chứng minh suy luận. Chuỗi `ans` Llama đạt backadj 78,2 so với 50,4 của bộ phân loại bề mặt, nên chuyển giao backadj của `ans` không giải thích được bằng các đặc trưng bề mặt đó, nhưng vẫn có thể là quy tắc đúng được học thẳng từ đáp án (lối tắt hợp lệ), không phải thủ tục suy diễn; điều này chính là chỗ cần bộ đo ở mục 4.

## 2. Khảo sát kỹ thuật

Cột "2×T4, 8B" dựa trên đo đạc của repo: một chuỗi QLoRA 8B khoảng 2,85 giây trên T4 (R63); 250 bước, 2000 mục, 37 đến 64 phút (R82); vLLM không nạp NF4 (R64) nên sinh mẫu cần fp16 chia tensor parallel trên hai T4 hoặc AWQ, mỗi lần khởi động vLLM 15 đến 20 phút; T4 không có bf16. Các ước lượng thông lượng và thời gian mỗi cặp DPO là giả định chưa đo, đánh dấu "(giả định)".

### 2.1 RL với phần thưởng kiểm chứng được và biến thể nhẹ

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng suy luận |
|---|---|---|---|
| GRPO, RLVR | DeepSeekMath arXiv 2402.03300 và DeepSeek-R1 2501.12948 (theo H3, abs đã mở ở đó; Nature 2025 theo H3). Tulu 3 RLVR 2411.15124 (theo H3). | Chỉ thử bằng pilot một giờ có luật dừng: TRL `GRPOTrainer` có `use_vllm` chế độ colocate, `peft_config`, `quantization_config` (theo E, đọc tài liệu TRL). Bằng chứng T4 của Unsloth chỉ là Qwen3-4B (14,5 GiB, chế độ standby); tôi tìm lại và không thấy nguồn cho Qwen3-8B QLoRA trên T4. E ước lượng chỉ 40 đến 60 bước trong ngân sách. Không đưa vào thiết kế chính. | Toán: nhiều. Nhân quả: CauGym (arXiv 2602.06337, đã mở, trang không ghi venue; E ghi ACL Findings 2026 theo kết quả tìm kiếm, chưa kiểm): GRPO 0,935 CaLM so với SFT 0,702 ở 14B distill, CLadder 0,577 lên 0,719 (số theo E). RLCausal (2512.20760, đã mở, không ghi venue): RLVR hơn SFT ở mô hình từ 7B, 3B không học được, phản thực không hơn SFT. |
| Dr. GRPO | Liu và cộng sự, arXiv 2503.20783, đã mở, trang không ghi venue. Sửa thiên lệch độ dài của GRPO; 43,3% AIME 2024 ở 7B. | Cùng GRPO. Là lựa chọn mặc định nếu chạy pilot. | Toán. |
| DAPO | Yu và cộng sự, arXiv 2503.14476, đã mở, không ghi venue. Decoupled clip và lấy mẫu động (bỏ nhóm toàn đúng hoặc toàn sai). | Phần lấy mẫu động dùng được ngoại tuyến như bộ lọc (không cần RL). | Toán, 32B, 50 điểm AIME 2024. |
| RLOO | Ahmadian và cộng sự, "Back to Basics", arXiv 2402.14740, đã mở, không ghi venue. Abstract không nêu tên RLOO; liên hệ giữa bài này và RLOO: chưa kiểm. Các biến thể REINFORCE hơn PPO và DPO theo abstract. | Không cần critic, nhẹ bộ nhớ hơn PPO; vẫn cần sinh xen kẽ, cùng giới hạn GRPO. | RLHF, không phải suy luận. |
| REINFORCE++ | Hu và cộng sự, arXiv 2501.03262, đã mở, không ghi venue. Chuẩn hóa lợi thế toàn lô. | Cùng GRPO. | Chưa có số trên trang. |
| Phần thưởng giả làm cảnh báo | Spurious Rewards, arXiv 2506.10947 (theo E, chưa mở lại): thưởng ngẫu nhiên vẫn tăng MATH-500 21,4 điểm trên Qwen2.5-Math-7B. Yue và cộng sự, 2504.13837, đã mở: NeurIPS 2025 Oral theo trang; mô hình gốc có pass@k cao hơn mô hình RL ở k lớn. | Không tốn chi phí; yêu cầu đối chứng thưởng ngẫu nhiên và lọc ngẫu nhiên. | Toán; ý nghĩa: mọi tăng cần đối chứng cùng chi phí. |

### 2.2 Rejection sampling, STaR, ReST-EM, expert iteration

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng |
|---|---|---|---|
| STaR | Zelikman và cộng sự, arXiv 2203.14465, đã mở, trang không ghi venue (H3 ghi NeurIPS 2022 theo trang proceedings, chưa kiểm). Ngang tinh chỉnh mô hình lớn gấp 30 lần trên CommonsenseQA. | Khả thi: sinh offline, SFT. Có lý giải ngược (rationalization) cho câu sai. Tác vụ nhị phân sinh lý giải kém theo kết luận của bài (theo H3). | Suy luận thường thức. |
| ReST-EM | Singh và cộng sự, arXiv 2312.06585, đã mở: "Accepted to TMLR". Trang không có số; số +5,9 đến +6,4 điểm trên MATH và +5,6 đến +6,4 trên APPS lấy từ E, chưa kiểm lại. | Khả thi theo hai pha (sinh vLLM, huấn luyện QLoRA); lợi ích chủ yếu vòng đầu theo E. | Toán, mã, PaLM 2. |
| RFT | Yuan và cộng sự, "Scaling Relationship...", arXiv 2308.01825, đã mở, ghi "Working in Progress", không venue. RFT hơn khi các mẫu có nhiều đường suy luận khác nhau; LLaMA-7B GSM8K 49,3% so với SFT 35,9% khi gộp mẫu nhiều mô hình. | Khả thi. Gợi ý đa dạng đường suy luận là biến cần đo. | Toán. |
| RAFT++ và Reinforce-Rej | arXiv 2504.11343 (theo E, chưa mở lại): trung bình ba tập, gốc 23,6, RAFT 52,3, RAFT++ 56,1, GRPO 56,3 ở Qwen2.5-Math-7B; bỏ nhóm toàn sai hoặc toàn đúng cho mức tăng lớn nhất trong ablation. | Khả thi; là nền của phương án B. | Toán, 3B và 7B. |
| Iterative RPO | Pang và cộng sự, arXiv 2404.19733, đã mở, không ghi venue. DPO cộng số hạng NLL trên chuỗi đúng; GSM8K 55,6 lên 81,6 ở Llama-2-70B-Chat. | Khả thi ở 8B với LoRA (giả định); số hạng NLL là thành phần dùng cho phương án A. | Toán, ARC. |

### 2.3 DPO, KTO, step-DPO

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng |
|---|---|---|---|
| DPO | Rafailov và cộng sự, arXiv 2305.18290, đã mở, trang không ghi venue. | Với PEFT, mô hình tham chiếu là adapter tắt, hoặc log-xác suất tham chiếu tính trước một lần; chi phí mỗi cặp khoảng hai đến bốn lần SFT mỗi mục (giả định). | CauGym (theo E): DPO 0,524 so với SFT 0,702 và GRPO 0,935, tức DPO trên nhãn đáp án thuần yếu ở nhân quả. |
| KTO | Ethayarajh và cộng sự, arXiv 2402.01306, đã mở: ICML 2024. Chỉ cần nhãn nhị phân mong muốn hay không. | Khả thi; hợp với bộ kiểm cho nhãn đúng/sai không cần cặp. | CauGym (theo E): KTO 0,574. |
| Step-DPO | Lai và cộng sự, arXiv 2406.18629, đã mở, trang không ghi venue. 10K cặp ưa thích theo bước; dưới 500 bước huấn luyện; khoảng +3% MATH ở mô hình trên 70B. Cách định vị lỗi bước của bài tôi chưa đọc nên không mô tả ở đây. | Chuỗi suy diễn của ta ngắn (khoảng 200 đến 450 token), cặp theo bước rẻ hơn toán. Khả thi (giả định). | Toán. |

### 2.4 Process reward từ engine (chấm từng bước)

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng |
|---|---|---|---|
| PRM nhãn người | Let's Verify Step by Step, arXiv 2305.20050 (theo H3, abs đã mở ở đó; ICLR 2024 chưa kiểm): giám sát quá trình 78% trên tập con MATH, PRM800K. | Không cần huấn luyện PRM nếu engine là bộ kiểm chính xác. | Toán. |
| Nhãn bước tự động | Math-Shepherd, arXiv 2312.08935, đã mở, không ghi venue: nhãn bước bằng mô phỏng tiếp nối; PPO theo bước nâng Mistral-7B GSM8K 77,9 lên 84,1 và MATH 28,6 lên 33,0. | Nhãn Monte Carlo tốn lấy mẫu; với engine nhân quả nhãn là chính xác, không cần mô phỏng. | Toán. |
| PRIME | Cui và cộng sự, arXiv 2502.01456, đã mở, không ghi venue. PRM ngầm cập nhật trực tuyến chỉ từ nhãn kết quả; +15,1% trung bình so với SFT ở Qwen2.5-Math-7B. | Cần RL trực tuyến; ngoài ngân sách. | Toán, mã. |
| VinePPO | Kazemnejad và cộng sự, arXiv 2410.01679, đã mở: ICML 2025. Ước lượng tín dụng bước bằng Monte Carlo; tốt hơn PPO trên MATH và GSM8K. | Ngoài ngân sách (RL trực tuyến); chỉ làm đối chiếu về ý tưởng tín dụng theo bước. | Toán. |
| Verifier nhân quả | DoVerifier, arXiv 2601.21210 (theo H3, EACL 2026): kiểm đáp án bằng do-calculus. CIVeX, arXiv 2605.09168, đã mở, không ghi venue: cổng định danh trước khi thực thi hành động, xác minh bằng LLM kém tin cậy. | Không dùng để huấn luyện trong cả hai; khoảng trống cho phương án A. | Công cụ và bảng, không phải suy diễn bước trong chuỗi LLM. |

### 2.5 Chương trình học, bài toán vừa tầm, self-play

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng |
|---|---|---|---|
| Biên giới khả học | Foster và cộng sự, "Learning to Reason at the Frontier of Learnability", arXiv 2502.12272, đã mở, không ghi venue. Ưu tiên câu hỏi mà mô hình đôi khi đúng, đôi khi sai. | Chỉ cần ước lượng tỷ lệ đúng theo nhóm bài toán: một lần sinh offline. | Toán, PPO và VinePPO. |
| Lọc độ khó trực tuyến | Bae và cộng sự, arXiv 2504.03380, đã mở: EACL 2026 (main). Cận cải thiện theo phương sai tỷ lệ thành công; tới 12% với dưới nửa số bước của GRPO. | Dùng làm bộ lọc offline. | Toán. |
| Self-play sinh bài | Absolute Zero, arXiv 2505.03335, đã mở, không ghi venue: một mô hình đề và giải, bộ thực thi mã kiểm. R-Zero, arXiv 2508.05004, đã mở, không ghi venue: Challenger sinh bài ở rìa năng lực Solver; Qwen3-4B-Base +6,49 toán. SPIRAL, arXiv 2506.24119, đã mở: ICLR 2026, trò chơi hai người tổng bằng không. | Bộ sinh của ta là chương trình, không phải LLM đề bài; thay bằng bộ điều khiển trên các núm của bộ sinh (phương án B). Self-play có LLM đề bài ngoài ngân sách và mất kiểm soát nhãn. | Toán, mã, trò chơi; chưa thấy cho nhân quả. |
| Bộ sinh với bộ kiểm | Reasoning Gym, arXiv 2505.24760 (theo H3: NeurIPS 2025 Spotlight); Enigmata, arXiv 2505.19914 (theo H3); Logic-RL, arXiv 2502.14768 (theo E: 7B, dưới 5000 câu đố). | Khuôn mẫu "bộ sinh cộng bộ kiểm" của ta đúng với nhóm này. | Logic tổng hợp; Logic-RL tổng quát sang AIME và AMC theo E, chưa kiểm. |

### 2.6 Đa dạng hóa diễn đạt, đối ngẫu phản thực, chống khuôn mẫu

| Kỹ thuật | Bài gốc và trạng thái nguồn | 2×T4, 8B | Bằng chứng |
|---|---|---|---|
| Diễn đạt lại có giữ đáp án | MetaMath, arXiv 2309.12284, đã mở: ICLR 2024 Spotlight; viết lại câu hỏi từ chuỗi đã có; MetaMath-7B 66,4% GSM8K. Back-translation có kiểm đáp án: chưa kiểm, không có nguồn đã mở. | Nên dùng bộ viết lại xác định (luật) vì ta có đồ thị gốc nên nhãn bất biến theo cấu tạo; diễn đạt lại bằng LLM chỉ khi qua vòng kiểm "đọc lại ra cùng cạnh". | Toán; ở ta chính là bài toán độ phủ câu ghép. |
| Dữ liệu đối ngẫu phản thực | Kaushik, Hovy, Lipton, arXiv 1909.12434, đã mở: ICLR 2020. Người sửa tối thiểu để đổi nhãn; huấn luyện trên gốc cộng đối ngẫu ít nhạy với tín hiệu giả hơn. | Ta tạo cặp đối ngẫu bằng chương trình (đổi một cạnh) và nhãn do engine tính, không cần người. | Phân loại văn bản. |
| Dữ liệu tiên đề tổng hợp | Axiomatic training, arXiv 2407.07612 (theo H3, không ghi venue): Llama-3-8B-Instruct tinh chỉnh trên dữ liệu tiên đề tăng Corr2Cause và CLEAR. | Gần nhất với hướng của ta ở 8B. | Nhân quả. |
| Giới hạn khuôn mẫu | Caliper, arXiv 2606.04915 (theo H3): đổi tên biến CLadder mất 7,6 đến 27,0 điểm ở 3,8B đến 14B. Procedural generation, arXiv 2610.38100 (theo H3): bộ sinh CLadder có khuôn mẫu bề mặt dự đoán được. | Hai phép thử (đổi tên, đổi cấu trúc) phải nằm trong bộ đo. | Nhân quả, zero-shot. |
| Thưởng nhân quả trong RL | CE-PO, arXiv 2509.23095, đã mở, không ghi venue: thêm thưởng nhất quán nhân quả; +5,49% trung bình trên bốn bộ; trang không nêu CLadder hay cỡ mô hình. GC2PO, arXiv 2602.06475 (theo E, không có CLadder). | Chưa dùng, chỉ là tiền lệ gần cho "thưởng nhất quán". | Chung, không phải định danh. |

## 3. Rút ra từ khảo sát cho bài toán của ta

1. Phần lớn bằng chứng RLVR là toán và mã; hai bài RL nhân quả (CauGym, RLCausal) dùng thưởng đáp án thuần trên nhãn từ bộ dữ liệu, không có thưởng cấp bước và không dùng engine định danh làm bộ kiểm. Khoảng trống này là chỗ phương án A đứng, nhưng tính mới phải nói thận trọng (mục 5.9).
2. Với nhãn nhị phân (50% đoán mò) và câu đúng kèm bước sai (mục 1), thưởng cấp đáp án giữ lại chuỗi sai; vì vậy lọc cấp bước (giữ chuỗi mà mọi bước xác minh được) là phần thay đổi có nội dung.
3. Ở ngân sách 2×T4, RL trực tuyến không có nguồn nào chứng minh chạy được ở 8B; expert iteration và DPO ngoại tuyến là con đường thực tế. RAFT++ ngang GRPO ở bốn mẫu mỗi prompt (số theo E) là lý do chấp nhận.
4. Bài của Yue và cộng sự (đã mở) và Spurious Rewards (theo E) buộc mọi bậc ablation có đối chứng cùng chi phí: lọc ngẫu nhiên hoặc thưởng ngẫu nhiên.
5. Khoảng cách hạt giống 26,8 điểm ở R82 và dải 77 đến 85 ở R83 lớn hơn mọi hiệu ứng ngưỡng +3 mà các bài trên báo; ngưỡng đăng ký ở đây là +5 trên tập đủ lớn và +8 trên backadj CLadder (xem 4.4).

## 4. Phê bình khuôn mẫu và cách đo (dùng chung cho cả hai phương án)

### 4.1 Những cách mô hình có thể đạt điểm CLadder mà không suy luận

1. Lối tắt bề mặt: bộ phân loại bề mặt đạt 90,9% ở ate, 100% ở collider_bias (mục 1). Tăng ở các loại này không có giá trị chứng minh.
2. Quy tắc đúng học thẳng từ đáp án: `ans` Llama đạt backadj 78,2 ở đồ thị chưa thấy. Đây có thể là phân loại đồ thị đúng theo cấu hình cạnh (hợp lệ nhưng không phải thủ tục), nên cần thử với đồ thị lớn hơn, nhiều biến hơn, và có phép đổi cạnh.
3. Bộ sinh và engine do cùng một nhóm viết: sự đồng ý 1400 trên 1400 không phải bằng chứng độc lập về CLadder. Nhãn vàng CLadder là bằng chứng độc lập; cổng bộ sinh v3 trong `proposal_r85` (khớp 1580 câu backadj) là cần thiết.
4. Chuỗi suy diễn có thể là trang trí: mô hình viết danh sách cạnh nhưng đáp án không phụ thuộc vào nó (mục 1: độ đúng 88,1% khi cạnh sai ở Qwen3-8B ate).
5. Mất tổng quát khi đổi cách viết (Caliper) và khi đổi cấu trúc.

### 4.2 Bộ đánh giá dựng trên CPU, nhãn từ engine, không cần GPU để xây

| Mã | Tập | Đo gì | Sàn |
|---|---|---|---|
| E1 | CLadder 1100 câu hiện có, theo loại, backadj là thước chính, ate/ett/collider chỉ mô tả | Chuyển giao sang đồ thị chưa thấy | backadj sàn bề mặt 50,4; ate 90,9 |
| E2 | CLadder viết lại bằng luật: câu nêu cạnh tách thành một cạnh một câu, gộp thành câu ghép, chuyển bị động, đổi tên biến thành từ vô nghĩa, đảo thứ tự câu; nhãn giữ vì đồ thị và số liệu lấy từ đặc tả vàng | Bất biến theo diễn đạt trên văn bản thật gần nhất | như E1; chênh lệch E2 so với E1 đo độ dựa vào bề mặt |
| E3 | Tập tổng hợp có đồ thị chưa thấy và kiểu diễn đạt chưa thấy (huấn luyện trên một số bộ viết câu, kiểm trên bộ còn lại: "leave-realizer-out") | Tổng quát theo diễn đạt, tránh vòng tròn với bộ sinh | 50% nhị phân, kèm bộ phân loại bề mặt leave-graph-out (hiện 51,5 đến 59,2) |
| E4a (thước chính) | Cặp đổi cạnh dựng từ văn bản CLadder: lấy câu backadj thật, sửa câu nêu cạnh (thêm hoặc bỏ một cạnh) theo khuôn câu của chính đồ thị đó, tính lại nhãn bằng engine, chỉ giữ cặp có nhãn đổi. CLadder có 1580 câu backadj, cân bằng 790 yes và 790 no, 158 câu mỗi đồ thị, 47 câu chuyện (đã đếm trong phiên này). Mô hình không huấn luyện trên CLadder nên toàn bộ 1580 câu đều dùng được | Độ đúng của cặp (đúng cả hai) trên văn bản thật gần nhất; công suất: mục tiêu 400 đến 800 cặp, cụm theo câu chuyện | ngẫu nhiên 25%; mô hình chỉ dựa vào văn bản và số liệu đưa cùng đáp án cho hai câu: 0% khi nhãn đổi |
| E4b | Cặp đối ngẫu tương tự trên tập tổng hợp (đồ thị và kiểu diễn đạt chưa thấy); thêm cặp ate khi bổ sung nhân tố gây nhiễu đổi dấu | Thứ cấp; vòng tròn với bộ sinh nên không dùng làm thước chính | như E4a |
| E5 | Cặp bất biến: hai cách viết cùng đồ thị và số liệu | Nhất quán diễn đạt | ngẫu nhiên 50% nhất quán; mô hình hằng số cũng 100%, nên chỉ đọc cùng E4a |
| E6 | Can thiệp lên chuỗi: dùng chuỗi của chính mô hình, xóa một cạnh trong danh sách cạnh, ép tiếp tục (teacher forcing) và đo đáp án có đi theo đáp án engine tính trên đồ thị bị xóa không | Chuỗi có được dùng hay chỉ trang trí | cùng dạng phép thử "propagate/repair" của các Round 52 đến 57 trong repo |
| E7 | Số liệu bước: tỷ lệ danh sách cạnh đúng hoàn toàn, tỷ lệ đường back-door đúng, tỷ lệ tập điều chỉnh đúng, bước sai đầu tiên | Chẩn đoán | baseline mục 1 (cạnh đúng backadj: 41,7% Qwen3-8B, 61,5% Llama) |
| E8 | Bộ không nhân quả nhỏ (độ đúng hội thoại chung, đã đề xuất ở R85) | Quên | gốc ± 1 điểm |

### 4.3 Báo cáo trung thực
Mỗi con số kèm sàn đoán mò, số mục, khoảng tin cậy cụm (theo câu chuyện cho CLadder, theo đồ thị cho tập tổng hợp), và tách theo đồ thị. Không gộp ate, ett, collider_bias vào chỉ số chính.

### 4.4 Công suất và ngưỡng
Trên 1100 câu CLadder có 165 backadj và 133 ate (theo số mục trong run R83 và R84). Với 165 mục, sai số chuẩn của độ đúng một cánh tay khoảng 3,5 điểm và sai số chuẩn của hiệu ghép cặp khoảng 4 điểm, nên hiệu +5 trên backadj CLadder không phân biệt được với nhiễu; chỉ hiệu từ khoảng +8 trở lên có thể mang cận dưới khoảng tin cậy trên 0, và đó là trước khi tính nhiễu hạt giống (26,8 điểm giữa hai hạt giống ở R82). Vì vậy: (a) giả thuyết chính được đăng ký trên E4a (cặp đổi cạnh dựng từ 1580 câu backadj CLadder, 400 đến 800 cặp, cụm theo 47 câu chuyện), ngưỡng +5 trên trung bình ba hạt giống ghép cặp theo dòng huấn luyện (mục 5.4); E3 và E4b (tổng hợp, tự nhiên vòng tròn với bộ sinh) là thứ cấp; (b) backadj của 1100 câu CLadder chỉ mang ngưỡng +8 và là mô tả; (c) cánh tay không có ba hạt giống chỉ báo cáo mô tả với khoảng bootstrap mục, và không dùng để kết luận hiệu ứng. Dựng E4a cần một bộ viết câu theo khuôn CLadder cho mười đồ thị (câu nêu cạnh cố định theo đồ thị), việc CPU, và phải qua kiểm: nhãn engine cho câu gốc khớp nhãn vàng trên 100% trong 1580 câu.

## 5. Phương án A: Exact-Step Preference (ESP), DPO theo bước với bộ kiểm cấp bước chính xác của engine

### 5.1 Ý tưởng
Engine định danh vừa là trình giải vừa là bộ kiểm từng bước của chuỗi suy diễn: danh sách cạnh (so khớp tập cạnh với đặc tả), liệt kê đường back-door (so khớp tập đường), tập điều chỉnh hợp lệ (engine), công thức ước lượng được chọn, và phép tính số học (tính lại). Từ đó xác định chính xác bước sai đầu tiên của mỗi chuỗi do mô hình sinh, kèm cờ "có hậu quả" (lỗi đó làm đổi tập đường back-door, tập điều chỉnh hợp lệ hoặc đáp án engine tính từ chuỗi), vì cổng 0 cho thấy phần lớn sai lệch cạnh vô hại. Khác với Step-DPO, Math-Shepherd và PRM800K (nhãn bước do mô hình hoặc người hoặc mô phỏng), nhãn bước ở đây là chính xác và rẻ, và bước đúng thay thế bước sai lấy thẳng từ engine (không cần may mắn lấy được mẫu đúng cùng tiền tố).

### 5.2 Vòng lặp (ai sinh, ai kiểm, ai cập nhật)
1. Sinh bài (CPU): bộ sinh v3 (câu ghép, câu đơn, bị động, đảo thứ tự, tên vô nghĩa, câu gây nhiễu, đồ thị 4 đến 7 biến, nhiều loại truy vấn). Dùng đồ thị không đẳng cấu với mười đồ thị CLadder cho phần huấn luyện, giữ nguyên quy tắc R82.
2. Khởi tạo π0: SFT trên chuỗi engine của bộ sinh v3 (bậc R2 của thang; đây là bậc baseline bắt buộc).
3. Sinh mẫu (GPU, một lần cho mỗi hạt giống): mỗi π0_s (s = 0, 1, 2) viết K = 4 chuỗi ở nhiệt độ 0,8 cho khoảng 1000 bài mới; R5_s tiếp tục từ R2_s và dùng mẫu của R2_s, nên hiệu R5 trừ R2 ghép cặp theo dòng huấn luyện (nhiễu hạt giống SFT 26,8 điểm ở R82 không lẫn vào hiệu). Một engine vLLM fp16 hai T4 phục vụ ba adapter cùng lúc (`enable_lora`), nên chỉ một lần khởi động. vLLM fp16 chia tensor parallel hai T4 với adapter gộp (rủi ro: adapter học trên NF4 gắn lên cơ sở fp16 lệch nhẹ; kiểm bằng cách so độ đúng 200 câu hai đường nạp trước khi dùng). Lưu nguyên văn dạng `.gz` kèm prompt và mô hình, theo CLAUDE.md mục 3e.
4. Kiểm (CPU, mọi biến thể chạy lại không tốn GPU): bộ kiểm cấp bước trả về chỉ số bước sai đầu tiên và loại lỗi (đọc cạnh, đường back-door, tập điều chỉnh, quy tắc cuối, số học).
5. Dựng cặp: với mỗi chuỗi có bước sai đầu tiên ở bước k, bị loại = tiền tố đúng (các bước nhỏ hơn k) cộng bước sai k; được chọn = tiền tố đó cộng bước k đúng do engine viết (cùng định dạng với dữ liệu SFT), và phần còn lại của chuỗi đúng; ngoài ra cặp theo lỗi tổng hợp "bỏ đúng một cạnh của câu ghép" để phủ lỗi đã quan sát. Chuỗi hoàn toàn đúng (cả bước) được dùng như mẫu được chọn cho chuỗi sai của cùng bài khi có.
6. Cập nhật (GPU): QLoRA tiếp từ π0, mục tiêu DPO trên token của bước k trở đi (β = 0,1) cộng số hạng NLL trên chuỗi được chọn (như Iterative RPO, đã mở). Log-xác suất tham chiếu tính trước một lần trong bước dựng cặp, nên bước huấn luyện không giữ hai bản mô hình.
7. Tối đa hai vòng (π1 sinh lại từ bài mới); lợi ích kỳ vọng ở vòng đầu (ReST-EM theo E).

Suy luận: chỉ mô hình, không engine, không JSON. Cơ sở và chuỗi giữ nguyên định dạng suy diễn của R82.

### 5.3 Thành phần mới so với "SFT trên chuỗi do engine sinh"
1. Nhãn bước chính xác và định vị lỗi đầu tiên thay cho nhãn đáp án.
2. Bước sửa do engine viết làm "chosen", nên mọi chuỗi sai đều tạo được cặp (không cần mẫu đúng cùng tiền tố).
3. Mô hình được huấn luyện trên lỗi của chính nó (on-policy) thay vì chỉ trên lời giải vàng; đây là chỗ SFT không phủ được lỗi tự sinh.
4. Bộ âm tổng hợp nhắm vào lỗi đọc cạnh quan sát được, và chỉ lấy lỗi có hậu quả làm bước bị loại (lỗi vô hại không tạo cặp).

### 5.4 Thang ablation (theo mô hình; ưu tiên Qwen3-8B vì còn chỗ tăng và có quên, nhân bản Llama cho R2 và R5)
| Bậc | Cấu hình | Câu hỏi | Hạt giống |
|---|---|---|---|
| R0 | Mô hình gốc, cùng harness | Mốc sạch | 1, đã có |
| R1 | SFT trên bộ sinh v2 (R83, R84) | Mốc hiện có | đã có |
| R2 | SFT trên bộ sinh v3 | Độ phủ diễn đạt đủ chưa; baseline mà tín hiệu phải vượt | 3 |
| R3 | R2 cộng DPO cấp đáp án (cặp chuỗi đúng đáp án so với sai đáp án, cùng bể mẫu) | Giá trị của nhãn bước so với nhãn đáp án | 1 |
| R4 | R2 cộng RFT lọc theo đáp án (SFT trên chuỗi đúng đáp án) và R4' lọc ngẫu nhiên cùng số mẫu | Đối chứng cùng chi phí; tách học định dạng khỏi học từ tín hiệu | 1 mỗi cánh |
| R5 | R2_s cộng ESP, tiếp từ R2_s và dùng mẫu của R2_s (phương án chính) | Hiệu ứng chính, đo bằng hiệu ghép cặp R5_s trừ R2_s rồi lấy trung bình | 3 |
| R6 | R5 với vị trí lỗi xáo trộn (bước bị đặt sai chỗ) hoặc không có "chosen" do engine viết | Định vị và bước sửa có cần | 1 mỗi cánh |
| R7 (tùy chọn) | R5 vòng hai | Có tăng thêm ở vòng sau | 1 |

### 5.5 Cổng và giả thuyết (để đăng ký trước khi chạy)
- Cổng faithfulness (CPU, trước R5): chạy engine trên đồ thị và tập phương pháp mô hình tự viết trong chuỗi R83 và R84 đã lưu (cần ánh xạ tên biến giữa chuỗi và đặc tả vàng); đo tỷ lệ đáp án khớp engine(đồ thị tự đọc) so với engine(đồ thị vàng) khi hai kết quả khác nhau. Phép xấp xỉ ở mục 1 (độ đúng 29,2% và 49,0% khi lỗi đổi đường back-door) gợi ý chuỗi được dùng ở backadj; cổng này là phép đo thật. Ngưỡng dừng: nếu đáp án khớp engine(đồ thị vàng) nhiều hơn engine(đồ thị tự đọc) khi hai khác nhau, chuỗi là trang trí và A đóng ở backadj; ate được loại khỏi A vì sàn bề mặt 90,9% và độ đúng không phụ thuộc cạnh.
- Cổng CPU 1: bộ sinh v3 qua kiểm khớp nhãn vàng 1580 câu backadj (100%), bộ phân loại bề mặt leave-graph-out dưới 55%, và đo lại tỷ lệ danh sách cạnh đúng trên CLadder-viết-lại sau khi có π0 (nhưng đó cần GPU nhỏ).
- Cổng 2 sau R2: nếu R2 đã đạt danh sách cạnh đúng hoàn toàn ≥ 95% trên E2 và độ đúng cặp E4a ≥ 90%, độ phủ diễn đạt đã đủ, A đóng và kết quả được báo là "sửa độ phủ giải quyết lỗi", không có đóng góp tín hiệu. Đây là kết quả âm hợp lệ.
- H-A1 (chính): trung bình ba cặp (R5_s trừ R2_s), độ đúng cặp E4a (cặp đổi cạnh dựng từ CLadder backadj) ≥ +5,0, cận dưới khoảng tin cậy cụm câu chuyện > 0.
- H-A1b (thứ cấp): cùng phép tính trên E4b (đồ thị và kiểu diễn đạt tổng hợp chưa thấy) ≥ +5,0.
- H-A2: độ đúng cặp E4a của R5_0 trừ R3 (DPO cấp đáp án) ≥ +3,0 trên một hạt giống, mô tả vì R3 không đủ hạt giống; chỉ kết luận nếu H-A1 đạt.
- H-A3: E7, tỷ lệ chuỗi không có lỗi cạnh có hậu quả (theo định nghĩa mục 1) trên E2, R5 trừ R2 ≥ +5,0 điểm; tỷ lệ danh sách cạnh đúng hoàn toàn chỉ báo cáo mô tả vì phần lớn lỗi cạnh vô hại.
- H-A4 (đối chiếu CLadder): backadj E1 trung bình ba hạt giống, R5 trừ R2 ≥ +8,0, cận dưới theo cụm câu chuyện > 0; ate, ett, collider_bias chỉ mô tả.
- H-A5 (quên): E8 của R5 không thấp hơn R2 và không thấp hơn gốc quá 1 điểm (mục tiêu chính cho Qwen3-8B, vì R83 mất 8 đến 10 điểm).
- H-A6 (E6): R5 có tỷ lệ đáp án đi theo chuỗi bị can thiệp cao hơn R2 và R3 ít nhất +10, mô tả.
- Quy tắc đọc viết trước: H-A1 không đạt thì dừng, kết quả âm; H-A1 đạt và R4' (lọc ngẫu nhiên) bằng R4 thì mức tăng chủ yếu do học định dạng; H-A1 đạt và R6 bằng R5 thì chỉ tính đóng góp của bước sửa do engine viết, không phải việc định vị.

### 5.6 Chi phí GPU (ước lượng, cần pilot)
Số đo của repo (R84, Llama, kernel `hgcd-causal-u`): huấn luyện 250 bước 2000 mục 67,7 phút; đánh giá bằng sinh HF trên 1100 câu CLadder mất 48,7 phút (70,7 đến 119,4 phút) và 400 mục tổng hợp mất 7,1 phút, tức khoảng 2,7 giây mỗi mục. Kernel một cánh tay vì vậy khoảng 2,1 giờ, trong đó gần một nửa là đánh giá. Hệ quả: nếu mỗi cánh tay đánh giá khoảng 2200 mục (800 sinh cho E4a, 300 E2, 300 E3, 800 E4b), HF tốn khoảng 1,7 giờ mỗi cánh, và 10 cánh tay là khoảng 17 giờ T4.

Phương án chi phí chính: gộp mọi adapter vào một lần khởi động vLLM fp16 hai T4 với `enable_lora` (CLAUDE.md mục 3e), dùng cho cả sinh mẫu và đánh giá. Thông lượng của vLLM trên T4 chưa đo (giả định 400 đến 800 token mỗi giây), nên pilot đo trước. Ước lượng cho Qwen3-8B, tính theo giờ kernel (mỗi kernel hai T4, một cánh huấn luyện mỗi T4):
- SFT v3 ba hạt giống (R2): 1,8 giờ mỗi cánh, hai kernel, khoảng 3,6 giờ.
- Sinh mẫu ba dòng (mỗi dòng 1000 bài × 4 chuỗi × 450 token, tổng 5,4 triệu token): khoảng 2 đến 4 giờ cho một kernel vLLM.
- ESP và đối chứng, 7 cánh (R5 × 3, R3, R4, R4', R6), mỗi cánh 2 giờ (khoảng 4 đến 6 giây mỗi cặp, 1000 đến 1500 cặp hai lượt; giả định): bốn kernel, khoảng 8 giờ.
- Đánh giá 10 adapter trong một kernel vLLM: khoảng 2 giờ nếu thông lượng giả định đúng; nếu phải quay lại sinh HF thì khoảng 8,5 giờ kernel.
- Tổng: khoảng 16 đến 18 giờ kernel (vLLM), khoảng 23 giờ nếu phải đánh giá bằng HF; cộng pilot 2 giờ. Nhân bản Llama (R2 và R5, một hạt giống) thêm khoảng 6 đến 7 giờ. Như vậy cả hai họ cần khoảng 26 đến 32 giờ kernel, xấp xỉ toàn bộ quota còn lại của một tài khoản (khoảng 27 giờ): làm Qwen3-8B trước, chỉ làm Llama khi Qwen3-8B đạt H-A1.

### 5.7 Rủi ro
1. Bộ sinh v3 có thể đã đủ (cổng 2). Đây là rủi ro lớn nhất và đã được đưa thành cổng.
2. Lỗi đúng-đáp-án-nhưng-sai-bước không đổi đáp án (mục 1), nên tín hiệu cấp bước có thể trừng phạt chuỗi vô hại; cần ghi riêng bước "cạnh thiếu nhưng không nằm trên đường back-door" và thử thang trọng số thấp hơn.
3. DPO có thể giảm xác suất cả chosen lẫn rejected; số hạng NLL và β nhỏ giảm rủi ro này (Iterative RPO).
4. Nhiễu hạt giống lớn; mọi kết luận qua trung bình ba hạt giống và E4a, E3 số mục lớn.
5. Thông lượng vLLM và thời gian mỗi cặp là giả định.
6. Học khuôn mẫu: nếu R5 tăng ở E3 nhưng không tăng ở E2 hay CLadder, kết luận là học khuôn mẫu của bộ sinh, ghi như kết quả âm.

### 5.8 Điều thật sự chưa thấy ở tiền lệ gần nhất (thận trọng)
Tiền lệ gần nhất: Step-DPO (arXiv 2406.18629, đã mở abs) cho tối ưu ưa thích theo bước nhưng với nhãn bước không chính xác và miền toán; Math-Shepherd (2312.08935) và PRM800K (2305.20050) cho nhãn bước bằng mô phỏng hoặc người; Iterative RPO (2404.19733) cho NLL cộng DPO; CauGym (2602.06337) và RLCausal (2512.20760) cho RL nhân quả với thưởng đáp án; CIVeX (2605.09168) cho cổng định danh ở thời điểm thực thi chứ không phải tín hiệu huấn luyện. Điều có thể tuyên bố, nếu thang ablation ủng hộ: dùng bộ kiểm định danh nhân quả chính xác làm nhãn bước cho giám sát ưa thích theo bước, đã cho mô hình 8B, cùng phép đo cặp đối ngẫu. Không tuyên bố tính mới thuật toán; cũng không tuyên bố "chưa ai làm", chỉ "khảo sát này không tìm thấy bài như vậy" (một câu tìm kiếm web cho kết luận tương tự).

## 6. Phương án B: Twin-Consistent Frontier Expert Iteration (TFC-EI)

### 6.1 Ý tưởng
Hai phần: (i) đơn vị thưởng là cặp đối ngẫu đổi nhãn: một bài và biến thể chỉ khác một cạnh nhưng có nhãn engine ngược lại; chỉ mẫu mà mô hình giải đúng cả hai (và bước đọc cạnh đúng) mới được giữ, nên mô hình dựa vào khuôn mẫu văn bản có thưởng bằng 0 theo cấu tạo; (ii) chương trình học tự động trên các núm của bộ sinh (cỡ đồ thị, số nhân tố gây nhiễu, trung gian, kiểu diễn đạt, câu gây nhiễu, tên biến) bằng bộ điều khiển chọn bucket có tỷ lệ đúng gần 0,5 (ưu tiên p(1−p), như Foster và cộng sự và Bae và cộng sự), thay vì LLM đề bài (Absolute Zero, R-Zero) vì nhãn của ta tính bằng engine và núm của bộ sinh có ý nghĩa nhân quả.

### 6.2 Vòng lặp
1. Bộ sinh v3 với các núm θ; bộ tạo đối ngẫu thêm hoặc bớt một cạnh (chỉ giữ cặp mà engine tính nhãn khác nhau) và bộ tạo bất biến (viết lại, giữ nhãn).
2. π0 = SFT bộ sinh v3 (R2 giống phương án A).
3. Thăm dò (GPU, một lần, khoảng 1,5 giờ): 24 bucket × 60 bài × K = 4 chuỗi để ước lượng tỷ lệ đúng từng bucket (khoảng 5760 chuỗi, 2,6 triệu token; giả định). Lưu gz.
4. CPU: bộ điều khiển dựng phân phối lấy mẫu ∝ p̂(1−p̂) cộng thăm dò (UCB); sinh 1500 cặp đối ngẫu theo phân phối đó. GPU sinh K = 4 chuỗi mỗi bài trong cặp.
5. CPU: giữ bài có nhóm lẫn (0 < tỷ lệ đúng < 1, như Reinforce-Rej và lấy mẫu động của DAPO); phần thưởng nhị phân r = 1 nếu chuỗi đúng đáp án, danh sách cạnh đúng, và bài đối ngẫu của nó cũng có ít nhất một chuỗi đúng thỏa cùng điều kiện; ngược lại 0.
6. GPU: cập nhật bằng SFT trên chuỗi r = 1 (RFT) và tùy chọn KTO trên chuỗi r = 0 (KTO chỉ cần nhãn nhị phân mong muốn hay không, không cần cặp; đã mở: ICML 2024).
7. Tối đa hai vòng.

### 6.3 Thành phần mới so với "SFT trên chuỗi do engine sinh"
Thưởng cặp đối ngẫu; chương trình học theo ngưỡng khả học trên núm cấu trúc và diễn đạt; sử dụng nhãn nhị phân hai phía (KTO) từ bộ kiểm.

### 6.4 Thang ablation
| Bậc | Cấu hình | Câu hỏi | Hạt giống |
|---|---|---|---|
| B0 | Gốc | Mốc | có |
| B1 | SFT v3 phân phối núm đều (= R2) | Baseline bắt buộc | 3 |
| B2 | B1 cộng RFT lấy mẫu đều, lọc đáp án | Giá trị của tự huấn luyện thuần | 1 |
| B3 | B1 cộng RFT theo chương trình khả học, lọc đáp án | Giá trị của chương trình học | 1 |
| B4 | B3 cộng điều kiện đối ngẫu và đọc cạnh đúng (phương án chính) | Giá trị của thưởng đối ngẫu | 3 |
| B5 | B4 cộng KTO trên chuỗi r = 0 | Nhãn âm | 1 |
| B6 | B4 với "đối ngẫu" là bản viết lại giữ nhãn (không đổi nhãn) | Đối ngẫu đổi nhãn có là thành phần tác động | 1 |
| B7 | B3 với thứ tự chương trình đảo (ưu tiên bài dễ nhất) | Chương trình đúng hướng | 1 |

### 6.5 Giả thuyết
- Cổng CPU: bộ tạo đối ngẫu đổi đúng nhãn engine cho 100% cặp được giữ; bộ phân loại bề mặt không đưa nhãn cặp đúng cả hai trên 5%.
- Cổng sau B1: nếu tỷ lệ đúng của B1 trên các bucket đều ≥ 90%, không có biên khả học, và B đóng (cùng loại cổng với A).
- H-B1: độ đúng cặp E4a, trung bình ba cặp (B4_s trừ B1_s), mỗi B4_s tiếp từ B1_s và dùng mẫu của B1_s như quy tắc ghép cặp của A, ≥ +5, cận dưới cụm câu chuyện > 0.
- H-B2: B3 trừ B2 ≥ +3 ở độ đúng E3 (cùng số mẫu); mô tả vì ba bậc một hạt giống.
- H-B3: B4 trừ B3 ≥ +5 ở độ đúng cặp E4a; B4 trừ B6 ≥ +3 (một hạt giống, mô tả).
- H-B4: backadj E1 B4 trừ B1 ≥ +8, cận dưới cụm câu chuyện > 0.
- H-B5: quên E8 như H-A5.

### 6.6 Chi phí
Thăm dò 1,5 giờ; mỗi vòng sinh khoảng 1,5 giờ và huấn luyện 1 đến 1,5 giờ mỗi cánh; hai vòng, năm cánh chính (B2, B3, B4×3 hạt giống) cộng đối chứng; đánh giá chung một kernel vLLM đa adapter như ở 5.6 (đo HF 2,7 giây mỗi mục nếu phải dùng); tổng khoảng 16 đến 20 giờ kernel cho một mô hình (giả định), tương đương A. Không đủ cho cả hai phương án đầy đủ trên cùng quota; nếu muốn cả hai, chạy B với một hạt giống mỗi cánh sau khi A cho kết quả.

### 6.7 Rủi ro
1. Sau SFT v3 có thể không còn biên khả học (cổng).
2. Đối ngẫu do bộ tạo có thể chứa dấu vết tạo cặp (câu sửa nằm cuối, v.v.); phải xáo vị trí câu và đo bộ phân loại bề mặt trên cặp.
3. Thưởng cặp làm giảm mật độ mẫu (cần cả hai bài đúng), nên có thể cần K = 8.
4. Chương trình học tăng độ khó có thể làm tăng quên (Qwen3-8B): theo dõi E8.
5. Cả hai bài của cặp dùng cùng đồ thị gốc: đối ngẫu không thay cho đồ thị thật chưa thấy; E1 và E2 vẫn bắt buộc.

### 6.8 Điều có thể tuyên bố
Tiền lệ gần nhất: Foster và cộng sự (2502.12272) và Bae và cộng sự (2504.03380) cho chương trình theo khả học ở toán; Absolute Zero (2505.03335) và R-Zero (2508.05004) cho tự đề bài; Kaushik và cộng sự (1909.12434) cho dữ liệu đối ngẫu phản thực do người sửa; Axiomatic training (2407.07612, theo H3) cho dữ liệu nhân quả tổng hợp ở 8B. Điều có thể tuyên bố, thận trọng: đơn vị thưởng theo cặp đối ngẫu do engine định danh gán nhãn tự động, kèm chương trình học theo núm cấu trúc, cho nhân quả; không tuyên bố tính mới thuật toán.

## 7. So sánh và khuyến nghị

| Tiêu chí | A (ESP) | B (TFC-EI) |
|---|---|---|
| Bằng chứng nền trong repo | Có (cổng 0: lỗi cạnh có hậu quả ở 19 đến 22% chuỗi backadj, hai đồ thị có lỗi hai bước) | Gián tiếp (bất biến diễn đạt, E4a chưa có số nền) |
| Thành phần có thể loại bằng ablation | Có (R3, R4, R4', R6) | Có (B2, B3, B6, B7) |
| Phụ thuộc vào có biên khả học sau SFT v3 | Có (cổng 2) | Có, nặng hơn |
| Rủi ro kỹ thuật | Thông lượng DPO, vLLM adapter | Thưởng cặp thưa, dấu vết tạo cặp |
| Quota (giả định) | khoảng 16 đến 23 giờ kernel cho Qwen3-8B, 26 đến 32 cho hai họ | khoảng 16 đến 20 giờ kernel một mô hình |
| Mức mới | Giám sát bước chính xác bằng engine định danh | Thưởng cặp đối ngẫu và chương trình học theo núm |

Khuyến nghị: làm A, có điều kiện vào cổng 2 và cổng faithfulness, và đưa bộ đo E2 đến E7 (đặc biệt E4a, cặp đổi cạnh dựng từ chính văn bản CLadder) vào làm thước chung cho cả hai, vì đó là phần trả lời trực tiếp câu hỏi "học khuôn mẫu hay thủ tục". Thứ tự: (1) CPU: bộ sinh v3, bộ kiểm cấp bước có cờ hậu quả, bộ tạo E2 và E4a (qua kiểm khớp nhãn vàng), cổng faithfulness thật, dựng lại cổng 0 với `tools/gate0_steps.py`; (2) pilot GPU không quá 2 giờ: SFT v3 một hạt giống trên Qwen3-8B, đo cổng 2 (ESP có còn chỗ tăng) và đo thông lượng vLLM và thời gian mỗi cặp DPO; (3) nếu cổng 2 qua, chạy R2, R3, R4, R4', R5, R6 theo ghi trong 5.4; (4) B chỉ mở nếu A đạt H-A1 và quota tuần còn, hoặc nếu cổng 2 cho thấy biên khả học nằm ở các núm cấu trúc chứ không phải ở bước đọc. Nếu cổng 2 đóng cả hai (sửa độ phủ đã đủ), báo cáo như kết quả âm có công suất và chuyển luận điểm sang chẩn đoán lỗi đọc cấu trúc cộng bộ đo cặp đối ngẫu, phù hợp mục 6 của `proposal_r85_architecture.md` (bài phân tích ở hội nghị nhỏ hơn).

Điều cần làm trước khi đăng ký ở REVIEW.md: phải có agent sonnet hoặc opus đánh giá tính phù hợp (CLAUDE.md mục 3 bước 2); phải thêm bộ thứ hai ngoài CLadder (proposal_r85 mục 6), vì cả A lẫn B đều không tự tạo ra tính tổng quát ngoài văn bản CLadder và bộ sinh của ta.

## 8. Mục chưa kiểm
Cách Step-DPO định vị bước sai (chưa đọc toàn văn); số liệu CauGym theo E (0,935 GRPO, 0,702 SFT, 0,524 DPO, 0,574 KTO, CLadder 0,577 lên 0,719) lấy từ E, trang abs đã mở chỉ nêu mức 93,5% CaLM ở 14B; venue ACL Findings 2026 của CauGym chưa kiểm (kết quả tìm kiếm có một đường dẫn ACL Anthology nhưng tôi không xác nhận nó là bài này); RAFT++, Spurious Rewards, Reasoning Gym, Enigmata, Logic-RL, DeepSeekMath, DeepSeek-R1, Tulu 3, PRM800K, DoVerifier, Axiomatic training, Caliper, Procedural generation, GC2PO: theo H3 hoặc E, chưa mở lại; back-translation có kiểm đáp án: chưa có nguồn; thông lượng vLLM trên T4, thời gian mỗi cặp DPO, khả năng GRPO QLoRA 8B trên T4: giả định chưa đo; tỷ lệ "câu đúng kèm cạnh sai" ở mục 1 là cận trên của đúng do may vì đẳng cấu có nhãn vai trò khoan dung và cạnh thiếu có thể vô hại.
