# I1: Kiến trúc và tham số nội tại để LLM tính cấu trúc nhân quả trong trọng số, và hai phương án đề xuất

Ngày viết: 17/12/2026. Trạng thái: đề xuất, chưa đăng ký giả thuyết trong REVIEW.md, chưa chạy GPU, chưa dùng token. Mọi con số chi phí GPU là ước lượng từ thời gian đã đo ở Round 83 và 84 (một hạt giống trace 250 bước khoảng 54 đến 68 phút trên một T4), chưa đo cho kiến trúc mới.

Quy ước kiểm nguồn. "Mở I1" nghĩa là tôi đã mở trang arXiv abstract trong phiên này và đối chiếu tiêu đề, tác giả, dòng Comments. "Theo H2" nghĩa là bài đã được mở ở `H2_architecture_and_added_parameters.md`, không mở lại. "Qua tìm kiếm" nghĩa là chỉ thấy trong kết quả tìm kiếm. "Chưa kiểm" là chưa thấy ở đâu cả. Trang abstract hầu như không có số tham số, nên mọi nhận định về khả thi trên T4 là suy luận của tôi, không phải số liệu của bài.

## 1. Hai ràng buộc cứng dùng để lọc kỹ thuật

Ràng buộc sử dụng. Lúc suy luận không có engine, không JSON và không đồ thị dựng sẵn. Kỹ thuật nào cần đồ thị ở đầu vào chỉ được làm teacher khi huấn luyện, không được là phần của kiến trúc suy luận. Hệ quả: GraphToken, GraphGPT, LLaGA, G-Retriever (bộ mã hóa đồ thị cộng soft prefix) bị loại làm kiến trúc suy luận, vì chúng nhận đồ thị đã có. Muốn dùng chúng phải có bộ mã hóa văn bản sang đồ thị, mà đúng bước đọc đồ thị từ câu văn là chỗ hệ hiện tại hỏng (chẩn đoán 17/12: mất cạnh `V1->Y` khi câu nêu hai cạnh).

Ràng buộc phần cứng. Hai T4 16 GB, fp16 (không bf16), QLoRA NF4, mô hình 8B, ngữ cảnh ngắn, mỗi kernel vài giờ. Kỹ thuật đòi tiền huấn luyện từ đầu hoặc hàng tỷ token (recurrent depth của Geiping, memory layers) bị loại. Kỹ thuật chỉ chứng minh ở cỡ khoảng 1B (retrofitted recurrence) hoặc GPT-2 (Coconut, CODI) không được xem là khả thi cho 8B nếu chưa có pilot.

## 2. Bảng kỹ thuật (2022 đến 2026)

Cột "Bằng chứng liên quan" chỉ ghi điều abstract hoặc trang đã mở nói. Cột "Khả thi" là đánh giá của tôi.

| Kỹ thuật | Bài gốc, nơi công bố, arXiv | Kiểm | Khả thi 8B trên 2×T4 | Bằng chứng về cấu trúc, đồ thị, nhân quả |
|---|---|---|---|---|
| Continuous thought (Coconut) | Hao và cộng sự, Training LLMs to Reason in a Continuous Latent Space, COLM 2025, 2412.06769 | Mở I1 (trang html v4 cho mô hình và số) | Thấp. Mỗi thought tốn một lượt forward tuần tự, cần curriculum nhiều giai đoạn, bài báo ghi loss spike khi 3 thought một lúc. Với Llama-3-8B chỉ thử trên GSM8k, 43,6 so với 42,2 của no-CoT | ProsQA (suy luận đồ thị có nhánh nhiễu, GPT-2): Coconut 97,0, CoT 77,5. Không đo nhân quả |
| Lý thuyết chain of continuous thought | Zhu và cộng sự, Reasoning by Superposition, NeurIPS 2025, 2505.12514 | Mở I1 | Không phải phương pháp, là lý thuyết | Chứng minh transformer hai lớp giải reachability trên đồ thị có hướng trong D bước thought (D là đường kính), nhờ superposition các biên tìm kiếm |
| Internalize CoT từng bước (iCoT) | Deng, Choi, Shieber, From Explicit CoT to Implicit CoT, 2405.14838, không có venue trên trang | Mở I1 | Cao. Chỉ là SFT với lịch cắt dần bước trung gian, hợp QLoRA | GPT-2 nhân 9×9 đạt tới 99%; Mistral 7B trên GSM8K trên 50% không bước trung gian. Không đo đồ thị |
| Nén CoT sang không gian liên tục bằng tự chưng cất (CODI) | Shen và cộng sự, 2502.21074, không có venue trên trang | Mở I1 | Trung bình. Chỉ báo cáo ở cỡ GPT-2 trên trang abstract | Hàm mất mát căn chỉnh hidden state của teacher và student, gần ý tưởng IIT nhưng là tương quan, không phải can thiệp |
| Chưng cất System 2 vào System 1 | Yu và cộng sự, 2407.06023, không có venue trên trang | Mở I1 | Cao | Tiền lệ cho "biên dịch" kết quả suy luận chậm vào sinh trực tiếp. Không về nhân quả |
| Recurrent depth từ đầu | Geiping và cộng sự, 2502.05171 | Mở I1 | Loại. Mô hình 3,5B huấn luyện trên 800B token | Không về đồ thị |
| Retrofitted recurrence | McLeish và cộng sự, 2511.07384 | Mở I1 (trang không ghi venue, NeurIPS 2025 chỉ qua tìm kiếm) | Thấp. Thử trên TinyLlama-1.1B, OLMo-2-1B, Llama-3.2-1B, trên toán; cắt lớp giữa rồi huấn luyện lại với curriculum số vòng | Không về đồ thị |
| Looped transformer: độ sâu quyết định suy luận | Saunshi và cộng sự, ICLR 2025, 2502.17416 | Mở I1 | Thấp nếu phải huấn luyện từ đầu | Mô hình k lớp lặp L lần gần bằng mô hình kL lớp trên bài toán tổng hợp (p-hop induction); chứng minh lặp T vòng mô phỏng T bước CoT |
| Looped transformer cho tổng quát độ dài | Fan và cộng sự, ICLR 2025, 2409.15647 | Mở I1 | Thấp, huấn luyện từ đầu | Số vòng thích ứng theo độ dài đầu vào giúp length generalization trên tác vụ có lời giải lặp RASP-L |
| Looped transformer mô phỏng thuật toán đồ thị | Back de Luca, Fountoulakis, 2402.01107, không có venue trên trang | Mở I1 | Không phải phương pháp huấn luyện | Chứng minh bằng cấu tạo mô phỏng Dijkstra, BFS, DFS, Kosaraju; số tham số không đổi theo kích thước đồ thị |
| Pause tokens | Goyal và cộng sự, ICLR 2024, 2310.02226 | Mở I1 | Trung bình. Bài ghi gain chỉ xuất hiện khi dùng pause ở cả tiền huấn luyện lẫn fine-tune; thêm ở suy luận thì không | Mô hình 1B, 8 trên 9 tác vụ. Không về cấu trúc |
| Adapter chỉ bật sau token gọi (aLoRA) | Greenewald và cộng sự, Activated LoRA, 2504.12397, không có venue trên trang | Mở I1 | Cao về cơ chế: LoRA chỉ áp lên token từ vị trí gọi trở đi, nên KV cache của phần trước vẫn là của mô hình gốc. Trang ghi đã đóng góp vào PEFT, phiên bản PEFT trong môi trường Kaggle chưa kiểm | Không về nhân quả. Tiền lệ trực tiếp của phương án B |
| Trộn LoRA có định tuyến | LoRAMoE, 2312.09979; HydraLoRA, 2404.19245; MoLE, ICLR 2024 qua tìm kiếm, 2404.13628 | LoRAMoE và HydraLoRA mở I1, MoLE theo H2 | Cao | LoRAMoE nêu đích danh giảm quên tri thức thế giới khi tăng dữ liệu instruction. Không về nhân quả |
| Hypernetwork sinh LoRA | Text-to-LoRA, ICML 2025, 2506.06105 (theo H2); Drag-and-Drop LLMs, 2506.16406 (mở I1) | Như ghi | Thấp. Cần nhiều LoRA đã huấn luyện làm dữ liệu cho hypernetwork, ta chỉ có vài adapter | Sinh adapter từ mô tả tác vụ hoặc prompt chưa gắn nhãn; không đo nhân quả. Loại |
| Soft prefix từ graph encoder | GraphToken 2402.05862 (mở I1); GraphGPT 2310.13023, LLaGA 2402.08170, G-Retriever 2402.07630 (theo H2) | GraphToken mở I1, ba bài kia theo H2 | Loại do ràng buộc sử dụng (cần đồ thị ở đầu vào) | GraphToken: tăng tới 73 điểm trên GraphQA. Không nhân quả |
| Memory layers | Berges và cộng sự, 2412.09764 | Theo H2 | Loại, cần tiền huấn luyện | Không đo nhân quả |
| State-tracking layers (linear RNN với trị riêng âm) | Grazzi và cộng sự, 2411.12537, dòng Comments ghi ICLR camera ready | Mở I1 | Loại, không gắn được vào Qwen3 hay Llama đã tiền huấn luyện | Chỉ parity và state tracking tổng hợp |
| Test-time training | Akyürek và cộng sự, 2411.07279, trang ghi "Preprint" | Mở I1 | Trung bình. Mô hình 8B với LoRA theo từng tác vụ; tốn một bước huấn luyện cho mỗi tác vụ lúc suy luận | ARC 53,0 (mô hình 8B), BBH 10-shot 50,5 lên 57,8. Không nhân quả. Cần tăng cường dữ liệu bảo toàn nhãn, mà không dùng engine thì chỉ có biến đổi bề mặt |
| Representation fine-tuning (LoReFT) | Wu và cộng sự, ReFT, 2404.03592, trang ghi "preprint" | Mở I1 | Cao | Can thiệp tuyến tính hạng thấp lên biểu diễn ẩn; hiệu quả tham số gấp 15 đến 65 lần LoRA theo abstract v3. Không nhân quả |
| Interchange intervention training (IIT) | Geiger và cộng sự, Inducing Causal Structure for Interpretable Neural Networks, 2112.00826, trang không ghi venue | Mở I1 | Cao về cơ chế: cần hai lượt forward và một hook | Huấn luyện mạng để tái tạo đầu ra phản thực tế của một mô hình nhân quả mức cao khi hoán đổi biểu diễn; loss bằng 0 thì mô hình mức cao là causal abstraction của mạng. Vượt multi-task và tăng cường dữ liệu trên MNIST-PVR, ReaSCAN, MQNLI (mô hình nhỏ) |
| IIT cho mô hình ngôn ngữ subword | Huang và cộng sự, Findings of ACL 2023, 2212.09897 | Mở I1 | Cao | IIT như mục tiêu huấn luyện LM cho cấu trúc ký tự; tốt hơn mô hình mức ký tự trên tác vụ trộn hình thức và nghĩa |
| Distributed alignment search | Geiger và cộng sự, 2303.02536 (trang không ghi venue); Boundless DAS, NeurIPS 2023, 2305.08809 | Mở I1 | Cao | Tìm căn chỉnh biến nhân quả mức cao với không gian con phân tán bằng gradient. Boundless DAS dùng trên Alpaca 7B để phân tích, không để huấn luyện |
| Transformer học cấu trúc nhân quả | Nichani, Damian, Lee, ICML 2024, 2402.14735 (dòng v2: ICML 2024 camera ready) | Mở I1 | Là lý thuyết | Hai lớp transformer học đồ thị nhân quả ẩn ở lớp attention đầu bằng gradient descent: gợi ý cấu trúc nằm ở lớp nông |
| Bằng chứng âm về học tìm kiếm | Saparov và cộng sự, Transformers Struggle to Learn to Search, ICLR 2025, 2412.04703 | Mở I1 | Là cảnh báo | Trên bài toán liên thông đồ thị, học khó hơn khi đồ thị lớn và tăng tham số không giúp; CoT cũng không giải quyết ở đồ thị lớn |
| Bằng chứng âm về lập luận hợp thành ngầm | Wang và cộng sự, Grokked Transformers are Implicit Reasoners, NeurIPS 2024, 2405.15071 | Mở I1 | Là cảnh báo | Implicit reasoning chỉ đạt qua grokking; ngoài phân phối, composition không tổng quát hóa còn comparison thì có |
| Ước lượng hiệu ứng nhân quả khuếch đại | Do-PFN, NeurIPS 2025, 2506.06039; CausalPFN, 2506.07918 | Mở I1 | Không phải LLM | Tiền huấn luyện trên dữ liệu tổng hợp từ nhiều cấu trúc nhân quả rồi ước lượng hiệu ứng trong ngữ cảnh. Củng cố triết lý "huấn luyện trên tiên nghiệm tổng hợp", không đo trên văn bản |
| Titans (bộ nhớ test-time) | Behrouz và cộng sự, 2501.00663 | Mở I1 | Loại, kiến trúc mới | Không về nhân quả |

### 2.1. Điều bảng cho thấy

1. Không có bằng chứng trực tiếp nào về "LLM 8B tính được cấu trúc nhân quả trong trọng số và tổng quát sang đồ thị chưa thấy". Các bài tích cực (Coconut, CODI, iCoT, looped) chạy ở GPT-2 hoặc 1B hoặc tác vụ tổng hợp; ở 7B đến 8B bằng chứng yếu (Coconut Llama-3-8B +1,4; iCoT Mistral-7B trên GSM8K chỉ trên 50%).
2. Hai bài âm (2412.04703, 2405.15071) nói đúng điểm yếu của hướng "tính ngầm": composition nhiều bước ngoài phân phối và đồ thị lớn hơn lúc huấn luyện. Phương án nào đặt cược vào tính ngầm một mạch phải có phép thử kích thước đồ thị lớn hơn lúc huấn luyện.
3. Cơ chế duy nhất trong bảng nói thẳng về "mạng có thực sự dùng biến nhân quả" là họ IIT và DAS. Đây là khoảng trống phương pháp đáng khai thác: hiện chỉ dùng để giải thích mô hình (Boundless DAS trên Alpaca 7B) hoặc để huấn luyện mô hình nhỏ. Trong một lượt tìm kiếm tôi không thấy bài dùng IIT làm mục tiêu để chưng cất một thuật toán định danh nhân quả vào LLM 8B. Đó là điều "không tìm thấy trong một lượt tìm", chưa phải kết luận khảo sát.
4. Cơ chế rẻ nhất để loại sự quên là aLoRA (adapter chỉ hoạt động sau token gọi), cho chính xác điều kết quả Round 83 đòi hỏi: Qwen3-8B mất 8 đến 10 điểm tổng, định tuyến theo loại post hoc cho +4,8 đến +6,1.

## 3. Nền chung cho cả hai phương án (không tính là điểm mới)

Cả hai phương án cần cùng một bộ dữ liệu và bộ đánh giá. Chúng được liệt kê một lần ở đây để các thang ablation phía dưới khỏi lặp.

1. Bộ sinh v3. Nêu cạnh theo nhiều họ cách viết: F1 câu ghép ("A có tác động trực tiếp lên B và C", đúng kiểu CLadder), F2 mỗi cạnh một câu, F3 bị động và đảo thứ tự, F4 diễn đạt tự nhiên do một LLM khác viết lại từ cấu trúc đã biết, F5 tên biến thật cộng tên vô nghĩa. Huấn luyện trên F1 đến F3, giữ F4 và F5 làm họ chưa thấy. Chia theo họ, không chia theo mẫu.
2. Bộ chuyển cấu trúc. Đồ thị 6 đến 7 nút và đường đi dài hơn (huấn luyện chỉ 4 đến 5 nút, như `hgcd/synth.py` hiện nay). Đây là phép thử trực tiếp của hai bài âm ở mục 2.1.
3. Cổng CPU cho nhãn của bộ sinh: `backdoor_valid` trên các câu backadj của CLadder (kỳ vọng khớp nhãn vàng ở 1580 câu), bộ phân loại bề mặt (n-gram) dự đoán biến mục tiêu không vượt 55 đến 60% trên họ chưa thấy.
4. Tập giữ lại không nhân quả: khoảng 300 câu hội thoại chung và 300 câu thống kê gần nhân quả (tương quan, xác suất có điều kiện, không có hỏi can thiệp). Đo quên và đo kích hoạt nhầm.
5. Bộ văn bản thứ hai có cách viết khác CLadder (ứng viên theo `docs/proposal_r85_architecture.md` mục 6: bản diễn đạt lại của Corr2Cause cho trục cấu trúc, hoặc phần văn bản của CauSciBench). Chưa chọn; cần một bước CPU kiểm nhãn.
6. Báo cáo: mỗi arm tối thiểu 3 hạt giống, so cặp với 3 hạt giống LoRA đơn, khoảng tin cậy bootstrap theo cụm câu chuyện. Biên độ giữa hạt giống đã quan sát: backadj 77,0 đến 84,8 (Qwen3-8B, R83) và 86,7 đến 89,7 (Llama, R84). Ngưỡng cải thiện phải lớn hơn biên độ này, hoặc dùng bộ OOD của bộ sinh với n lớn (n = 600 cho sai số chuẩn khoảng 2 điểm ở độ đúng 80%) thay vì các tập con CLadder chỉ 11 đến 29 câu.

## 4. Phương án A: IIT-Distill, chưng cất engine có căn chỉnh nhân quả bằng interchange intervention

### 4.1. Ý tưởng

Các vòng trước chưng cất engine bằng cách bắt mô hình bắt chước chuỗi suy diễn (R83, R84). Kết quả: dữ liệu mang chuyển giao, chuỗi chỉ thêm 3 đến 11 điểm ở Llama và đầu phụ trace_aux nằm trong biên nhiễu. Một đầu dò tuyến tính (trace_aux) là mục tiêu tương quan: nó chỉ đòi hidden state chứa thông tin, không đòi mô hình dùng thông tin đó. Phương án A đổi thành mục tiêu can thiệp: ép một không gian con của hidden state là nguyên nhân của đầu ra theo đúng mô hình nhân quả mức cao do engine định nghĩa. Đây là câu trả lời cho phản biện hiển nhiên "đầu phụ của bạn rỗng, sao cái này khác?".

Một lưu ý về từ ngữ để tránh reviewer hiểu nhầm. "Nhân quả" ở đây có hai tầng. Tầng thứ nhất là nhiệm vụ: mô hình trả lời câu hỏi định danh nhân quả. Tầng thứ hai là cơ chế: tính toán nội tại của mô hình là một causal abstraction của thuật toán định danh, kiểm bằng interchange intervention. Bài không tuyên bố mô hình "học được quan hệ nhân quả của thế giới".

### 4.2. Thành phần mới

1. Mô hình nhân quả mức cao do engine cung cấp. Biến: V1 = có đường back-door mở giữa X và Y khi chưa điều kiện hóa; V2 = tập Z được nêu có chặn mọi đường back-door và không chứa hậu duệ của X. Đầu ra mức cao là hàm của (V1, V2, số liệu đã nêu): với câu backadj đáp án là V2; với câu ate công thức chọn theo V1 (điều chỉnh theo Z nếu V1 mở, không điều chỉnh nếu đóng) rồi tính từ số liệu. Bộ sinh hiện đã luôn nêu cả xác suất theo tầng và xác suất biên (ghi trong `hgcd/synth.py`), nên đáp án phản thực tế của cả hai công thức tính được trên cùng một câu.
2. Cặp phản thực tế sinh bởi bộ sinh v3. Hai câu có cùng câu chuyện và cùng số liệu, khác đúng một cạnh sao cho một biến mức cao đổi giá trị. Trong tập này có đủ cách viết ghép câu đã chẩn đoán là nguồn lỗi của confounding và diamondcut.
3. Không gian con học được, kiểu DAS. Ma trận trực giao hạng r (khoảng 16 đến 32 cột cho mỗi biến) áp lên đầu ra của lớp l (khoảng giữa mạng) tại một vị trí cố định. Thêm khoảng 4096 nhân r nhân số biến tham số, vài trăm nghìn, tính bằng fp32.
4. Mục tiêu huấn luyện: L = L_LM(trace và đáp án) + λ·L_IIT. L_IIT: chạy nguồn s (không gradient), lấy biểu diễn tại không gian con của biến j, chèn vào lượt chạy nền b tại cùng vị trí và lớp, và bắt đầu ra của b khớp đầu ra phản thực tế do engine tính cho mô hình mức cao khi V_j nhận giá trị của s. Có thể hoán đổi nhiều biến cùng lúc (nhiều nguồn).
5. Vị trí can thiệp. Chính: token kết thúc dòng liệt kê cạnh trong chuỗi suy diễn (định dạng trace R83 đã có dòng này), vì ở đó V1 chỉ còn là tra cứu trên danh sách cạnh đã viết tường minh, khả thi hơn nhiều so với đòi tính nó ở token cuối của prompt không có bước viết ra. Phụ (một bậc ablation): token cuối của prompt. Lý do chọn cách này là cảnh báo của hai bài âm: tính toán ngầm hợp thành nhiều bước thường không học được.

### 4.3. Vì sao khác baseline LoRA đơn

LoRA đơn (R83, R84) có cùng dữ liệu nhưng không có áp lực nào buộc mô hình dùng biến cấu trúc theo cách có thể kiểm. A thêm một mục tiêu phản thực tế và một phép đo mới (độ đúng interchange, IIA) cho biết mô hình có thực sự dựa vào V1 và V2 hay chỉ khớp bề mặt. Hai thí nghiệm không có ở bất kỳ vòng nào hiện nay: so cùng dữ liệu cặp phản thực tế trong SFT thường (đối chứng dữ liệu), và so IIT tại không gian con ngẫu nhiên hoặc lớp sai (đối chứng mục tiêu).

### 4.4. Thang ablation (mô hình chính Qwen3-8B, nhân bản bậc 2 và 5 trên Llama-3.1-8B)

| Bậc | Cấu hình | Câu hỏi |
|---|---|---|
| 0 | Mô hình gốc, cùng harness | Mốc sạch |
| 1 | LoRA trace trên dữ liệu v3 (3 hạt giống) | Mốc đã có công thức, chạy lại trên dữ liệu mới, vì kết quả R83 và R84 dùng bộ sinh v2 nên không so trực tiếp |
| 2 | Bậc 1 cộng cặp phản thực tế làm câu SFT thường, không có L_IIT (3 hạt giống) | Đối chứng dữ liệu: lợi ích có chỉ do dữ liệu cặp |
| 3 | Bậc 2 cộng đầu dò trên V1 và V2 (kiểu trace_aux, 1 hạt giống) | Đối chứng tương quan, kỳ vọng rỗng như R83 |
| 4 | IIT tại không gian con ngẫu nhiên hoặc lớp sai (1 đến 2 hạt giống) | Đối chứng giả: L_IIT có tác dụng chỉ như regularizer không |
| 5 | IIT tại không gian con đã căn chỉnh, lớp giữa (3 hạt giống) | Điều bài tuyên bố |
| 6 | Bậc 5 với đáp án ngắn thay vì trace đầy đủ (1 hạt giống) | Mở rộng, có nội hóa được việc viết trace không |

### 4.5. Giả thuyết kiểm chứng được (đề xuất, chưa đăng ký)

- H-A1 (cơ chế). Độ đúng interchange ở bậc 5 trên họ cách viết chưa thấy (F4, F5) tối thiểu 0,80 và hơn bậc 4 tối thiểu 0,25. Không đạt thì mô hình không dựa vào biến, bài dừng ở kết quả âm.
- H-A2 (lợi ích hành vi ngoài phân phối). Độ đúng trên bộ OOD của bộ sinh (họ F4, F5 cộng đồ thị 6 đến 7 nút, n ≥ 600) của bậc 5 hơn bậc 2 tối thiểu +5 điểm, cận dưới khoảng tin cậy theo cụm lớn hơn 0, ở ít nhất hai trên ba cặp hạt giống. Không đạt, đọc là: dữ liệu mang lợi ích, mục tiêu không.
- H-A3 (CLadder). backadj trên confounding và diamondcut gộp (bộ sinh v2 cho 0 đến 36%) đạt tối thiểu 60 ở bậc 5, và độ đúng tổng 1100 câu không thấp hơn bậc 2 quá 2 điểm. Cảnh báo công suất: hai đồ thị này chỉ có khoảng 22 câu, nên H-A3 chỉ là mô tả, không dùng làm điều kiện then chốt.
- H-A4 (chuyển giao theo họ mô hình). H-A1 và H-A2 lặp lại trên Llama-3.1-8B.

### 4.6. Chi phí GPU (ước lượng, chưa đo)

L_IIT thêm một lượt forward không gradient cho nguồn, một lượt forward và backward cho đích có chèn, cộng lượt LM thường: khoảng 2,2 đến 2,5 lần một bước LoRA đơn, tức 2 đến 2,5 giờ cho một hạt giống 250 bước trên một T4. Tổng cho Qwen3-8B: bậc 1 (3 hạt giống × 1 giờ), bậc 2 (3 × 1,1), bậc 3 (1 × 1,2), bậc 4 (2 × 2,3), bậc 5 (3 × 2,3), bậc 6 (1 × 1,5), cộng sinh và chấm khoảng 3 giờ: khoảng 23 giờ. Nhân bản bậc 2 và 5 trên Llama khoảng 10 giờ. Pilot tối đa 2 giờ: một hạt giống bậc 5 với 100 bước, kiểm loss IIT có giảm không và IIA có vượt 0,5 trên tập đã thấy không. Quota tuần này chỉ còn nguyenpn và ngpnguyen (khoảng 54 giờ cả hai, trừ 20% dự phòng còn khoảng 43 giờ); A đầy đủ cho Qwen3-8B chiếm khoảng một nửa.

### 4.7. Rủi ro và tự phê bình

1. Nguy cơ "học khuôn mẫu" lớn nhất của A. IIA cao trên các câu của bộ sinh chỉ chứng minh mô hình căn chỉnh biến với một tập mẫu câu; nếu bộ sinh có tín hiệu bề mặt dự đoán V1 (ví dụ vị trí hoặc số lần xuất hiện của tên biến), mô hình học tín hiệu đó và vẫn có IIA cao. Giảm nhẹ: họ cách viết chưa thấy và cổng CPU của bộ phân loại bề mặt. Nhưng CLadder là khuôn mẫu cố định nên độ đúng trên CLadder, dù cao, vẫn không phân biệt "đã học thuật toán" với "đã thuộc ba bốn khuôn câu"; vì thế các giả thuyết then chốt đặt trên bộ OOD, không trên CLadder.
2. Mục tiêu có thể không hội tụ. Tương quan với kết quả âm của trace_aux: một đầu dò tuyến tính đã rỗng. Nếu IIT cũng rỗng, A suy biến thành "chưng cất có cặp phản thực tế", một kết quả tăng cường dữ liệu, không đủ cho A*. Dự báo của tôi: khả năng H-A1 đạt khoảng một nửa, H-A2 đạt thấp hơn.
3. Cạm bẫy kỹ thuật. IIT hai lượt trong QLoRA 4 bit và fp16 có thể mất ổn định; hook trên lớp giữa cùng gradient checkpointing cần kiểm bằng smoke test trên một mô hình nhỏ chỉ để kiểm mã (không dùng làm kết luận).
4. Mô hình mức cao còn hẹp: chỉ V1, V2. Collider, trung gian, phản thực tế cần biến khác; phạm vi tuyên bố phải giới hạn ở định danh back-door.
5. Hoán đổi một biến có thể sinh câu không tương ứng đồ thị thật. Giải thích: IIT xác định đầu ra phản thực tế theo mô hình mức cao, không theo đồ thị thật; tính nhất quán phải kiểm bằng một bộ kiểm cho các cặp thực sự là một câu có thật (cặp khác một cạnh) so với cặp tổng hợp theo biến.

### 4.8. Điều bài có thể tuyên bố là mới (thận trọng)

Tiền lệ gần nhất: Geiger và cộng sự 2112.00826 (IIT trên mô hình nhỏ), Huang và cộng sự 2212.09897 (IIT cho LM trên cấu trúc ký tự), Boundless DAS 2305.08809 (căn chỉnh trên Alpaca 7B, để phân tích). Điều có thể nói: dùng IIT với mô hình nhân quả mức cao là thuật toán định danh back-door, trên LLM 8B, với đối chứng cùng dữ liệu không có mục tiêu can thiệp và đo trên cách viết và kích thước đồ thị chưa thấy. Không được nói "tính mới thuật toán của IIT" hay "LLM học nhân quả". Điều kiện để dám nói: đọc kỹ thêm tài liệu IIT cho LLM 2024 đến 2026 (một lượt tìm kiếm của tôi chưa đủ).

## 5. Phương án B: chuyên gia nhân quả tự gọi (self-invoked aLoRA expert) với định tuyến theo năng lực được engine kiểm

### 5.1. Ý tưởng

Người dùng muốn một LLM dùng như bình thường. Kết quả R83 nói: mô hình LoRA đơn là chuyên gia, không phải mô hình tổng quát (Qwen3-8B mất 8 đến 10 điểm, định tuyến oracle theo loại cho +4,8 đến +6,1). Phương án B làm cho chuyên gia là một phần của mô hình mà không làm hỏng mô hình gốc theo cấu tạo, và để mô hình tự quyết khi nào gọi nó.

### 5.2. Thành phần

1. Token gọi `<ci>` (và nếu mở rộng, nhiều thẻ cho nhiều chuyên gia). Thêm vào từ vựng một hàng embedding đầu ra, mô hình tự sinh nó ngay sau câu hỏi khi cần.
2. aLoRA (2504.12397): LoRA chỉ áp vào token từ vị trí `<ci>` trở đi. Các token của câu hỏi chạy hoàn toàn trên mô hình gốc, nên biểu diễn câu hỏi và KV cache giống mô hình gốc từng bit. Khi mô hình không sinh `<ci>`, đầu ra là của mô hình gốc: không quên theo cấu tạo, không cần bộ định tuyến ngoài.
3. Định tuyến học theo năng lực chứ không theo nhãn loại. Với mỗi câu huấn luyện, sinh K lời giải từ mô hình gốc và từ chuyên gia, dùng engine kiểm đáp án (một lần, lưu lại theo CLAUDE.md mục 3e). Thẻ mục tiêu là `<ci>` khi chuyên gia đúng nhiều hơn mô hình gốc hơn ngưỡng, không có thẻ khi mô hình gốc đã đủ tốt. Cộng hàng âm khó: câu thống kê và tương quan nghe giống nhân quả nhưng không đòi định danh.
4. Chuyên gia bên trong: chính mô hình ở phương án A (hoặc LoRA trace nếu A không đạt). B và A ghép được: B là khung sử dụng, A là mục tiêu huấn luyện chuyên gia.

### 5.3. Vì sao khác baseline LoRA đơn

Baseline đã có là một LoRA bật trên mọi token. B cho: (1) không quên theo cấu tạo; (2) không bộ định tuyến ngoài và không đọc nhãn loại lúc suy luận; (3) định tuyến theo năng lực, tức mô hình chỉ gọi chuyên gia khi nó giúp; (4) chi phí suy luận bằng mô hình gốc cộng phần chuyên gia chỉ ở token sau thẻ.

### 5.4. Thang ablation

| Bậc | Cấu hình | Câu hỏi |
|---|---|---|
| 0 | Mô hình gốc | Mốc |
| 1 | LoRA đơn bật trên mọi token, cùng dữ liệu (R83 công thức, dữ liệu v3) | Mốc LoRA đơn, đo quên |
| 2 | aLoRA với thẻ gọi do oracle theo nhãn loại (không học thẻ) | Trần của định tuyến; quên về 0 có đạt không |
| 3 | aLoRA, mô hình tự sinh thẻ, nhãn thẻ theo loại truy vấn | Định tuyến học theo nhãn |
| 4 | Bậc 3 với nhãn thẻ theo năng lực được engine kiểm | Điều bài tuyên bố |
| 5 | Bậc 4 cộng hàng âm khó | Có giảm kích hoạt nhầm không |
| 6 | Bậc 4 với bộ định tuyến là LoRAMoE kiểu cổng softmax trên mọi token | So với tiền lệ trộn LoRA có cổng |

### 5.5. Giả thuyết (đề xuất, chưa đăng ký)

- H-B1 (không quên). Trên tập giữ lại không nhân quả, tỷ lệ sinh `<ci>` không quá 2%, và khi không có thẻ, đầu ra tham lam khớp chuỗi với mô hình gốc ít nhất 98% (theo cấu tạo gần 100%, chênh lệch chỉ từ sai khác số học NF4 và batching).
- H-B2 (gọi đúng). Trên các họ diễn đạt chưa thấy (F4, F5) cộng câu gần nhân quả, độ nhạy của thẻ tối thiểu 90% ở câu nhân quả và độ đặc hiệu tối thiểu 95% ở câu thống kê. Độ đúng của bộ định tuyến trên CLadder không tính, vì CLadder có thân câu cố định theo loại truy vấn nên cổng "tối thiểu 90% trên CLadder" trong `docs/proposal_r85_architecture.md` gần như chắc chắn đạt mà không chứng minh gì.
- H-B3 (hiệu năng tổng). Độ đúng tổng trên 1100 câu CLadder, khi mô hình tự sinh thẻ, hơn mô hình gốc tối thiểu +8, cận dưới khoảng tin cậy theo cụm lớn hơn 0 ở Qwen3-8B, và không thấp hơn định tuyến oracle (bậc 2) quá 2 điểm.
- H-B4 (định tuyến theo năng lực). Bậc 4 so với bậc 3: tỷ lệ gọi chuyên gia trên tập có mặt cả câu mô hình gốc đã đúng giảm tương đối tối thiểu 20%, độ đúng tổng không giảm quá 1 điểm. Không đạt thì định tuyến theo năng lực chỉ là một cách gán nhãn khác, bỏ.

### 5.6. Chi phí GPU

Huấn luyện chuyên gia không đắt hơn LoRA đơn (khoảng 1 giờ một hạt giống 250 bước); phần thêm là sinh lời giải K = 4 cho khoảng 2000 câu từ mô hình gốc và chuyên gia để gán nhãn năng lực, khoảng 1,5 giờ một lần, lưu nén lại dùng cho mọi biến thể trên CPU. Qwen3-8B: bậc 1 (3 × 1), bậc 2 (3 × 1), bậc 3 và 4 (2 × 3 × 1), sinh nhãn 1,5, đánh giá 1100 câu cộng tập giữ lại khoảng 2 giờ: khoảng 12 giờ. Pilot: gắn cơ chế aLoRA vào `hgcd/distill.py` và kiểm trên CPU rằng đầu ra khi không có thẻ khớp mô hình gốc (smoke test mã, không phải kết luận), rồi một hạt giống GPU 100 bước.

### 5.7. Rủi ro và tự phê bình

1. B dễ học khuôn mẫu nhất. Câu CLadder có thân cố định theo loại truy vấn, nên bộ định tuyến sẽ học nhận dạng khuôn câu, không học "câu cần định danh". Độ đúng thẻ trên CLadder cao không nói gì; chỉ các họ diễn đạt chưa thấy và hàng âm khó mới phân biệt (H-B2). Nếu H-B2 hỏng, B là một bộ phân loại khuôn mẫu gắn vào LoRA và bài không có phần mới.
2. B không chứng minh mô hình tính nhân quả tốt hơn. B chỉ chứng minh chuyên gia dùng được mà không làm hỏng phần còn lại; mọi phần "nhân quả" nằm ở chuyên gia. Một mình B là kết quả kỹ thuật.
3. Quên được loại theo cấu tạo, nhưng độ đúng tổng bị chặn bởi bộ gọi: một câu nhân quả bị bỏ qua thẻ nhận kết quả của mô hình gốc (khoảng 53% cho ett, 50% cho backadj ở Qwen3-8B chưa huấn luyện).
4. aLoRA phụ thuộc phiên bản PEFT hoặc phải tự cài mặt nạ vị trí trên LoRA; chưa kiểm phiên bản trong môi trường Kaggle. Khi sinh có KV cache cần theo dõi chỉ số vị trí để mặt nạ đúng.
5. Tiền lệ mạnh: aLoRA (đúng cơ chế bật sau token gọi), LoRAMoE (giảm quên bằng trộn LoRA có router) và HydraLoRA. Điểm mới có thể tuyên bố hẹp và chỉ ở cách ghép (tự gọi bằng token cộng nhãn năng lực do bộ kiểm hình thức cung cấp); không tuyên bố tính mới về cơ chế adapter.

### 5.8. Điều bài có thể tuyên bố là mới (thận trọng)

Tiền lệ gần nhất: Greenewald và cộng sự 2504.12397 (aLoRA cho "intrinsics"), Dou và cộng sự 2312.09979 (giảm quên bằng trộn LoRA có router). Điều có thể nói, nếu H-B2 và H-B4 đạt: nhãn định tuyến lấy từ bộ kiểm hình thức (engine kiểm đáp án) thay cho nhãn loại, cho phép mô hình học không gọi chuyên gia khi không cần. Mức tuyên bố: kỹ thuật, không phải khoa học.

## 6. Các kỹ thuật đã cân nhắc và không chọn làm phương án chính

1. Coconut hoặc continuous thought sinh từng bước: chỉ giữ là bậc phụ nếu A đạt. Lý do: số của chính bài ở Llama-3-8B (43,6 so với 42,2), curriculum nhiều giai đoạn, loss spike, và chi phí tuần tự.
2. Looped block hoặc retrofitted recurrence: lý thuyết đẹp (reachability trong D vòng, mô phỏng BFS) khớp với back-door như lan truyền trên đồ thị, nhưng bằng chứng thực nghiệm chỉ cỡ 1B và huấn luyện từ đầu, và Saparov và cộng sự cho thấy học tìm kiếm khó với đồ thị lớn. Có thể là phương án thứ ba nếu một pilot rất rẻ (lặp bốn lớp giữa của Qwen3-8B hai lần, đo perplexity của mô hình gốc, dưới nửa giờ) cho thấy mô hình chịu được; chưa có số, chưa kiểm.
3. Hypernetwork sinh adapter (Text-to-LoRA, Drag-and-Drop): cần nhiều adapter làm dữ liệu huấn luyện hypernetwork; ta có vài adapter.
4. Graph encoder cộng soft prefix: vi phạm ràng buộc sử dụng ở mục 1.
5. Memory layers, state-tracking layers, Titans: cần tiền huấn luyện.
6. Test-time training: khả thi về cỡ mô hình (8B với LoRA) nhưng cần tăng cường dữ liệu bảo toàn nhãn; không dùng engine thì chỉ có biến đổi bề mặt, dùng engine thì vi phạm ràng buộc sử dụng.

## 7. Khuyến nghị

Chọn A làm phương án khoa học chính và B làm khung sử dụng, theo thứ tự: cổng CPU, pilot A, rồi quyết định.

Lý do. A là thứ duy nhất trong bảng đối mặt thẳng với câu "mạng có thực sự dùng cấu trúc nhân quả hay không", có phép thử chống khuôn mẫu sẵn (IIA trên cách viết chưa thấy, đối chứng cùng dữ liệu không có mục tiêu can thiệp, đối chứng IIT giả). Nó cũng là phương án duy nhất có lời đáp rõ cho kết quả âm của đầu dò trace_aux. B giải bài toán quên, cho "một LLM dùng như bình thường", nhưng độ mới thấp và dễ là bộ phân loại khuôn mẫu; làm B khi đã có chuyên gia đáng tin để gắn vào.

Thứ tự đề xuất. (1) Cổng CPU của mục 3 (bộ sinh v3, nhãn khớp CLadder, bộ phân loại bề mặt) và một smoke test mã IIT cùng aLoRA bằng mô hình nhỏ chỉ để kiểm mã. (2) Pilot A 2 giờ (một hạt giống bậc 5, 100 bước, so với bậc 2) trên Qwen3-8B; điều kiện đi tiếp: loss IIT giảm và IIA trên tập đã thấy vượt 0,5 rõ rệt. (3) Nếu pilot đạt, chạy thang A đầy đủ (khoảng 23 giờ), sau đó B (khoảng 12 giờ). (4) Nếu pilot hỏng ở hai lần thử cấu hình (vị trí can thiệp, lớp, hạng), đóng A, ghi vào worklog và làm B một mình như bài kỹ thuật, hoặc rẽ sang bài phân tích "chưng cất engine: dữ liệu mang chuyển giao" ở một hội nghị nhỏ hơn.

Điều bài A* cần mà hai kiến trúc không tự tạo ra: một bộ văn bản thứ hai có cách viết khác CLadder và kết quả dương trên đó (mục 3, điểm 5). Nếu mô hình giữ lợi ích trên CLadder và mất trên bộ OOD, kết luận là "học khuôn mẫu", dù kiến trúc phức tạp đến đâu.

## 8. Nguồn đã mở trang arXiv trong phiên này

2412.06769, 2502.05171, 2502.17416, 2405.14838, 2502.21074, 2405.15071, 2411.07279, 2506.06039, 2112.00826, 2303.02536, 2402.14735, 2407.06023, 2506.16406, 2402.05862, 2411.12537, 2404.19245, 2505.12514, 2402.01107, 2412.04703, 2310.02226, 2312.09979, 2506.07918, 2404.03592, 2409.15647, 2305.08809, 2504.12397, 2511.07384, 2212.09897, 2501.00663. Nơi công bố ghi ở bảng là nơi trang abstract ghi trong dòng Comments hoặc "Accepted to"; phần ghi "qua tìm kiếm" chưa xác minh trên trang chính thức. Các id theo H2, không mở lại trong phiên này: 2412.09764 (memory layers), 2404.13628 (MoLE), 2506.06105 (Text-to-LoRA), 2310.13023 (GraphGPT), 2402.08170 (LLaGA), 2402.07630 (G-Retriever).
