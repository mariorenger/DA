# J2. Khám phá và định danh cấu trúc: hợp nhất tiên nghiệm ngôn ngữ với bằng chứng thống kê

Ngày: 18/12/2026. Người viết: agent đề xuất phương pháp (sonnet). Phạm vi: LLM làm tiên nghiệm cho khám phá cấu trúc (PC, GES, hill-climbing, NOTEARS), kiểm chứng bằng kiểm định độc lập có điều kiện, active querying, và rủi ro ghi nhớ đồ thị bnlearn. Không chạy GPU, không dùng token Kaggle. Các phép đo CPU nằm ở mục 3, mã chạy trong thư mục scratchpad của phiên (không commit, xem phụ lục).

Quy ước nguồn: "đã mở" nghĩa là phiên này đã mở trang arXiv (abs hoặc html) bằng WebFetch; "G2" nghĩa là agent khảo sát G2 (`docs/survey/phase2/G2_llm_causal_knowledge.md`) đã mở, phiên này không mở lại; "chưa kiểm" nghĩa là chỉ thấy trong kết quả tìm kiếm.

## 0. Kết luận ngắn

Hai phương pháp đề xuất.

Phương pháp A, SemDir: tiên nghiệm ngữ nghĩa học từ nhiều mạng chuyên gia (LoRA trên Qwen3-8B, tách theo họ mạng, tăng cường che tên), cho logit tồn tại cạnh và hướng cạnh; hiệu chỉnh độ tin cậy ngay trên mạng đích bằng các cặp neo mà dữ liệu đã quyết định; cộng vào điểm BIC như log-odds khả phân rã. Khoảng trống (tìm kiếm một lượt, không loại trừ): mô hình mở 8B được huấn luyện trên tập mạng, đánh giá trên họ mạng chưa thấy cùng bài kiểm "dữ liệu mâu thuẫn trí nhớ". Công trình gần nhất là CARE (2511.16016, SFT Qwen2.5-1.5B), khác ở chỗ CARE học cách dùng đầu ra của thuật toán khám phá, còn A học tiên nghiệm theo tên biến trên tập nhiều mạng rồi hợp nhất bằng điểm BIC.

Phương pháp B, MEC-Post: posterior chính xác trên các hướng hóa nhất quán Markov của từng thành phần chuỗi trong CPDAG, bằng chứng LLM vào như likelihood, hỏi dạng danh sách "biến nào là gốc" cho mỗi thành phần. Độ mới thấp: Long et al. (2307.02390), MosaCD (2509.23570), Kitson và Constantinou (2608.27472) đã chiếm phần lớn ý tưởng. Chỉ nên làm như một mô-đun của A, không là bài riêng.

Khuyến nghị: chạy A, và gom B vào bậc 5 của thang ablation của A. Cổng quyết định không nằm ở CPU mà ở một pilot GPU dưới 1 giờ: độ chính xác hướng cạnh của Qwen3-8B zero-shot trên các họ mạng ít nổi tiếng (xem 4.5). Số đo CPU cho thấy lợi ích của tiên nghiệm hướng lớn khi độ chính xác hướng từ 0,8 trở lên, còn ở 0,7 thì phụ thuộc mạng (hơi hại ở child và insurance khi n=1000, nhưng giúp ở alarm vì lỗi hướng ở đó chủ yếu là cạnh bắt buộc); một bộ mã hóa nhỏ (MiniLM cộng hồi quy logistic) chỉ đạt 55,6% độ chính xác hướng trên họ mạng chưa thấy, nên chưa có bằng chứng CPU nào rằng ngữ nghĩa tên biến chuyển giao được.

Mức sẵn sàng A*: thấp đến trung bình. Mảng này đông (mục 1), tính mới của A nằm ở tập huấn luyện nhiều mạng, mô hình mở nhỏ và giao thức kiểm soát ghi nhớ; nếu pilot cho thấy 8B chỉ ghi nhớ thì kết quả trở thành bài phân tích âm, vẫn dùng được cho luận văn.

## 1. Khảo sát 2023 đến 2026

Cột "khả thi" là đánh giá cho Qwen3-8B hoặc Llama-3.1-8B trên 2×T4 (NF4 hoặc fp16 với vLLM).

| Bài | Nơi, năm | arXiv | Dữ liệu | Kết quả được ghi | Khả thi 8B |
|---|---|---|---|---|---|
| Kıcıman, Ness, Sharma, Tan. Causal Reasoning and LLMs | TMLR, 2023 | 2305.00050 (G2, đã mở abs) | Tübingen cặp nhân quả và tác vụ khác | 97% (hơn thuật toán 13 điểm) trên pairwise discovery, GPT-3.5/4; tác giả khẳng định không chỉ do ghi nhớ | Cặp đơn giản, hỏi rẻ; kết quả GPT-4 chưa tái lập ở 8B trong repo này |
| Ban et al. Query Tools to Causal Architects (ILS-CSL) | IEEE TAI, 2025 | 2306.16902 (G2, đã mở abs) | tám cấu trúc thật | LLM cho ràng buộc tổ tiên vào học cấu trúc chịu lỗi; abstract không có số | Cao: chỉ cần hỏi cặp |
| Long, Schuster, Piché. Can LLMs build causal graphs? | Workshop NeurIPS 2022, arXiv 2023 | 2303.05279 (G2, đã mở abs) | đồ thị y khoa | LLM chấm điểm cạnh ứng viên; nhạy với prompt | Cao |
| Long, Piché, Zantedeschi, Schuster, Drouin. Causal Discovery with LMs as Imperfect Experts | workshop ICML 2023 (SPIGM) | 2307.02390 (đã mở) | "dữ liệu thật" (abstract không nêu tên) | hỏi chuyên gia hướng cạnh trong lớp tương đương Markov, sửa lỗi bằng nhất quán (không chu trình, độc lập có điều kiện); không có số trong abstract | Cao; đối thủ trực tiếp của B |
| Vashishtha et al. Causal Order: key to imperfect experts | arXiv 2023, v2 2025 | 2310.15117 (G2) | đồ thị thật nhiều bộ | thứ tự nhân quả ổn định hơn đồ thị; truy vấn bộ ba; mô hình nhỏ với bộ ba có thể hơn GPT-4 hỏi cặp | Cao, đã tính đến Llama-3 8B |
| Jiralerspong et al. Efficient Causal Graph Discovery using LLMs | workshop ICLR 2024 | 2402.01207 (G2) | không nêu trong abstract | BFS, số truy vấn tuyến tính thay vì bậc hai | Cao |
| Cohrs et al. LLMs for Constrained-Based Causal Discovery (chatPC) | arXiv 2024 | 2406.07378 (đã mở) | "hệ có đồ thị đã biết" | LLM làm oracle độc lập có điều kiện cho PC; chất lượng biến thiên nhiều; có bỏ phiếu thống kê kiểm soát FP/FN | Trung bình: hỏi theo bộ ba và tập điều kiện, nhiều prompt |
| Takayama et al. Integrating LLMs in Causal Discovery | TMLR, 2025 | 2402.01454 (G2) | một bộ dữ liệu thật chưa thấy trong huấn luyện | prior vào thuật toán thống kê, gần ground truth hơn (theo tác giả) | Cao |
| Darvariu, Hailes, Musolesi. LLMs are Effective Priors for Causal Graph Discovery | arXiv 2024 | 2405.13551 (đã mở) | "common-sense benchmarks" | prior cải thiện nhất ở hướng cạnh; abstract không có số, không nói về ghi nhớ | Cao |
| Feng et al. On the Reliability of LLMs for Causal Discovery | ACL 2025 (theo ghi chú trang) | 2407.19638 (đã mở) | OLMo, BLOOM vì có kho tiền huấn luyện | nhận ra quan hệ phổ biến trong kho, kém với quan hệ hiếm; quan hệ sai trong kho làm giảm độ tin cậy | Cao về chi phí; đây là bằng chứng trực tiếp rằng tín hiệu có thể là tần suất kho |
| Khatibi et al. ALCM | arXiv 2024, v2 2025 | 2405.01744 (G2) | bảy bộ | số không nêu | Trung bình |
| Li, Russo. Constraint-based, Argumentation-driven | UAI 2026 | 2602.16481 (G2) | năm bộ benchmark, Sachs phụ, MIMIC-IV | prior ngữ nghĩa cộng độc lập có điều kiện trong khung biện luận; giao thức đánh giá giảm thiên lệch ghi nhớ; số không có trong abstract | Trung bình |
| Verma, Arbour, ... Sequential Causal Discovery with Noisy LM Priors (bản đầu tên "Think Global, Act Local", BLANCE) | TMLR, 2026 | 2506.16234 (đã mở) | không nêu trong abstract | PAG thay DAG; truy vấn cạnh theo thông tin (active querying); bền với nhiễu LM | Trung bình |
| Baldo, Ferreira, Assaad. Retrieving Classes of Causal Orders with Inconsistent KBs | CLeaR 2026 | 2412.14019 (đã mở) | DAG từ văn dịch tễ và y tế công cộng | điểm nhất quán cặp từ LLM, hợp nhất thành MPDAG và lớp thứ tự nhân quả | Cao |
| Zanna, Sano. Fairness-Driven LLM-based CD with Active Learning | arXiv 2025 | 2503.17569 (đã mở) | không nêu | chấm điểm truy vấn theo thông tin (MI, tương quan riêng, độ tin cậy LLM), BFS, số truy vấn tuyến tính | Trung bình |
| Lyu, Turcan, Zhang, Wilder. MosaCD | arXiv 2025, v2 2026 | 2509.23570 (đã mở cả html) | 10 mạng bnlearn (Cancer đến Win95pts), 20 000 mẫu | nền GPT-4o-mini; hỏi hướng cạnh vô hướng kèm tập tách và p-value, đảo thứ tự lựa chọn, lặp 5 lần mỗi thứ tự, giữ hạt giống nhất quán, lan truyền theo độ tin cậy giảm dần; F1 (PC skeleton): Asia 0,93, Child 0,90, Insurance 0,87 so với 0,70 của baseline tốt nhất, Alarm 0,93, Hepar2 0,72 so với 0,54; tốt nhất 9/10 bộ. Không có thí nghiệm ghi nhớ; có thí nghiệm thay một phần mô tả bằng mô tả vô nghĩa ở Insurance (số trong hình) | Cao: nhưng chưa biết 8B có chất lượng ngang GPT-4o-mini không; ablation backbone của họ có gpt-oss-120b kém nhẹ |
| Zhang, Zhang, Kordjamshidi, Cui. Bayesian Network Structure Discovery using LLMs (PromptBN, ReActBN) | TMLR, 2026 | 2511.00574 (đã mở) | "out-of-distribution datasets" | PromptBN một lệnh gọi sinh cả DAG, ReActBN tinh chỉnh bằng BIC; số không nêu trong abstract | Trung bình |
| Dong et al. CARE: Turning LLMs into Causal Reasoning Expert | arXiv 2025 | 2511.16016 (đã mở) | không nêu | SFT dạy LLM dùng đầu ra thuật toán khám phá, vì LLM bỏ qua dữ liệu và dựa vào tên biến; Qwen2.5-1.5B tinh chỉnh hơn thuật toán và LLM lớn hơn 1000 lần (theo abstract) | Cao; đối chứng gần nhất của hướng "huấn luyện" (A và các biến thể) |
| Peng et al. CauScientist | arXiv 2026 | 2601.13614 (G2) | tối đa 37 nút | LLM đề xuất, BIC kiểm; tăng F1 tối đa 53,8% (không rõ baseline) | Dùng Qwen3-32B trong bài, 8B chưa rõ |
| KaPatel et al. DMCD | arXiv 2026 | 2602.20333 (G2) | ba bộ | LLM vẽ nháp, kiểm tra bằng độc lập có điều kiện; ablation cho thấy không phải ghi nhớ (theo tác giả) | Trung bình |
| Peng et al. CauTion | arXiv 2026 | 2606.03602 (G2) | sáu bộ | bỏ phiếu đồng thuận ensemble, LLM phân xử các cạnh còn lại; tối đa 96% cạnh giải bằng đồng thuận | Cao |
| Tench, Demeester. Dynamic Expert-Guided Model Averaging | arXiv 2026 | 2601.16715 (đã mở) | không nêu | ensemble thuật toán; tách tồn tại cạnh và hướng cạnh; hỏi chuyên gia khi các thuật toán bất đồng | Cao |
| Kitson, Constantinou. LLM-Augmented CD: Probabilistic Fusion of Edge Existence and Orientation | PGM 2026 (poster) | 2608.27472 (đã mở) | 26 mạng chuẩn (abstract không nêu tên) | ba thuật toán BNSL (FGES, Tabu, PC) và ba LLM thương mại; trộn 50/50 trên PDG; cải thiện F1 so với nguồn tốt hơn ở 22/26 mạng, trung bình +0,056 (p<0,001); BNSL có recall skeleton 80% so với 60% của LLM; LLM đúng hướng 96% so với 77% của BNSL | Chỉ dùng LLM thương mại; kết quả này là bằng chứng đối chứng chính cho A và B, và là đối thủ trực tiếp |
| Srivastava et al. Realizing LLMs' Causal Potential Requires Science-Grounded, Novel Benchmarks | arXiv 2025 | 2510.16530 (G2) | đồ thị trích từ công bố mới và bnlearn | LLM kém nhiều trên đồ thị mới so với gần hoàn hảo trên bnlearn; prior LLM vào PC hơn cả hai nguồn riêng lẻ | Phần đồ thị mới đáng thử nếu tải được (chưa kiểm) |
| Caliper (Yu, Zhou) | arXiv 2026 | 2606.04915 (G2) | CLadder, CRASS, e-CARE | thay tên bằng placeholder làm giảm độ chính xác ở 39/40 ô; khoảng cách sụp 17 lần ở tập pseudoword của CLadder | Dùng làm chẩn đoán, không là kiểm soát (mục 2) |
| Schema-Guided LLM Verification (LLM-CR) | EACL 2027 | 2611.37328 (G2) | năm bộ, Sachs phụ, MIMIC-IV | giữ cạnh đồng thuận, giải cạnh bất đồng bằng điểm bất định hiệu chỉnh bằng semantic entropy; coi Sachs là có khả năng nhiễm | Trung bình |
| Huntington-Klein, Murray. Do LLMs Act as Repositories of Causal Knowledge? | arXiv 2024 | 2412.10635 (G2) | Coronary Drug Project | LLM xác định confounder mức trung bình, không ổn định | Bằng chứng ngoài benchmark |
| Zhou et al. CausalBN-Bench | IEEE TAI, 2026 | 2404.06349 (G2) | 19 LLM, mạng lớn hơn 50 nút | LLM thua thuật toán cổ điển trên mạng lớn; giỏi chain, kém collider | Phù hợp với phát hiện của mục 3 |

Các số sau chỉ có trong kết quả tìm kiếm, chưa kiểm nguồn, không được trích vào slide: F1 của một baseline "Memorization" giảm từ 0,71 xuống 0,22 ở Asia, từ 0,27 xuống 0,05 ở Insurance (không rõ bài); GPT-4 nhớ 61% ô của một bộ dữ liệu (không rõ bài); nhận định rằng kết quả obfuscation của Kitson và Constantinou cho thấy điểm nhận diện benchmark không liên quan tới mức lợi của hợp nhất (trang abstract không nói điều này, chỉ thấy trong snippet). Tübingen: chưa kiểm khả năng tải; Kıcıman et al. dùng nó nhưng nó là bộ 108 cặp, không phải đồ thị, nên chỉ dùng làm probe ghi nhớ nếu cần.

## 2. Rủi ro ghi nhớ và cách kiểm soát

Bằng chứng ghi nhớ có thật nhưng gián tiếp: Feng et al. thấy LLM chỉ nhận ra quan hệ phổ biến trong kho tiền huấn luyện; Srivastava et al. thấy LLM gần hoàn hảo trên bnlearn nhưng kém trên đồ thị mới; các bài LLM-CR và Li và Russo coi Sachs là có khả năng nhiễm. Mạng bnlearn (asia, sachs, child, insurance, alarm, hepar2) xuất hiện trong hàng trăm bài báo và tài liệu R/Python, nên mọi kết quả LLM trên chúng phải coi là có thể thuộc lòng.

Đổi tên biến thành placeholder không phải là kiểm soát ghi nhớ: nó xóa luôn phần ngữ nghĩa mà phương pháp muốn dùng, nên chỉ cho biết LLM có dựa vào tên hay không (Caliper). Cũng không đủ khi chỉ xóa mô tả mà giữ tên (DMCD ghi nhận điều này). Giao thức đề xuất gồm bốn lớp.

Một, bộ đánh giá chính là các mạng ít nổi tiếng. Phiên này đã tải được 230 mạng qua `pgmpy.example_models.load_model` (bnlearn: asia, sachs, child, insurance, alarm, hepar2, cancer, survey và các mạng khác; bnrep: 217 mạng có tên là bnrep/...; có CPD nên lấy mẫu được), chia thành 159 họ sau khi bỏ chữ số cuối tên và bỏ các bản bnrep trùng mạng bnlearn. Tách huấn luyện, kiểm chứng và kiểm tra theo họ (agropastoral1 đến 5 là một họ). Các mạng nổi tiếng báo riêng, không gộp.

Hai, probe nhiễm: cho mô hình tên mạng và k nút đầu rồi yêu cầu đọc nốt danh sách cạnh, đo khớp nguyên văn. Mạng nào vượt ngưỡng đăng ký trước thì gắn cờ "nghi thuộc lòng" và loại khỏi kết luận chính.

Ba, bài kiểm quyết định: SCM tổng hợp mang tên thật nhưng sửa m cạnh ngược với đồ thị đã công bố (chỉ chọn các sửa đổi làm đổi lớp tương đương Markov, nếu không dữ liệu không phân biệt được). Dữ liệu nói một đằng, trí nhớ nói đằng khác; phương pháp hợp nhất đúng phải theo dữ liệu ở các cạnh bị sửa khi n đủ lớn, và theo LLM ở các cạnh dữ liệu không phân biệt được. Phương án chỉ thắng ở bnlearn nổi tiếng và thua bài kiểm này thì ghi thẳng là học thuộc lòng.

Bốn, bài kiểm tên bị xáo: hoán vị tên giữa các biến cùng kích thước trạng thái. Tiên nghiệm lúc này vô nghĩa; phương pháp có hiệu chỉnh phải suy giảm về dữ liệu thuần, còn phương pháp ràng buộc cứng phải hỏng nặng (mục 3.4 cho thấy mức hỏng trong mô phỏng).

Phụ: đồ thị trích từ công bố sau mốc huấn luyện của mô hình (Srivastava et al., chưa kiểm khả năng tải); đổi tên sang từ đồng nghĩa (giữ ngữ nghĩa, phá khớp chuỗi) là kiểm soát ghi nhớ thật, khác với placeholder.

## 3. Cổng CPU đã đo (18/12/2026)

Phương pháp chung: mạng và CPD lấy từ pgmpy 1.1.2; lấy mẫu thuận; hill-climbing điểm BIC (`HillClimbSearch`, max_indegree 4) và PC-stable (chi-square, mức 0,01); CPDAG tính bằng v-structure cộng luật Meek 1 đến 3, đã đối chiếu 222 mạng với `DAG.to_pdag()` của pgmpy (0 sai khác). "CPDAG-SHD" là số cặp nút có trạng thái (vắng, có hướng a→b, có hướng b→a, vô hướng) khác với CPDAG vàng. Số hạt giống 2 đến 4, chưa có khoảng tin cậy; mọi số trong mục này là chỉ dẫn cho quyết định cổng, không phải kết quả công bố.

### 3.1 Trần của phương pháp định hướng trong MEC (B)

Trên 222 mạng (nhiều nhất 90 nút), tỉ lệ cạnh có thể đảo trong lớp tương đương Markov (vô hướng trong CPDAG vàng) là 25,9% gộp (1316 trên 5073 cạnh), trung vị theo mạng 22,5%, tứ phân vị 0 và 75%; 61 trên 222 mạng không có cạnh nào đảo được. Sáu mạng bnlearn: asia 3/8, sachs 17/17, child 12/25, insurance 18/52, alarm 4/46, hepar2 9/123. Nghĩa là B bị chặn bởi các tỉ lệ này; ở alarm và hepar2 thì gần như không còn gì để định hướng.

### 3.2 Lỗi của phương pháp chỉ dùng dữ liệu ở n hữu hạn

Hill-climbing BIC, lấy mẫu từ CPD của bnlearn (1 hạt giống mỗi dòng):

| Mạng | n | cạnh thật | thiếu | thừa | sai hướng | trong đó đảo được trong MEC |
|---|---|---|---|---|---|---|
| child | 500 | 25 | 8 | 2 | 4 | 2 |
| child | 2000 | 25 | 3 | 4 | 8 | 4 |
| child | 10000 | 25 | 0 | 4 | 9 | 7 |
| insurance | 500 | 52 | 28 | 5 | 9 | 3 |
| insurance | 2000 | 52 | 21 | 7 | 11 | 3 |
| insurance | 10000 | 52 | 13 | 9 | 11 | 5 |
| alarm | 500 | 46 | 13 | 3 | 10 | 2 |
| alarm | 2000 | 46 | 5 | 5 | 7 | 2 |
| alarm | 10000 | 46 | 2 | 9 | 10 | 2 |
| sachs | 10000 | 17 | 0 | 1 | 9 | 9 |

PC-stable ở n nhỏ còn tệ hơn về hướng: sachs n=10000 có 7 cạnh sai hướng và 6 đúng trong số 17 (13 có hướng); child n=500 có 9 trên 25 cạnh thiếu. Hai nguồn lỗi tách bạch: cạnh yếu bị bỏ sót (insurance thiếu 28 trong 52 ở n=500) và hướng sai, trong đó ở insurance và alarm phần lớn cạnh sai hướng là cạnh bắt buộc (do v-structure giả của dữ liệu), mà việc định hướng chỉ trong MEC không sửa được. Điều này hạn chế B: B chỉ sửa cạnh đảo được.

### 3.3 Tiên nghiệm tồn tại cạnh (A, phần skeleton)

Cộng log-odds khả phân rã vào điểm BIC của hill-climbing (mỗi cặp trong điểm cục bộ của nút con). LLM mô phỏng: mỗi cạnh thật được "biết" với xác suất recall r, mỗi cặp không cạnh bị đề xuất sai với xác suất f; log-odds hiệu chỉnh đúng log(r/f) cho "có", log((1-r)/(1-f)) cho "không"; ORACLE là ±8 nat (LLM thuộc lòng đồ thị). 4 hạt giống. CPDAG-SHD (thấp hơn là tốt):

| Mạng, n | chỉ dữ liệu | calibrated r=0,8 f=0,03 | hard cùng LLM | ORACLE |
|---|---|---|---|---|
| child 200 | 19,2 | 17,5 | 17,5 | 15,5 |
| child 500 | 20,2 | 18,8 | 15,8 | 14,2 |
| child 2000 | 11,2 | 11,0 | 10,0 | 11,0 |
| insurance 200 | 46,8 | 44,2 | 44,5 | 40,5 |
| insurance 500 | 50,5 | 46,2 | 42,2 | 42,0 |
| insurance 2000 | 47,2 | 45,0 | 45,5 | 45,5 |
| alarm 200 | 46,2 | 43,0 | 40,8 | 37,0 |
| alarm 500 | 37,5 | 36,2 | 35,5 | 32,5 |

Đọc: trần tiên nghiệm tồn tại cạnh nhỏ (ORACLE cũng chỉ giảm 15 đến 20% SHD ở n nhỏ) và mất hẳn ở n từ 2000. Vùng có ý nghĩa là n khoảng 200 đến 500 và mạng có nhiều cạnh yếu (insurance, alarm). Kèm hai cảnh báo: mô phỏng giả định lỗi LLM độc lập giữa các cặp, điều này thiên vị ràng buộc cứng (hard thắng calibrated trong bảng); LLM thật có lỗi tương quan và có hệ thống.

### 3.4 Tiên nghiệm sai hoặc vô thông tin

Tiên nghiệm không mang thông tin (mô phỏng "LLM nói có" ngẫu nhiên): ràng buộc cứng làm CPDAG-SHD tăng mạnh (child n=200 từ 19,2 lên 33,8; insurance n=200 từ 46,8 lên 62,8; alarm n=200 từ 46,2 lên 64,0), kể cả ở n=2000 (child 11,2 lên 15,0). Trọng số nhẹ nhưng chưa hiệu chỉnh vẫn có hại ở insurance (46,8 lên 52,2 ở n=200; 50,5 lên 58,5 ở n=500). Đây là lý do cần bước hiệu chỉnh độ tin cậy trên mạng đích (bậc 3 và 4 của thang A).

### 3.5 Tiên nghiệm hướng (A, phần hướng): phần có giá trị lớn nhất

Lần chạy đầu của thí nghiệm này (chỉ đặt thưởng cho cặp là cạnh vàng) rò rỉ skeleton vàng và bị hủy. Bản sửa áp tiên nghiệm cho mọi cặp: hướng ưa thích nhận 0, hướng ngược nhận −L với L = log(ρ/(1−ρ)), ρ là độ chính xác hướng của LLM trên cạnh vàng; trên cặp không phải cạnh vàng hướng ưa thích là ngẫu nhiên. Không có thưởng kề nhau ròng. 3 hạt giống, CPDAG-SHD và số cạnh sai hướng (tách đảo được trong MEC, bắt buộc):

| Mạng, n | chỉ dữ liệu | ρ=0,7 | ρ=0,8 | ρ=0,96 | ρ=1,0 |
|---|---|---|---|---|---|
| child 1000 | 12,0 (sai hướng 5,0; đảo được 2,7; bắt buộc 2,3) | 12,7 | 8,3 (bắt buộc 0,3) | 8,0 | 6,7 |
| child 5000 | 14,7 (8,3; 5,0; 3,3) | 6,0 | 1,7 | 2,0 | 0,0 |
| insurance 1000 | 43,7 (10,0; 3,0; 7,0) | 45,0 | 34,7 (bắt buộc 2,7) | 29,7 | 28,0 |
| insurance 5000 | 39,0 (14,0; 5,3; 8,7) | 38,0 | 32,0 | 26,7 | 21,7 |
| alarm 1000 | 36,3 (16,7; 2,0; 14,7) | 30,0 | 31,0 | 23,7 | 14,7 |
| alarm 5000 | 29,7 (14,7; 2,3; 12,3) | 20,0 | 28,3 | 16,3 | 14,7 |

Đọc: tiên nghiệm hướng chủ yếu loại bỏ cạnh sai hướng bắt buộc và cạnh thừa sinh v-structure giả (child n=5000: cạnh thừa 3,3 xuống 0,7 ở ρ=0,8), nên lợi ích lớn ở CPDAG-SHD; chỉ số này vẫn mù với hướng của cạnh đảo được trong MEC. Ở ρ=0,8 lợi ở cả ba mạng: n=1000 giảm 31% (child), 21% (insurance), 15% (alarm). Ở ρ=0,7 kết quả phụ thuộc mạng: hơi hại ở child và insurance khi n=1000 (12,0 lên 12,7; 43,7 lên 45,0), nhưng giúp ở alarm (36,3 xuống 30,0, giảm 17%) và ở child n=5000. Lợi ích phụ thuộc vào tỉ lệ lỗi hướng bắt buộc của mạng, không chỉ vào ρ. Vì vậy ngưỡng 0,80 ở cổng 0 là lựa chọn thận trọng, không phải điểm gãy mà mô phỏng chỉ ra. Với alarm, hầu hết cạnh sai hướng của chỉ-dữ-liệu là cạnh bắt buộc (14,7 trên 16,7 ở n=1000), nên tiên nghiệm hướng có chỗ tác động lớn; nhưng kết quả không đơn điệu theo ρ (alarm n=5000: ρ=0,7 cho 20,0, ρ=0,8 cho 28,3), do 3 hạt giống và hill-climbing tham lam mắc cực trị địa phương, nên chỉ đọc xu hướng chung (ρ từ 0,96 luôn tốt hơn chỉ-dữ-liệu, ρ từ 0,7 đến 0,8 thất thường). Lưu ý: ρ trong mô phỏng là độ chính xác trên cạnh vàng, tức giả định LLM chỉ bị hỏi trên cặp đã biết là cạnh; trên cặp thật sự bị hỏi (cặp ứng viên của hill-climbing) độ chính xác hướng có thể thấp hơn. Số của Kitson và Constantinou (LLM thương mại đúng hướng 96% so với 77% của BNSL) cho thấy vùng ρ này đạt được với mô hình lớn; 8B chưa đo.

### 3.6 Mô phỏng posterior định hướng trong MEC (B)

Trên 48 mạng có ít nhất một thành phần chuỗi enumerate được (98 thành phần, 444 cạnh đảo được, trung vị 3 hướng hóa, tối đa 324), biên điểm LLM mô phỏng x_e = d·t_e + N(0,1), ρ = Φ(d); 30 lần lặp. Độ chính xác hướng trên cạnh đảo được:

| d (ρ) | LLM độc lập | greedy theo độ tin cậy giảm dần (kiểu MosaCD) | posterior chính xác trên các hướng hóa |
|---|---|---|---|
| 0 (0,50) | 0,49 | 0,686 | 0,707 |
| 0,25 (0,60) | 0,60 | 0,745 | 0,816 |
| 0,52 (0,70) | 0,70 | 0,817 | 0,859 |
| 0,84 (0,80) | 0,80 | 0,882 | 0,903 |
| 1,28 (0,90) | 0,90 | 0,949 | 0,955 |

Sàn của chỉ số: không có tín hiệu LLM, posterior đều trên các hướng hóa vẫn đúng 0,707 vì các hướng hóa tương quan (đoán gốc sai thì vẫn đúng phần lớn cạnh); độ chính xác theo cạnh độc lập 0,5 không phải sàn đúng. Đối chứng công bằng là greedy chiếu lên tập hướng hóa, không phải "LLM độc lập". Lợi của posterior chính xác so với greedy: +7,1 điểm ở ρ=0,6, +4,2 ở 0,7, +2,1 ở 0,8, +0,6 ở 0,9. Tức là ý tưởng posterior chính xác chỉ có giá trị ở ρ thấp; ở ρ từ 0,8, greedy đã đủ. Kết hợp với 3.1 (25,9% cạnh) thì đóng góp của B lên SHD toàn mạng là vài phần trăm cạnh.

Tự hiệu chỉnh không nhãn: khi biết σ của biên điểm, cực đại hóa likelihood biên trên các hướng hóa khôi phục d chính xác (d thật 0,25, 0,52, 0,84, 1,28 cho ước lượng 0,24, 0,54, 0,86, 1,28; độ chính xác khi dùng d ước lượng 0,815, 0,852, 0,907, 0,951, gần bằng khi biết d). Khi không biết σ, ước lượng d/σ lệch nặng (d thật 0,25 cho 0,85; d thật 1,28 cho 2,20): không định danh được. Logit của LLM không có thang đơn vị, nên chưa được tuyên bố "ước lượng độ tin cậy từ nhất quán MEC mà không cần nhãn". Điều kiện để giữ thành phần này: neo σ bằng một đại lượng quan sát được, ví dụ độ lệch của logit giữa hai thứ tự hỏi đảo cặp (xem 5.3); nếu không neo được thì bỏ thành phần này và dùng hiệu chỉnh trên cặp neo (4.3).

### 3.7 Tín hiệu ngữ nghĩa chuyển giao bằng bộ mã hóa nhỏ

Cổng thô để xem tên biến có mang tín hiệu chuyển giao qua họ mạng không: MiniLM-L6-v2 nhúng tên (tách camelCase), hồi quy logistic trên [e_u, e_v, e_u⊙e_v], GroupKFold 5 theo họ mạng, 209 mạng, 159 họ. Hướng cạnh trên cạnh vàng: đúng 55,6% (khoảng tin cậy 95% theo bootstrap mạng [52,7; 59,1], 4950 cạnh). Tồn tại cạnh: AUC 0,580 (tỉ lệ dương:âm 1:3). Đây là cận dưới của tín hiệu ngữ nghĩa với bộ mã hóa nhỏ và đầu tuyến tính, không phải độ chính xác của Qwen; nhưng nó cũng nói rằng không có tín hiệu chuyển giao dễ lấy. Nếu Qwen3-8B zero-shot không vượt hẳn mức này trên họ mạng chưa thấy thì A không có chất liệu.

## 4. Phương pháp A: SemDir

### 4.1 Ý tưởng

Dữ liệu quan sát mù ở hai chỗ: cạnh yếu ở n nhỏ, và hướng của cạnh trong lớp tương đương Markov; thêm nữa, lỗi v-structure giả do kiểm định sai kéo theo hướng sai bắt buộc (3.2). Ngôn ngữ biết ngược lại: ai gây ra ai, và có liên kết nào hợp lý. Phần chưa có là một tiên nghiệm ngữ nghĩa học được, hiệu chỉnh được và đo được trên mạng chưa thấy từ mô hình mở 8B, và một phép hợp nhất biết lúc nào nên tin.

### 4.2 Thành phần

1. Bộ gợi ý (elicitor). Qwen3-8B (Llama-3.1-8B làm họ thứ hai), LoRA hạng 16 đến 32, nhận (tên hai biến, các trạng thái của chúng, tên các biến còn lại ở dạng danh sách rút gọn làm ngữ cảnh) và trả logit trên ba nhãn {u→v, v→u, không có cạnh} bằng một token. Huấn luyện trên các mạng bnrep và bnlearn của tập huấn luyện, tách theo họ, với các cặp âm cứng (cách nhau hai nút, chung cha, chung con) và tăng cường che tên: với xác suất 0,3 thay tên bằng từ đồng nghĩa hoặc viết tắt do LLM tạo, để mô hình phải dùng nghĩa chứ không dùng chuỗi ký tự. Mỗi cặp hỏi hai thứ tự hiển thị và lấy trung bình (loại thiên lệch vị trí mà MosaCD ghi nhận).
2. Bộ hiệu chỉnh trên mạng đích. Cặp neo là cặp mà dữ liệu đã quyết định: hướng bắt buộc bởi v-structure với cả hai kiểm định quyết liệt (kiểm soát FDR), và cặp độc lập biên với p cực nhỏ để làm mẫu dương cho tồn tại cạnh. Khớp Platt trên logit của LLM theo nhóm biên (|logit|) cho các neo, rồi áp lên các cặp còn lại. Rủi ro chọn lệch: neo là v-structure, cặp cần hiệu chỉnh là cặp đảo được; ablation so sánh hiệu chỉnh bằng neo với hiệu chỉnh bằng nhãn vàng để đo khoảng cách này.
3. Hợp nhất. Log-odds đã hiệu chỉnh cộng vào điểm BIC cục bộ như tiên nghiệm khả phân rã (đúng Bayes vì BIC xấp xỉ log marginal likelihood, đã dùng ở 3.3 và 3.5), tìm kiếm bằng hill-climbing và ensemble bootstrap để lấy độ ổn định cạnh.
4. Cổng an toàn. Nếu độ chính xác neo của LLM không hơn đối chứng mức 0,5 theo kiểm định nhị thức ở mức đăng ký trước, trọng số bằng 0 và hệ trả về đúng đầu ra chỉ dữ liệu.

### 4.3 Đối chứng cùng chi phí

Cùng số lệnh gọi LLM và cùng số token cho: (a) chỉ dữ liệu (hill-climbing BIC, PC-stable, ensemble bootstrap); (b) chỉ LLM (zero-shot 8B hỏi mọi cặp, và PromptBN một lệnh); (c) hợp nhất ngây thơ, hai kiểu: ràng buộc cứng kiểu ILS-CSL, trộn 50/50 kiểu Kitson và Constantinou; (d) greedy kiểu MosaCD với 8B. Báo cáo CPDAG-SHD, F1 skeleton, và riêng số cạnh sai hướng bắt buộc và đảo được; bootstrap theo họ mạng.

### 4.4 Thang ablation (6 bậc)

0. Chỉ dữ liệu.
1. Cộng prior zero-shot 8B thô, ràng buộc cứng.
2. Cộng prior zero-shot, log-odds mềm không hiệu chỉnh.
3. Cộng hiệu chỉnh trên cặp neo.
4. Thay zero-shot bằng bộ gợi ý SFT trên mạng (tách họ).
5. Thêm tăng cường che tên và hai thứ tự hỏi; thêm B (posterior MEC) ở đầu ra.
6. Thêm cổng an toàn và giảm trọng số theo n.

### 4.5 Giả thuyết và ngưỡng đăng ký (đề xuất, đăng ký trong REVIEW.md trước khi chạy)

Cổng GPU 0 (pilot dưới 1 giờ, không huấn luyện): Qwen3-8B zero-shot, hướng cạnh trên cạnh vàng của các họ bnrep ít nổi tiếng. Đạt nếu độ chính xác từ 0,80 (khoảng tin cậy dưới từ 0,75) và hơn bộ mã hóa nhỏ của 3.7 ít nhất 15 điểm; không đạt thì A chuyển thành bài phân tích âm (8B không biết hướng cạnh trên mạng lạ), không huấn luyện thêm.

H1. SFT tách họ nâng độ chính xác hướng so với zero-shot ít nhất 8 điểm trên họ chưa thấy, và không kém hơn zero-shot trên bài kiểm tên bị xáo (hiệu chỉnh phải đưa trọng số về 0).
H2. Ở n=500 và n=1000, bậc 4 giảm CPDAG-SHD ít nhất 15% so với chỉ dữ liệu trên mạng nhỏ đến vừa (không tính mạng nghi thuộc lòng), khoảng tin cậy bootstrap theo họ không chứa 0. Ngưỡng 15% đặt theo mô phỏng 3.5: ở ρ=0,8 và n=1000 mức giảm là 15% đến 31%, nên ngưỡng 25% sẽ trượt ở hai trên ba mạng dù cổng 0 đạt. Nếu cổng 0 đo được ρ khác 0,8, đặt lại ngưỡng bằng một tỉ lệ cố định của khoảng cách từ chỉ-dữ-liệu đến ORACLE trước khi chạy.
H3. Ở bài kiểm quyết định (2, lớp ba), tại n=5000 bậc 4 theo dữ liệu ở ít nhất 80% các cạnh bị sửa, còn ràng buộc cứng (bậc 1) theo dữ liệu ở không quá 50%.
H4. Hiệu chỉnh bằng neo gần hiệu chỉnh bằng nhãn vàng: chênh lệch CPDAG-SHD không quá 10%.
H5. Lợi ở bậc 4 không tập trung ở mạng nghi thuộc lòng: tỷ lệ lợi ở nhóm bị gắn cờ không lớn hơn nhóm còn lại quá 2 lần.

### 4.6 Bộ dữ liệu và khả năng tải

`pgmpy.example_models.load_model('bnlearn/<tên>')` và `'bnrep/<tên>'`; phiên này tải thành công 230 mạng có CPD và lấy mẫu thuận được. Giới hạn: pgmpy lấy dữ liệu từ HF Hub, gặp mã 429 và cảnh báo hạn mức tải ẩn danh khi tải hàng loạt; nên tải một lần và lưu pickle. Sachs trong bnlearn là bản rời rạc 3 mức với 11 nút, 17 cạnh; không phải dữ liệu can thiệp thật của Sachs. Dữ liệu thật có đồ thị vàng cùng tên nghĩa (Tübingen, Sachs liên tục) chưa kiểm khả năng tải.

### 4.7 Chi phí GPU (ước lượng, chưa đo)

Cổng 0: suy luận khoảng 20 000 prompt ngắn (alarm 666 cặp, hepar2 2415 cặp, hai thứ tự, vài mạng) bằng vLLM trên T4: dưới 1 giờ. SFT: khoảng 60 000 ví dụ, 70 token mỗi ví dụ, 2 epoch QLoRA 8B: khoảng 2 đến 3 giờ; suy luận đánh giá thêm khoảng 1 giờ; Llama thêm bằng một nửa. Tổng khoảng 6 đến 8 giờ GPU, chia thành nhiều kernel nhỏ theo giới hạn 2 giờ cho pilot. Tuân thủ quy tắc "chạy một lần, lưu, dùng lại": logit mọi cặp được lưu `.gz`; mọi biến thể hợp nhất, hiệu chỉnh, ablation chạy trên CPU từ logit đã lưu.

### 4.8 Rủi ro

Mô hình có thể chỉ thuộc lòng (mục 2); phần ghi nhớ trong dữ liệu huấn luyện của bnrep nằm ngoài kiểm soát vì bnrep công khai, nên một họ "chưa thấy" với SFT vẫn có thể đã thấy khi tiền huấn luyện. Rò rỉ giữa các họ (agropastoral1 đến 5, algal1 và 2, soilliquefaction2 đến 4) nếu tách họ sai. Lợi ích có thể nằm hết ở n nhỏ và tiêu biến ở n lớn (3.3). Sai hiệu chỉnh vì neo chọn lệch. Việc tăng cường che tên bằng LLM tự tạo từ đồng nghĩa có thể sinh nhiễu không kiểm soát. Dữ liệu rời rạc nhiều mức làm kiểm định CI kém ở hepar2 (70 nút).

### 4.9 Có thể tuyên bố (thận trọng)

Được: giao thức đánh giá tiên nghiệm ngôn ngữ trên họ mạng chưa thấy với bài kiểm "dữ liệu mâu thuẫn trí nhớ" và tên bị xáo; đo trực tiếp độ chính xác hướng và tồn tại cạnh của mô hình mở 8B và mức lợi theo n; hiệu chỉnh bằng neo. Không được: tính mới về thuật toán hợp nhất (BIC cộng prior là cổ điển, ILS-CSL và Kitson và Constantinou đã làm); khái quát cho miền ngoài mạng bayes có tên nghĩa; bất kỳ kết quả nào chưa vượt cổng ghi nhớ.

## 5. Phương pháp B: MEC-Post

### 5.1 Ý tưởng

Trong CPDAG mỗi thành phần chuỗi (cạnh vô hướng liên thông) là đồ thị chordal; tập các hướng hóa không tạo v-structure mới và không chu trình của nó là hữu hạn và có cấu trúc: mỗi hướng hóa có đúng một nút nguồn. Do đó bằng chứng hướng của LLM trên các cạnh của một thành phần không độc lập: một thành phần dạng cây k nút chỉ có k hướng hóa. Posterior chính xác trên tập hướng hóa, với likelihood theo biên điểm của LLM, thay cho lọc từng cạnh hoặc greedy theo độ tin cậy.

### 5.2 Thành phần

1. Dữ liệu cho CPDAG ổn định: lấy v-structure chỉ khi xuất hiện ổn định trong bootstrap, các cạnh còn lại vô hướng (tránh v-structure giả của 3.2).
2. Liệt kê hướng hóa của từng thành phần bằng đệ quy chọn nút nguồn rồi lan truyền Meek 1 (đếm kiểu He, Jia và Yu); tối đa vài nghìn hướng hóa thì liệt kê, hơn thì lấy mẫu.
3. Truy vấn LLM dạng danh sách: cho một thành phần, hỏi "biến nào là gốc (ở thượng nguồn nhất)", trả logit trên các nút; cộng truy vấn theo cặp cho cạnh trong thành phần. Mỗi thành phần mất một đến vài lệnh gọi thay vì một lệnh mỗi cạnh.
4. Posterior: log P(o) = Σ_e w_e t_e(o) + log prior đều; đầu ra là hướng cận biên theo cạnh. Trọng số w_e từ hiệu chỉnh trên neo (4.2); phương án neo σ bằng độ lệch logit giữa hai thứ tự hỏi chỉ được giữ nếu qua cổng 3.6.
5. Kiểm toán v-structure: hướng đã chọn tạo v-structure mà kiểm định CI không ủng hộ thì gắn cờ; hai hướng bị bác bởi dữ liệu thì truy vấn lại LLM kèm p-value (kiểu MosaCD).

### 5.3 Đối chứng, thang ablation (6 bậc), giả thuyết

Đối chứng cùng số lệnh gọi: chỉ dữ liệu với hướng hóa đều (tức "trung tâm" 0,707 ở mô phỏng); LLM độc lập từng cạnh; greedy theo độ tin cậy kiểu MosaCD cộng Long et al.; PC cộng prior kiểu Darvariu.

Thang: 0 trung tâm đều; 1 LLM độc lập; 2 greedy; 3 posterior chính xác biết trọng số; 4 trọng số hiệu chỉnh trên neo; 5 truy vấn danh sách gốc thay vì từng cạnh; 6 kiểm toán v-structure.

H1: độ chính xác hướng trên cạnh đảo được của bậc 3 vượt bậc 2 ít nhất 3 điểm (mô phỏng cho +7,1 ở ρ=0,6, +4,2 ở 0,7, +2,1 ở 0,8, nên H1 chỉ đạt khi ρ đo được không quá khoảng 0,75). H2: truy vấn danh sách gốc có độ chính xác không kém truy vấn từng cạnh và dùng ít lệnh gọi hơn ít nhất 3 lần. Cổng thật là 8B: độ chính xác hướng từ 0,75 trên cạnh đảo được của họ mạng ít nổi tiếng. Lưu ý mâu thuẫn thiết kế: cổng đòi ρ từ 0,75 trong khi H1 chỉ đạt khi ρ không quá khoảng 0,75, nên cửa sổ để cả hai cùng đạt gần như không có; nếu 8B đủ giỏi để qua cổng thì greedy đã đủ và B không hơn đáng kể. Đây là lý do không tách B thành bài riêng.

### 5.4 Chi phí, rủi ro, điều có thể tuyên bố

Chi phí GPU dưới 1 giờ (số thành phần nhỏ). Rủi ro: trần 25,9% cạnh đảo được và 27% mạng không có cạnh nào (3.1); cạnh sai hướng bắt buộc ở mạng thật không sửa được; độ mới thấp (Long et al., MosaCD, Kitson và Constantinou, Baldo et al.). Có thể tuyên bố: hướng hóa chính xác và truy vấn danh sách gốc là cách chặt hơn lọc từng cạnh trong mô phỏng ở ρ thấp (+7,1 điểm ở ρ=0,6), phép đo trên mô hình mở 8B. Không được tuyên bố mới về ý tưởng định hướng trong MEC bằng LLM.

## 6. Tự phê bình

Chỗ nào chỉ là học thuộc lòng: mọi lợi ích lớn trong mô phỏng ở mục 3 đến từ LLM gần như thuộc đồ thị (ORACLE ±8 nat, ρ từ 0,96 đến 1,0, hoặc r=0,9 và f=0,01); đó chính là chế độ ghi nhớ. Ở chế độ LLM thật, calibrated r=0,8 f=0,03 chỉ giảm SHD vài đơn vị ở n nhỏ và không giảm ở n=2000 (3.3). Phương án zero-shot chạy trên asia, sachs, child, insurance, alarm, hepar2 chỉ đo ghi nhớ và không được dùng cho kết luận. Phương án B chỉ có giá trị nếu LLM biết hướng, và nếu nó biết hướng vì thuộc lòng thì B chỉ là cách trộn bằng chứng không hơn greedy ở ρ cao (+0,6 ở ρ=0,9).

Điểm yếu thật của A: (a) ngữ nghĩa chuyển giao có thể yếu đến mức SFT không có tín hiệu (3.7: 55,6%); (b) nếu cổng 0 đạt chỉ nhờ ghi nhớ trong tiền huấn luyện, SFT trên bnrep có thể học lại cái đã thuộc; (c) lợi ích ở n lớn gần bằng không; (d) mô phỏng giả định lỗi LLM độc lập, thực tế tương quan; (e) chỉ có kết quả CPU mô phỏng, chưa có số nào từ LLM thật, 2 đến 4 hạt giống không khoảng tin cậy.

Điểm cần đối chiếu trước khi viết bài: Kitson và Constantinou cho thấy LLM thương mại đã đạt 96% đúng hướng, nên câu hỏi mới nằm ở 8B và ở kiểm soát nhiễm, không ở việc hợp nhất tồn tại và hướng.

## 7. Khuyến nghị

1. Chạy cổng GPU 0 (dưới 1 giờ): độ chính xác hướng zero-shot và probe nhiễm của Qwen3-8B và Llama-3.1-8B trên các họ bnrep ít nổi tiếng so với mạng bnlearn nổi tiếng. Chênh lệch giữa hai nhóm tự nó là phép đo ghi nhớ.
2. Nếu qua cổng: làm A, tích hợp B ở bậc 5, ưu tiên bài kiểm quyết định (H3) làm thí nghiệm trung tâm của bài.
3. Nếu không qua cổng: đóng hướng, ghi vào worklog, giữ kết quả CPU (mục 3) và kết quả cổng 0 như phân tích âm cho chương về giới hạn của tiên nghiệm ngôn ngữ cỡ 8B; không huấn luyện thêm.
4. Dù quyết định thế nào, đo chênh lệch ghi nhớ giữa mạng nổi tiếng và ít nổi tiếng là kết quả báo cáo được với chi phí rất thấp.

Đánh giá của người viết: A có tính mới vừa phải ở giao thức và mô hình mở nhỏ, rủi ro âm cao; B không đủ mới để tách riêng. Nếu người dùng muốn hướng khác hẳn với chi phí thấp nhất, cổng 0 là bước rẻ nhất và đủ để quyết định.

## Phụ lục. Tái lập số đo CPU

Mã (không commit, nằm trong scratchpad của phiên `/tmp/claude-0/s/820112132341/scratchpad/gate/`; nên chuyển vào `tools/` nếu được phép): `common.py` (CPDAG bằng v-structure và Meek 1 đến 3, liệt kê hướng hóa), `gate_inf.py` (tỉ lệ cạnh đảo được), `gate_sim.py` và `gate_est.py` (mô phỏng định hướng và ước lượng d), `gate_pc.py` và `gate_hc.py` (lỗi chỉ dữ liệu), `gate_fuse2.py` (tiên nghiệm tồn tại), `gate_dir2.py` (tiên nghiệm hướng, bản đã sửa rò rỉ), `gate_sem.py` (MiniLM, hồi quy logistic, GroupKFold), `load_all.py` (tải 230 mạng). Phụ thuộc: `pgmpy` 1.1.2, `sentence-transformers`, `networkx`, `scikit-learn`.
