# G2. LLM như nguồn tri thức nhân quả tiên nghiệm và độ tin cậy của nó

Ngày khảo sát: 2026-12-12. Phạm vi: LLM đề xuất cấu trúc nhân quả (đồ thị, thứ tự nhân quả, tập điều chỉnh, thiết kế nghiên cứu) từ tên biến và mô tả, các lai giữa tri thức LLM và dữ liệu, và các kết quả về ghi nhớ dữ liệu (memorization) và contamination.

Quy ước: mỗi mục ghi tiêu đề, tác giả, nơi công bố và năm, arXiv id, tóm tắt một đoạn, số liệu đúng như nguồn ghi, và cột "đã mở nguồn" cho biết đã mở trang arXiv (abs hoặc html) hay chỉ thấy kết quả tìm kiếm. Trang arXiv được mở qua công cụ WebFetch, nên các đoạn trích số liệu là nguyên văn do công cụ trả về từ trang đó, không phải đọc toàn bộ PDF trừ khi có ghi chú khác. Mục nào không kiểm được ghi "chưa xác minh".

Lưu ý về tên: truy vấn ghi "CausalBench" trả về bài có tiêu đề trên arXiv là "CausalBN-Bench". Trong tài liệu này dùng tiêu đề trên arXiv. Không tìm thấy bài "Ban et al. 2023" với nội dung khớp tên; bài thực sự là Ban et al. (arXiv 2306.16902). Không tìm thấy bài tên "DAgent" trong kết quả tìm kiếm, nên không đưa vào.

## 1. Nền tảng: LLM như nguồn tri thức nhân quả

### 1.1 Kıcıman, Ness, Sharma, Tan. Causal Reasoning and Large Language Models: Opening a New Frontier for Causality
- Nơi công bố: TMLR (trang arXiv ghi "To be published in TMLR"). arXiv 2305.00050, v1 28/04/2023, v3 20/08/2024.
- Tóm tắt: đánh giá LLM tạo lập luận nhân quả trên nhiều tác vụ. Phương pháp dựa trên GPT-3.5 và GPT-4 vượt thuật toán hiện có trên pairwise causal discovery, counterfactual reasoning và event causality. Bài nêu các failure mode khó đoán và đề xuất kết hợp LLM với kỹ thuật nhân quả cổ điển, vì LLM làm việc từ metadata văn bản chứ không từ dữ liệu.
- Số liệu nguyên văn từ abstract: "(97%, 13 points gain)" cho pairwise causal discovery; "(92%, 20 points gain)" cho counterfactual reasoning; "86% accuracy in determining necessary and sufficient causes in vignettes" cho event causality.
- Tuyên bố về ghi nhớ, nguyên văn: "the capabilities cannot be explained by dataset memorization alone", dựa trên kiểm tra trên các bộ dữ liệu tạo sau mốc huấn luyện.
- Đã mở nguồn: có (trang abs và html v3, phần abstract; đoạn cuối bài chưa đọc hết).

### 1.2 Long, Schuster, Piché. Can large language models build causal graphs?
- Nơi công bố: được chấp nhận tại workshop CML4Impact, NeurIPS 2022 (theo trang arXiv). arXiv 2303.05279, v1 07/03/2023, v2 23/02/2024.
- Tóm tắt: đề xuất dùng LLM chấm điểm các cạnh trong đồ thị ứng viên, vì mô hình mã hóa tri thức y khoa phổ thông. Bài ghi nhận LLM nhạy với cách diễn đạt prompt và ngữ cảnh.
- Số liệu: abstract không có số liệu kết quả. Kết quả trên đồ thị y khoa chưa xác minh.
- Đã mở nguồn: có (abs).

### 1.3 Vashishtha et al. Causal Order: The Key to Leveraging Imperfect Experts in Causal Inference
- Tác giả: Aniket Vashishtha, Abbavaram Gowtham Reddy, Abhinav Kumar, Saketh Bachu, Vineeth N Balasubramanian, Amit Sharma. arXiv 2310.15117, v1 23/10/2023, v2 08/04/2025. Nơi công bố: không ghi.
- Tóm tắt: lập luận rằng thứ tự nhân quả (causal order) đáng tin hơn đồ thị khi lấy tri thức từ LLM hoặc chuyên gia. Hỏi theo pairwise sinh đồ thị lỗi và chu trình; đề xuất truy vấn "triplet" có biến phụ trợ và bỏ phiếu. Thứ tự thu được giúp tìm tập điều chỉnh backdoor hợp lệ. Mô hình nhỏ với triplet có thể vượt GPT-4 với pairwise.
- Số liệu: abstract không có con số kết quả. Có nhắc "Llama-3 8B Instruct" và đánh giá "across multiple real-world graphs".
- Đã mở nguồn: có (abs).

### 1.4 Jiralerspong, Chen, More, Shah, Bengio. Efficient Causal Graph Discovery Using Large Language Models
- Nơi công bố: arXiv 2402.01207 (cs.LG). v1 02/02/2024, bản mới nhất được ghi là v5 (02/04/2026). Poster tại workshop ICLR 2024 "How Far Are We From AGI" (theo kết quả tìm kiếm, chưa mở trang workshop).
- Tóm tắt: dùng tìm kiếm theo chiều rộng (BFS) để hỏi LLM về đồ thị đầy đủ với số truy vấn tuyến tính, thay vì truy vấn từng cặp biến (bậc hai). Có thể đưa dữ liệu quan sát vào để cải thiện.
- Số liệu: abstract và trang không ghi accuracy, F1 hay số đồ thị. Chỉ có "state-of-the-art or competitive" và so sánh định tính "quadratic" với "linear".
- Đã mở nguồn: có (abs).

### 1.5 Zhou, Wu, Wu, Feng, Tan. CausalBN-Bench: A Comprehensive Benchmark for Causal Learning Capability of LLMs
- Nơi công bố: arXiv 2404.06349 (cs.LG); trang ghi "Accepted for publication in IEEE Transactions on Artificial Intelligence", DOI 10.1109/TAI.2026.3703427. v1 09/04/2024, v3 07/09/2026.
- Tóm tắt: benchmark với ba nhiệm vụ tăng dần khó (tương quan, skeleton, nhận diện nhân quả). LLM đóng nguồn xử lý tốt quan hệ đơn giản nhưng thua thuật toán cổ điển trên mạng lớn. LLM gặp khó với collider và làm tốt với chain. Tác giả kết luận LLM hiểu nhân quả qua liên hệ ngữ nghĩa của thực thể hơn là từ ngữ cảnh hay phân phối số.
- Số liệu nguyên văn: "Evaluations of 19 leading LLMs"; lag trên "larger-scale networks ($>50$ nodes)". Không có điểm số cụ thể trên trang.
- Đã mở nguồn: có (abs).

### 1.6 Jin et al. Can Large Language Models Infer Causation from Correlation? (Corr2Cause)
- Tác giả: Zhijing Jin, Jiarui Liu, Zhiheng Lyu, Spencer Poff, Mrinmaya Sachan, Rada Mihalcea, Mona Diab, Bernhard Schölkopf. arXiv 2306.05836, v1 09/06/2023, v3 17/04/2024. ICLR 2024.
- Tóm tắt: benchmark suy luận nhân quả thuần từ phát biểu tương quan, giảm vai trò của tri thức thường thức. LLM gần ngẫu nhiên. Fine-tune giúp một phần nhưng không tổng quát sang biến đổi tên biến hay cách diễn đạt.
- Số liệu nguyên văn: "We curate a large-scale dataset of more than 200K samples"; "seventeen existing LLMs"; "almost close to random performance". Không có bảng accuracy trong abstract.
- Đã mở nguồn: có (abs, qua công cụ tóm tắt; bảng chi tiết chưa xác minh).

### 1.7 Khatibi et al. ALCM: Autonomous LLM-Augmented Causal Discovery Framework
- arXiv 2405.01744, v1 02/05/2024, v2 16/04/2025. Nơi công bố không ghi (cs.LG, stat.ME).
- Tóm tắt: kết hợp thuật toán khám phá dữ liệu với LLM qua ba thành phần: học cấu trúc, causal wrapper và LLM refiner. Tác giả báo cáo thử nghiệm trên bảy bộ dữ liệu và vượt phương pháp LLM và phương pháp dữ liệu thông thường.
- Số liệu: accuracy, SHD, F1 và tên bộ dữ liệu "not stated" trên trang arXiv.
- Đã mở nguồn: có (abs). Số liệu trong bài đầy đủ: chưa xác minh.

### 1.8 Causal-Copilot (Wang, Zhou, Wu, Singh, ... Huang)
- Tác giả: Xinyue Wang, Kun Zhou, Wenyi Wu, Har Simrat Singh, Fang Nan, Songyao Jin, Aryan Philip, Saloni Patnaik, Hou Zhu, Shivam Singh, Parjanya Prashant, Qian Shen, Biwei Huang. arXiv 2504.13263, v1 17/04/2025, v2 21/04/2025.
- Tóm tắt: agent LLM tự động hóa toàn bộ quy trình khám phá và suy diễn nhân quả trên dữ liệu bảng và chuỗi thời gian, gồm chọn thuật toán và chỉnh siêu tham số. Tích hợp hơn 20 phương pháp.
- Số liệu: "not stated" cho kết quả benchmark, chỉ có khẳng định "superior performance" so với baseline.
- Đã mở nguồn: có (abs).

## 2. Lai giữa tri thức LLM và dữ liệu, kiểm chứng bằng dữ liệu

### 2.1 Ban, Chen, Lyu, Wang, Zhu, Tu, Chen. Integrating Large Language Model for Improved Causal Discovery
- Nơi công bố: IEEE Transactions on Artificial Intelligence, 2025 (theo trang arXiv). Bản đầu có tiêu đề "From Query Tools to Causal Architects..." (arXiv 2306.16902). v1 29/06/2023, v2 26/08/2025.
- Tóm tắt: khung khám phá nhân quả "error-tolerant", dùng phát biểu nhân quả của LLM làm ràng buộc tổ tiên. Cân bằng độ khớp dữ liệu với mức tuân theo prior của LLM để chịu được prior sai.
- Số liệu nguyên văn: "Evaluation of eight real-world causal structures". Không có metric trong abstract.
- Đã mở nguồn: có (abs).

### 2.2 Takayama et al. Integrating Large Language Models in Causal Discovery: A Statistical Causal Approach
- Tác giả: Masayuki Takayama, Tadahisa Okuda, Thong Pham, Tatsuyoshi Ikenoue, Shingo Fukuma, Shohei Shimizu, Akiyoshi Sannai. arXiv 2402.01454, v1 02/02/2024, v5 11/05/2025. TMLR, 05/2025.
- Tóm tắt: kết hợp khám phá thống kê với suy luận tri thức bằng LLM qua "statistical causal prompting" (đưa kết quả khám phá không prior vào prompt) và bổ sung prior vào SCD. Tác giả ghi kết quả đến gần ground truth hơn và LLM cải thiện SCD trên một bộ dữ liệu thật chưa có trong dữ liệu huấn luyện (theo tuyên bố của tác giả).
- Số liệu: "Metrics, accuracy changes, dataset sizes ... Not stated" trong abstract.
- Đã mở nguồn: có (abs).

### 2.3 Srivastava, Nagalapatti, Jajoo, Vashishtha, Krishnamurthy, Sharma. Realizing LLMs' Causal Potential Requires Science-Grounded, Novel Benchmarks
- arXiv 2510.16530, v1 18/10/2025. Không ghi nơi công bố. Cùng nhóm với Sharma (Vashishtha là đồng tác giả).
- Tóm tắt: lập luận kết quả LLM trên causal discovery có thể bị thổi phồng vì benchmark nằm trong dữ liệu huấn luyện. Đề xuất đánh giá trên nghiên cứu khoa học sau mốc huấn luyện và phương pháp lai. Trên đồ thị được trích từ công bố mới, LLM kém hơn nhiều so với BNLearn, nơi LLM đạt độ chính xác gần hoàn hảo. Dùng dự đoán LLM làm prior cho thuật toán PC cho độ chính xác cao hơn cả LLM đơn thuần lẫn thống kê thuần.
- Số liệu: không có số cụ thể trong abstract. Các so sánh chỉ là định tính.
- Đã mở nguồn: có (abs).

### 2.4 Li, Russo. Leveraging LLMs for Causal Discovery: a Constraint-based, Argumentation-driven Approach
- arXiv 2602.16481, v1 18/02/2026, v2 11/08/2026. Trang ghi "Accepted at UAI 2026".
- Tóm tắt: dùng LLM như chuyên gia không hoàn hảo trong Causal Assumption-based Argumentation. LLM đưa prior cấu trúc từ tên và mô tả biến, kết hợp với bằng chứng độc lập có điều kiện. Đề xuất giao thức đánh giá giảm thiên lệch ghi nhớ.
- Số liệu: không có F1, SHD, accuracy hay số bộ dữ liệu trên trang. Tuyên bố "state-of-the-art" chưa xác minh bằng số.
- Đã mở nguồn: có (abs).

### 2.5 Schema-Guided LLM Verification and Conflict Resolution (LLM-CR)
- Tác giả: Amana Batool, Zhangchi Qiu, Christopher P. Carty, Michael Schwartz, Alan Wee-Chung Liew. arXiv 2611.37328, v1 27/11/2026. Trang ghi "Accepted to EACL 2027 Main Conference".
- Tóm tắt: đồ thị LLM có schema và đồ thị dữ liệu được giữ ở các cạnh đồng thuận; cạnh bất đồng được giải bằng điểm bất định kết hợp độ khớp thống kê, bằng chứng phụ thuộc phi tuyến và prior LLM được hiệu chỉnh bằng semantic entropy. Tác giả báo cáo cải thiện so với baseline dữ liệu, LLM đơn thuần và lai.
- Số liệu: F1, SHD, accuracy và phần trăm "not stated". Có năm bộ benchmark chính không tên, một bộ phụ Sachs được coi là có khả năng bị contamination, và một bộ dự đoán lâm sàng từ MIMIC-IV.
- Đã mở nguồn: có (abs).

### 2.6 CauScientist: Teaching LLMs to Respect Data for Causal Discovery
- Tác giả: Bo Peng, Sirui Chen, Lei Xu, Chaochao Lu. arXiv 2601.13614, v1 20/01/2026.
- Tóm tắt: LLM đề xuất giả thuyết cấu trúc, verifier thống kê (BIC) kiểm tra từng đề xuất sửa cạnh. Có khởi tạo lai và bộ nhớ lỗi. Tác giả ghi nhận LLM đơn thuần suy giảm khi đồ thị phức tạp hơn.
- Số liệu nguyên văn: "achieving up to 53.8% F1 score improvement"; recall tăng "from 35.0% to 100.0%"; SHD giảm "44.0% reduction compared to Qwen3-32B on 37-node graphs". Baseline thuần dữ liệu không được nêu tên trên trang.
- Đã mở nguồn: có (abs). Đây là bằng chứng gần nhất với câu hỏi "kiểm chứng bằng dữ liệu có giúp không", nhưng con số "up to" chưa rõ so với baseline nào.

### 2.7 DMCD: Semantic-Statistical Framework for Causal Discovery
- Tác giả: Samarth KaPatel, Sofia Nikiforova, Giacinto Paolo Saggese, Paul Smith. arXiv 2602.20333, v1 23/02/2026.
- Tóm tắt: giai đoạn I, LLM soạn đồ thị thưa từ metadata biến; giai đoạn II, kiểm định độc lập có điều kiện kiểm tra và sửa cạnh. Tác giả báo cáo tăng recall và F1 rõ rệt, và cho rằng ablation cho thấy nguồn tăng là suy luận ngữ nghĩa chứ không ghi nhớ.
- Số liệu: số bộ dữ liệu (ba) và metric cụ thể "not stated".
- Đã mở nguồn: có (abs).

### 2.8 CauTion: Knowing When to Trust LLMs for Ensemble Causal Discovery
- Tác giả: Bo Peng, Kaiwen Wu, Sirui Chen, Zhiheng Wang, Yu Qiao, Chaochao Lu. arXiv 2606.03602, v1 02/06/2026, v2 16/10/2026.
- Tóm tắt: bỏ phiếu đồng thuận trên ensemble thuật toán thống kê; các cạnh còn lại được hiệu chỉnh độ tin cậy trước khi LLM phân xử; cuối cùng sửa chu trình.
- Số liệu nguyên văn: "up to 96% of edges" được giải bằng bỏ phiếu đồng thuận; sáu bộ dữ liệu. Không đo trực tiếp mức giảm hiệu năng khi prior LLM sai.
- Đã mở nguồn: có (abs).

## 3. Ghi nhớ, contamination và độ bền khi đổi tên biến

### 3.1 Huntington-Klein, Murray. Do LLMs Act as Repositories of Causal Knowledge?
- arXiv 2412.10635, v1 14/12/2024. Thuộc econ.EM. Nơi công bố không ghi.
- Tóm tắt: thử LLM xác định confounder trong Coronary Drug Project, lấy confounder do chuyên gia chọn làm chuẩn. LLM làm việc "mediocre"; biến chuyên gia gọi là confounder chỉ được LLM đánh dấu nhiều hơn non-confounder một chút. Kết quả không ổn định theo mô hình, prompt và cả thứ tự lựa chọn trắc nghiệm.
- Số liệu: không có accuracy hay F1 trong abstract. Có "8 figures, 27 pages".
- Đã mở nguồn: có (abs). Đây là bằng chứng trực tiếp nhất về việc LLM đề xuất confounder trên dữ liệu thật ngoài benchmark tổng hợp, nhưng kết quả định tính.

### 3.2 Caliper: Probing Lexical Anchors versus Causal Structure in LLMs
- Tác giả: Zhenyu Yu, Shuigeng Zhou. arXiv 2606.04915, v1 03/06/2026. Nơi công bố không ghi.
- Tóm tắt: thay tên biến ngữ nghĩa bằng token giữ chỗ nhưng giữ nguyên đồ thị và đặc tả xác suất. Đo độ giảm accuracy.
- Số liệu nguyên văn: "50 to 70% accuracy on causal reasoning benchmarks such as CLadder" (baseline); giảm accuracy "+7.6, +27.0, and +11.1 pp" trên bộ 3.8B-14B (abstract không nói từng giá trị thuộc benchmark nào); "+29.6 and +18.0 pp" trên CRASS và e-CARE với chín mô hình biên; "Of 40 engaged model-by-benchmark cells, 39 show a positive gap"; "the gap collapses by 17x on CLadder's pseudoword subset".
- Kết luận của tác giả, nguyên văn: "Current instruction-tuned LLMs, evaluated zero-shot, show little evidence of structural causal reasoning once lexical anchors are removed."
- Đã mở nguồn: có (abs). Đây là kiểm soát quan trọng cho đề tài: đổi tên biến là một đối chứng rẻ về mặt tính toán.

### 3.3 Vaidya et al. When Many Answers Are Valid, Voting Fails: Symbolic Verification for Best-of-K Causal Reasoning in LLMs (CALVER)
- arXiv 2608.03506, v1 04/08/2026. Nơi công bố không ghi.
- Tóm tắt: verifier ký hiệu không cần đáp án chuẩn, chấm chuỗi suy luận theo d-separation, backdoor và intervention, rồi chọn ứng viên điểm cao nhất. Trên bộ CLEAR "find-one-valid", vượt bỏ phiếu đa số và các baseline khác.
- Số liệu nguyên văn: CALVER "42.1%"; baseline "remain near 30%"; giám khảo 72B "does not close the gap"; trong nhóm kiểm toán "11 of 21 graph-valid CALVER selections" khác đáp án của benchmark; "ten published networks" cho Bayesian networks.
- Đã mở nguồn: có (abs). Đây là preprint 2026 chưa qua bình duyệt; số K và tên mô hình sinh chưa được nêu.

### 3.4 Algorithmic Blindness in Large Language Models: A Calibration Study of Performance Prediction
- Tác giả: Sohan Venkatesh, Ashish Mahendran Kurapath, Tejas Melkote. arXiv 2602.21947, v1 25/02/2026, v5 25/07/2026.
- Tóm tắt: dùng khám phá nhân quả làm bài kiểm tra xem LLM có dự đoán được hiệu năng thuật toán hay không. Tám mô hình đều thất bại; khoảng dự đoán rộng hơn nhiều so với khoảng tin cậy thật.
- Số liệu nguyên văn: "evaluate eight frontier LLMs". Tuyên bố memorization nguyên văn: "The best model's marginal improvement points to benchmark memorization rather than principled reasoning."
- Đã mở nguồn: có (abs). Các benchmark bnlearn được nhắc trong kết quả tìm kiếm nhưng không thấy trong abstract, nên không dùng.

### 3.5 Liu et al. Are LLMs Capable of Data-based Statistical and Causal Reasoning? (QRData)
- Tác giả: Xiao Liu, Zirui Wu, Xueqing Wu, Pan Lu, Kai-Wei Chang, Yansong Feng. arXiv 2402.17644, v1 27/02/2024, v2 09/06/2024. Findings of ACL 2024.
- Tóm tắt: benchmark 411 câu hỏi thống kê và nhân quả trên dữ liệu thật, có QRText 290 câu không có dữ liệu. Mô hình lấy tri thức nhân quả từ pretraining nhưng khó tích hợp với dữ liệu được cung cấp.
- Số liệu nguyên văn: "411 questions"; "290 text-only"; GPT-4 "achieves an accuracy of 58%"; mô hình mở tốt nhất "Deepseek-coder-instruct ... highest accuracy of 37%".
- Đã mở nguồn: có (abs). Số liệu là năm 2024, không cập nhật.

### 3.6 Bằng chứng ghi nhớ trên Asia và Sachs (không rõ nguồn gốc)
- Đoạn tìm kiếm nêu F1 trên Asia giảm rõ với LLM so với PC, còn trên Alzheimer hầu như không. Bài nguồn của nhận định này chưa xác định và chưa mở, nên mọi con số chưa xác minh.
- Được xác minh qua abstract của 2611.37328: Sachs được coi là bộ có khả năng contamination (tên biến có tỉ lệ nhớ cao). Các nghiên cứu này không đưa số liệu về mức đó trong abstract.

## 4. Chọn thiết kế nghiên cứu và adjustment set có LLM tham gia

### 4.1 CausalReasoningBenchmark (CRB). Sawarni, Tan, Syrgkanis
- arXiv 2602.20571. Hai phiên bản có số liệu khác nhau, nên ghi cả hai.
- v1 (24/02/2026): "a benchmark of 173 queries over 138 real-world datasets" (85 bài báo, bốn sách giáo khoa); mô hình đúng chiến lược cấp cao "in 84 % of cases"; đặc tả nhận diện đầy đủ đúng "drops to only 30 %". Một mô hình SOTA chưa nêu tên.
- v3 (27/09/2026, trang đang hiển thị): "174 queries across 139 real-world datasets"; "73 peer-reviewed research papers"; ba sách giáo khoa; "81% of cases" cho chiến lược; "drops to only 38%" cho đặc tả.
- Tác giả chỉ ra nút thắt nằm ở chi tiết thiết kế nghiên cứu, không phải tính toán.
- Đã mở nguồn: có (abs v1 và trang v3). Lưu ý: số liệu v1 và v3 khác nhau; trước khi trích vào slide cần chọn một phiên bản và ghi rõ.

### 4.2 CauSciBench (Acharya, Zhang, Kim, Shrestha, Sun, Cobben, Mordig, Emmerson, ... Jin)
- Chưa xác minh arXiv id. Kết quả tìm kiếm cho thấy bản ICML 2026 (PMLR volume 306, trang 332–384, proceedings.mlr.press/v306/acharya26a.html) và bản workshop NeurIPS 2025 có tên "CauSciBench: Assessing LLM Causal Reasoning for Scientific Research". Chưa mở trang proceedings.
- Nội dung theo kết quả tìm kiếm (chưa kiểm chứng trực tiếp): hơn 300 câu hỏi từ công bố, QRData-CI và kịch bản tổng hợp; bảy mô hình biên; mô hình kém hơn trên dữ liệu thật; nút thắt là chọn phương pháp.
- Đã mở nguồn: không.

### 4.3 InterveneBench. Shi, Shi, Zheng, ... Wu
- arXiv 2603.15542, v1 16/03/2026. cs.CY.
- Tóm tắt: 744 nghiên cứu khoa học xã hội đã được bình duyệt, đề bài không có đồ thị hay phương trình cấu trúc cho trước; LLM SOTA gặp khó; đề xuất STRIDES, hệ đa agent.
- Số liệu: số nghiên cứu 744 là nguyên văn; số mô hình, số câu hỏi và accuracy "not stated". Kết quả STRIDES chỉ có "significant performance improvements" trong abstract.
- Đã mở nguồn: có (abs).

### 4.4 CaLM. Chen, Peng, Chen, ... Lu. Causal Evaluation of Language Models
- arXiv 2405.00622, v1 01/05/2024. cs.CL.
- Tóm tắt: benchmark đánh giá suy luận nhân quả của mô hình ngôn ngữ theo bốn mô-đun: causal target, adaptation, metric và error.
- Số liệu nguyên văn: "126,334 data samples"; "28 leading language models"; "92 core causal targets"; "9 adaptations"; "7 metrics"; "12 error types". Kết quả cụ thể "not stated" trong abstract.
- Đã mở nguồn: có (abs).

## 5. Thông tin không xác minh hoặc không dùng

- Long et al. (2303.05279): kết quả cụ thể trên đồ thị y khoa chưa xác minh.
- Ban et al. (2306.16902): số liệu thử nghiệm chưa xác minh (abstract không có).
- ALCM, Causal-Copilot, LLM-CR, DMCD, CauTion, Li và Russo: không có số liệu trong abstract; các tuyên bố "vượt baseline" chưa xác minh bằng số.
- CauSciBench: arXiv id và chi tiết kết quả chưa xác minh.
- "DAgent" và "Causal Discovery Bench" (2611.09934) không mở; không dùng số liệu nào của chúng.

## Gợi ý cho đề tài

Có thể kiểm tra cheap tri thức nhân quả tham số của mô hình trên bảng thật bằng cách lấy CRB (v3, 174 câu, 139 bộ dữ liệu) làm bộ chính và chỉ đưa tên biến, mô tả và đề bài vào prompt, sau đó đo tỉ lệ đặc tả nhận diện đúng so với baseline 38% đã báo cáo. Đối chứng mạnh là một baseline chỉ dùng dữ liệu, không có LLM, chẳng hạn chọn thiết kế bằng kiểm định thống kê hoặc thuật toán khám phá cấu trúc cổ điển, vì CauScientist cho thấy kiểm chứng bằng dữ liệu có thể nâng mạnh chất lượng đồ thị (up to 53.8% F1, theo tác giả). Một đối chứng thứ hai là đổi tên biến thành token giữ chỗ theo kiểu Caliper, vì nó đo trực tiếp mức phụ thuộc vào ngữ nghĩa mà không cần thêm dữ liệu. Với mỗi bài CRB, nên tách kết quả theo loại thiết kế (DiD, IV, RDD, hiệu chỉnh) để không gộp che giấu biến thiên, và báo cáo khoảng tin cậy bootstrap theo bài báo. Bộ Srivastava et al. (2510.16530) cho thấy trên đồ thị sau mốc huấn luyện LLM kém hơn nhiều so với BNLearn, nên cần kiểm tra thêm bộ dữ liệu mới để tránh ghi nhớ. Tất cả các số ở đây đều lấy từ mục đã xác minh; CauSciBench và các con số chưa kiểm chứng không được dùng làm mốc so sánh.

Sources (arXiv): 2305.00050, 2303.05279, 2306.16902, 2310.15117, 2402.01207, 2404.06349, 2306.05836, 2405.01744, 2504.13263, 2402.01454, 2510.16530, 2602.16481, 2611.37328, 2601.13614, 2602.20333, 2606.03602, 2412.10635, 2606.04915, 2608.03506, 2602.21947, 2402.17644, 2602.20571, 2603.15542, 2405.00622.
