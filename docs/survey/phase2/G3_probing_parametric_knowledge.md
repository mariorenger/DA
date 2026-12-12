# Survey giai đoạn 2, chủ đề G3: đọc tri thức nhân quả từ biểu diễn nội tại và tham số của LLM

Ngày viết: 12/12/2026. Người viết: agent khảo sát (haiku). Phạm vi: causal parrots và probe nhân quả, causal abstraction, định vị và chỉnh sửa tri thức trong tham số (ROME, knowledge neurons), probe tính đúng sai (CCS, ITI, Geometry of Truth), confidence nội tại để định tuyến công cụ, và các probe hướng nhân quả trên Qwen3 hoặc mô hình mở 7B đến 32B.

Quy ước: "đã mở" nghĩa là đã tải và đọc trang arXiv (abs hoặc HTML) bằng công cụ WebFetch. Các con số lấy từ trang đã mở được ghi kèm vị trí (bảng, mục). Trang abs của arXiv chỉ chứa abstract, nên nhiều bài không có con số. Những gì chỉ thấy trong snippet tìm kiếm được đánh dấu "chưa xác minh". Theo CLAUDE.md mục 3b, trích dẫn từ agent haiku phải được kiểm lại nguồn trước khi đưa vào REVIEW.md hoặc slide.

## Nhóm 1: Causal parrots và khả năng nhân quả của LLM

### 1. Causal Parrots: Large Language Models May Talk Causality But Are Not Causal
- Tác giả: Matej Zečević, Moritz Willig, Devendra Singh Dhami, Kristian Kersting
- Venue, năm: Transactions on Machine Learning Research (TMLR), 2023. Nộp arXiv 24/08/2023.
- arXiv: 2308.13067
- Tóm tắt: Lập luận rằng LLM có thể trả lời một số câu hỏi nhân quả vì dữ liệu huấn luyện chứa tương quan giữa các sự kiện nhân quả, nên mô hình tái tạo tri thức đã học thay vì suy luận nhân quả. Abstract khẳng định "We make it clear that large language models (LLMs) cannot be causal" và kết luận bằng chứng thực nghiệm cho thấy LLM hiện tại còn là "weak causal parrots".
- Con số chính: Trang abs không có con số thực nghiệm. Trang ghi 3 bảng chính và 5 hình chính, nhưng nội dung không hiển thị. Chưa xác minh số liệu cụ thể.
- Có probe nội tại không: Chưa xác minh. Abstract mô tả là "empirical analysis" và không nhắc truy cập hidden state; khả năng cao là thí nghiệm hành vi, nhưng chưa kiểm chứng.
- Đã mở nguồn: có (trang abs).

### 2. Causal Tongue-Tie: LLMs Can Encode Causal Direction, But Their Yes/No Outputs Fail to Express
- Tác giả: Ziyi Ding, Xiao-Ping Zhang
- Venue, năm: preprint arXiv, nộp 25/05/2026 (chỉ v1, chưa phản biện).
- arXiv: 2605.25891
- Tóm tắt: Mỗi item gồm một prompt hỏi "c có gây ra e không" và một prompt phản thực hỏi "e có gây ra c không" (anti-commonsense CLadder). Một probe logistic regression có ℓ2 được huấn luyện trên hidden state ở layer chọn, không cập nhật tham số LLM. Probe đọc ra đáp án được bằng chứng ủng hộ, còn đáp án Yes/No sinh ra lại theo commonsense. Tác giả chỉ ra rằng đánh giá chỉ bằng một con số accuracy có thể gây hiểu lầm cả hai chiều.
- Con số (đã mở bản HTML arxiv.org/html/2605.25891; bản HTML bị cắt giữa Appendix B, nên Appendix C trở đi chưa đọc):
  - Mục 5.1 (Finding), abstract: probe accuracy "≥0.969" trên mọi mô hình; Figure 3: Qwen2.5-0.5B probe 0.969, Qwen2.5-72B-NF4 probe 1.000.
  - Mục 5.1, abstract: Yes/No accuracy nằm trong khoảng 0.350 đến 0.525 trên tám mô hình (gold-Yes rate 0.475).
  - Mục 5.1 (DeepSeek-LLM-7B-Chat): probe 0.975, output 0.475, gap +0.500.
  - Mục 5.1, kiểm soát shuffled-label: selectivity +0.302 đến +0.361, bootstrap p(control ≥ real) = 0.
  - Mục 5.1 (logit-lens check): 0.500 đến 0.583.
  - Mục 5.2, Table 1 (Qwen-7B layer 27, N=30): KL baseline 0.252; sau khi chiếu bỏ V_cs còn 0.009 (−96.3%); V_ns −31.7%; V_rand +0.7%; LEACE −21.6% (trong văn bản).
  - Mục 5.2, Figure 5 (N=42): patching từ 0 lên 0.571.
  - Mục 6.1, Table 2 (Qwen-14B layer 48, N=20): direct edge TP 1.000; causal word vs conflict FP 0.000.
- Mô hình: Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B, 14B; Qwen2.5-32B-NF4, Qwen2.5-72B-NF4; Mistral-7B-Instruct-v0.3; DeepSeek-LLM-7B-Chat. Không có Qwen3.
- Đã mở nguồn: có (abs và HTML, HTML bị cắt).
- Ghi chú: Đây là bằng chứng gần nhất với câu hỏi "cause hay effect" trên mô hình mở, và có kiểm soát shuffled-label. Chưa thấy đối chứng surface-text (ví dụ bag-of-words trên prompt) trong phần đã đọc.

### 3. On the Reliability of Large Language Models for Causal Discovery
- Tác giả: Tao Feng, Lizhen Qu, Niket Tandon, Zhuang Li, Xiaoxi Kang, Gholamreza Haffari
- Venue, năm: ACL 2025 (theo trường Comments trên arXiv).
- arXiv: 2407.19638
- Tóm tắt: Đánh giá độ tin cậy của LLM cho causal discovery; kết luận LLM nhận ra tốt các quan hệ nhân quả phổ biến nhưng khả năng tổng quát sang quan hệ hiếm còn hạn chế.
- Mô hình: OLMo và BLOOM.
- Con số: Trang abs không có accuracy hay F1. Chưa xác minh phát hiện "reversed causal relations làm giảm độ tin cậy" trong bài gốc.
- Đã mở nguồn: có (trang abs).

### 4. Critical review: Causal reasoning benchmarks (arXiv 2407.08029)
- Chưa mở nguồn. Chỉ thấy qua snippet tìm kiếm: lập luận rằng nhiều benchmark đo recall hơn là suy luận. Không dùng làm căn cứ số liệu.

### 5. Kudo et al. (arXiv 2412.01113), LLMs Faithfully and Iteratively Compute Answers During CoT
- Tác giả: Keito Kudo, Yoichi Aoki, Tatsuki Kuribayashi, Shusaku Sone, Masaya Taniguchi, Ana Brassard, Keisuke Sakaguchi, Kentaro Inui
- Venue: arXiv preprint (v4 sửa 19/03/2026).
- Tóm tắt: Probe tuyến tính trên hidden state theo từng bước trong phép tính nhiều bước, kết hợp can thiệp để kiểm tra liên hệ với đáp án. Không phải probe hướng nhân quả.
- Con số: Trang abs không có con số probe; không nêu mô hình.
- Đã mở nguồn: có.
- Liên quan: thấp với causal direction, nhưng là ví dụ về probe theo bước.

## Nhóm 2: Probe tính đúng sai, sự thật và confidence nội tại

### 6. The Geometry of Truth: Emergent Linear Structure in LLM Representations of True/False Datasets
- Tác giả: Samuel Marks, Max Tegmark
- Venue, năm: COLM 2024 (theo trường Comments), arXiv v3 sửa 19/08/2024.
- arXiv: 2310.06824
- Tóm tắt: LLM biểu diễn tuyến tính tính đúng sai của phát biểu sự thật ở quy mô đủ lớn. Probe difference-in-mean tổng quát ngang các phương pháp probe khác và xác định các hướng có liên quan nhân quả hơn đến đầu ra. Can thiệp dịch chuyển activation dọc hướng truth làm mô hình coi phát biểu sai trong ngữ cảnh là đúng và ngược lại. Kết luận chính: "at sufficient scale, LLMs linearly represent the truth or falsehood of factual statements."
- Con số (đã mở bản HTML v3 arxiv.org/html/2310.06824v3, bản bị cắt ở Appendix D):
  - Mô hình: LLaMA-2-7B, 13B, 70B (§5.3, App. D). LLaMA-13B chỉ dùng để sinh tập likely (App. H).
  - Mục 5.3: probe huấn luyện trên larger_than + smaller_than đạt ">95% accuracy on sp_en_trans" cho LLaMA-2-13B và 70B. Các accuracy trung bình ở Figure 5 và Figures 9 đến 11 chỉ là hình, chưa đọc được giá trị.
  - Mục 6, Table 2 (NIE, false→true / true→false, trung bình trên sp_en_trans), một số dòng:
    - cities, LR: 13B .13 / .19; 70B .55 / .99
    - cities + neg_cities, MM: 13B .85 / .97; 70B .81 / .95
    - larger_than, MM: 13B .71 / .79; 70B .67 / 1.01
    - likely, MM: 13B .70 / .54; 70B .68 / .27
  - Giới hạn tự nêu (Intro): "these probes may be identifying not truth, but other features that correlate with truth on their training data." Mục 7.1: không tách được truth khỏi "commonly believed" hoặc "verifiable".
- Đã mở nguồn: có.

### 7. Inference-Time Intervention: Eliciting Truthful Answers from a Language Model
- Tác giả: Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg
- Venue, năm: NeurIPS 2023 (spotlight, theo trang arXiv v6 sửa 26/06/2024).
- arXiv: 2306.03341
- Tóm tắt: Dịch chuyển activation tại một số đầu attention theo hướng liên quan đến tính trung thực, trong lúc suy luận, với hướng xác định từ vài trăm ví dụ.
- Con số (đã mở bản HTML v6, bị cắt ở 100.000 ký tự đầu):
  - Table 2 (mô hình đã instruction-tune, 2-fold CV): Alpaca True*Info 32.5 → 65.1 (ITI); Alpaca True 32.7 → 66.6; Vicuna True*Info 51.5 → 74.0; Vicuna True 55.6 → 88.6. MC acc Alpaca 27.8 → 31.9, Vicuna 33.3 → 38.9.
  - Table 1 (LLaMA-7B, 5% TruthfulQA, trung bình ba lần chạy): Baseline True*Info 30.5; Baseline + ITI 43.5; Few-shot + ITI 51.4.
  - Mục 4.3: K = 48 và α = 15 cho LLaMA-7B. Table 3 và Table 5 ghi α = 20, không khớp với α = 15 ở mục 4.3; cần kiểm lại.
  - Giới hạn (mục 1): "We do not claim that ITI by itself is anywhere near sufficient for ensuring truthful answers from LLMs."
- Đã mở nguồn: có.

### 8. Discovering Latent Knowledge in Language Models Without Supervision (CCS)
- Tác giả: Collin Burns, Haotian Ye, Dan Klein, Jacob Steinhardt
- Venue, năm: ICLR 2023. arXiv v2 sửa 02/03/2024.
- arXiv: 2212.03827
- Tóm tắt: Trả lời câu hỏi yes/no chỉ từ activation chưa gắn nhãn, bằng cách tìm hướng thỏa mãn ràng buộc nhất quán giữa phủ định và khẳng định.
- Con số (abs): đánh giá trên "6 models and 10 question-answering datasets"; vượt zero-shot accuracy "by 4% on average"; "cuts prompt sensitivity in half".
- Đã mở nguồn: có (trang abs).

### 9. Challenges with unsupervised LLM knowledge discovery
- Tác giả: Sebastian Farquhar, Vikrant Varma, Zachary Kenton, Johannes Gasteiger, Vladimir Mikulik, Rohin Shah
- Venue, năm: arXiv (arXiv:2312.10029), tháng 12/2023.
- Tóm tắt: Chứng minh rằng các đặc trưng tùy ý cũng thỏa mãn cấu trúc nhất quán của CCS, nên CCS không phân biệt được tri thức với đặc trưng khác.
- Con số: Không có trong trang abs. Chưa xác minh mô hình nào được dùng.
- Đã mở nguồn: có (trang abs).

### 10. Language Models (Mostly) Know What They Know
- Tác giả: Saurav Kadavath và cộng sự (36 tác giả, Anthropic; trang arXiv liệt kê đầy đủ)
- Venue, năm: arXiv, nộp 11/07/2022 (v4 sửa 11/2022).
- arXiv: 2207.05221
- Tóm tắt: Mô hình lớn được hiệu chuẩn tốt trên câu hỏi trắc nghiệm và đúng/sai khi định dạng đúng. P(True) là tự đánh giá xác suất câu trả lời đúng; P(IK) dự đoán mô hình có biết câu trả lời hay không, có tổng quát một phần sang task khác nhưng hiệu chuẩn P(IK) trên task mới còn yếu.
- Con số: Trang abs không có con số.
- Đã mở nguồn: có.

### 11. Knowledge Neurons in Pretrained Transformers
- Tác giả: Damai Dai, Li Dong, Yaru Hao, Zhifang Sui, Baobao Chang, Furu Wei
- Venue, năm: ACL 2022. arXiv 2104.08696 (nộp 18/04/2021).
- Tóm tắt: Định nghĩa knowledge neurons bằng knowledge attribution; activation của chúng tương quan dương với việc biểu hiện fact. Thử chỉnh sửa tham số FFN trực tiếp trên hai case study.
- Mô hình: BERT, cloze task một từ. Giới hạn tự nêu: chưa trả lời được liệu kiến thức trong Transformer có dùng tổng quát được cho suy luận hay không.
- Con số: Trang abs không có con số.
- Đã mở nguồn: có.

### 12. Locating and Editing Factual Associations in GPT (ROME)
- Tác giả: Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov
- Venue, năm: NeurIPS 2022. arXiv 2202.05262, v5 sửa 13/01/2023.
- Tóm tắt: Liên kết sự thật trong GPT tự hồi quy được lưu ở các module FFN giữa tầng, tại token subject. ROME sửa trực tiếp tham số một hạng.
- Con số (đã mở bản HTML, bị cắt ở 100.000 ký tự đầu, Table 4 nằm trong phần đã đọc):
  - GPT-2 XL, CounterFact (Table 4, "Quantitative Editing Results"): Efficacy Score 100.0 (±0.1), Paraphrase Score 96.4 (±0.3), Neighborhood Score 75.4 (±0.7).
  - GPT-2 XL, zsRE (Table 1): Efficacy 99.8 (±0.0), Paraphrase 88.1 (±0.5), Specificity 24.2 (±0.5).
  - Giới hạn tự nêu: "we have not investigated other kinds of learned beliefs such as logical, spatial, or numerical knowledge."
- Đã mở nguồn: có.
- Ghi chú: Mô hình 1.5B, nên không dùng để kết luận cho 8B đến 32B.

### 13. Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability (Geiger và cộng sự)
- Tác giả: Atticus Geiger, Duligur Ibeling, Amir Zur, Maheep Chaudhary, Sonakshi Chauhan, Jing Huang, Aryaman Arora, Zhengxuan Wu, Noah Goodman, Christopher Potts, Thomas Icard
- Venue, năm: arXiv 2301.04709 (v1 nộp 01/2023, v4 sửa 05/2025). Trang arXiv chỉ liệt kê cs.AI. Chưa xác minh việc đăng JMLR 2025 (chỉ thấy trong snippet).
- Tóm tắt: Đặt can thiệp interchange (cố định một biến về giá trị nó có với input đối chứng) làm nền cho diễn giải cơ chế; độ chính xác interchange intervention đo mức một mô hình cấp cao là trừu tượng hợp lệ của mạng.
- Con số: Trang abs không có con số.
- Đã mở nguồn: có (trang abs).

### 14. Same Evidence, Different Target: Decoding How Diagnostic Evidence Bears on Causal Questions from Language-Model States
- Tác giả: Weiyi Kong, Zhuoran Li
- Venue, năm: preprint arXiv, nộp 29/07/2026 (cs.CL, cross cs.LG, một phiên bản).
- arXiv: 2607.26929
- Tóm tắt: Mỗi cặp prompt lặp lại đúng cùng một bằng chứng chẩn đoán nhưng đổi mục tiêu nhân quả. Readout tuyến tính trên hidden state cuối token ở block áp chót, phân loại Favors, Challenges, Unresolved, Wrong Target. Một cặp chỉ được tính khi cả hai prompt đều đúng.
- Mô hình: Qwen2.5-7B-Instruct, Qwen3-8B, Llama-3.1-8B-Instruct.
- Con số (trang abs):
  - Balanced accuracy 0.654 đến 0.659 trên các checkpoint (không gán cho từng mô hình).
  - Phục hồi 18 đến 21 cặp trên 49 cặp (98 prompt, 9 họ chẩn đoán).
  - Hai người gán nhãn đồng ý 95/98 prompt (96.9%).
  - Permutation null bảo toàn nhóm kịch bản; balanced accuracy và số cặp vượt null, nhưng giá trị null không có trên trang.
  - Readout huấn luyện không có ví dụ từ họ được đánh giá vẫn phục hồi 21 cặp, có ít nhất một cặp mỗi họ.
  - Hidden-state readout vượt linear classifier trên answer-option logits và text baselines; số liệu không có trên trang.
- Kiểm soát: Trang không nêu rõ shuffled-label control.
- Đã mở nguồn: có.
- Ghi chú: Đây là bài duy nhất đã mở có Qwen3-8B và probe trên câu hỏi nhân quả, nhưng mục tiêu là đọc mức độ bằng chứng liên quan đến câu hỏi, không phải hướng cause→effect.

### 15. Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States
- Tác giả: Subramanyam Sahoo, Vinija Jain, Aman Chadha, Divya Chaudhary
- Venue, năm: TrustNLP 2026 (theo snippet, chưa xác minh trên trang abs).
- arXiv: 2606.02907
- Tóm tắt: Probe tuyến tính trên Qwen3-14B đạt độ chính xác cao trên LogiQA 2.0, ARC-Challenge và αNLI, nhưng khi khử định dạng (source identity, option count, response length) thì về mức ngẫu nhiên. Kết luận: độ chính xác cao phản ánh định dạng tác vụ, không phải cấu trúc tính toán.
- Con số (trang abs): 100% cross-validated accuracy ở layer 32 trên 40; intrinsic dimension 20.6, 28.5, 33.6; trace-anchor agreement 42.5% so với 33.3% chance; steering với random control (n=20) cho p=0.286.
- Đã mở nguồn: có.
- Ghi chú: Cảnh báo quan trọng cho thiết kế probe: phải khử định dạng và kiểm soát nhãn.

### 16. Linear Representations of Hierarchical Concepts in Language Models
- Tác giả: Masaki Sakata, Takumi Ito, Sho Yokoi, Kentaro Inui, Benjamin Heinzerling
- arXiv: 2604.07886
- Con số Qwen3-14B (Accuracy và Causality, từ snippet): chưa xác minh; trang abs không nêu mô hình cụ thể ("Across four LMs") và không có số liệu trong nội dung đã đọc.
- Đã mở nguồn: có (trang abs). Không dùng con số.

### 17. MeCo: Adaptive Tool Use in Large Language Models with Meta-Cognition Trigger
- Tác giả: Wenjun Li, Dexun Li, Kuicai Dong, Cong Zhang, Hao Zhang, Weiwen Liu, Yasheng Wang, Ruiming Tang, Yong Liu
- arXiv: 2502.12961 (2025)
- Tóm tắt: Probe tín hiệu nhận thức nội tại để quyết định gọi công cụ hay retrieval, không fine-tune, chi phí thấp. Câu chính trong abstract: "MeCo reliably detects LLMs' internal cognitive signals and significantly improves tool-use decision-making."
- Mô hình: "multiple backbone models", không nêu tên. Không có số trong abstract.
- Đã mở nguồn: có.

### 18. LLM Agents Already Know When to Call Tools -- Even Without Reasoning (Probe&Prefill)
- Tác giả: Chung-En Sun, Linbo Liu, Ge Yan, Zimo Wang, Tsui-Wei Weng
- Venue, năm: NeurIPS 2026 (poster, theo snippet).
- arXiv: 2605.09252
- Tóm tắt: Probe tuyến tính trên last-token hidden state dự đoán có cần công cụ không, rồi prefill một câu định hướng trước khi sinh. Câu chính: "models already know when tools are needed, but fail to act on this knowledge during generation."
- Con số (trang abs): giảm 38% số lần gọi công cụ với mất 1.7% accuracy, trên tất cả mô hình thử (abstract nói "six models" nhưng không nêu tên). Baseline tốt nhất đạt mức giảm tương đương chỉ 6% hoặc cùng mức giảm với mất accuracy cao gấp 5 lần.
- Lưu ý sai khác: Snippet NeurIPS ghi 48%; abstract arXiv ghi 38%. Dùng 38% từ arXiv, chưa xác minh 48%.
- Đã mở nguồn: có.

## Nguồn chưa mở (không dùng làm căn cứ số liệu)
- Sinii et al., "Steering LLM Reasoning Through Bias-Only Adaptation", arXiv 2505.18706. Snippet cho thấy bảng Qwen2.5-1.5B GSM8K (Steering 73.84 so với Full-Tune 78.91), nhưng chưa mở; số liệu chưa xác minh.
- GeoSteer, arXiv 2601.10229 (Qwen3, GSM8K, +0.9 accuracy từ snippet): chưa mở, chưa xác minh.
- Kıcıman et al. (2023), direct LLM causal direction queries: chỉ nhắc qua snippet, chưa mở, chưa xác minh.

## Kết quả tổng hợp về câu hỏi cụ thể
- Probe hướng nhân quả (cause vs effect) trên Qwen3 hoặc mô hình mở 7B đến 32B: chưa tìm thấy bài đã xác minh. Bài gần nhất là Causal Tongue-Tie (2605.25891), nhưng dùng Qwen2.5 và Mistral, DeepSeek, không có Qwen3. Qwen2.5 72B và 32B đều có trong bài đó (dưới dạng NF4).
- Có kiểm soát shuffled-label trong Causal Tongue-Tie (selectivity +0.302 đến +0.361). Không thấy đối chứng surface-text (bag-of-words hoặc TF-IDF trên prompt) trong phần đã đọc; phải kiểm tra Appendix C.
- Qwen3-8B được probe trong 2607.26929 và 2606.02907 (Qwen3-14B). Không có bài nào đã mở so sánh probe với baseline surface-text cùng mô hình.

## Gợi ý cho đề tài
Một probe trên hidden state Qwen3-8B cho "biến nào gây ra biến nào" là khả thi về mặt tính toán: một forward pass trên prompt ngắn, lưu hidden state tại token cuối, rồi logistic regression, và 8B ở fp16 cần khoảng 16 GB nên phải chia hai T4 bằng device_map hoặc dùng 4-bit (ước lượng, chưa đo). Causal Tongue-Tie đã cho thấy kết quả tương tự trên Qwen2.5 (probe khoảng 0.97 so với Yes/No khoảng 0.50 trên anti-commonsense CLadder), nên đây là hướng có bằng chứng sơ bộ, nhưng cần lặp lại trên Qwen3-8B và không có sẵn số Qwen3. Kiểm soát bắt buộc gồm: (a) shuffled-label, báo cáo selectivity như Causal Tongue-Tie; (b) probe trên đặc trưng surface-text của prompt (bag-of-words, độ dài, thứ tự từ khóa) để loại trừ việc probe chỉ đọc bề mặt; (c) Yes/No output của chính mô hình để đo khoảng cách probe và đầu ra; (d) cặp đối xứng c→e và e→c để tránh đoán theo tần suất. Với "bài toán này có identifiable không", kiểm soát tương tự cần thêm các biến thể phản thực và probe chéo theo họ chẩn đoán, như 2607.26929 đã làm (readout không dùng ví dụ của họ được đánh giá vẫn phục hồi 21 cặp). Cảnh báo từ Geometry of Truth và Farquhar et al. là probe có thể đọc đặc trưng tương quan với nhãn, nên mọi probe cần permutation null và báo cáo theo nhóm. Chưa có số liệu đã xác minh nào cho thấy probe Qwen3-8B vượt baseline surface-text trên causal direction, nên giả thuyết này phải đăng ký trong REVIEW.md với ngưỡng trước khi chạy GPU.
