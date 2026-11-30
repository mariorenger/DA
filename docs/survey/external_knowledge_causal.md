# Survey: tri thức ngoài và đồ thị nhân quả cho suy luận của LLM (2023 đến 2026)

Phạm vi: causal reasoning benchmark, LLM kết hợp causal graph hoặc causal inference engine, causal RAG và knowledge graph RAG, rule induction, neuro-symbolic solver, xây causal graph tự động từ corpus bài báo. Mục tiêu: chọn 3 đến 5 thí nghiệm kiểm chứng giả thuyết của thầy (LLM không tự suy luận nhân quả được, cần thông tin phụ như bảng luật hoặc đồ thị) dưới các ràng buộc của docs/research_constraints.md. Ngày viết: 2026-11-30.

Quy ước kiểm chứng: mọi bài trong mục 2 đã được tải PDF từ arXiv và đọc bằng pdftotext; con số trong bảng là con số em đọc trực tiếp trong văn bản hoặc bảng của bài. Những bài chỉ thấy qua snippet tìm kiếm không được đưa vào danh sách. Thư viện phần mềm (DoWhy, pgmpy, y0, z3, causal-learn) được nhắc như công cụ, không trích dẫn kết quả nào của chúng.

## 1. Bối cảnh từ repo, điều đã biết trước khi đọc tài liệu

* Round 41b (CLUTRR, bảng composition rút từ train, dùng làm step verifier): H-V1 và H-V2 trượt ở 4 trên 4 mô hình 1.5B đến 4B; tỷ lệ sửa lỗi 2.8 đến 10.7%; lỗi composition chỉ chiếm 8 đến 27% lỗi greedy, phần còn lại là hop error (đọc sai fact trong truyện); bảng có 10% luật sai làm mất 3.0 đến 12.5 điểm. Bài học: tri thức ngoài chỉ giúp khi nó thay đúng bước mà mô hình sai, và tri thức không chính xác thì có hại.
* Round 52 (Qwen3-8B, GSM-Plus): 112 trên 124 chuỗi sai là lỗi suy luận chứ không phải lỗi số học; probe trên hidden state không hơn surprisal; recompute cue kích hoạt bởi detector không hơn cue ngẫu nhiên. Round 53 chuyển sang chọn ở mức chuỗi (weighted voting).
* Ràng buộc: chỉ mô hình trên 7B (8B, 12B, 14B, 32B 4-bit); phương pháp tổng quát, luật hay đồ thị phải được xây tự động; dùng được như LLM thường hoặc kèm RAG; mục tiêu là tăng accuracy đo được; Kaggle 2 T4, HF transformers, khoảng 3 giờ GPU mỗi thí nghiệm; dữ liệu tải được từ Hugging Face hoặc arXiv API. Ngân sách GPU còn lại trước Round 53 là khoảng 7.5 giờ, Round 53 dự tính 2.5 đến 3 giờ mỗi mô hình, nên trong cửa sổ hiện tại chỉ chạy được một hoặc hai đề xuất. Thứ hạng ở mục 4 vì thế là quyết định chọn, không chỉ là danh sách.

## 2. Các bài đã mở và điều đã kiểm chứng

### 2.1 Benchmark suy luận nhân quả

| Bài | Link | Mô hình và kích thước | Con số đã kiểm chứng |
|---|---|---|---|
| CLadder (Jin et al., NeurIPS 2023) | https://arxiv.org/abs/2312.04350 | LLaMa 6.7B, Alpaca 6.7B, GPT-3 các bản, GPT-3.5, GPT-4 | 10K câu hỏi theo ba rung của Pearl. Random 49.27; LLaMa 44.03; Alpaca 44.66; GPT-4 62.03; GPT-4 với CausalCoT 70.40 (cộng 8.37). Bảng 3 (CausalCoT, GPT-4): trích graph node F1 99.34, edge F1 97.01, edit distance 1.69; bước estimand F1 khoảng 53; arithmetic 99. Lỗi nằm ở bước dịch câu hỏi sang estimand và áp dụng suy diễn, không ở bước đọc đồ thị. HF: causal-nlp/CLadder |
| Corr2Cause (Jin et al., ICLR 2024) | https://arxiv.org/abs/2306.05836 | 17 LLM, gồm LLaMa-7B, Alpaca-7B, GPT-3.5, GPT-4; fine-tune GPT2, LLaMA-7B, LLaMA2-7B, BERT, RoBERTa | Hơn 200K mẫu. GPT-4 F1 29.08; tốt nhất khi không fine-tune là BART MNLI 33.38; random uniform 20.38. Fine-tune RoBERTa-Large MNLI đạt 94.74 F1 nhưng rơi còn khoảng 39 khi paraphrase và khoảng 62 đến 68 khi đổi tên biến. Test split em tải: 1162 câu, 982 nhãn 0 và 180 nhãn 1 (luôn trả lời không đạt 84.5% accuracy, nên phải dùng F1). HF: causal-nlp/corr2cause |
| CausalBN-Bench (Zhou et al., IEEE TAI; arXiv 2404.06349, bản trước tên CausalBench) | https://arxiv.org/abs/2404.06349 | 19 LLM | Ba task: correlation, causal skeleton, causality identification. LLM đóng tốt với quan hệ đơn giản, kém thuật toán cổ điển khi mạng trên 50 node; yếu ở collider, khá ở chain. Kết luận của tác giả: LLM hiểu nhân quả qua liên tưởng ngữ nghĩa của tên thực thể |
| CRAB (Romanou et al., arXiv 2311.04284) | https://arxiv.org/abs/2311.04284 | nhiều LLM | Khoảng 2.7K cặp sự kiện thật từ timeline tin tức, nhãn độ mạnh nhân quả; mô hình kém hơn ở cấu trúc phức tạp so với chuỗi tuyến tính |
| Kiciman et al. (TMLR; arXiv 2305.00050) | https://arxiv.org/abs/2305.00050 | GPT-3.5, GPT-4 | Tübingen pairwise discovery 97% (cộng 13 điểm), counterfactual 92% (cộng 20), necessary và sufficient cause 86%. Đây là phía lạc quan: LLM giỏi tri thức nhân quả theo ngữ nghĩa |
| Causal Parrots (Zečević et al., TMLR 2023) | https://arxiv.org/abs/2308.13067 | phân tích lý thuyết và thực nghiệm | Lập luận rằng LLM chỉ lặp lại causal fact có trong dữ liệu huấn luyện (meta SCM), không suy luận nhân quả. Phía bi quan, gần ý thầy |
| Caliper (Yu, arXiv 2606.04915, 2026) | https://arxiv.org/abs/2606.04915 | Local: Phi-3-mini, Qwen2.5-7B, Mistral-7B, Llama-3.1-8B, Qwen2.5-14B AWQ; frontier đến 671B | Ẩn danh tên biến làm giảm accuracy CLadder trung bình 7.6 điểm ở rung interventional (5 mô hình 3.8B đến 14B). Bảng 1 (CLadder commonsensical): rung observational 48.8 đến 55.0, interventional 58.4 đến 64.8 ở các mô hình local. Nghĩa là 8B đến 14B gần mức ngẫu nhiên trên CLadder |
| Evaluating Causal Reasoning in LLMs, procedural generation (Clarke và Karn, arXiv 2610.38100, 2026) | https://arxiv.org/abs/2610.38100 | random forest và nhiều LLM thương mại | CLadder chứa pattern bề mặt có tính dự báo cao; random forest đạt kết quả tốt sau khi huấn luyện trên mẫu sinh ra; xóa phần văn bản quan trọng cho suy luận hầu như không đổi accuracy của LLM. Bắt buộc phải có control khi dùng CLadder |
| ReCITE (Saklad et al., ACL 2026; arXiv 2505.18931) | https://arxiv.org/abs/2505.18931 | Claude Opus 4.5, GPT 5.2, Gemini 3 Pro và Flash, GLM 4.7, Kimi K2, DeepSeek R1, QwQ 32B, Qwen 2.5 32B, Llama 3.1 8B | 292 bài báo thật có causal loop diagram; văn bản trung bình 40.5K ký tự (tối đa 171K), 25 node và 37 cạnh mỗi đồ thị, 87.7% node được nhắc trong văn bản. F1 tốt nhất 0.535 (Claude Opus 4.5, edge recall 0.305); Qwen 2.5 32B F1 0.386, edge recall 0.180; Llama 3.1 8B F1 0.295, edge recall 0.111. Domain tag: Engineering and Technology có ở 212 trên 292 bài. HF: RyanSaklad/ReCITE (gồm test, responses, evaluations) |
| Realizing LLMs causal potential (Srivastava et al., arXiv 2510.16530) | https://arxiv.org/abs/2510.16530 | position paper | Benchmark causal discovery phổ biến bị rò rỉ vào pretraining; đề nghị đánh giá trên nghiên cứu khoa học mới và phương pháp lai giữa prior từ LLM và thống kê |

### 2.2 LLM kết hợp causal graph, causal engine, hay verifier

| Bài | Link | Mô hình | Con số đã kiểm chứng |
|---|---|---|---|
| DoVerifier (He, Huang, Sachan, Jin; arXiv 2601.21210) | https://arxiv.org/abs/2601.21210 | Llama3.1-8B, Llama3.1-8B-Instruct, Mistral-7B, Gemma-7B-it | Verifier symbolic kiểm tra causal expression do LLM sinh có suy ra được từ graph theo luật do-calculus không. Feedback từ verifier nâng semantic correctness của expression, ví dụ 0.73 lên 0.93 (Llama3.1-8B), 0.90 lên 0.98 (Llama3.1-8B-Instruct). Đây là độ đúng của biểu thức, không phải accuracy câu trả lời cuối |
| LLM4Causal (COLM 2024; arXiv 2312.17122) | https://arxiv.org/abs/2312.17122 | fine-tune từ Llama-2 7B; so với GPT-4 | Mô hình fine-tune nhận câu hỏi, chọn và chạy công cụ causal, giải thích kết quả; Llama-2-7B gốc không theo được prompt. Dưới 7B nên chỉ dùng làm tham chiếu thiết kế |
| Long et al., Can LLMs build causal graphs (arXiv 2303.05279) | https://arxiv.org/abs/2303.05279 | GPT-3 | Dùng LLM chấm cạnh của graph y khoa; nhạy với cách diễn đạt và prompt |
| PC-SubQ (Sgouritsa et al., arXiv 2412.13952) | https://arxiv.org/abs/2412.13952 | năm LLM | Chia Corr2Cause thành các câu hỏi con theo từng bước của PC algorithm; cải thiện so với prompting cơ sở và bền với đổi tên biến, paraphrase |
| Structured Thinking (Sun, arXiv 2505.18034) | https://arxiv.org/abs/2505.18034 | Qwen3-32B | Cho mô hình dựng knowledge graph có cấu trúc qua tool call; Corr2Cause test F1 từ 32.71 lên 48.26 |
| Externalized CPDAG Summaries (Sun, arXiv 2609.31071, 2026) | https://arxiv.org/abs/2609.31071 | Qwen3.5-27B, Qwen3.6-27B, Qwen3.5-9B, Gemma-4-31B, GPT-5.4-mini | Mô hình tóm tắt CPDAG theo schema rồi kiểm tra claim, không fine-tune, không solver ngoài. Qwen3.5-27B F1 77.48 lên 86.48 (ba seed); Qwen3.5-9B 39.18 lên 59.56. Thay graph của mô hình bằng CPDAG tham chiếu thì phần lớn lỗi còn lại biến mất: lỗi nằm ở bước dựng graph. Chạy với vLLM, max_model_len 32768, có thinking: vượt khả năng T4 |
| A-CBO (Roy và Parbhoo, arXiv 2605.27567, 2026) | https://arxiv.org/abs/2605.27567 | LLaMA-7B, Gemma-3-12B, Llama-3.3-70B, Qwen3-30B, Qwen3.5-122B, GLM-5.1 | LLM đóng băng làm interventional oracle, vòng Bayesian ngoài chọn graph. Corr2Cause: GLM-5.1 F1 93.2 so với LLaMA-7B fine-tune 92.0; vòng ngoài cộng 45.8 (LLaMA-7B) đến 59.3 điểm (Qwen3-30B); Extended Corr2Cause cộng 13.3 (Gemma-3-12B) đến 23.2. Đây là bằng chứng mạnh nhất cho ý thầy: engine ngoài, không phải mô hình, tạo ra phần lớn accuracy |
| Causal Reasoning in Pieces (arXiv 2507.23488) | https://arxiv.org/abs/2507.23488 | o-series, DeepSeek-R | Pipeline in-context theo từng bước PC, cải thiện gần gấp ba so với baseline thông thường trên Corr2Cause |

### 2.3 Knowledge graph RAG và causal RAG

| Bài | Link | Mô hình | Con số đã kiểm chứng |
|---|---|---|---|
| GraphRAG (Edge et al., arXiv 2404.16130) | https://arxiv.org/abs/2404.16130 | GPT-4 | Hai corpus khoảng 1M và 1.7M token; câu hỏi global sensemaking; comprehensiveness win rate 72 đến 83% (podcast) và 72 đến 80% (news) so với vector RAG; đánh giá bằng LLM judge, không có nhãn chính xác |
| HippoRAG (Gutiérrez et al., NeurIPS 2024; arXiv 2405.14831) | https://arxiv.org/abs/2405.14831 | GPT-3.5-turbo-1106 cho OpenIE; Contriever, ColBERTv2; ablation Llama-3.1-8B và 70B | KG schemaless từ OpenIE và Personalized PageRank. Tốt hơn tới 20% so với SOTA retrieval trên MuSiQue và 2Wiki; rẻ hơn IRCoT 10 đến 20 lần. Llama-3.1-8B làm OpenIE cạnh tranh với GPT-3.5 trừ 2Wiki |
| HippoRAG 2 (Gutiérrez et al., arXiv 2502.14802) | https://arxiv.org/abs/2502.14802 | (bài dùng LLM lớn cho indexing) | Cải thiện 7% ở associative memory so với embedding model SOTA, không mất factual memory |
| CausalRAG (Wang et al., ACL Findings 2025; arXiv 2503.19878) | https://arxiv.org/abs/2503.19878 | GPT-4o-mini cho mọi framework | Corpus: bài báo lấy mẫu từ OpenAlex, tổng 21,285 token; câu hỏi do LLM sinh (5 câu mỗi tài liệu); thước đo Ragas (faithfulness, context precision, context recall); k bằng s bằng 3. Không có accuracy trên nhãn chính xác. Đây là khoảng trống gần ý thầy nhất |
| Causal Graphs Meet Thoughts (Luo et al., arXiv 2501.14892) | https://arxiv.org/abs/2501.14892 | GPT-4o, GPT-4o-mini | Lọc KG giữ cạnh nhân quả, căn retrieval theo CoT; MedMCQA và MedQA; tăng tới 10 điểm tuyệt đối; CGMT với GPT-4o đạt 92.90 và 88.36 so với Graph-RAG 86.89 và 83.07 |
| SARG, Structure-Augmented Reasoning Generation (Parekh et al., arXiv 2506.08364; tên bản đầu là CC-RAG) | https://arxiv.org/abs/2506.08364 | GPT-4o-mini làm teacher, DistilBERT phân loại hướng cạnh | Trích triple từ passage đã retrieve, dựng KG, duyệt multi-hop; HotpotQA, MuSiQue và hai corpus tự dựng (Bitcoin, Gaucher). Bộ phân loại hướng nhân quả distill đạt 99.13% test |
| Think-on-Graph (Sun et al., ICLR 2024; arXiv 2307.07697) | https://arxiv.org/abs/2307.07697 | ChatGPT, GPT-4, Llama2-70B-Chat | LLM beam search trên KG (Freebase, Wikidata); SOTA ở 6 trên 9 dataset, không huấn luyện |

### 2.4 Rule induction và rule-guided RAG

| Bài | Link | Mô hình | Con số đã kiểm chứng |
|---|---|---|---|
| Hypotheses-to-Theories, HtT (Zhu et al., arXiv 2310.07064) | https://arxiv.org/abs/2310.07064 | GPT-3.5, GPT-4 | Induction sinh luật trên train, giữ luật theo coverage và confidence; deduction tra luật. CLUTRR symbolic: cộng 11.1 đến 16.4 điểm; GPT-3.5 dùng luật do GPT-4 sinh cộng 27.2. Luật ngẫu nhiên làm hại. Quan trọng cho luận văn: trên CLUTRR dạng văn bản, cải thiện ở GPT-3.5 không đáng kể vì mô hình thường mắc lỗi khác lỗi luật. Đây chính là kết quả Round 41b, đã được công bố, và là lý do bảng luật đơn thuần là ngõ cụt ở 8B đến 14B |
| ChatRule (Luo et al., arXiv 2309.01538) | https://arxiv.org/abs/2309.01538 | ChatGPT | LLM đề xuất luật trên KG, xếp hạng bằng support, coverage, confidence, PCA confidence |
| RuleRAG (Chen et al., arXiv 2410.22353) | https://arxiv.org/abs/2410.22353 | LLAMA2 7B và 13B, ChatGLM2 6B, Mistral 7B v0.2, GPT-3.5-Turbo | Luật khai thác bằng AMIE từ KG (ICEWS14, YAGO, Wikidata, FB15K-237, NELL-995) dẫn retrieval và generation. RuleRAG-ICL cải thiện Recall@10 89.2% và Exact Match 103.1%, đây là mức tăng tương đối, không phải điểm tuyệt đối |

### 2.5 Neuro-symbolic solver

| Bài | Link | Mô hình | Con số đã kiểm chứng |
|---|---|---|---|
| Logic-LM (Pan et al., EMNLP Findings 2023; arXiv 2305.12295) | https://arxiv.org/abs/2305.12295 | gpt-3.5-turbo, text-davinci-003, gpt-4 | LLM dịch sang dạng symbolic, solver suy diễn, self-refine bằng thông báo lỗi; fallback về CoT khi không chạy được. Trung bình cộng 39.2% so với standard và 18.4% so với CoT (GPT-3.5); với GPT-4 cộng 24.98 và 10.44 |
| LINC (Olausson et al., EMNLP 2023; arXiv 2310.15164) | https://arxiv.org/abs/2310.15164 | StarCoder+ 15.5B, GPT-3.5, GPT-4 | LLM dịch sang FOL, Prover9 chứng minh, majority vote. ProofWriter: StarCoder+ với LINC hơn GPT-3.5 CoT 38 điểm và hơn GPT-4 CoT 10 điểm; FOLIO với GPT-4 ngang CoT; lỗi của LINC và CoT bổ sung cho nhau |
| SatLM (Ye et al., NeurIPS 2023; arXiv 2305.09656) | https://arxiv.org/abs/2305.09656 | code-davinci-002, code-davinci-001, text-davinci-003, gpt-3.5-turbo | Declarative prompting và SAT solver (z3); GSM-SYS hơn ProgLM 23 điểm; GSM 84.8 với self-consistency; trên CLUTRR (greedy, code-davinci-002) CoT khoảng 40.8, ProgLM 58.9, SatLM 68.3 theo bảng em trích bằng pdftotext (thứ tự cột cần đối chiếu lại PDF). Solver báo UNSAT hay AMBIG cho phép abstain, selective accuracy cao hơn |
| Intermediate Languages Matter (Beiser et al., arXiv 2502.17216) | https://arxiv.org/abs/2502.17216 | GPT-4o-mini, Ministral-8B, Llama-8B, DeepSeek-8B, DeepSeek-32B, DeepSeek-V3 (8B đến 671B) | Lựa chọn ngôn ngữ formal ảnh hưởng mạnh tới kết quả neuro-symbolic; FOL tốt hơn logic programming trên ProntoQA, ProofWriter, FOLIO |
| Adaptive LLM-Symbolic Reasoning (Xu et al., arXiv 2510.06774) | https://arxiv.org/abs/2510.06774 | GPT-4o, DeepSeek-V3, Llama-3.1-8B, Qwen-2.5-7B, Qwen-2.5-Coder-7B | Mô hình nhỏ tụt 8% (Llama-3.1-8B), 12.6% (Qwen-2.5-7B), 26.2% (Coder-7B) khi phải tự formal hóa; 60 đến 80% lỗi là formalization không hợp lệ; fine-tune bằng demonstration của mô hình lớn đạt 41.0% (Llama-3.1-8B), 50.1% (Qwen-2.5-7B) |
| ProverQA (Qi et al., ICLR 2025; arXiv 2502.06563) | https://arxiv.org/abs/2502.06563 | GPT-4o, Claude-3.5-Sonnet, Llama3.1-8B và 70B, Mistral-7B, Mistral-Large, Mixtral-8x22B | 1500 câu FOL sinh bằng Llama3.1-70B và Prover9, ba mức easy (1 đến 2 bước), medium (3 đến 5), hard (6 đến 9). Llama3.1-8B-Instruct với CoT: 75.6, 46.6, 33.6 (hard gần mức ngẫu nhiên ba lựa chọn); GPT-4o CoT 94.2, 79.4, 50.0. Dữ liệu có trường nl2fol (FOL vàng cho từng câu) và tập train provergen-5000. HF: opendatalab/ProverQA |

## 3. Tổng hợp: điều tài liệu nói về giả thuyết của thầy

1. Bằng chứng ủng hộ giả thuyết: ở 7B đến 14B, CLadder gần mức ngẫu nhiên (Caliper: 48.8 đến 64.8) và accuracy còn dựa vào tên biến; Corr2Cause gần ngẫu nhiên khi không có cấu trúc; A-CBO cho thấy vòng engine ngoài tạo ra 46 đến 59 điểm F1 trên Corr2Cause; Logic-LM, LINC, SatLM cho thấy solver ngoài hơn CoT rõ rệt ở mô hình lớn.
2. Điều kiện để tri thức ngoài có ích, rút từ chính các bài: tri thức ngoài phải thay đúng bước mà mô hình sai. CLadder (Bảng 3): mô hình đọc đồ thị gần đúng hết (edge F1 97) nhưng sai ở bước estimand (F1 khoảng 53), nên đưa bước estimand và tính toán cho engine là thay đúng chỗ. CLUTRR thì ngược lại: HtT và Round 41b đều thấy lỗi chủ yếu nằm ở bước đọc fact, nên bảng luật không chạm tới. Externalized CPDAG cũng thấy phần lớn lỗi còn lại nằm ở bước dựng graph.
3. Mô hình nhỏ formal hóa kém: 60 đến 80% lỗi của 7B đến 8B trong pipeline symbolic là formalization không hợp lệ (2510.06774). Đề xuất nào dùng solver đều phải đo riêng độ đúng của bước parse và có fallback.
4. Graph tự xây từ corpus thật vẫn còn yếu: trên ReCITE, Llama 3.1 8B chỉ thu được 11% cạnh. Causal RAG trên bài báo (CausalRAG) chưa được đánh giá bằng accuracy trên nhãn chính xác; GraphRAG và CausalRAG dùng LLM judge hoặc Ragas. Đây là khoảng trống, nhưng cũng là chỗ dễ thất bại nhất.
5. Benchmark tổng hợp có shortcut: 2610.38100 cho thấy CLadder chứa pattern bề mặt; Corr2Cause có premise theo template, nên pipeline parse cộng PC gần như chắc chắn đúng và chỉ chứng minh điều đã biết. Mọi kết quả trên hai bộ này phải kèm control.

### 3.1 Pilot không tốn GPU trên ReCITE (đã chạy)

Script: /tmp/claude-0/-home-user-DA/153a9331-9349-5ae8-a928-f4cb3c52c859/scratchpad/recite_pilot_final.py (bản sao tạm, không nằm trong repo). Dữ liệu: RyanSaklad/ReCITE test và responses (graph mà các mô hình đã sinh, được tác giả công bố). Câu hỏi sinh tự động từ graph vàng, chỉ dùng node được nhắc trong văn bản: edge (A tác động trực tiếp lên B; âm tính là cạnh đảo chiều không có trong graph vàng) và path (có đường nhân quả từ A tới B mà không có cạnh trực tiếp; âm tính là cặp không có đường; cân bằng 20 dương và 20 âm mỗi bài). Trả lời bằng tra graph mô hình đã sinh ở task có cho sẵn tên node (cạnh ghi bằng chỉ số node theo thứ tự alphabet, đã ánh xạ lại). Thước đo: balanced accuracy, 0.5 là mức ngẫu nhiên.

| Mô hình sinh graph (một lượt trên cả bài) | Edge precision | Edge recall | Edge balanced acc | Path balanced acc |
|---|---|---|---|---|
| Llama 3.1 8B Instruct | 0.129 | 0.121 | 0.522 | 0.536 |
| Qwen 2.5 32B Instruct | 0.222 | 0.181 | 0.557 | 0.558 |
| QwQ 32B | 0.439 | 0.365 | 0.656 | 0.615 |
| Claude Opus 4.5 | 0.523 | 0.521 | 0.735 | 0.694 |

Đọc: một graph do 8B đến 32B sinh trong một lượt chỉ cho mức trả lời câu hỏi nhân quả gần ngẫu nhiên khi tra graph (0.52 đến 0.56). Ở task không cho tên node, so khớp tên chính xác cho balanced accuracy khoảng 0.50 với mọi mô hình vì tên node do mô hình tự đặt không trùng tên vàng; số đó không dùng được và không được diễn giải. Hệ quả cho đề xuất C ở mục 4: phải có bước xây graph tốt hơn một lượt (chia chunk, cho tên node, bỏ phiếu cạnh) và một cổng dừng sớm.

## 4. Đề xuất thí nghiệm (xếp hạng)

Ký hiệu chung. Mô hình: Qwen3-8B fp16 trên hai T4 (đã dùng ở Round 52) và Qwen2.5-14B-Instruct NF4 (đã dùng ở Round 48, 53); Mistral-Nemo-12B là lựa chọn thay thế khi đã sửa lỗi tokenizer ghi ở Round 52. Thông lượng tham chiếu từ log của repo: Qwen2.5-14B NF4 batch 4 sinh 500 chuỗi GSM8K greedy trong 86 phút. Khoảng tin cậy: paired bootstrap trên câu hỏi, 2000 lần. Một seed trừ khi ghi khác. Baseline bắt buộc ở mọi đề xuất: plain CoT, và plain RAG ở cùng ngân sách token với tri thức ngoài.

### Đề xuất A (hạng 1): CLadder, Formalize then Engine, kèm nhánh rule library tự cảm sinh

* Giả thuyết. Ở 8B đến 14B, khi mô hình chỉ làm bước đọc (trích graph, loại query, các xác suất đã cho) và một causal inference engine tổng quát làm bước estimand và tính toán, accuracy tăng mạnh so với plain CoT và plain RAG. Lý do có thể kiểm tra trước: theo Bảng 3 của CLadder, bước đọc gần đúng hết còn bước estimand sai nhiều, tức là engine thay đúng bước mô hình sai, trái với tình huống CLUTRR của Round 41b.
* Thiết kế.
  1. Stage 0 (CPU, bắt buộc, cổng dừng). Parse trường reasoning vàng của CLadder thành graph, query, số liệu; cho engine tính đáp án; yêu cầu tối thiểu 98% trùng label. Nếu thấp hơn, dừng và sửa engine trước khi tốn GPU.
  2. Arm cot: plain CoT, 0-shot và 3-shot.
  3. Arm rag: 3-shot với ví dụ train gần nhất theo embedding, kèm reasoning vàng, số token prompt bằng arm fte.
  4. Arm fte: mô hình xuất cấu trúc theo schema chung (danh sách cạnh, treatment, outcome, loại query trong từ vựng Pearl gồm marginal, conditional, ATE, ETT, NDE, NIE, backdoor, collider, các xác suất số); engine tính; nếu output không parse được thì fallback về CoT, như Logic-LM.
  5. Arm rule (HtT): trên tập train, mô hình đề xuất estimand cho mỗi câu; luật được giữ khi engine tính ra đúng label với confidence và coverage vượt ngưỡng; lúc test, luật được retrieve theo loại query và graph mà mô hình đã trích. Arm này kiểm tra trực tiếp ý thầy về bảng luật xây tự động.
  6. Đo riêng độ đúng từng thành phần parse so với reasoning vàng (edge F1, đúng loại query, đúng số), để tách lỗi đọc và lỗi suy diễn.
* Bước xây tri thức tự động. Engine không chứa tri thức miền; nó dựng một SCM nhị phân tổng quát từ graph và các xác suất do mô hình trích, xác định estimand bằng thư viện có sẵn (y0 hoặc pgmpy cho identification, truncated factorization cho do-query, twin network cho counterfactual), không viết công thức riêng cho từng loại câu. Rule library của arm rule do chính mô hình sinh và được lọc tự động bằng nhãn train.
* Ràng buộc. Trên 7B: Qwen3-8B và Qwen2.5-14B. Tổng quát: engine dùng chung cho mọi SCM nhị phân, không mã theo miền; rule library sinh tự động. Ứng dụng: như một tool call của LLM thường. Đo được: accuracy trên nhãn chính xác.
* Control bắt buộc. Tách train và test theo story_id (47 story ở tập balanced). CLadder chỉ có 10 cấu trúc graph, nên arm rule được báo thêm ở chế độ bỏ ra hai cấu trúc (luật không thể nhớ graph sang estimand). Đánh giá chính trên test-anticommonsense-v1.5 và test-noncommonsense-v1.5 để loại lợi thế tên biến (Caliper). Text ablation theo 2610.38100: xóa các câu xác suất; fte phải rơi về mức ngẫu nhiên, còn nếu cot không đổi thì cot đang dùng shortcut.
* Dữ liệu. HF causal-nlp/CLadder: data/test-balanced-v1.5.csv (10112 câu), data/test-anticommonsense-v1.5.csv (10392), data/test-noncommonsense-v1.5.csv (10240); trường prompt, label, reasoning, graph_id, story_id, rung, query_type. Prompt trung bình 498 ký tự.
* GPU. Mẫu test 600 câu cân bằng theo rung, cộng 300 câu train cho induction. Khoảng 2100 lượt sinh ngắn (prompt khoảng 130 token, output 150 đến 300 token). Qwen3-8B: khoảng 2.5 giờ; Qwen2.5-14B NF4: khoảng 3 giờ, chạy riêng. Engine chạy trên CPU.
* Giả thuyết đăng ký. H-A1: fte hơn cot ít nhất 10 điểm trên anticommonsense ở cả hai mô hình, khoảng tin cậy không chứa 0. H-A2: fte hơn rag ít nhất 5 điểm. H-A3: trong các câu cot sai, ít nhất 60% có parse đúng (nghĩa là lỗi nằm ở bước engine thay thế). H-A4: rule kém fte, và ở chế độ bỏ hai cấu trúc thì rule mất phần lớn lợi thế.
* Kết quả dương: một phương pháp tổng quát, dùng được ngay, tăng accuracy đo được ở 8B đến 14B, và một bằng chứng đúng nghĩa cho giả thuyết của thầy với điều kiện rõ: tri thức ngoài có ích khi nó thay bước mà mô hình sai. Kết quả âm: nếu parse của 8B sai nhiều (như 60 đến 80% lỗi formalization trong 2510.06774), H-A3 trượt và kết luận là ở cỡ này điểm nghẽn đã chuyển sang bước đọc, giống Round 41b; vẫn báo cáo được nhờ phép tách lỗi.
* Rủi ro novelty. Gần nhất là CausalCoT (GPT-4 tự làm mọi bước, cộng 8.37) và DoVerifier (Llama3.1-8B, kiểm biểu thức và feedback, không đo accuracy câu trả lời). Em chưa tìm thấy bài chạy LLM 8B đến 14B cộng engine tổng quát end to end trên CLadder có control anticommonsense và ablation, nhưng ý tưởng này đơn giản nên rủi ro có bài chưa thấy là trung bình. Phản biện dễ gặp: engine gần với bộ sinh dữ liệu của CLadder. Trả lời: engine là phép suy diễn Pearl tổng quát, và phép tách lỗi cho biết đóng góp thật nằm ở đâu.

### Đề xuất B (hạng 2): ProverQA, formal hóa nhiều lần, solver, bỏ phiếu trên kết quả đã thực thi

* Giả thuyết. Ở 8B đến 14B, sinh K bản formal hóa FOL ở temperature 0.7, chạy solver trên từng bản, bỏ phiếu trên các bản thực thi được và fallback về CoT khi không bản nào chạy, sẽ hơn CoT self-consistency cùng K trên mức medium và hard. Đề xuất nối tiếp Round 53: chọn ở mức chuỗi, nhưng tín hiệu chọn là việc solver thực thi được và nhất quán, không phải confidence.
* Thiết kế. Arm cot (greedy), cot_sc (K bằng 4, majority), rag (ví dụ train gần nhất kèm reasoning vàng, cùng token), lm_greedy (một formal hóa cộng solver, kiểu Logic-LM, fallback CoT), lm_vote (K bằng 4 formal hóa cộng solver cộng majority), oracle parse (FOL vàng cộng solver, trần trên). Đo tỷ lệ thực thi được và độ đúng của từng câu FOL so với trường nl2fol vàng.
* Bước xây tri thức tự động. Mô hình tự dịch từng câu sang FOL theo few-shot lấy từ provergen-5000; solver là z3 (pip z3-solver) hoặc Prover9, dùng chung cho mọi bài toán FOL, không mã theo miền.
* Ràng buộc. Trên 7B; tổng quát (một solver FOL cho mọi văn bản có thể formal hóa); dùng như tool call; đo bằng accuracy ba lựa chọn.
* Dữ liệu. HF opendatalab/ProverQA: dev/easy.json, dev/medium.json, dev/hard.json (500 mỗi file; trường context, question, options, answer, nl2fol, conclusion_fol), train/provergen-5000.json.
* GPU. 300 câu medium cộng 300 câu hard; cot_sc 4 mẫu và lm_vote 4 mẫu là khoảng 5400 lượt sinh với output 200 đến 400 token. Một mô hình 8B: khoảng 3 giờ nếu giảm còn 400 câu; 14B NF4 chỉ chạy được 200 câu trong 3 giờ.
* Giả thuyết đăng ký. H-B1: lm_vote hơn cot_sc ít nhất 5 điểm trên hard ở Qwen3-8B. H-B2: lm_vote hơn lm_greedy ít nhất 3 điểm (bỏ phiếu sửa được lỗi formal hóa). H-B3: oracle parse đạt ít nhất 95% (kiểm tra solver).
* Kết quả dương: neuro-symbolic dùng được ở 8B với một cơ chế chọn tổng quát, và bằng chứng rằng engine ngoài cộng chọn ở mức chuỗi vượt tự kiểm tra của mô hình. Kết quả âm: tỷ lệ thực thi được thấp đến mức lm_vote rơi về CoT; báo cáo như giới hạn của formal hóa ở cỡ này, khớp 2510.06774.
* Rủi ro novelty: cao. LINC đã dùng majority vote trên nhiều formal hóa (StarCoder+ 15.5B), Logic-LM có self-refine. Đóng góp chỉ là phép so sánh có kiểm soát ở 8B đến 14B trên ProverQA hard với baseline self-consistency cùng K và oracle parse. Ngoài ra đây là suy luận logic, không phải nhân quả; nó chỉ phục vụ nhánh solver của giả thuyết.

### Đề xuất C (hạng 3): causal graph xây tự động từ corpus bài báo (ReCITE), đo bằng câu hỏi có nhãn chính xác

* Giả thuyết. Đây là đề xuất bám sát gợi ý của thầy (luật hoặc graph xây trên corpus miền như bài báo IT). Giả thuyết: một causal graph do chính mô hình 8B đến 14B xây theo chunk, có cho tên node và bỏ phiếu cạnh, khi được đưa vào prompt như tri thức phụ, giúp trả lời câu hỏi nhân quả về bài báo đúng hơn plain CoT trên văn bản bị cắt và plain RAG ở cùng ngân sách token.
* Thiết kế.
  1. Câu hỏi sinh tự động từ graph vàng như ở pilot (edge và path, cân bằng dương âm, chỉ node có trong văn bản). Lưu ý: đây là causal loop diagram có chu trình và dấu, nên do-calculus không áp dụng; câu hỏi chỉ hỏi ảnh hưởng trực tiếp và có đường ảnh hưởng.
  2. Arm cot: văn bản cắt còn tối đa 6K token (bài dài nhất 171K ký tự không vừa T4) cộng câu hỏi.
  3. Arm rag: BM25 hoặc embedding lấy top chunk theo câu hỏi, cùng số token với arm graph.
  4. Arm graph: offline, chia bài thành chunk khoảng 1.5K token, với mỗi chunk mô hình liệt kê cạnh giữa các node đã cho kèm câu trích dẫn; một cạnh được giữ khi xuất hiện ở ít nhất hai chunk hoặc hai mẫu; lúc hỏi, đưa đường đi liên quan cùng câu trích dẫn vào prompt và để mô hình trả lời.
  5. Arm graph_lookup: trả lời thuần bằng tra graph, để tách đóng góp của graph và của mô hình.
* Bước xây tri thức tự động: toàn bộ graph do mô hình xây từ văn bản, không có luật viết tay; cùng pipeline dùng được cho bất kỳ corpus nào (chọn tập con Engineering and Technology để gần miền IT).
* Ràng buộc. Trên 7B; tổng quát; đúng dạng auxiliary knowledge như RAG; đo bằng balanced accuracy trên nhãn chính xác từ graph vàng do tác giả bài báo vẽ.
* Cổng dừng sớm (từ pilot). Pilot cho thấy graph một lượt của 8B chỉ đạt 0.52 đến 0.54 khi tra. Chạy trước 30 bài: nếu edge recall của graph theo chunk dưới 0.30 hoặc graph_lookup dưới 0.60 balanced accuracy, dừng và báo cáo kết quả âm có kiểm soát.
* Dữ liệu. HF RyanSaklad/ReCITE (test.parquet 292 bài, trường input_text, nodes, edges, node_explicitness, domains; responses.parquet chứa graph của 11 mô hình, dùng làm baseline không tốn GPU).
* GPU. 120 bài thuộc Engineering and Technology, trung bình khoảng 10K token, khoảng 8 chunk mỗi bài, 2 mẫu mỗi chunk: khoảng 1900 lượt sinh output khoảng 300 token cộng 120 bài nhân 40 câu hỏi ở ba arm (câu trả lời ngắn). Qwen3-8B: khoảng 3 giờ, sát giới hạn; 14B không vừa trong một phiên.
* Giả thuyết đăng ký. H-C1: graph hơn cot ít nhất 5 điểm balanced accuracy trên path. H-C2: graph hơn rag ít nhất 3 điểm ở cùng token. H-C3: edge recall theo chunk ít nhất gấp đôi mức một lượt của cùng cỡ (0.121 ở Llama 3.1 8B).
* Kết quả dương: lần đầu có bằng chứng accuracy trên nhãn chính xác rằng causal graph tự xây từ bài báo giúp mô hình 8B; trả lời trực tiếp gợi ý của thầy. Kết quả âm (khả năng cao theo pilot): graph xây tự động ở cỡ này quá thiếu cạnh, tri thức ngoài không chính xác nên không giúp hoặc có hại, đúng như phần noisy table của Round 41b; vẫn là kết quả âm có kiểm soát đáng báo cáo.
* Rủi ro novelty: thấp ở phần đánh giá (CausalRAG dùng Ragas với câu hỏi LLM sinh trên 21K token; ReCITE chỉ đo chất lượng graph), cao ở phần phương pháp (chunk và vote là kỹ thuật quen thuộc, gần SARG và HippoRAG). Rủi ro chính là kết quả, không phải novelty.

### Đề xuất D (hạng 4): Corr2Cause và Extended Corr2Cause, parse rồi chạy PC, làm kiểm tra trần

* Giả thuyết. Khi mô hình chỉ chép premise thành danh sách quan hệ độc lập có điều kiện và hypothesis thành một truy vấn trên CPDAG (parent, ancestor, collider, confounder), còn PC algorithm với oracle CI test (causal-learn) làm phần suy diễn, F1 gần trần; mức tăng so với CoT là thước đo khoảng cách giữa tự suy luận và engine.
* Thiết kế. Arm cot, rag (ví dụ train cùng template, cùng token), parse_pc, và kiểm tra trên perturbation_by_paraphrasing và perturbation_by_refactorization. Thước đo F1 (lớp dương chỉ 15.5% ở test).
* Ràng buộc. Trên 7B; engine tổng quát; đo được. Yếu điểm: premise theo template nên bước parse có thể thay bằng regex, khi đó kết quả không chứng minh gì về LLM. Chỉ có ý nghĩa nếu chạy thêm trên bản paraphrase và Extended Corr2Cause (HF Amartya77/Extended_Corr2Cause, đến 24 biến, theo A-CBO), nơi parse khó hơn.
* Dữ liệu. HF causal-nlp/corr2cause (train, dev, test 1162 câu, hai cấu hình perturbation).
* GPU. 1162 câu test ngắn, ba arm, Qwen3-8B: khoảng 1.5 giờ.
* Kết quả dương: F1 trên 90 với 8B, so với CoT dưới 40, tức một con số minh họa rất rõ cho giả thuyết của thầy. Kết quả âm: parse sai ở bản paraphrase.
* Rủi ro novelty: rất cao. A-CBO (Gemma-3-12B, LLaMA-7B, F1 đến 93.2) và Externalized CPDAG (Qwen3.5-9B 39.18 lên 59.56) đã chiếm chỗ này. Chỉ nên dùng làm sanity check hoặc một hình minh họa trong chương giới thiệu, không phải đóng góp.

### Không đề xuất

* Bảng luật hay rule library dùng làm step verifier trên CLUTRR, ở bất kỳ cỡ nào: Round 41b và HtT (CLUTRR văn bản, GPT-3.5) đều cho thấy lỗi nằm ngoài luật.
* GraphRAG hay HippoRAG trên MuSiQue và 2Wiki với Llama 8B: HippoRAG đã có ablation Llama-3.1-8B; không có thành phần nhân quả; novelty thấp.
* Fine-tune kiểu LLM4Causal: ngoài ngân sách và mô hình gốc dưới 7B.

## 5. Xếp hạng và khuyến nghị

1. A (CLadder, Formalize then Engine cộng rule library tự cảm sinh): khả năng tăng accuracy cao nhất, rẻ nhất (prompt ngắn), có Stage 0 trên CPU, kiểm tra cả hai dạng tri thức ngoài mà thầy nêu (engine và bảng luật tự xây), và có lý do đã kiểm chứng (Bảng 3 CLadder) vì sao lần này tri thức ngoài thay đúng bước mà mô hình sai. Nếu ngân sách chỉ đủ một thí nghiệm, chạy A với Qwen3-8B.
2. B (ProverQA, formal hóa nhiều lần cộng solver cộng bỏ phiếu): khả năng tăng tốt, nối với Round 53, nhưng novelty thấp và không phải nhân quả.
3. C (ReCITE, causal graph tự xây từ bài báo): bám sát gợi ý của thầy nhất, nhưng pilot cho thấy graph của 8B đến 32B gần mức ngẫu nhiên khi tra; chỉ chạy khi thầy muốn chương miền mở, và luôn qua cổng 30 bài trước.
4. D (Corr2Cause parse cộng PC): con số đẹp nhưng gần như đã được công bố; chỉ dùng làm minh họa.

Gợi ý câu nói với thầy: tài liệu và dữ liệu của luận văn ủng hộ giả thuyết của thầy ở dạng có điều kiện. Tri thức ngoài giúp mô hình 8B đến 14B khi nó thay bước suy diễn mà mô hình làm sai (CLadder, Corr2Cause, ProverQA), và không giúp khi lỗi nằm ở bước đọc (CLUTRR, Round 41b) hoặc khi tri thức ngoài tự xây còn thiếu và sai (ReCITE pilot).
