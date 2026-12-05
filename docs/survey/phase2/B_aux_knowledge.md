# Survey B (giai đoạn 2): cải thiện LLM mở 8B đến 32B bằng tri thức phụ có cấu trúc hoặc nhân quả

Ngày viết: 05/12/2026. Phạm vi: knowledge graph RAG, causal graph RAG, bảng luật và neuro-symbolic executor, truy xuất ví dụ đã giải, gọi công cụ (Python, sympy, DoWhy), và thích nghi rẻ (LoRA SFT trên tập train, rejection-sampling fine-tuning) dạy mô hình dùng nguồn phụ. Không lặp lại các bài đã có trong `docs/survey/external_knowledge_causal.md` (GraphRAG, HippoRAG, CausalRAG, CGMT, SARG, ToG, HtT, ChatRule, RuleRAG, Logic-LM, LINC, SatLM, ProverQA, A-CBO, LLM4Causal) và `docs/survey/A_cladder_scale.md` (CLadder, DoVerifier, CDCR-SFT, Caliper, debate Qwen3-32B, Structured Thinking, Causal-Audit, Causal Agent); các bài đó chỉ được nhắc lại khi cần để so sánh.

Quy ước độ tin cậy. "Đọc từ bảng" nghĩa là con số lấy từ bảng kết quả của bản HTML của bài (đọc qua công cụ tải trang, không phải từ đoạn trích của máy tìm kiếm). "Chưa kiểm chứng" nghĩa là chỉ thấy trong abstract, slide hoặc đoạn trích tìm kiếm; các con số này không được dùng làm căn cứ chính cho đề xuất.

Bối cảnh repo cần nhớ khi đọc. Round 9: trên CLUTRR, trích fact rồi ghép bằng bảng luật rút từ train hơn self-consistency cùng chi phí 21 đến 37 điểm ở 1.5B đến 7B (chuỗi ngắn), và hơn 24 điểm ở chuỗi dài chưa thấy tại 7B. Round 10: SFT LoRA trên chuỗi vàng lại hơn pipeline bảng luật (few-shot extraction) 15 đến 25 điểm ở 3B. Round 41b: lỗi còn lại của mô hình 3B đến 4B sau SFT là lỗi đọc fact (81 đến 88%), bảng luật làm verifier không sửa được; độ phủ của bảng luật cặp trên chuỗi vàng chỉ 53% (c5) và 75% (c6). Round 54 đến 56: trên CLadder anticommonsense, engine nhân quả đúng 99.5% với bản dịch vàng và 97.8% khi có loại truy vấn và hướng vàng, nhưng Qwen3-8B few-shot chỉ phân loại đúng loại truy vấn 28.7 đến 30% và hướng 47 đến 51%, nên engine chỉ hơn plain +0.3 đến +2.0 điểm (khoảng chứa 0).

## 1. Kết quả đã trích dẫn

### 1.1 Knowledge graph RAG cho QA nhiều bước, mô hình 7B đến 8B

| Bài, venue | Thiết lập | Con số | Độ tin cậy |
|---|---|---|---|
| RoG, Reasoning on Graphs (Luo, Li, Haffari; ICLR 2024; arXiv 2310.01061) | LLaMA2-Chat-7B fine-tune 3 epoch trên train WebQSP và CWQ cộng Freebase (216,006 mẫu planning, 30,465 mẫu retrieval-reasoning; 2 A100-80G, 38 giờ); sinh relation path làm kế hoạch, truy xuất path trên KG, suy luận | Hits@1 WebQSP 85.7, CWQ 62.6 so với LLaMA2-Chat-7B không KG 64.4 và 34.6, ChatGPT+CoT 75.6 và 48.9. Plug-and-play: LLaMA2-Chat-7B cộng planning của RoG 64.37 lên 74.20 (WebQSP), 34.60 lên 56.41 (CWQ) | Đọc từ bảng (Bảng 1, 3) |
| SubgraphRAG, Simple Is Effective (ICLR 2025; arXiv 2410.20724) | Chỉ huấn luyện một retriever MLP nhẹ trên subgraph; LLM đọc tập triple, không fine-tune | Llama3.1-8B-Instruct: WebQSP Macro-F1 70.57, Hit 86.61; CWQ 47.16 và 56.98. Cùng prompt, không triple: 35.86 / 51.90 và 25.64 / 32.34. Tức +34.7 Hit (WebQSP) và +24.6 Hit (CWQ) nhờ tri thức KG ở 8B. Bài cũng chỉ ra RoG-Joint có rò nhãn; RoG-Sep huấn luyện lại 82.19 và 60.55 Hit. GNN-RAG 85.7 và 66.8 Hit (như bài GNN-RAG báo) | Đọc từ bảng (Bảng 3, 6) |
| GNN-RAG (Mavromatis, Karypis; Findings ACL 2025) | GNN truy xuất path, LLM 7B tune đọc path | Hit 85.7 (WebQSP), 66.8 (CWQ), theo bảng của SubgraphRAG; abstract nói ngang GPT-4 với LLM 7B | Số đọc gián tiếp qua bảng SubgraphRAG |
| Less but Sufficient (arXiv 2611.01733, 2026) | Ngữ cảnh KG gọn chọn theo tri thức quan hệ, bảy LLM mở; WebQSP, CWQ | Ngang SubgraphRAG trên CWQ với khoảng một phần tư token; gate precision trả lời 18% (WebQSP) và 5% (CWQ) câu với độ đúng 90% và 96%; kiểm tra nhất quán chỉ phán được khoảng 2.5% fact | Chưa kiểm chứng (abstract) |
| Think-on-Graph 2.0 (ICLR 2025; arXiv 2407.10805) | Xen kẽ truy xuất trên graph và trên văn bản | AdvHotpotQA EM: Llama3-8B 20.8 lên 34.7, Qwen2-7B 17.9 lên 30.8 (so với trả lời trực tiếp, không phải CoT hay RAG) | Chưa kiểm chứng (slide ICLR) |
| The Reasoning Bottleneck in Graph-RAG (Findings EACL 2027; arXiv 2603.14045) | Graph-RAG trên HotpotQA, MuSiQue, 2Wiki với Llama-3.1-8B và 70B | Đáp án vàng nằm trong ngữ cảnh 77 đến 91% nhưng 73 đến 84% lỗi là lỗi suy luận; prompt kiểu SPARQL CoT +2 đến +14 điểm; Llama-8B được tăng cường đầy đủ ngang hoặc hơn Llama-70B không tăng cường | Chưa kiểm chứng (abstract) |
| RAG vs. GraphRAG (Han et al., arXiv 2502.11371) | So sánh có kiểm soát | Llama-3.1-8B, MultiHop-RAG: Community-GraphRAG Local 69.01 so với RAG 67.02, Global 64.40; RAG tốt hơn ở câu một bước | Chưa kiểm chứng (đoạn trích bảng) |
| Search-R1 (arXiv 2503.09516, bản v4) | RL dạy Qwen2.5-7B gọi search | EM RAG thường so với Search-R1-base: HotpotQA 0.299 lên 0.433, 2Wiki 0.235 lên 0.382, MuSiQue 0.058 lên 0.196; số thay đổi giữa các phiên bản | Chưa kiểm chứng (đoạn trích bảng), và RL quá đắt cho T4 |

Rút ra. Ở 7B đến 8B, KG có sẵn và sạch (Freebase subgraph) cho mức tăng rất lớn so với không truy xuất (+25 đến +35 Hit), và mức tăng vẫn còn +10 đến +22 Hits@1 khi chỉ cắm planning của RoG vào mô hình 7B. Với Graph-RAG trên văn bản (HotpotQA, MuSiQue), graph tự xây giúp ít hơn và không ổn định so với RAG thường; điểm nghẽn là suy luận, không phải truy xuất. Không bài nào trong nhóm này có thành phần nhân quả.

### 1.2 Tri thức nhân quả cho câu hỏi nhân quả thường thức (COPA, e-CARE)

| Bài | Thiết lập | Con số | Độ tin cậy |
|---|---|---|---|
| Unveiling Causal Reasoning in LLMs: Reality or Mirage? (arXiv 2506.21215, G²-Reasoner) | RAG từ một kho Q&A tri thức chung (Contriever, Faiss) cộng prompt định hướng nhân quả | LLaMA 3 8B: COPA vanilla 0.937, CoT 0.944, RAG 0.912, G²-Reasoner 0.948; e-CARE 0.778, 0.770, 0.760, 0.779; CausalProbe-H 0.652, 0.644, 0.655, 0.658. LLaMA 2 7B: COPA 0.752 lên 0.813 nhưng CoT đã 0.812 | Đọc từ bảng (Bảng 2) |
| SERE (Findings ACL 2026) | Truy xuất ví dụ theo đường khái niệm trên ConceptNet, cây cú pháp, mẫu nhân quả, cho event causality identification | Đo bằng F1 trên ESC, CTB, MAVEN-ERE; phần fine-tune dùng Qwen2.5-3B | Đọc phần đầu PDF, không lấy số |

Rút ra. Trên COPA và e-CARE, mô hình 8B đã gần trần (COPA 0.94) hoặc RAG không giúp (e-CARE: RAG thấp hơn vanilla 1.8 điểm, G²-Reasoner chỉ +0.1). Không có cơ sở để kỳ vọng +5 điểm từ tri thức phụ trên nhóm benchmark này ở 8B trở lên.

### 1.3 Suy luận quan hệ có cấu trúc (CLUTRR) với executor ký hiệu

| Bài | Thiết lập | Con số | Độ tin cậy |
|---|---|---|---|
| Path-of-Thoughts (Zhang et al.; TMLR 2026; arXiv 2412.17963) | Trích graph, tìm path, suy luận; PoT-Symbolic ghép bằng luật ASP do chuyên gia viết; CLUTRR đã bỏ thẻ tên | CoT-SC so với PoT-Symbolic: GPT-4o 59.4 lên 67.7 (+8.3); Llama3-70B 54.7 lên 65.9 (+11.2); GPT-4-turbo 54.6 lên 66.1; GPT-3.5 37.1 lên 54.1 (+17.0). LLM-ASP thuần dễ vỡ ở mô hình lập luận (o1-mini 20.2, GPT-5 minimal 2.3) | Đọc từ bảng (Bảng 1, 2) |
| SLR (arXiv 2506.15787) | Fine-tune trên dữ liệu logic tổng hợp | Llama-3.1-8B: trung bình +6.6 điểm trên các biến thể CLUTRR | Chưa kiểm chứng |
| Attention at Absolute Zero (arXiv 2611.11937) | Thêm một khối vào mô hình 7B đóng băng | CLUTRR 33% lên 65% | Chưa kiểm chứng (abstract, không nêu tên mô hình) |
| Repo, Round 9 và Round 10 | Qwen2.5 1.5B đến 7B | Trích fact rồi bảng luật hơn SC +21 đến +37; SFT trên chuỗi vàng ở 3B hơn pipeline +15 đến +25 | Số của repo |

Rút ra. Executor ký hiệu hơn CoT-SC 8 đến 17 điểm ở mô hình lớn và 21 đến 37 điểm ở 1.5B đến 7B (repo). Ở 8B đến 14B mức tăng so với CoT nhiều khả năng vẫn trên 10 điểm, nhưng baseline cần thắng thật sự là SFT đầu cuối trên cùng tập train, và ở 3B baseline này đã hơn pipeline.

### 1.4 Engine ngoài và thích nghi rẻ cho câu hỏi nhân quả có cấu trúc

| Bài | Thiết lập | Con số | Độ tin cậy |
|---|---|---|---|
| Generalization of RLVR Using Causal Reasoning as a Testbed (arXiv 2512.20760) | Tập RLCausal kiểu CLadder với graph 10 biến; train SCM từ 80 graph, dev và test từ 200 graph khác; 8,000 train mỗi rung; Qwen2.5-Instruct 3B, 7B, 32B; SFT và GRPO | Số chính chỉ có trong hình. Văn bản: RLVR tổng quát hóa trong và giữa các rung tốt hơn SFT với mô hình từ 7B, ở rung association và intervention; 3B không học được | Đọc thiết lập từ HTML, không có số |
| CDCR-SFT (arXiv 2508.12495; đã có trong survey A) | LoRA SFT trên vết suy luận dựng DAG từ train CLadder | Llama-3.1-8B: CoT-SC 72.88 lên 95.33 | Đã kiểm chứng ở survey A; trong phân phối |
| DoVerifier (EACL 2026; survey A) | Verifier do-calculus phản hồi cho mô hình 7B đến 8B | Biểu thức đúng 0.73 lên 0.93 (Llama3.1-8B) | Đã kiểm chứng ở survey A |
| ToRA (ICLR 2024; arXiv 2309.17452) | Imitation learning trên quỹ đạo dùng công cụ cộng output space shaping | ToRA-7B MATH 44.6%, hơn WizardMath-70B 22 điểm; trung bình +13 đến +19 điểm so với mô hình mở trên 10 bộ toán | Chưa kiểm chứng (abstract) |

### 1.5 Suy luận nhân quả trên dữ liệu bảng, có công cụ

| Bài | Thiết lập | Con số | Độ tin cậy |
|---|---|---|---|
| QRData (Liu et al.; Findings ACL 2024; arXiv 2402.17644) | 411 câu kèm bảng dữ liệu thật (269 nhân quả, 142 thống kê; 248 trắc nghiệm, 163 số, đúng nếu trong ±3%) | Nhân quả: ngẫu nhiên 27.2; Deepseek-coder-6.7B CoT 20.4, PoT 32.3, ReAct 21.2; GPT-4 CoT 42.8, PoT 36.8, ReAct 51.3, code interpreter 46.8; người 68.8. Không có mô hình mở 8B đến 14B thế hệ mới | Đọc từ bảng (Bảng 2) |
| DataMind, Scaling Generalist Data-Analytic Agents (ICLR 2026; arXiv 2509.25084) | SFT cộng RL trên 11,707 quỹ đạo lọc bằng self-consistency, Qwen2.5-Coder 7B và 14B | DABench pass@1 77.30 (7B), 80.29 (14B) so với GPT-4o ReAct 76.39; trung bình 68.10 và 71.16; chấm bằng GPT-4o-mini; không báo QRData | Đọc từ bảng |
| Causal Agent (arXiv 2408.06849) và CARL-GT (arXiv 2412.17970) | Agent gọi causal-learn, EconML; benchmark bảng và graph | QRData: agent GLM-4-Plus 57.3, GPT-3.5 52.4; CARL-GT kết luận LLM 7B đến 9B yếu trên dữ liệu bảng | Chưa kiểm chứng (đoạn trích) |

## 2. Khoảng trống

1. Không có kết quả nào trong tài liệu cho thấy tri thức nhân quả (causal graph, CausalNet, ConceptNet) tăng accuracy từ 5 điểm trở lên trên benchmark nhân quả có nhãn chính xác ở mô hình 8B đến 14B. Nhóm causal RAG (CausalRAG, CDF-RAG, CGMT, SARG) đo bằng Ragas, LLM judge, hoặc dùng GPT-4o; nhóm COPA, e-CARE có mức tăng dưới 1 điểm ở 8B (1.2).
2. Mức tăng lớn và chắc nhất ở 7B đến 8B đều đến từ tri thức có cấu trúc sạch được ghép bởi một executor hoặc retriever đã huấn luyện (KGQA: +25 đến +35 Hit; CLUTRR ký hiệu: +8 đến +17 ở mô hình lớn), không phải từ văn bản tự xây thành graph.
3. Mẫu số chung với kết quả của repo: tri thức phụ chỉ giúp khi bước đọc (dịch câu hỏi sang dạng engine dùng được) đủ đúng. Round 54 đến 56 và Round 41b đều vấp ở bước đọc. Tài liệu không có thí nghiệm nào dạy riêng bước đọc bằng LoRA rẻ cho mô hình 8B đến 14B rồi giao phần suy luận cho engine nhân quả, và đo tổng quát hóa sang cấu trúc graph chưa thấy, đối chứng với SFT đầu cuối trên cùng dữ liệu. RLCausal so SFT với RLVR nhưng không có engine; CDCR-SFT chỉ đo trong phân phối.
4. QRData chưa có số cho Qwen2.5 hoặc Qwen3 ở 8B đến 14B; mẫu nhân quả nhỏ (269 câu), nên mọi mức tăng dưới khoảng 8 điểm khó tách khỏi nhiễu.
5. Rủi ro chung cho CLadder và CLUTRR: cả hai sinh theo template. LoRA trên template có thể học thuộc bề mặt. Một kết quả bảo vệ được phải có tách theo story, theo graph hoặc theo độ dài, và một tập diễn đạt lại.

## 3. Đề xuất thí nghiệm (xếp hạng)

Ngưỡng chung: mức tăng ít nhất +5 điểm so với baseline tốt nhất của cùng mô hình trong số CoT không thinking, Qwen3 thinking, self-consistency cùng hoặc nhiều hơn số token, với khoảng paired bootstrap 95% loại 0. Số đo là accuracy trên nhãn chính xác. Chỉ dùng mô hình 8B trở lên.

### Đề xuất 1 (hạng 1): CLadder, LoRA dạy bước dịch, engine nhân quả làm phần suy luận, kiểm tra trên story và graph chưa thấy

Ý tưởng. Round 56 cho thấy engine đúng 97.8% khi loại truy vấn và hướng đúng, và cả hai chỉ là phân loại ngắn mà mô hình 8B few-shot làm ở mức ngẫu nhiên. Đây đúng là chỗ một LoRA rẻ giải quyết được: dạy mô hình dùng nguồn phụ, không dạy nó trả lời.

Dữ liệu và split (đã kiểm tra trên CPU từ `causal-nlp/CLadder`). `full_v1.5_default.csv` có 10,112 câu trên 47 story; 10 story `nonsense0` đến `nonsense9` không xuất hiện trong `test-anticommonsense-v1.5.csv` (10,392 câu, 37 story). Train: 3,842 câu của 10 story nonsense; bỏ ba graph IV, frontdoor, diamondcut khỏi train còn 2,331 câu. Bản dịch vàng (graph, loại truy vấn, xác suất, hướng) dựng tự động từ cột `reasoning` và `formal_form` bằng `demo_json`. Test chính: anticommonsense trên ba graph giữ lại (1,720 câu; lấy mẫu 600, phân tầng theo loại truy vấn), tức vừa khác story, vừa khác từ vựng, vừa khác cấu trúc graph. Test phụ: 600 câu anticommonsense trên bảy graph đã thấy (khác story). Kiểm tra bề mặt: 150 câu diễn đạt lại bằng Qwen2.5-32B NF4, kiểm tay 50 câu.

Mô hình. Qwen3-8B (train NF4, eval fp16 trên hai GPU); nhân rộng sang Qwen3-14B NF4 nếu 8B qua cổng.

Phương pháp. LoRA r 16 trên đầu ra JSON vàng (chỉ bản dịch, không có đáp án), 2 epoch; suy luận greedy không thinking, khoảng 250 token; engine `causalengine` cộng `causalengine2`; khi engine không trả lời (JSON lỗi, không xác định được) thì dùng đáp án CoT của chính mô hình (báo tỉ lệ fallback).

Baseline reviewer sẽ đòi. (a) CoT không thinking có câu trả lời ép buộc; (b) Qwen3 thinking với ngân sách 2,048 token, baseline plain mạnh nhất; (c) self-consistency 5 mẫu không thinking, tức nhiều token hơn pipeline khoảng 8 lần; (d) quan trọng nhất: LoRA SFT đầu cuối trên đúng 2,331 câu train với cột `reasoning` vàng làm chuỗi (kiểu CDCR-SFT), cùng r, cùng số bước; (e) LoRA SFT chỉ đáp án; (f) engine với dịch few-shot (Round 55 và 56); (g) trần engine với bản dịch vàng. Phân rã báo cáo: đúng loại truy vấn, hướng, cạnh, xác suất.

Mức tăng kỳ vọng và căn cứ. So với (a) đến (c): Qwen3-8B plain 52.7% (Round 55); với thinking chưa đo trên tập này, Qwen3-32B thinking trên toàn CLadder (phần lớn commonsense) 84.16% và rung 3 71.53% (survey A), nên Qwen3-8B thinking trên anticommonsense nhiều khả năng 60 đến 75%. Nếu LoRA đưa loại truy vấn và hướng lên trên 90% (phân loại câu template, cụm từ hỏi không phụ thuộc graph) và cạnh từ 88% (Round 56) lên trên 95% (câu mô tả cạnh là câu cục bộ), engine cho 80 đến 90%, tức +10 đến +25 điểm so với thinking. So với (d): trong phân phối, CDCR-SFT đạt 95.33% ở Llama-3.1-8B, nên trên graph đã thấy SFT đầu cuối có thể ngang pipeline; trên graph chưa thấy, RLCausal ghi nhận SFT tổng quát hóa kém, và pipeline tách phần suy luận nhân quả khỏi mô hình nên không cần học công thức của graph mới. Kỳ vọng +5 đến +15 điểm trên graph giữ lại, đây là giả thuyết chính có rủi ro.

Khả thi trên Kaggle 2×T4. Train LoRA NF4 Qwen3-8B trên khoảng 2,300 chuỗi ngắn (khoảng 1 triệu token mỗi epoch): khoảng 1.0 đến 1.5 giờ; baseline (d) và (e) mỗi cái khoảng 1.5 giờ; eval 1,200 câu: dịch 0.4 giờ, thinking khoảng 2.5 giờ, SC5 khoảng 3 giờ, CoT 0.7 giờ. Tổng 8B khoảng 10 đến 11 giờ GPU, chia ba kernel; 14B NF4 khoảng 16 giờ. Cổng CPU trước khi chạy GPU: `demo_json` dựng được JSON vàng cho ít nhất 98% câu train và engine đúng ít nhất 98% trên JSON vàng của ba graph giữ lại (dùng lại `tools/cladder_gate2.py`).

Rủi ro. (1) Trùng với agent A (causal QA có công cụ); cần thống nhất ai sở hữu CLadder. (2) Nhận xét template: trả lời bằng tách story nonsense sang anticommonsense, tách graph, tập diễn đạt lại. (3) Quy ước hướng (Round 56 ghi nhận có thể không suy ra được từ câu hỏi): LoRA học quy ước từ nhãn vàng, nên chênh giữa hướng few-shot và hướng LoRA phải báo như hệ quả của giao diện. (4) SFT đầu cuối có thể tổng quát hóa tốt; khi đó kết quả vẫn là +10 trở lên so với CoT và thinking nhưng không hơn SFT, và phải báo đúng như vậy. (5) Loại `nde`, `exp_away`, `collider_bias` vắng hoặc ít ở test giữ lại; báo theo loại.

Code dùng lại. `hgcd/cladder.py` (tải dữ liệu, `demo_json`, `extract_json`), `hgcd/cladder3.py` (thinking baseline, ép đáp án, `engine3`, bootstrap), `hgcd/causalengine.py`, `hgcd/causalengine2.py`, `hgcd/selftrain.py` (vòng LoRA NF4, adapter không merge), `hgcd/metrics.py`, `tools/cladder_gate2.py`, `tools/analyze_r56.py`, `tools/analyze_r57.py`.

### Đề xuất 2 (hạng 2): CLUTRR ở 8B và 14B, LoRA trích fact cộng bảng luật làm executor, tổng quát hóa theo độ dài

Ý tưởng. Round 9 đã cho thấy executor bảng luật mạnh và điểm nghẽn là trích fact. Ở 8B trở lên, và nhất là khi bước trích được dạy bằng LoRA trên cạnh vàng của train, điểm nghẽn này nhiều khả năng biến mất, vì trích fact là việc cục bộ từng câu, không phụ thuộc độ dài chuỗi.

Dữ liệu và split. CLUTRR (bộ đang dùng trong `hgcd/data.py`). Train LoRA trích fact trên story k từ 2 đến 4 (khoảng 3,000 story, cạnh vàng có sẵn); test c4 (k 2 đến 4, khác story), c5 (k 5 đến 8, độ dài chưa thấy), cộng k 9 đến 10 nếu có; 300 story mỗi tập; thêm điều kiện đổi tên và chèn câu nhiễu từ `hgcd/data.py` làm kiểm tra bề mặt.

Mô hình. Qwen3-8B và Qwen2.5-14B-Instruct NF4.

Phương pháp. LoRA trích danh sách (người, quan hệ, người) và giới tính; bảng luật rút từ train (`induce_table`, `extend_table`) ghép theo đường đi; khi bảng không có luật cho một cặp (độ phủ chỉ 53 đến 75% trong Round 41), mô hình tự ghép trên đường đã trích theo kiểu PoT-LLM; báo riêng phần được bảng phủ.

Baseline. CoT few-shot; Qwen3 thinking; SC cùng token; LoRA SFT đầu cuối trên chuỗi vàng (Round 10 s_plain, baseline mạnh nhất ở 3B); ablation ghép bằng LLM trên đúng fact đã trích (Round 9), để tách đóng góp của executor.

Mức tăng kỳ vọng. So với CoT và SC: tài liệu cho +8 đến +17 (Path-of-Thoughts, mô hình lớn) và repo cho +21 đến +37 ở 7B trở xuống, nên +10 điểm trở lên ở 8B đến 14B là khả năng cao. So với SFT đầu cuối: ở c4 có thể ngang hoặc thua (3B: SFT hơn pipeline 25 điểm, nhưng pipeline khi đó trích few-shot); ở c5 SFT 3B rơi còn 59%, nên lợi thế của executor nằm ở độ dài chưa thấy, kỳ vọng +5 đến +15 trên c5, phụ thuộc phần fallback.

Khả thi. LoRA trích fact khoảng 1 giờ mỗi mô hình; SFT đầu cuối khoảng 1 giờ; eval bốn arm trên 900 story khoảng 3 đến 4 giờ cho 8B, 5 đến 6 giờ cho 14B. Tổng khoảng 12 đến 14 giờ GPU.

Rủi ro. (1) Không phải nhân quả: phù hợp mục tiêu 3(a) (tri thức phụ, bảng luật) nhưng yếu với mục tiêu 2; nên trình bày như minh họa quy luật "tri thức phụ chỉ giúp khi bước đọc đủ đúng" bên cạnh đề xuất 1. (2) Độ phủ bảng luật giới hạn trần trên chuỗi dài. (3) Một số nhãn CLUTRR có lỗi (bài coupling LLM with logic programming đã ghi nhận), làm trần dưới 100%. (4) HtT, Path-of-Thoughts đã chiếm phần ý tưởng; đóng góp mới chỉ là quy mô 8B đến 14B, LoRA cho bước đọc và đối chứng SFT theo độ dài.

Code dùng lại. `hgcd/data.py` (`load_clutrr`, `sample_by_k`, `rename`, `distract`), `hgcd/causaldec.py` (`induce_table`, `compose`, `extract_messages`, `parse_facts`), `hgcd/cftrain.py` (s_plain SFT, `extend_table`), `hgcd/ruleverify.py`, `hgcd/intercheck.py`, `hgcd/metrics.py`.

### Đề xuất 3 (hạng 3): QRData nhân quả, thư viện công cụ nhân quả cộng ví dụ đã giải được truy xuất, rejection-sampling fine-tuning trên SCM tổng hợp

Ý tưởng. Hướng 3(b) của mục tiêu: mô hình đọc bảng số liệu, gọi pandas, statsmodels, DoWhy qua một API nhỏ (ước lượng ATE với adjustment set, kiểm định độc lập có điều kiện, hồi quy); kèm 3 ví dụ đã giải truy xuất theo loại câu hỏi. Dữ liệu train sinh trên CPU: SCM ngẫu nhiên 4 đến 8 biến, bảng 500 đến 5,000 dòng, câu hỏi ATE, hướng nhân quả, adjustment, với đáp án tính chính xác; Qwen3-14B sinh quỹ đạo có công cụ, giữ quỹ đạo đúng (RFT), LoRA.

Dữ liệu. QRData 411 câu (269 nhân quả) chỉ làm test; không có train chính thức, nên mọi huấn luyện dùng dữ liệu tổng hợp, tránh rò.

Mô hình. Qwen3-14B NF4 (một GPU), Qwen3-8B kiểm tra phụ.

Baseline. CoT; PoT với Python tự do (baseline chuẩn của QRData); ReAct; PoT với SC 5 mẫu; các arm của phương pháp tách riêng: chỉ API công cụ, API cộng ví dụ truy xuất, API cộng RFT.

Mức tăng kỳ vọng. QRData: PoT hơn CoT 11.9 điểm nhân quả với Deepseek-coder-6.7B; ReAct hơn CoT 8.5 điểm với GPT-4. Mức tăng của phần tri thức phụ so với PoT cùng mô hình chưa có trong tài liệu; ước lượng +3 đến +10 điểm. Với 269 câu, khoảng paired bootstrap khoảng ±5 điểm nếu 20% câu bất đồng, nên +5 là ngưỡng sát; cần mức tăng khoảng 8 điểm để kết luận.

Khả thi. Sinh quỹ đạo RFT trên 1,500 bài tổng hợp, nhiều lượt, thực thi code trên CPU: khoảng 5 đến 6 giờ GPU ở 14B; LoRA khoảng 1.5 giờ; eval 411 câu nhiều arm khoảng 4 giờ. Tổng khoảng 11 đến 12 giờ. Cần tải QRData (GitHub) lên Kaggle làm dataset, cài DoWhy trong kernel.

Rủi ro. Mẫu nhỏ, công suất thấp; khoảng cách phân phối giữa SCM tổng hợp và bảng thật trong QRData (biến liên tục, dữ liệu thiếu); câu trắc nghiệm có ngẫu nhiên 27.2% làm nhiễu; chưa có code nào trong repo cho sandbox thực thi. Trùng một phần với agent A.

Code dùng lại. `hgcd/selftrain.py` (sinh mẫu, lọc theo đáp án, LoRA NF4), `hgcd/vote2.py` (sinh N mẫu một lần, tính SC offline), `hgcd/metrics.py`, `hgcd/causalengine2.py` (tiêu chí backdoor dùng cho API adjustment set). Phần thực thi code và sinh SCM phải viết mới.

### Không đề xuất

COPA, e-CARE, CausalProbe với RAG nhân quả: 8B đã gần trần hoặc RAG không giúp (G²-Reasoner, đọc từ bảng). Graph-RAG trên MuSiQue, HotpotQA: không nhân quả, mức tăng không ổn định, và Round 11 của repo đã cho thấy hiệu ứng chính trên MuSiQue là fine-tune. KGQA trên WebQSP, CWQ (subgraph của RoG có sẵn trên Hugging Face) cho mức tăng lớn và chắc nhất ở 8B (+25 đến +35 Hit, SubgraphRAG) nhưng không có nhân quả và kết quả đã được công bố; chỉ nên giữ làm phương án dự phòng nếu người dùng nới mục tiêu 2. Search-R1 và các RL agent: quá đắt cho T4.

## 4. Khuyến nghị

Đề xuất 1 cho khả năng cao nhất có một kết quả nhân quả mạnh và bảo vệ được ở 8B: nó nhắm đúng hai bước mà Round 56 đã đo là điểm nghẽn, trần engine đã đo (97.8 đến 99.5%), dữ liệu train tách story và tách graph có sẵn trong CLadder, và chi phí khoảng 11 giờ GPU cho 8B. Mức tăng so với CoT, thinking và SC dự kiến từ +10 điểm trở lên; câu hỏi khoa học có rủi ro là phần hơn SFT đầu cuối trên graph chưa thấy. Đề xuất 2 là phương án gần như chắc có mức tăng so với CoT và SC nhưng không nhân quả. Đề xuất 3 khớp mục tiêu 3(b) nhất nhưng công suất thấp và phần lớn code phải viết mới.

## Nguồn

- RoG: https://arxiv.org/abs/2310.01061
- SubgraphRAG: https://arxiv.org/abs/2410.20724
- GNN-RAG: https://aclanthology.org/2025.findings-acl.856
- Less but Sufficient: https://arxiv.org/abs/2611.01733
- Think-on-Graph 2.0: https://arxiv.org/abs/2407.10805 , slide https://iclr.cc/media/iclr-2025/Slides/28367.pdf
- Reasoning Bottleneck in Graph-RAG: https://arxiv.org/abs/2603.14045
- RAG vs. GraphRAG: https://arxiv.org/abs/2502.11371
- Search-R1: https://arxiv.org/abs/2503.09516
- G²-Reasoner: https://arxiv.org/abs/2506.21215
- SERE: https://aclanthology.org/2026.findings-acl.2126.pdf
- Path-of-Thoughts: https://arxiv.org/abs/2412.17963
- SLR: https://arxiv.org/abs/2506.15787
- Attention at Absolute Zero: https://arxiv.org/abs/2611.11937
- RLVR với causal reasoning: https://arxiv.org/abs/2512.20760
- ToRA: https://arxiv.org/abs/2309.17452
- QRData: https://arxiv.org/abs/2402.17644
- DataMind: https://arxiv.org/abs/2509.25084
- Causal Agent: https://arxiv.org/abs/2408.06849 ; CARL-GT: https://arxiv.org/abs/2412.17970
- CLadder dữ liệu: https://huggingface.co/datasets/causal-nlp/CLadder
