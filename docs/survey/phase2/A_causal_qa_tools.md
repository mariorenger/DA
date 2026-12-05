# Survey giai đoạn 2, chủ đề A: causal QA với LLM mở 8B đến 32B, có công cụ nhân quả ngoài hoặc tri thức cấu trúc

Ngày viết: 05/12/2026. Phạm vi: CLadder, Corr2Cause, CaLM, CausalProbe, QRData và causal tabular, CausalCoT, DoVerifier, causal agent, program-aided và tool-using causal reasoning, small causal reasoner fine-tune. Không lặp lại các bài đã có trong `docs/survey/A_cladder_scale.md` và `docs/survey/external_knowledge_causal.md` (CLadder gốc, DoVerifier, debate Qwen3-32B, CDCR-SFT, Structured Thinking, Causal-Audit, Causal Agent trên CausalTQA, Caliper, Corr2Cause gốc, PC-SubQ); chỉ nhắc lại con số khi cần cho đề xuất.

Quy ước kiểm chứng: "đã đọc" nghĩa là con số lấy từ toàn văn (PDF tải về rồi `pdftotext`, hoặc bản HTML arXiv). "Chưa kiểm chứng" nghĩa là chỉ thấy qua snippet tìm kiếm hoặc nhớ lại; không dùng làm căn cứ chính.

## 0. Phát hiện quan trọng nhất (kiểm tra trên CPU trong lúc khảo sát): bước dịch thất bại vì câu hỏi bị cắt khỏi dữ liệu

Các file `data/test-*-v1.5.csv` của HF `causal-nlp/CLadder` (anticommonsense, commonsense, noncommonsense, balanced) có cột `prompt` **chỉ chứa phần bối cảnh và các xác suất, không chứa câu hỏi cuối**. Kiểm tra ngày 05/12/2026:

* Tỉ lệ prompt chứa dấu `?`: 0.0 ở cả bốn file test v1.5; 1.0 ở `data/full_v1.5_default.csv`.
* Với 10,112 id của `test-balanced-v1.5.csv`, prompt của file test luôn là tiền tố của prompt trong `full_v1.5_default.csv` (100%); phần thiếu đúng là câu hỏi, ví dụ "If we disregard the mediation effect through wife, would husband positively affect alarm clock?".
* Trong `test-anticommonsense-v1.5.csv`, 17.5% các prompt phân biệt được dùng chung cho các item có query type khác nhau và 34.9% dùng chung cho các item có nhãn khác nhau. Ví dụ prompt của một item `ate` và một item `ett` (cùng câu chuyện cà phê và chuông báo) giống hệt nhau từng chữ. Không mô hình nào phân biệt được ate với ett, hay yes với no, từ input đó.
* `hgcd/cladder.py` (R54, R55), `hgcd/cladder_cls.py` (R56) và `hgcd/cladder3.py` (R57, chưa chạy) đều đánh giá trên `load(args.split)` với `split = test-anticommonsense-v1.5.csv` và dùng `ev.prompt`; `results/cladder/q3-8b_v2/args.json` xác nhận split này. Trong khi đó demonstration được lấy từ `full_v1.5_default.csv`, tức demo có câu hỏi còn item đánh giá thì không.

Hệ quả: các con số "loại truy vấn đúng 28.7 đến 30%", "direction đúng 47 đến 52% (ngẫu nhiên)", "plain 52.7% (ngẫu nhiên)" của R54 đến R56 là hệ quả của input thiếu câu hỏi, không phải giới hạn năng lực của Qwen3-8B. Phần ceiling (gold parse cộng engine 99.5% và 97.8%) không bị ảnh hưởng vì nó đọc trường `reasoning`. Kết luận "khép hướng engine ở Qwen3-8B" trong REVIEW.md (R56) cần được rút lại và ghi chú.

Bằng chứng định lượng rằng câu hỏi chứa đủ thông tin về query type (CPU, scikit-learn, không dùng LLM): trên `full_v1.5_default.csv`, chia 47 story làm hai nửa (seed 0); tập đánh giá là 300 item `question_property == anticommonsense` thuộc nửa A; pool là toàn bộ item thuộc nửa B (4,177 item, story không giao nhau). Chỉ dùng câu cuối của prompt (câu hỏi):

| Biểu diễn câu hỏi | kNN top-1 query type | kNN có query type đúng trong 4 láng giềng | Logistic regression |
|---|---|---|---|
| câu hỏi thô (TF-IDF 1 đến 3-gram) | 92.0% | 92.0% | 100.0% |
| câu hỏi với tên biến bị che (từ xuất hiện trong bối cảnh thay bằng V) | 100.0% | 100.0% | 100.0% |
| so sánh: prompt của file test v1.5 (không có câu hỏi), cùng thiết kế | 51 đến 56% | 64 đến 73% | 56 đến 57% |

Script: `/tmp/claude-0/s/820112132341/scratchpad/knn3.py` (có câu hỏi) và `/tmp/claude-0/s/820112132341/scratchpad/knn.py`, `knn2.py` (không có câu hỏi). Tập `full_v1.5_default.csv` có 3,129 item anticommonsense có câu hỏi (37 story; marginal 500, backadj 497, correlation 458, ate 441, ett 392, det-counterfactual 345, nie 262, nde 120, exp_away 57, collider_bias 57; yes 1,588, no 1,541), đủ cho mọi thiết kế dưới đây.

Ghi chú: Caliper (arXiv 2606.04915) in ví dụ prompt "For people who do not drink coffee, the probability of ringing alarm is 42%." và báo rung observational 48.8 đến 55.0 ở 7B đến 14B; có thể (chưa kiểm chứng) bài này cũng dùng bản thiếu câu hỏi. Khi trích Caliper làm baseline cần thận trọng.

## 1. Kết quả đã trích dẫn, có số và venue

### 1.1 CLadder: baseline của mô hình mở và phương pháp dùng công cụ

| Bài, venue | Thiết lập | Con số (đã đọc trừ khi ghi khác) |
|---|---|---|
| From Causal Parrots to Causal Prophets? (Shrestha, Malberg, Groh; NLP4DH workshop tại NAACL 2025, aclanthology 2025.nlp4dh-1.29) | 1,000 câu commonsense lấy mẫu từ CLadder, thêm bản anti-commonsense và nonsensical do GPT-4o viết lại (không phải split anticommonsense gốc); input-output prompting | Llama 3.1 8B: trung bình toàn bài 59.1; commonsense 64.9 (R1 68.1, R2 79.7, R3 54.3); anti-commonsense 58.6 (R1 61.7, R2 69.0, R3 50.3); nonsensical 53.8; Mistral 7B 53.1; Llama 3.1 70B 78.6; GPT-4o 82.0; DeepSeek R1 88.1 (trung bình toàn bài). Bảng 4, GPT-4o trên anti-commonsense: IO 82.4, CoT 83.7, CausalCoT 80.2, SC-10 80.3, CausalToT 86.5, **CausalPoT (sinh code DoWhy, chạy, đưa ước lượng lại cho LLM) 90.3**, riêng rung 3 từ 68.8 lên 90.2. CausalPoT chỉ chạy với GPT-4o, không có số ở 8B. Bài cũng trích Yu et al. (2025): script Python giải 100 câu CLadder đúng 76% (chưa kiểm chứng) |
| Evaluating Causal Reasoning in LLMs: procedural generation (Clarke, Karn, Murray, Hill, Jensen; arXiv 2610.38100, 10/2026) | Sinh lại 9,866 câu bằng code gốc của CLadder; random forest trên đặc trưng bề mặt; LoRA (r 16, alpha 32, 5 epoch, lr 2e-4) trên CLadder công khai, test trên tập sinh lại | Random forest trên đặc trưng bề mặt: 86.8% tổng (ate 96.8, collider_bias 100, marginal 93.8, det-counterfactual 48.6). Zero-shot: Llama-3.1-8B-Instruct 55.7, OLMo-3-7B 55.3, Qwen2.5-3B 52.1, OLMo-3.1-32B 63.9. LoRA trên nhãn yes/no: mọi mô hình vượt 80% với 2,000 mẫu và vượt 94% với 16,000 mẫu, tốc độ tăng như nhau ở 3B và 32B, tác giả đọc là học shortcut. Mô hình đạt điểm cao trên CLadder không hơn ngẫu nhiên trên CounterBench |
| When Many Answers Are Valid, Voting Fails: CALVER (Vaidya, Jerzak, Sprague, Yin, Ho; arXiv 2608.03506, 08/2026) | Verifier ký hiệu chấm trace có cấu trúc theo d-separation, backdoor, do; chọn best-of-K không cần nhãn; Qwen2.5 7B, 14B, 32B (cả NF4), Mistral NeMo 12B; K = 8, T 0.8 | CLEAR find-one-valid: CALVER 42.1% so với tốt nhất trong các scorer chung 30.5%; hơn plurality +11.3 [7.8, 14.9], hơn reward model 8B +11.6, hơn LLM judge +14.8; judge Qwen2.5-72B không hơn plurality (+0.4). Với SFT 7B, CALVER tăng theo K: 20.6 (K 1), 38.1 (K 4), 44.7 (K 8), 57.9 (K 32) trong khi plurality dừng ở 32.5. **Chọn ứng viên bằng DoVerifier nâng first-sample accuracy từ 49.6% lên 80.0% trên 240 câu causal identification**. Bộ chọn chỉ kiểm định dạng (bỏ phần ngữ nghĩa nhân quả) chỉ đạt 23.5%: lợi ích đến từ predicate nhân quả thực thi được |
| Generalization of RLVR Using Causal Reasoning as a Testbed (arXiv 2512.20760, 12/2025) | Qwen2.5-Instruct 3B, 7B, 32B; đồ thị ngẫu nhiên 10 biến nhị phân, ba rung, 8,000 train mỗi rung | RLVR (GRPO, DAPO) hơn SFT ở association và intervention từ 7B trở lên, kém ở 3B và ở counterfactual mọi kích thước; số chỉ có trong hình (không trích được số chính xác). Không đánh giá trên CLadder |
| Debate trên CLadder (arXiv 2511.22854), CDCR-SFT (2508.12495), DoVerifier (EACL 2026) | đã đọc trong survey trước | Qwen3-32B một agent 84.16 toàn CLadder; CDCR-SFT Llama-3.1-8B 72.88 lên 95.33 (trong phân phối); DoVerifier: biểu thức của Llama3.1-8B đúng 0.73, phản hồi của verifier nâng lên 0.93 |
| Causal Tongue-Tie (arXiv 2605.25891) | chưa kiểm chứng, snippet | Qwen2.5-7B-Instruct 0.500 và Qwen2.5-14B-Instruct 0.525 trên một lát "anti-causal-shortcut" của CLadder |
| tunedailabs/causal-reasoning-qwen-7b (model card HF) | chưa kiểm chứng, tự báo | Adapter trên Qwen2.5-7B tự báo 96.96% trên 10,112 câu CLadder; không có peer review |

Không tìm thấy bài nào báo con số Qwen3-8B hay Qwen3-14B trên CLadder (có câu hỏi), có hay không thinking. Cận dưới hợp lý cho mô hình 8B không thinking là 55 đến 60 (Llama-3.1-8B 55.7 và 58.6 ở hai bài trên); cận trên cho mô hình lập luận cùng họ là Qwen3-32B 84.16 (toàn CLadder, phần lớn commonsense).

### 1.2 Program-aided và solver-aided translation ngoài miền nhân quả (cơ sở cho bước dịch)

| Bài, venue | Nội dung liên quan | Con số |
|---|---|---|
| LINC (Olausson et al., EMNLP 2023, Outstanding Paper) | LLM dịch tiền đề sang first-order logic, Prover9 suy diễn, majority vote trên K bản dịch | Abstract (đã đọc): StarCoder+ 15.5B với LINC trên ProofWriter hơn GPT-3.5 CoT 38 điểm và GPT-4 CoT 10 điểm; GPT-4 với LINC hơn CoT 26 điểm trên ProofWriter, ngang trên FOLIO. K = 10 (chưa kiểm chứng) |
| Logic-LM (Pan et al., Findings EMNLP 2023) | dịch sang ngôn ngữ của solver, self-refine bằng thông báo lỗi của solver | chưa kiểm chứng số; chỉ GPT-3.5 và GPT-4 |
| CARING (Findings NAACL 2025) | LLM sinh biểu diễn ký hiệu, Prolog suy luận | chưa kiểm chứng số |
| Rubin et al. EPR (NAACL 2022); DAIL-SQL (Gao et al., VLDB 2024) | chọn demonstration theo độ giống câu hỏi và độ giống skeleton đã che tên thực thể | là căn cứ phương pháp cho retrieval demo trong Đề xuất 1; không trích số |
| Let Me Speak Freely? (Tam et al., EMNLP 2024 Industry) | ép định dạng JSON chặt có thể làm giảm chất lượng suy luận | căn cứ cho thiết kế: để mô hình đọc tự do rồi xuất schema, hoặc chỉ ràng buộc phần JSON cuối; chưa kiểm chứng số |

### 1.3 Causal tabular: QRData và các benchmark gần

| Bài, venue | Thiết lập | Con số (đã đọc) |
|---|---|---|
| QRData (Liu et al., Findings of ACL 2024, arXiv 2402.17644) | 411 câu (269 causal, 142 statistical), 195 file dữ liệu; 248 trắc nghiệm, 163 số (đúng khi sai lệch tối đa 3%) | Bảng 2, cột causal: ngẫu nhiên 27.2; CoT: Llama-2-chat 7B 23.0, Deepseek-coder 6.7B 20.4, GPT-4 42.8; PoT: Deepseek-coder 32.3, GPT-4 36.8; ReAct: Deepseek-coder 21.2, GPT-4 51.3; code interpreter GPT-4 46.8. Tổng: GPT-4 code interpreter 57.9, mô hình mở tốt nhất 37.0 (Deepseek-coder PoT). Phân tích 50 lỗi của GPT-4: 44% lỗi gọi lại tri thức (dùng phương pháp thống kê cho câu hỏi nhân quả), 34% phân tích dữ liệu |
| Causal Agent (Han, Kuang et al., arXiv 2408.06849 v2) | agent gọi causal-learn, EconML; tập con causal của QRData | Bảng 9: Causal Agent với GPT-3.5 52.4, với GLM-4-Plus 57.3 so với GPT-4 ReAct 51.3 và GPT-3.5 code interpreter 31.2 (cột causal). Không có mô hình mở |
| Why Do Open-Source LLMs Struggle with Data Analysis? (Zhu et al., zjunlp DataMind; arXiv 2506.19794, có vẻ là bản AAAI; venue chưa kiểm chứng) | ReAct nhiều lượt, chấm bằng GPT-4o-mini, toàn QRData (causal và statistical gộp) | Bảng 3: Qwen2.5-7B-Instruct 39.71, **Qwen2.5-14B-Instruct 53.53**, Qwen2.5-32B-Instruct 57.18, R1-Distill-Qwen-7B 30.41, GPT-4o 59.85, DeepSeek-V3 65.21. Tỉ lệ lỗi code trên QRData: 14B 29.94%. Fine-tune trên 5,613 trace tổng hợp tăng thêm (số trong hình) |
| CauSciBench (Acharya et al., ICML 2026, PMLR v306) | 300+ truy vấn: bài báo thật, QRData-CI (câu causal inference có đáp án số của QRData, đã xóa tên phương pháp khỏi câu hỏi), tổng hợp; đo method selection và effect accuracy (sai lệch tối đa 5%) | Chỉ mô hình lớn (lớn nhất mở là Qwen3-Next-80B). Method correctness trung bình 45.8% trên dữ liệu thật, 63.5% trên QRData-CI; nút thắt chính là chọn phương pháp, mô hình lạm dụng OLS; pass@3 chỉ tăng method selection 7.3 điểm |
| CARL-GT (Tu et al., arXiv 2412.17970) | đồ thị và bảng, Llama3-8B, Qwen2-7B, Gemma2-9B, Mistral-7B | LLM yếu nhất ở phần dữ liệu bảng; không trích số |

### 1.4 Benchmark khác trong phạm vi

| Bài, venue | Con số |
|---|---|
| CausalProbe-2024 và G2-Reasoner (Chi et al., NeurIPS 2024) | Bảng 2 (đã đọc, EM): LLaMA 3 8B trên CausalProbe-H vanilla 0.652, CoT 0.644, RAG 0.655, G2-Reasoner 0.658; CausalProbe-E 0.715 lên 0.718. Tăng dưới 1 điểm: tri thức chung kiểu RAG không giúp ở 8B |
| CaLM (Chen et al., arXiv 2405.00622) | 126,334 mẫu, 92 causal target, 28 mô hình; không xác nhận venue; không trích số |
| Corr2Cause (ICLR 2024) | đã có trong survey trước; GPT-4 F1 29.08 |

## 2. Khoảng trống

1. **Khoảng trống của chính repo, quan trọng nhất.** Thí nghiệm R54 đến R56 dùng input thiếu câu hỏi (mục 0). Chưa có số nào của hệ LLM dịch cộng engine trên CLadder có câu hỏi, ở 8B đến 14B. Bằng chứng CPU (query type 100% từ câu hỏi bằng logistic regression, kNN skeleton 100%) cho thấy bước dịch có thể gần trần.
2. Không bài nào ghép mô hình mở 8B đến 14B với engine nhân quả tổng quát trên CLadder rồi báo accuracy câu trả lời với khoảng tin cậy. CausalPoT (DoWhy) chỉ có GPT-4o (+7.9 điểm trên anti-commonsense tự viết lại); DoVerifier đo biểu thức chứ không đo câu trả lời; CALVER đo CLEAR và ATE tổng hợp.
3. Fine-tune trên CLadder: các bài đều fine-tune **nhãn đáp án** (CDCR-SFT, 2610.38100, model card HF) và đều có thể chỉ học shortcut. Chưa ai fine-tune **bộ dịch** (đầu ra là đồ thị, estimand, xác suất) rồi để engine tính, và chưa ai so hai cách này trên split để ra ngoài các đồ thị đã thấy hoặc trên CounterBench. Đây là câu hỏi có ý nghĩa khoa học: engine tổng quát không học shortcut, nên nếu bộ dịch chuyển được sang đồ thị mới thì toàn hệ chuyển được.
4. Selection theo verifier nhân quả (CALVER, DoVerifier-as-selector) chưa được thử trên CLadder với yêu cầu trả lời yes/no; self-consistency trên bản dịch kiểu LINC chưa được thử cho causal estimand.
5. QRData: chưa có số theo tập con causal cho Qwen2.5/Qwen3 8B đến 14B; con số 53.53 của Qwen2.5-14B là gộp và chấm bằng LLM judge. Chưa có bài nào dùng mô hình mở 8B đến 14B với thư viện công cụ nhân quả (DoWhy, EconML) trên QRData. CauSciBench chỉ ra nút thắt là chọn phương pháp, không phải viết code.
6. Shortcut và contamination: random forest đạt 86.8% trên CLadder, nên mọi mức tăng trên CLadder phải kèm phân tích theo query type và một kiểm tra ngoài phân phối (CounterBench, đồ thị bị loại khỏi train) mới thuyết phục được hội đồng.

## 3. Ba đề xuất thí nghiệm, xếp hạng

Ràng buộc chung: chỉ Qwen3-8B, Qwen3-14B, Qwen2.5-14B-Instruct; độ đo accuracy trên nhãn chính xác, paired bootstrap 95%; ngưỡng thành công đăng ký trước là +5 điểm so với baseline plain tốt nhất của cùng mô hình (gồm cả thinking) ở chi phí tương đương hoặc ghi rõ. Mọi số dự kiến dưới đây là ước lượng, không phải kết quả.

### Đề xuất 1 (hạng 1): sửa dữ liệu, retrieval demo theo skeleton câu hỏi, self-consistency trên bản dịch có engine kiểm chứng

* Dữ liệu. `full_v1.5_default.csv`, chỉ item `question_property == anticommonsense` (3,129 câu, có câu hỏi). Split theo story: 37 story anticommonsense chia đôi theo seed cố định; tập đánh giá 600 item (cân theo rung) từ nửa A; pool demo là mọi item của các story thuộc nửa B (mọi question_property), dùng gold parse làm đáp án của demo. Báo thêm trên 300 item noncommonsense theo cùng cách để kiểm tra bền.
* Mô hình. Qwen3-8B fp16 (hai GPU) là chính; Qwen3-14B NF4 (một GPU) là bản lặp.
* Các bước.
  0. Cổng CPU (bắt buộc, trước mọi GPU): sửa `load()` để lấy prompt có câu hỏi; chạy lại gate của engine (`tools/cladder_gate2.py`) trên tập mới, yêu cầu gold_engine ≥ 97% trên các item số và cả backadj, det-counterfactual qua `causalengine2`.
  1. Retrieval: với mỗi item, che tên biến trong câu hỏi (từ xuất hiện ở bối cảnh thay bằng V), TF-IDF, lấy k = 4 demo gần nhất từ pool (kiểu DAIL-SQL, EPR). Demo gồm prompt có câu hỏi và JSON vàng (query type, đồ thị, xác suất, direction). Không có bước phân loại query type riêng nữa: query type đi kèm bản dịch.
  2. Dịch: greedy một lần (arm `ret1`), và K = 8 mẫu ở T 0.7 (arm `retK`). Mỗi mẫu đi qua `causalengine` hoặc `causalengine2`.
  3. Chọn kiểu LINC và CALVER: bỏ các bản dịch mà engine từ chối (JSON hỏng, đồ thị có chu trình, xác suất thiếu, query không định danh được), rồi majority vote trên câu trả lời yes/no của các bản còn lại; khi không bản nào được engine nhận, dùng đáp án plain của cùng mô hình.
  4. Ablation (một trong hai, tùy ngân sách): giao diện viết estimand dạng biểu thức (như DoVerifier) thay cho nhãn query type; demo cố định (như R55) thay cho demo truy hồi, để tách đóng góp của retrieval.
* Baseline hội đồng sẽ đòi. (a) plain không thinking, CoT 1,500 token, có forced answer (như R55); (b) **plain thinking** (Qwen3 enable_thinking, 2,048 token), là control mạnh của R57; (c) plain thinking self-consistency với số token tương đương arm `retK` (cùng chi phí); (d) plain few-shot với cùng 4 demo truy hồi nhưng demo là chuỗi suy luận vàng dạng văn bản (tách đóng góp của engine khỏi đóng góp của demo); (e) random forest bề mặt của 2610.38100 làm mốc shortcut.
* Kỳ vọng và căn cứ. Thành phần của engine đã đo ở R55 và R56: xác suất trích đúng 97%, số cạnh đúng 88%, gold query type cộng gold direction cho 97.8%. Khi có câu hỏi, query type đạt 100% bằng retrieval trên CPU, và direction đọc được từ các từ "increase/decrease, more/less likely, positively/negatively" trong câu hỏi. Ước lượng pipeline 80 đến 90%. Plain không thinking của 8B kỳ vọng 55 đến 65 (Llama-3.1-8B 55.7 và 58.6); plain thinking kỳ vọng 75 đến 85 (Qwen3-32B 84.16 trên CLadder toàn phần, R1-Distill-Qwen-32B 78.03). Mức tăng kỳ vọng so với plain thinking +5 đến +12, lớn nhất ở rung 3 và các loại nde, nie, ett (CausalPoT nâng rung 3 của GPT-4o từ 68.8 lên 90.2; Qwen3-32B rung 3 chỉ 71.53). CALVER và LINC cho thấy chọn theo verifier hơn vote thuần 10 điểm trở lên khi bản dịch sai đa dạng; ở đây kỳ vọng +2 đến +4 của `retK` so với `ret1`.
* Kaggle 2×T4. Qwen3-8B fp16 trên hai GPU, HF generate batch 4 như R55 (165 phút cho 300 item với plain 1,500 token cộng phân loại cộng dịch 700 token). Cho 600 item: plain không thinking khoảng 2.5 giờ, plain thinking khoảng 4 giờ, dịch greedy 0.7 giờ, dịch K = 8 với 400 token mỗi mẫu khoảng 3 giờ. Tổng khoảng 10 giờ cho 8B, chia thành hai kernel trên hai tài khoản (plain trên một, pipeline trên một). Qwen3-14B NF4: khoảng 1.5 lần, chạy plain thinking và `ret1` trước (khoảng 9 giờ).
* Rủi ro. (1) Plain thinking của Qwen3-8B có thể đã đạt 88 đến 90% khi có câu hỏi, khiến phần cách biệt nhỏ hơn 5; khi đó báo theo rung 3 và theo loại (đăng ký trước một giả thuyết phụ trên rung 3). (2) Retrieval cùng template có thể bị gọi là "học shortcut"; trả lời: demo chỉ cho định dạng và loại estimand, phép tính do engine tổng quát làm, và có kiểm tra noncommonsense. (3) Direction có thể còn lệch quy ước (ghi chú của R56); khắc phục bằng việc để engine tự trả lời câu hỏi bằng cách so dấu của đại lượng và để mô hình chỉ chép cụm "increase/decrease" của câu hỏi.
* Code dùng lại. `hgcd/cladder.py` (`load`, `demo_json`, `extract_json`, `engine_answer`, `plain_prompt`, `parse_yes`, `INSTR`, `QDEF`), `hgcd/cladder3.py` (thinking prompt, forced answer, `engine3` gồm backadj và det-counterfactual, `boot`, `summarize`, `--deadline_min`), `hgcd/causalengine.py` (`answer`, `parse_gold`), `hgcd/causalengine2.py` (`backadj_answer`, `detcf_answer`, `gold_backadj`, `parse_gold_detcf`), `tools/cladder_gate2.py`. Việc mới: hàm `load` lấy `full_v1.5_default.csv` và lọc theo `question_property`; hàm retrieval (khoảng 30 dòng, scikit-learn); vòng K mẫu và vote có lọc bằng engine.

### Đề xuất 2 (hạng 2): LoRA fine-tune bộ dịch so với LoRA fine-tune đáp án, kiểm tra ngoài các đồ thị đã thấy

* Dữ liệu. `full_v1.5_default.csv` cộng các item có câu hỏi của bản v1 (`cladder-v1-prompts.json`) để tăng pool train; target của bộ dịch là JSON vàng sinh bằng `demo_json` và `parse_gold` (không cần LLM thầy). Hai split đánh giá: (i) theo story như Đề xuất 1 (600 item anticommonsense); (ii) **leave-graphs-out**: bỏ hẳn hai trong mười graph_id (ví dụ frontdoor và arrowhead, tức có biến ẩn và collider) khỏi train, đánh giá trên các item của hai đồ thị đó. Tùy chọn: CounterBench (2610.38100 báo mô hình fine-tune CLadder ở mức ngẫu nhiên trên bộ này; số liệu và giấy phép của CounterBench chưa kiểm chứng).
* Mô hình. Qwen3-8B NF4 cộng LoRA r 16 (cùng cấu hình kernel R58, QLoRA trên một T4), suy luận ở fp16 có gộp adapter trên hai GPU.
* Các bước. (1) Arm `trans-SFT`: 2,000 cặp (câu hỏi, JSON vàng), 2 epoch, rồi engine trả lời. (2) Arm `answer-SFT` (control bắt buộc, cùng câu hỏi, cùng số bước): target là chuỗi lập luận vàng (trường `reasoning`) cộng yes/no, tức kiểu CDCR-SFT rút gọn. (3) Base với retrieval của Đề xuất 1 làm baseline không huấn luyện. Báo accuracy theo split (i) và (ii), theo rung và theo loại.
* Baseline hội đồng sẽ đòi. answer-SFT cùng dữ liệu và cùng compute; plain thinking của base; random forest bề mặt; Đề xuất 1 (`ret1`) để xem huấn luyện có hơn retrieval không.
* Kỳ vọng và căn cứ. Split (i): cả hai SFT đều trên 90% (2610.38100: trên 80% sau 2,000 mẫu, trên 94% sau 16,000; CDCR-SFT 95.33), nên khác biệt nhỏ; giá trị của split (i) chỉ là chứng minh pipeline không thua. Split (ii) là nơi chứa giả thuyết chính: answer-SFT học quy tắc bề mặt gắn với đồ thị (Hình 2 của 2610.38100: ate và ett tách tuyến tính theo hai xác suất trong mỗi polarity), nên sụt mạnh trên đồ thị mới, trong khi trans-SFT chỉ cần chép đồ thị và xác suất (đã đúng 88% và 97% ngay cả khi chưa huấn luyện) và engine tổng quát làm phần còn lại. Kỳ vọng trans-SFT hơn answer-SFT ít nhất +10 trên split (ii) và hơn plain thinking ít nhất +5. Đây là giả thuyết, chưa có bài nào đo.
* Kaggle 2×T4. QLoRA 8B NF4 trên 2,000 mẫu ngắn (khoảng 600 token mỗi mẫu): khoảng 1.5 đến 2 giờ mỗi arm trên một T4 (R58 dùng cùng ngăn xếp); đánh giá 600 cộng khoảng 400 item mỗi arm, dịch ngắn: khoảng 1 giờ (trans-SFT) và 2 giờ (answer-SFT, chuỗi dài hơn). Tổng khoảng 7 đến 8 giờ, chia hai kernel.
* Rủi ro. Bản v1 và v1.5 có thể chung câu chuyện với tập đánh giá (phải lọc theo story_id ở cả hai). Leave-graphs-out làm demo JSON trong train không chứa biến ẩn nếu bỏ frontdoor, nên trans-SFT có thể không biết khai báo latent; giảm rủi ro bằng cách giữ một đồ thị có latent khác (IV hoặc arrowhead) trong train. Câu hỏi về tính tổng quát: hội đồng có thể cho là fine-tune trên CLadder trái ràng buộc "tổng quát"; câu trả lời nằm ở split (ii) và ở chỗ engine không gắn với CLadder.
* Code dùng lại. `hgcd/cladder.py:demo_json` để sinh target; `hgcd/cladder3.py` cho đánh giá; code QLoRA của R58 (xem `docs/prereg/R58_B.md` và kernel R58) cho huấn luyện; `hgcd/causalengine*.py` không đổi.

### Đề xuất 3 (hạng 3): QRData tập con causal, agent dùng thư viện công cụ nhân quả có bước chọn phương pháp

* Dữ liệu. QRData (github xxxiaol/QRData), 269 câu causal; báo riêng 142 câu statistical như kiểm tra không gây hại. Chấm theo quy tắc gốc của QRData (trắc nghiệm khớp chính xác, câu số sai lệch tối đa 3%), không dùng LLM judge.
* Mô hình. Qwen2.5-14B-Instruct NF4 (một T4) là chính, vì có số tham chiếu 53.53 trên toàn QRData ở ReAct nhiều lượt; Qwen3-8B là bản lặp.
* Các bước. (1) Bước chọn phương pháp (method card): mô hình đọc câu hỏi và mô tả cột, chọn một trong các estimand và phương pháp có định nghĩa ngắn (difference in means khi ngẫu nhiên hóa, backdoor adjustment hay propensity, IV, DiD, RDD, mediation, chỉ tương quan), nêu treatment, outcome, covariates. (2) Gọi công cụ đã viết sẵn: các hàm bọc DoWhy (`identify_effect`, `estimate_effect` với backdoor.linear_regression, propensity_score_weighting, iv.instrumental_variable), linearmodels hoặc statsmodels cho DiD và RDD; mô hình chỉ điền tham số. (3) ReAct tối đa 6 lượt để sửa lỗi code; (4) self-consistency K = 3 trên lựa chọn phương pháp, vote theo đáp án.
* Baseline hội đồng sẽ đòi. ReAct với pandas tự do (giao thức của QRData và DataMind), PoT một lần, cùng số lượt và cùng giới hạn token; plain CoT không dữ liệu (Bảng 4 của QRData cho thấy GPT-4 làm câu trắc nghiệm causal tốt hơn khi không có dữ liệu, 60.0 so với 50.7).
* Kỳ vọng và căn cứ. Causal Agent với GPT-3.5 đạt 52.4 trên tập con causal so với 31.2 của GPT-3.5 code interpreter (khác thiết lập, nên chỉ là chỉ dấu); CauSciBench cho thấy lỗi chính là chọn phương pháp và lạm dụng OLS, đúng bước mà method card nhắm vào; 44% lỗi của GPT-4 trên QRData là áp phương pháp thống kê cho câu hỏi nhân quả. Kỳ vọng +5 đến +10 trên tập con causal so với ReAct tự do của cùng mô hình. Độ bất định lớn: 269 câu cho khoảng tin cậy rộng khoảng ±6 điểm cho một hiệu số ghép cặp, nên cần ba seed.
* Kaggle 2×T4. 269 câu × (chọn phương pháp 300 token cộng tối đa 6 lượt ReAct khoảng 400 token mỗi lượt) × 3 mẫu; 14B NF4 ở HF generate khoảng 8 đến 12 token mỗi giây với batch 1, nên khoảng 5 đến 7 giờ cho arm phương pháp và 3 đến 4 giờ cho baseline ReAct. Code Python chạy trên CPU của kernel. Tổng khoảng 10 giờ, hai kernel.
* Rủi ro. Tải dữ liệu QRData trong kernel (cần đưa vào Kaggle dataset trước); một số câu cần nhiều file hoặc phương pháp ML; mô hình gọi sai cột. Phần "causal" của QRData có nhiều câu trắc nghiệm kiến thức, nơi công cụ không giúp; báo riêng câu số và câu trắc nghiệm. Đây là hướng xa code hiện có nhất.
* Code dùng lại. Ít: `hgcd/cladder3.py` (`boot`, `summarize`, khung sinh có `deadline_min`) và lớp `LM` dùng chung; phần công cụ và vòng ReAct phải viết mới. `causalengine*.py` không áp dụng trực tiếp vì dữ liệu là bảng chứ không phải bảng xác suất đã cho.

### Thứ tự khuyến nghị

1. Trước mọi GPU: sửa `load()` và ghi một mục trong REVIEW.md rằng R54 đến R56 chạy trên input thiếu câu hỏi (chỉ kết luận ceiling của engine còn giữ). Chạy lại cổng CPU.
2. Đề xuất 1 với Qwen3-8B (khoảng 10 giờ GPU). Nếu pipeline hơn plain thinking ít nhất +5, lặp ở Qwen3-14B NF4.
3. Đề xuất 2 nếu Đề xuất 1 đạt, để có đóng góp về tính tổng quát (leave-graphs-out); nếu Đề xuất 1 không đạt vì plain thinking đã quá cao, Đề xuất 2 split (ii) vẫn là nơi engine có lợi thế rõ nhất.
4. Đề xuất 3 là hướng causal tabular độc lập, rủi ro cao hơn, phù hợp mục 1.3(b) của goals_phase2.

## 4. Nguồn

* https://aclanthology.org/2025.nlp4dh-1.29.pdf
* https://arxiv.org/abs/2610.38100
* https://arxiv.org/abs/2608.03506
* https://arxiv.org/html/2512.20760v1
* https://arxiv.org/html/2402.17644v2 và https://aclanthology.org/2024.findings-acl.548.pdf
* https://arxiv.org/abs/2408.06849
* https://arxiv.org/abs/2506.19794
* https://proceedings.mlr.press/v306/acharya26a.html
* https://arxiv.org/html/2506.21215v1 (CausalProbe, NeurIPS 2024)
* https://arxiv.org/abs/2405.00622 (CaLM)
* https://arxiv.org/abs/2412.17970 (CARL-GT)
* https://arxiv.org/abs/2310.15164 (LINC)
* https://arxiv.org/html/2606.04915 (Caliper)
* https://arxiv.org/pdf/2605.25891v1 (Causal Tongue-Tie, chỉ snippet)
* https://huggingface.co/datasets/causal-nlp/CLadder (các file `data/test-*-v1.5.csv` và `data/full_v1.5_default.csv`, kiểm tra ngày 05/12/2026)
