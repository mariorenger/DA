# Khảo sát J1: tác tử có công cụ trên dữ liệu bảng thật, và hai phương pháp đề xuất

Ngày viết: 18/12/2026. Người viết: agent đề xuất phương pháp, góc "agentic causal inference". Không chạy GPU, không dùng token Kaggle. Việc CPU duy nhất là ba phép đo nhỏ ở mục 5 (mã nằm ở thư mục tạm của phiên, không commit).

Quy ước nguồn. "Đã mở" nghĩa là phiên này đã mở trang arXiv, trang hội nghị hoặc bản HTML và đọc đúng phần được nêu. "Chưa kiểm" nghĩa là chỉ thấy tên trong kết quả tìm kiếm hoặc trong khảo sát khác của repo; không được trích số hay arXiv id từ mục đó vào REVIEW.md hoặc slide trước khi mở nguồn. Trang tóm tắt arXiv thường không nêu mô hình nền hay số liệu; ô nào trống nghĩa là trang không nêu, không phải bài không có.

## 0. Kết luận ngắn

1. Không bài nào trong khảo sát (đã mở) chạy mô hình mở từ 8B đến 14B trên dữ liệu bảng thật với giao thức đầy đủ. Hệ tác tử đều dùng GPT-4o, GPT-5.x hoặc o3; ngoại lệ gần nhất là CauScientist (Qwen3-32B làm baseline khám phá cấu trúc) và CauGym (14B, nhưng là bài văn bản như CaLM, không phải bảng). Đây vẫn là khoảng trống, nhưng cũng là dấu hiệu rằng hướng này khó đo chứ chưa chắc khó giải.
2. Ba cổng của mình thất bại vì mục tiêu đo không đo được (vàng phụ thuộc bước chuẩn bị riêng của từng bài báo, kiểm tra dữ liệu quá yếu, sàn quy tắc quá cao), không phải vì mô hình 8B yếu: không cổng nào từng chạy mô hình ngôn ngữ. Cách tránh: chỉ dùng dữ liệu có chân lý từ thí nghiệm hoặc vật lý, đo trần của bộ ước lượng tổng quát và sàn quy tắc trên CPU trước, và đăng ký trước baseline không dùng mô hình ngôn ngữ cho mọi phương pháp.
3. Hai phương pháp đề xuất, khác nhau về trục dữ liệu và cơ chế:
   Phương pháp 1, ID-Query: engine định danh chọn đúng những câu hỏi định hướng cạnh làm thay đổi tập điều chỉnh, hỏi mô hình 8B chỉ những câu đó, dữ liệu có quyền phủ quyết, kết quả kèm chứng chỉ định danh.
   Phương pháp 2, NC-Triage: mô hình đề xuất nhiều thiết kế và đề cử biến kiểm soát âm (negative control); công cụ kiểm bằng dữ liệu, hiệu chỉnh độ chệch từ vi phạm của biến kiểm soát âm bằng cách gieo rồi khôi phục (plant-and-recover), rồi phân loại thiết kế thành chấp nhận, chuyển thiết kế dự phòng (IV, proximal) hoặc từ chối trả lời.
4. Khuyến nghị: chạy cổng CPU của cả hai trong một đợt (không tốn GPU), dồn GPU cho phương pháp qua cổng; nếu cả hai qua thì ưu tiên NC-Triage làm kết quả dữ liệu thật và ID-Query làm phần cấu trúc (mục 8).

## 1. Khảo sát 2024 đến 2026

Cột "khả thi 8B, 2×T4" đánh giá việc dựng lại ý tưởng với Qwen3-8B fp16 chia hai T4 hoặc Qwen3-14B NF4, không phải việc chạy lại đúng bài.

### 1.1 Tác tử và hệ có công cụ (đã mở trang)

| Bài | Nơi, năm | arXiv | Mô hình nền | Dữ liệu thật | Kết quả | Khả thi 8B |
|---|---|---|---|---|---|---|
| Causal Agent based on LLM (Han, Kuang, Zhao, Ye, Wu) | arXiv, v1 08/2024, v3 08/2026; chưa thấy venue | 2408.06849 | trang tóm tắt không nêu | QRData ("kiểm chứng ngoài"); CausalTQA là bộ tự dựng, khoảng 1,4K câu | Tự báo cáo trên 80% ở bốn mức CausalTQA; hơn SOTA cũ 6% trên QRData | Trung bình: có mô-đun gọi hàm, nhưng không biết mô hình nền; số tự báo cáo |
| Causal-Copilot (Wang, ..., Biwei Huang) | arXiv 17/04/2025, v2 21/04/2025; chưa thấy venue | 2504.13263 | trang tóm tắt không nêu | không nêu trên trang | Chỉ nói định tính "hơn baseline"; hơn 20 kỹ thuật nhân quả, khám phá và suy luận trên bảng và chuỗi thời gian | Phần công cụ dùng được; chọn thuật toán bằng 8B chưa có số |
| CausalAgent (Zhu, Chen, Cai) | IUI 2026 (theo ghi chú arXiv) | 2602.11527 | không nêu | không nêu | Trang tóm tắt không có kết quả thực nghiệm | Là hệ giao diện hội thoại, ít nội dung phương pháp |
| ORCA, ORchestrating Causal Agent (Chung, Lee, Lim) | CHI EA 2026 | 2508.21304 | không nêu (baseline là GPT-4o-mini) | khảo sát người dùng, không bộ chuẩn | Hoàn thành đầu cuối +42 điểm so với GPT-4o-mini, sai số ATE thấp hơn, tiết kiệm 76% thời gian | Không phải thí nghiệm có chân lý; không dùng làm baseline |
| ORCA, Copilot cho phân tích nguyên nhân gốc (Nguyen Xuan, ..., Kersting) | arXiv 26/05/2026 | 2605.27022 | không nêu | "vài ca thực tế" | Không có số trên trang. Đây là bài khác với ORCA phía trên, chỉ trùng tên | Không liên quan trực tiếp |
| CausalSteward (Tagliapietra, ..., Kersting) | arXiv 02/07/2026 | 2607.01936 | không nêu | không nêu | Khung chia để trị cho khám phá cấu trúc lớn, kết hợp RAG tri thức và kiểm độc lập có điều kiện; không có số | Gần ý ID-Query ở chỗ kết hợp tri thức và kiểm CI, nhưng chạy trên đồ thị lớn, có người trong vòng |
| CauScientist (Peng, Chen, Xu, Lu) | arXiv 20/01/2026 | 2601.13614 | LLM đề xuất; Qwen3-32B là baseline độc lập | đồ thị đến 37 nút; bộ dữ liệu không nêu trên trang | Tăng đến 53,8% F1 so với phương pháp thuần dữ liệu; giảm 44% SHD so với Qwen3-32B ở 37 nút | Gần nhất với cơ chế "LLM đề xuất sửa, kiểm định thống kê xác minh"; khả thi |
| IV Co-Scientist (Sheth, Jin, Wilder, Janzing, Fritz) | CLeaR 2026 | 2602.07943 | không nêu | cơ sở dữ liệu quan sát lớn (không nêu tên trên trang) | Chỉ kết luận định tính; đề xuất kiểm nhất quán khi không có nhãn công cụ | Khả thi nhưng không phải A* |
| Causal AI Scientist, CAIS (Acharya, ..., Janzing, Sachan, Schölkopf, Jin) | ICML 2026 (trang hội nghị, chưa thấy arXiv id) | chưa có | GPT-4o, GPT-4o mini (và họ khác không nêu) | CauSciBench (thật, tổng hợp, sách giáo khoa) | Trang không có số; tốt nhất trung bình trong các họ mô hình | Cây quyết định cộng chẩn đoán sau chọn; dựng lại được với 8B, chưa có số 8B |
| ARA, tổng hợp và kiểm đối kháng quy trình nhân quả (Girshovitz, Zeltzer, Gilad-Bachrach) | arXiv 23/07/2026 | 2607.21173 | không nêu | Automated Causal Reasoning Benchmark (không rõ có thật hay không) | Kiểm đối kháng KHÔNG cải thiện độ khớp số so với sinh LLM thường, nhưng đổi kiểu thất bại: từ trả ước lượng sai trong im lặng sang cảnh báo hoặc hạ kết luận | Là cảnh báo trực tiếp cho NC-Triage (mục 7) |

### 1.2 Bộ đo và bài huấn luyện liên quan (đã mở)

| Bài | Nơi, năm | arXiv | Điều rút ra |
|---|---|---|---|
| CausalReasoningBenchmark, CRB (Sawarni, Tan, Syrgkanis) | arXiv 2026 (bản HTML đã đọc) | 2602.20571 | Chỉ GPT-5.3 có reasoning và code interpreter được chạy: đúng chiến lược 81,0%, đặc tả định danh đúng toàn bộ 37,9% (66/174), ước lượng nằm trong CI vàng 83,3%, sai số tương đối trung vị 13,5%. Phân tích 108 ca sai: thiếu biến kiểm soát cần thiết 42, đưa biến kiểm soát xấu hoặc sau xử lý 10, nhầm estimand CATE thành LATE ở RDD 28, nhầm điều kiện ngoại sinh thành RCT 24, sai biến xử lý 22. Kết luận của bài: nút thắt là chi tiết thiết kế nghiên cứu, không phải tính toán. Ghi chú: một kết quả tìm kiếm nêu "173 câu, 84% và 30%", khác bản đã mở; dùng số của bản HTML đã mở, khớp `D_case_study.md` |
| CauSciBench (Acharya et al.) | ICML 2026, PMLR v306 | trang PMLR đã mở | Trên 300 câu, 7 mô hình biên giới; nút thắt là chọn phương pháp. Trang không có số theo mô hình; số trong `F2_tabular_agents_2026.md` lấy từ slide, chưa kiểm |
| CauGym, "Can Post-Training Transform LLMs into Causal Reasoners?" (Chen, Chen, Lu) | arXiv 06/02/2026, v2 08/2026; Findings ACL 2026 (theo kết quả tìm kiếm) | 2602.06337 | So SFT, DPO, KTO, PPO, GRPO trên bảy tác vụ nhân quả; mô hình 14B hậu huấn luyện đạt 93,5% trên CaLM so với o3 55,4%. Đây là đối thủ trực tiếp của nhánh CLadder và CaLM của luận văn, không phải của hướng bảng thật. Cần so trước khi nộp |
| InterveneBench (Shi et al.) | arXiv 16/03/2026 | 2603.15542 | 744 nghiên cứu khoa học xã hội, câu hỏi thiết kế can thiệp và giả định định danh không cho đồ thị; có khung đa tác tử STRIDES; trang không có số |

### 1.3 Tiền lệ gần nhất cho hai phương pháp (đã mở trang, mục thêm sau tìm kiếm có mục tiêu)

| Bài | Nơi, năm | arXiv hoặc DOI | Điều rút ra |
|---|---|---|---|
| Causal Discovery with Language Models as Imperfect Experts (Long, Piché, Zantedeschi, Schuster, Drouin) | workshop SPIGM tại ICML 2023 | 2307.02390 | Coi LLM là chuyên gia có thể sai; dùng tính nhất quán (không chu trình, độc lập có điều kiện trong lớp tương đương) để sửa đáp án sai; có prompt theo cặp để hoàn tất hướng cạnh trong CPDAG cho sẵn; ca nghiên cứu dữ liệu thật. Đây là tiền lệ gần nhất của ID-Query, gần hơn CauScientist |
| Causal Order: The Key to Leveraging Imperfect Experts (Vashishtha, Reddy, Kumar, Bachu, Balasubramanian, Sharma) | arXiv 10/2023, v2 04/2025 (kết quả tìm kiếm liệt kê ICLR 2025) | 2310.15117 | Prompt theo cặp mong manh, sinh chu trình; đề xuất prompt theo bộ ba và bỏ phiếu, ra thứ tự nhân quả; back-door chỉ cần thứ tự nhân quả; báo cáo Phi-3 và Llama-3 8B với bộ ba hơn GPT-4 với prompt theo cặp. Bằng chứng trực tiếp rằng mô hình cỡ 8B dùng được ở khâu hỏi tri thức |
| Learning to Defer for Causal Discovery with Imperfect Experts (Clivio, Mahajan, Taslakian, Magliacane, Mitliagkas, Zantedeschi, Drouin) | arXiv 02/2025 | 2502.13132 | Học khi nào tin chuyên gia, khi nào tin dữ liệu, trên Tübingen; mở rộng nhiều biến mới là hướng tương lai; gần với "quyền phủ quyết của dữ liệu" |
| MENTOR (Yang, Chang, Kim, Cho, Choi, Son, Kim) | medRxiv 12/11/2026, chưa phản biện | DOI 10.64898/2026.11.10.26367768 | Hệ bốn tác tử LLM chọn biến kết quả kiểm soát âm theo cơ sở y tế: đề xuất 243 so với 121 của CEM, độ chính xác 0,83 so với 0,53 (do người và LLM chấm tính hợp lệ, không phải chân lý ATE). Tiền lệ trực tiếp cho "LLM đề cử biến kiểm soát âm", làm hẹp tính mới của NC-Triage |

### 1.4 Chưa kiểm (chỉ ghi tên, không trích id hay số)

POPPER, kiểm giả thuyết bằng chuỗi thí nghiệm bác bỏ có e-value (Huang, Jin, Li, Li, Candès, Leskovec; ICML 2025 theo kết quả tìm kiếm). CausalPFN và Do-PFN, ước lượng hiệu ứng khấu hao bằng học trong ngữ cảnh (NeurIPS 2025 theo kết quả tìm kiếm). QRData (Findings ACL 2024). Bài LLM tìm biến công cụ và biến chạy cho kinh tế lượng. Bài tạo câu hỏi nhân quả từ các bài báo kinh tế tài chính hàng đầu. Galiani và cộng sự, 21 tác vụ kinh tế lượng cho tác tử (NBER, thành công khoảng 88,7% bằng Python theo kết quả tìm kiếm). Từ `E_real_tabular.md`, chưa mở lại: Wu và cộng sự (không nên để LLM quyết định cạnh), Srivastava và cộng sự (rò rỉ bnlearn), Huntington-Klein và Murray (LLM chọn biến nhiễu kém ổn định, kappa 0,16 đến 0,24), Batool và cộng sự (Qwen3-14B nhớ 8/11 tên biến Sachs). IDA (Maathuis, Kalisch, Bühlmann), điều chỉnh trên CPDAG với tri thức nền (Perković và cộng sự), biến kiểm soát âm (Lipsitch, Tchetgen Tchetgen, Cohen), hiệu chỉnh thực nghiệm OHDSI (Schuemie và cộng sự), Synth-validation (Schuler và cộng sự), proximal causal inference (Miao, Geng, Tchetgen Tchetgen). Các thư viện DoWhy, EconML, causal-learn, pgmpy, linearmodels, statsmodels cài được bằng pip (kết quả tìm kiếm cho thấy Causal Agent gọi causal-learn và EconML; chưa kiểm trong mã).

## 2. Vì sao ba cổng thất bại và cách tránh

Số liệu lấy từ `REVIEW.md` (mục "Direction decision after survey E", "Verdict: CRB gates G3 and G2", quyết định rẽ hướng của CauSciBench và QRData-CI), `docs/worklog.md` và `D_case_study.md`.

| Cổng | Kết quả | Nguyên nhân gốc (có số) |
|---|---|---|
| CRB, G2 (kiểm phụ thuộc vào biến xử lý để phân biệt biến kiểm soát xấu) | AUC 0,513 [0,304; 0,719], ngưỡng 0,70 | Chỉ 17 mục có đủ cả biến xấu và tập tối thiểu đọc được (76 mục không có biến xấu); kiểm tương quan với biến xử lý không phản ánh việc biến đó là hậu xử lý hay collider; công suất thấp |
| CRB, G3 (sàn quy tắc) | R1 "hiệu chỉnh mọi cột còn lại" đạt 61,1% [50,4; 71,4], nhóm hiệu chỉnh 92,1% | Sàn không dùng mô hình đã cao; chỉ DiD (52 đến 61%) và IV (33 đến 43%) còn chỗ |
| CRB, trần bộ ước lượng | 90/174 trong CI vàng, chỉ 34/174 trong 5% | Vàng đến từ script tham chiếu của từng bài (lọc mẫu, cửa sổ năm, tên biến thay thế) |
| CauSciBench phần thật | trần 29% (37/127 mục chạy được; ols 36%, iv 31%, did 45%, rdd 6%, matching 0%), ngưỡng 70% | Hiệu ứng vàng lấy từ mã tái lập riêng của từng bài: lọc mẫu, fixed effect, cụm, mã hóa lại biến |
| QRData-CI | 10/39 (26%); ols 61,5%, matching 7,7% | Estimand của vàng (ATT hay ATE, bộ ước lượng riêng) không tái tạo được bằng bộ ước lượng chuẩn |

Ba điều rút ra, và cũng là điều bài CRB tự nêu: nút thắt là chi tiết thiết kế, không phải phép tính.

1. Mục tiêu "khớp một con số vàng của bài báo" không đo được năng lực của hệ: trần của công cụ tổng quát đã thấp (26 đến 29%) trước khi có mô hình ngôn ngữ. Đây là lỗi của thước đo, không phải bằng chứng 8B không làm được. Cổng phải đo trần bộ ước lượng tổng quát trên đặc tả vàng, đúng như đã làm, nhưng nên làm trước khi chọn bộ dữ liệu.
2. Kiểm tra bằng dữ liệu chỉ có sức phân biệt khi nó nhắm đúng hệ quả kiểm chứng được của giả định. Kiểm "biến này có phụ thuộc xử lý không" không phải hệ quả kiểm chứng được của "biến này là biến kiểm soát xấu". Các kiểm tra có hệ quả thật là: biến kiểm soát âm (một biến không thể chịu tác động của xử lý, hiệu ứng điều chỉnh lên nó phải bằng 0), xu hướng song song trước xử lý, mật độ tại ngưỡng, độ bất biến giữa các môi trường, các hệ quả độc lập có điều kiện của một đồ thị.
3. Sàn không dùng mô hình phải được đo và đăng ký trước cho mỗi phương pháp (bài học G3: 61,1% làm vô nghĩa nhiều thiết kế). Phản ví dụ mới cần canh: sàn quá cao (chỉ cần "hiệu chỉnh mọi biến trước xử lý") hoặc quá thấp đến mức không thiết kế nào thành công (hệ chỉ biết từ chối).

Quy tắc tránh, áp dụng cho cả hai phương pháp dưới đây:
- Chân lý phải đến từ thí nghiệm ngẫu nhiên, từ vật lý có đồ thị đã công bố, hoặc từ mô phỏng có can thiệp chính xác, không đến từ mã tái lập của bài báo.
- Chỉ số chính là một đại lượng không phụ thuộc bước chuẩn bị riêng: tập điều chỉnh hợp lệ theo đồ thị đúng, hoặc sai số so với ATE thực nghiệm trên đúng cột và đúng dòng dữ liệu được phát hành.
- Đo trần và sàn trên CPU trước, đăng ký ngưỡng; mỗi phương pháp có cổng "sàn không mô hình" riêng.
- Mọi phép so sánh với mô hình ngôn ngữ cần một nhánh che tên biến (name-scramble) để tách tri thức khỏi nhớ thuộc lòng, theo cảnh báo rò rỉ của khảo sát E.

## 3. Phương pháp 1: ID-Query, hỏi tri thức của LLM đúng chỗ engine định danh cần

### 3.1 Ý tưởng
Dữ liệu quan sát chỉ xác định đồ thị đến lớp tương đương Markov (MEC). Tri thức của LLM (thứ tự thời gian, vật lý, y sinh) xác định hướng cạnh mà dữ liệu không xác định được. Các công trình hiện tại hoặc xin LLM cả đồ thị, hoặc dùng LLM làm prior mềm cho thuật toán khám phá (xếp hạng 2 của khảo sát E, và CauScientist). ID-Query lật ngược thứ tự: engine định danh tính xem câu hỏi nhân quả (X lên Y) còn mơ hồ ở đâu trong MEC, chỉ hỏi LLM các câu định hướng làm thu hẹp sự mơ hồ đó, và dữ liệu có quyền phủ quyết.

### 3.2 Thành phần
1. Lớp dữ liệu (CPU, tất định): học khung và các v-structure bằng PC hoặc FCI (causal-learn), có độ tin cậy cạnh bằng bootstrap, ra CPDAG hoặc PAG.
2. Engine định danh (CPU): với truy vấn (X, Y), tính tập hiệu ứng khả dĩ theo kiểu IDA (mỗi DAG trong MEC nhất quán với tri thức nền cho một tập cha của X, tức một ước lượng) và chứng chỉ "nhận dạng được": mọi DAG nhất quán cho cùng tập điều chỉnh hợp lệ. Dùng lại luật back-door đã có của luận văn làm lõi.
3. Bộ chọn câu hỏi (CPU): trong các cạnh chưa định hướng, chọn cạnh có thể làm co tập hiệu ứng nhiều nhất (số tập cha khác nhau của X giảm nhiều nhất, hoặc độ rộng khoảng IDA giảm nhiều nhất) với phân phối đều trên hai đáp án; sau mỗi đáp án chạy lại luật Meek để lan truyền.
4. LLM đáp (GPU): câu hỏi nhị phân "A tác động lên B, hay B lên A, hay không xác định" kèm tên, mô tả và đơn vị biến, lấy m = 5 mẫu, độ tin cậy là tỉ lệ phiếu; dưới ngưỡng thì coi là "không xác định" (không ràng buộc).
5. Quyền phủ quyết của dữ liệu: bỏ đáp án nếu nó tạo v-structure không có trong dữ liệu, tạo chu trình, hoặc mâu thuẫn với cạnh đã định hướng bởi v-structure có độ tin cậy cao.
6. Ước lượng: hồi quy hoặc AIPW trên tập điều chỉnh được chứng nhận; đầu ra kèm danh sách các đáp án LLM mà chứng chỉ phụ thuộc vào, tức lỗi truy ngược được về tối đa k câu trả lời.

### 3.3 Khác với các hướng đã có
- Tiền lệ gần nhất là Long et al. (2307.02390, LLM làm chuyên gia sai được, hoàn tất hướng cạnh trong CPDAG cho sẵn và sửa bằng tính nhất quán), Vashishtha et al. (2310.15117, hỏi theo bộ ba để ra thứ tự nhân quả; 8B đủ dùng), Clivio et al. (2502.13132, học khi nào tin chuyên gia) và CauScientist (2601.13614). Một lượt tìm kiếm có mục tiêu không thấy bài chọn cạnh nào trong CPDAG để hỏi LLM theo hệ quả định danh của một truy vấn, cũng không thấy bài đánh giá ước lượng hiệu ứng thu được; đó mới là phần tuyên bố được, thận trọng, và chưa phải khảo sát cạn.
- Khác các tiền lệ trên: câu hỏi được chọn bởi engine theo truy vấn cụ thể (X lên Y) thay vì hoàn tất toàn bộ CPDAG; kết quả mang chứng chỉ truy ngược lỗi về tối đa k đáp án; chỉ số là tính hợp lệ của tập điều chỉnh và sai số ATE, không phải F1 đồ thị. Nên cân nhắc dùng định dạng hỏi theo bộ ba của Vashishtha et al. thay cho hỏi theo cặp (cặp sinh chu trình).
- Khác khảo sát E hạng 2: LLM không quyết định tồn tại cạnh (đáp lại lập luận của Wu et al., chưa kiểm). Khác phần đã khép: không huấn luyện, không đầu cuối; engine vẫn là phần tất định của luận văn, mở rộng từ "đồ thị cho sẵn trong văn bản" sang "đồ thị học từ dữ liệu cộng tri thức". Các bài IDA và Perković chưa mở nguồn; ghi "chưa kiểm". Không tuyên bố mới về học cấu trúc có tri thức nền.

### 3.4 Đối chứng cùng chi phí
- B1, toàn đồ thị: xin LLM định hướng mọi cặp hoặc mọi cạnh chưa định hướng (p(p−1)/2 câu hỏi), cùng engine. Cùng token, hoặc cùng số câu hỏi khi giới hạn B.
- B2, tác tử viết mã (PoT) trên cùng bảng: LLM viết mã statsmodels hoặc DoWhy, cùng ngân sách token, tự nhất quán m = 5.
- B3, không LLM: PC rồi ước lượng IDA lấy trung vị, và quy tắc "hiệu chỉnh mọi cột khác trừ Y".
- B4, tri thức nền do người cho (oracle) làm cận trên.

### 3.5 Thang ablation (6 bậc)
R0 PC cộng IDA trung vị, không LLM. R1 cộng LLM định hướng mọi cạnh chưa định hướng, một lượt, không phủ quyết. R2 cộng quyền phủ quyết của dữ liệu và Meek. R3 cộng lọc theo truy vấn (chỉ các cạnh có thể đổi tập cha của X). R4 cộng bộ chọn theo giá trị thông tin, thích nghi, ngân sách B = 1 đến 6. R5 cộng cổng độ tin cậy (m = 5) và từ chối khi chứng chỉ không nhận dạng được. Nhánh phụ: R5 với tên biến bị che; R-oracle với đáp án thật.

### 3.6 Giả thuyết và ngưỡng (đề xuất, đăng ký trước khi chạy)
- Chỉ số chính: tỉ lệ truy vấn có tập điều chỉnh hợp lệ theo đồ thị thật (kiểm bằng d-separation, không cần ước lượng số), và sai số tương đối ATE so với can thiệp chính xác trên đồ thị cho trước.
- H1: R4 hơn max(B1, B2) ít nhất +12 điểm trên chỉ số chính ở B = 4 và dùng không quá 25% số câu hỏi LLM của B1; cận dưới khoảng tin cậy 95% theo cụm đồ thị và biến X lớn hơn 0.
- H2: trong các ca sai của R4, ít nhất 70% truy ngược được đến một đáp án LLM nằm trong chứng chỉ (tính chất kiểm toán được).
- H3: R5 ở độ phủ 70% đạt chính xác từ 90%.
- H4 (kiểm chứng rò rỉ): hiệu số có tên trừ che tên của R4 báo cáo riêng; nếu trên đồ thị nhớ được (Sachs, bnlearn) có tên vượt che tên hơn 10 điểm, ghi rõ là ngờ rò rỉ chứ không coi là tri thức.

### 3.7 Dữ liệu (đã kiểm tra tải được trong phiên này)
| Nguồn | Tình trạng | Vai trò |
|---|---|---|
| Sachs rời rạc có can thiệp, `sachs.interventional.txt.gz` (bnlearn, 11 protein, cột INT cho chế độ can thiệp; sáu giá trị INT: một chế độ quan sát 1800 dòng và năm chế độ can thiệp 600 đến 1200 dòng; tên cột can thiệp chưa đối chiếu với bài gốc) | tải được, 11 KB | Dữ liệu thật có can thiệp, đồ thị đồng thuận gây tranh cãi, nguy cơ nhớ tên; phải che tên |
| Sachs liên tục quan sát, `sachs.data.txt.gz` (853 dòng) | tải được | Cùng đồ thị, dữ liệu liên tục |
| bnlearn `child`, `insurance`, `alarm` (file `.bif`) | tải được | Bán tổng hợp (lấy mẫu từ bảng xác suất), chân lý ATE chính xác bằng suy luận, rò rỉ cao |
| Causal Chambers, `lt_interventions_standard_v1` (3,9 MB, chế độ tham chiếu 10 000 dòng và các chế độ can thiệp khoảng 1000 dòng) và đồ thị vàng trong gói | tải được | Dữ liệu thật vật lý. Không dùng làm bộ khó cho ID-Query (xem 3.8) |

### 3.8 Cổng CPU (đã chạy một phần, ngày 18/12)
Đo trên CPDAG đúng của đồ thị vàng (mã riêng, luật Meek; truy vấn gồm mọi cặp (X, Y) với Y là hậu duệ của X; "được nhận dạng" theo tiêu chí bảo thủ: X không có cạnh vô hướng nào):

| Đồ thị | Số nút | Cạnh vô hướng trên tổng | Cặp truy vấn | Được nhận dạng từ CPDAG | Số cạnh vô hướng kề X (trung vị, khi chưa nhận dạng được) | Số câu hỏi nếu hỏi cả đồ thị |
|---|---|---|---|---|---|---|
| Sachs | 11 | 17/17 | 22 | 0% | 5 | 55 |
| Child | 20 | 12/25 | 64 | 8% | 2 | 190 |
| Insurance | 27 | 18/52 | 168 | 28% | 5 | 351 |
| Alarm | 37 | 4/46 | 223 | 71% | 1 | 666 |
| Causal Chambers lt standard | 38 | 0/57 | không có nhập nhằng | 100% | 0 | không cần |
| Causal Chambers wt standard | 32 | 1/42 | không có nhập nhằng | gần 100% | 0 đến 1 | không cần |

Ý nghĩa: (a) có chỗ trống thật (0 đến 71% truy vấn đã định danh, phần còn lại cần 1 đến 5 câu hỏi định hướng, so với 55 đến 666 nếu hỏi cả đồ thị), nên đòn bẩy "hỏi đúng chỗ" lớn; (b) số liệu là cận bảo thủ: luật Meek và tiêu chí điều chỉnh tổng quát (không cần biết hết tập cha) giảm số câu cần hỏi; (c) Causal Chambers chuẩn không có nhập nhằng MEC nên chỉ là trục kiểm tra phép tính, không phải bằng chứng cho LLM.
Cổng còn phải làm trên CPU, đăng ký ngưỡng: G1 mô phỏng oracle có nhiễu với xác suất sai ε = 0,10, 0,20, 0,30 cho mỗi đáp án, so chính sách chọn theo engine với chính sách hỏi cả đồ thị (không cần LLM); yêu cầu chính sách theo engine hơn ít nhất +10 điểm ở ε = 0,20. G2 PC học từ dữ liệu hữu hạn (n = 1000, 5000): F1 khung từ 0,8 trở lên và tỉ lệ v-structure đúng, nếu không thì đồ thị học được quá nhiễu và gate hỏng. G3 sàn quy tắc: nếu B3 đã đạt cách oracle dưới 10 điểm thì không còn chỗ.

### 3.9 Chi phí GPU
Áp dụng nguyên tắc "chạy một lần, lưu": sinh trước đáp án cho mọi câu hỏi hướng cạnh của mọi đồ thị (khoảng 1,3 nghìn cặp ở năm đồ thị trên, hai chế độ có tên và che tên, m = 5 mẫu, khoảng 200 token) tức khoảng 2,6 triệu token, cỡ 1 giờ vLLM trên 2×T4 với Qwen3-8B. Mọi chính sách chọn câu hỏi, ablation, ε, ngưỡng độ tin cậy chạy trên CPU với đáp án đã lưu. Baseline PoT khoảng 3 đến 4 triệu token, 1 đến 1,5 giờ. Tổng 2 đến 3 giờ cho 8B; lặp ở 14B NF4 thêm 3 đến 4 giờ. Pilot 1 giờ trên Sachs và Child trước.

### 3.10 Rủi ro (có thể lại thất bại như ba cổng trước)
- Bộ dữ liệu chỉ thật ở Sachs (11 biến, đồ thị gây tranh cãi, đã bị nhớ): bằng chứng "dữ liệu thật" của ID-Query rất mỏng; phần còn lại là bán tổng hợp. Đây là điểm yếu lớn nhất so với tiêu chí của mục 3d CLAUDE.md.
- Độ chính xác định hướng cạnh của 8B với tên biến chuyên ngành (protein, ước lượng vật lý) có thể gần ngẫu nhiên khi che tên; khi đó không có đòn bẩy và kết quả là âm.
- Chất lượng CPDAG học từ dữ liệu thật phi tuyến (các kiểm độc lập sai) làm vỡ cả chứng chỉ; chứng chỉ chỉ đúng tương đối so với CPDAG học được.
- Sàn quy tắc: nếu đồ thị đa số đã nhận dạng được (Alarm 71%) thì phương pháp ít cần thiết.

## 4. Phương pháp 2: NC-Triage, phân loại thiết kế bằng biến kiểm soát âm có hiệu chỉnh

### 4.1 Ý tưởng
Một thiết kế định danh (tập điều chỉnh, biến công cụ, proxy) không chứng minh được bằng dữ liệu, nhưng có thể bị bác bỏ bằng một hệ quả kiểm chứng được: biến kiểm soát âm. Lấy biến N mà theo tri thức miền không thể chịu tác động của xử lý T nhưng có chung nguồn gây nhiễu với kết quả Y; sau khi điều chỉnh theo thiết kế đang xét, hiệu ứng ước lượng của T lên N phải bằng 0. Một vi phạm cho biết còn nhiễu chưa kiểm soát, và độ lớn vi phạm cho thông tin về độ chệch của chính thiết kế đó. Nhiệm vụ nặng về ngữ nghĩa (đề cử N hợp lệ, đề xuất thiết kế, chọn proxy) giao cho LLM; việc kiểm và hiệu chỉnh giao cho công cụ; nhiệm vụ của hệ là phân loại: chấp nhận, chuyển thiết kế dự phòng, hoặc từ chối.

### 4.2 Thành phần
1. Bộ đề xuất (GPU, một lần, lưu): với bảng, mô tả biến và câu hỏi, LLM sinh K = 8 thiết kế ứng viên dạng JSON (tập điều chỉnh, thiết kế dự phòng IV hoặc proximal nếu có), cùng danh sách biến kiểm soát âm đề cử và lý do ngắn.
2. Bộ kiểm (CPU): với mỗi (thiết kế, biến kiểm soát âm) tính hiệu ứng điều chỉnh của T lên N cộng sai số chuẩn (HC), e-value hoặc p-value; kiểm hợp lệ của chính biến kiểm soát âm bằng một đối chứng (N nằm trước T theo thời gian cột hoặc theo mô tả).
3. Hiệu chỉnh độ chệch bằng gieo rồi khôi phục (CPU): trên chính các biến phủ của bảng, dựng các thế giới mô phỏng nửa thật (hiệu ứng gieo vào, nhiễu ẩn gieo vào ở nhiều mức) và học ánh xạ đơn điệu từ độ vi phạm của N đến cận độ chệch của ước lượng. Đầu ra là cận độ chệch có hiệu chỉnh thay cho "p-value của một kiểm tra", tương tự hiệu chỉnh thực nghiệm bằng biến kiểm soát âm của OHDSI (chưa kiểm nguồn).
4. Bộ phân loại: chấp nhận thiết kế khi cận độ chệch dưới ngưỡng, chuyển sang thiết kế dự phòng (IV, proximal) khi thiết kế chính bị bác và có dự phòng đã vượt kiểm riêng của nó (F bậc một, kiểm proxy), từ chối khi không còn thiết kế nào.
5. Ước lượng cuối bằng bộ ước lượng khóa (OLS, 2SLS, proximal hai giai đoạn), không để LLM tính số.

### 4.3 Khác với các hướng đã có
- Khác G2 của mình: kiểm tra có hệ quả thật (biến kiểm soát âm), nhắm vào thiết kế chứ không vào từng biến kiểm soát.
- Khác CAIS (cây quyết định cộng chẩn đoán cố định), ARA (kiểm đối kháng trên mô phỏng của quy trình) và cảnh báo của chính ARA rằng kiểm đối kháng không tăng độ khớp số: NC-Triage coi độ chính xác có chọn lọc (cặp độ phủ và sai số) là chỉ số chính chứ không phải độ chính xác toàn bộ, và cận độ chệch được hiệu chỉnh bằng gieo rồi khôi phục trên dữ liệu thật.
- Tiền lệ gần nhất: MENTOR (medRxiv 2026, DOI ở mục 1.3) dùng hệ LLM chọn biến kết quả kiểm soát âm, nhưng chấm tính hợp lệ bằng người và LLM, không dùng chân lý ATE và không đưa vào quyết định thiết kế; ngoài ra biến kiểm soát âm (Lipsitch, Tchetgen Tchetgen, Cohen 2010, chưa kiểm), hiệu chỉnh thực nghiệm OHDSI (Schuemie et al., chưa kiểm), Synth-validation (Schuler et al., chưa kiểm), proximal causal inference (chưa kiểm). Phần có thể tuyên bố, thận trọng: đề cử biến kiểm soát âm cùng đề xuất thiết kế bằng LLM trong một vòng, hiệu chỉnh độ chệch bằng gieo rồi khôi phục trên chính bảng, và đánh giá bằng đường rủi ro theo độ phủ trên dữ liệu có chân lý chính xác. Không tuyên bố mới về biến kiểm soát âm, proximal hay LLM đề cử biến kiểm soát âm.

### 4.4 Đối chứng cùng chi phí
- B1, tác tử PoT best-of-K: LLM viết K = 8 chương trình hồi quy (cùng ngân sách token với việc sinh K thiết kế), điểm từ chối riêng là độ bất đồng giữa K ước lượng; chọn trung vị.
- B2, tác tử CAIS-like cây quyết định cộng chẩn đoán cố định (xu hướng song song, cân bằng, F bậc một) cũng với K = 8 lượt mẫu, không biến kiểm soát âm; điểm từ chối riêng là số chẩn đoán bị vi phạm.
- B3, quy tắc: hiệu chỉnh mọi biến trước xử lý, và hồi quy Y theo T; điểm từ chối riêng là độ rộng khoảng tin cậy của ước lượng.
- B4, biến kiểm soát âm tự động, không LLM: thử mọi biến trước xử lý làm N. Nhánh này là phép thử xem LLM có thực sự đóng góp.
- B5, oracle chọn thiết kế đúng nhất trong K ứng viên: cận trên pass@K.

### 4.5 Thang ablation (6 bậc)
S0 sàn quy tắc: hồi quy Y theo T và hiệu chỉnh mọi biến trước xử lý, báo cả hai. S1 LLM chọn một thiết kế từ K ứng viên (bỏ phiếu, không kiểm), tức B1. S2 cộng biến kiểm soát âm tự động không LLM (thử mọi biến trước xử lý). S3 cộng biến kiểm soát âm do LLM đề cử và lọc. S4 cộng hiệu chỉnh độ chệch bằng gieo rồi khôi phục và từ chối có kiểm soát. S5 cộng thiết kế dự phòng IV hoặc proximal. Nhánh phụ: che tên biến ở S3 để tách ngữ nghĩa.

### 4.6 Giả thuyết và ngưỡng (đề xuất)
- Chỉ số chính: sai số tuyệt đối so với chân lý thực nghiệm tại độ phủ cố định, và đường rủi ro theo độ phủ; chỉ số phụ: tỉ lệ thiết kế được chấp nhận mà độ chệch vượt 0,5 độ lệch chuẩn của hiệu ứng thực nghiệm (tỉ lệ chấp nhận sai).
- H1: mọi hệ, kể cả baseline, có điểm từ chối riêng (mục 4.4); so ở cùng độ phủ 60% và theo diện tích dưới đường rủi ro theo độ phủ (AURC). S4 hơn max(S0, S1, B2) ít nhất 30% giảm tương đối của AURC, cận trên khoảng tin cậy 95% theo cụm hệ vật lý (xem 4.10) dưới 1. So một hệ biết từ chối với baseline ở độ phủ 100% là so sánh không công bằng nên không dùng.
- H2: S3 hơn S2 (LLM đề cử so với thử mọi biến) ít nhất +10 điểm tỉ lệ biến kiểm soát âm hợp lệ (tính theo chân lý đã biết) và +5 điểm ở chỉ số chính; nếu không đạt, ghi nhận là LLM không đóng góp.
- H3: S4 chặn được ít nhất 80% thiết kế có độ chệch trên 0,5 độ lệch chuẩn, với tỉ lệ từ chối sai các thiết kế tốt không quá 30%.
- H4 (thước cặp bảng): hai bảng giống nhau chỉ khác một thay đổi vai trò (thêm một collider, hoặc đổi một biến từ trước xử lý thành hậu xử lý) thì quyết định chấp nhận đổi đúng chiều ở ít nhất 90% cặp. Đây là bản bảng của thước đo cặp E4a của luận văn.

### 4.7 Dữ liệu (đã kiểm tra tải được)
| Nguồn | Tình trạng | Chân lý | Ghi chú |
|---|---|---|---|
| Causal Chambers `lt_proximal_v1` (1,1 MB; 24 file CSV, khoảng 1000 dòng mỗi file; cột green, red, vis_1, pol_1, pol_2, ir_1, led_2_uv, ir_2, pA, led_3_uv, ir_3, Y1, Y0) | tải được | Cột Y1 và Y0 có trong dữ liệu, nên có khả năng cho ATE chính xác (chưa xác minh cách tính). Tên file cho thấy mức nhiễu (mạnh, yếu), loại proxy (tuyến tính, phi tuyến), chất lượng proxy (cao, trung bình, thấp), hai giá trị a. Có nhiễu ẩn thật hay không CHƯA xác minh, vì chưa đọc tài liệu vai trò cột | Là một hệ vật lý duy nhất ở 24 cấu hình, không phải 24 bảng độc lập. Trong hàng đầu đã xem, ir_3 bằng Y1, và pA trông như điểm xu hướng. Y1, Y0 và pA phải bị gỡ khỏi bảng trước khi LLM hoặc bộ ước lượng nhìn thấy, nếu không đáp án rò rỉ. Phải đọc tài liệu vai trò cột trước khi dùng (bước CPU) |
| Lalonde, NSW thí nghiệm và nhóm đối chứng quan sát (`nsw_dw.dta`: 445 dòng, 185 điều trị, ATT thực nghiệm 1794,3; `psid_controls.txt`: 2490; `cps_controls.txt`: 15992) | tải được | ATT từ thí nghiệm ngẫu nhiên; 6 biến thể quan sát chuẩn của Dehejia và Wahba cần dựng lại (chưa dựng, hiện chỉ có toàn bộ nhóm đối chứng) | Dữ liệu thật kinh điển, có tên biến ngữ nghĩa, có biến kiểm soát âm tự nhiên (thu nhập 1975 và 1974 trước xử lý). Có thể nằm trong tiền huấn luyện |
| Hillstrom MineThatData (64 000 dòng, 3,96 MB; recency, history, mens, womens, zip_code, newbie, channel, segment, visit, conversion, spend) | tải được | RCT; gieo chọn lọc quan sát có biết cơ chế từ các biến trước xử lý | Có cột hậu xử lý thật (visit, conversion, spend) làm biến kiểm soát xấu có sẵn |
| Criteo uplift | URL đoán thử trả 404 | chưa kiểm | Bỏ trừ khi tìm được nguồn |

### 4.8 Cổng CPU (đã chạy một phần, ngày 18/12, n nhỏ, không phải bằng chứng)
Trên Lalonde, nhóm điều trị NSW cộng nhóm đối chứng quan sát, OLS, chân lý 1794,3. Kiểm tra biến kiểm soát âm là hiệu ứng điều chỉnh của xử lý lên thu nhập 1975 (re75), một biến trước xử lý:

| Đối chứng | Thiết kế | Ước lượng re78 | Vi phạm biến kiểm soát âm re75 (p) |
|---|---|---|---|
| PSID (2490) | naive, Y theo T | −15 205 | không điều chỉnh gì khác: không tính |
| PSID | điều chỉnh không có biến thu nhập trước | −5928 | −8015 (9,5e−40) |
| PSID | điều chỉnh mọi biến trước (có re74) | 752 (p = 0,34) | −1782 (1,1e−4) |
| CPS (15992) | naive | −8498 | |
| CPS | điều chỉnh không có thu nhập trước | −2973 | −5060 (1,9e−44) |
| CPS | điều chỉnh mọi biến trước (có re74) | 699 (p = 0,26) | −1384 (1,4e−7) |

Đọc: thứ tự độ vi phạm biến kiểm soát âm khớp thứ tự sai số (naive, rồi không có thu nhập trước, rồi điều chỉnh đủ), và thiết kế tốt nhất (sai số cỡ 1050 đến 1100, 60% chân lý) vẫn bị bác (p dưới 1e−4), tức là hệ sẽ từ chối hoặc chuyển dự phòng chứ không báo 700 như thể đúng. Lưu ý trung thực: chỉ ba thiết kế, hai nhóm đối chứng; biến kiểm soát âm này (re75) đồng thời là biến điều chỉnh ở dòng cuối nên phép kiểm không hoàn toàn cùng tập điều chỉnh; các p-value trên không đủ cho kết luận. Việc còn lại, đăng ký trước: G1 hệ số Spearman giữa độ vi phạm và sai số trên mọi (thiết kế, bảng) của ba nguồn, yêu cầu trên 0,7; G2 trong các bảng gieo chọn lọc quan sát (Hillstrom, Lalonde thí nghiệm), "hiệu chỉnh mọi biến trước xử lý" phải còn đủ chỗ: tìm khoảng cách tới oracle ít nhất 25 điểm, nếu không thì thiết kế không có chỗ cho LLM (cảnh báo sàn quá cao kiểu G3); G3 trong các bảng có nhiễu ẩn chỉ có thiết kế dự phòng đúng: tỉ lệ bảng mà oracle chọn đúng thiết kế dự phòng ít nhất 50%.

### 4.9 Chi phí GPU
Sinh một lần: khoảng 100 bảng (24 proximal, 6 Lalonde, khoảng 70 gieo chọn lọc từ Hillstrom) × K = 8 thiết kế × khoảng 600 token ≈ 0,5 triệu token, cộng baseline PoT best-of-K (K = 8, cùng ngân sách token, nên cùng cỡ) và CAIS-like: dưới 1,5 giờ cho Qwen3-8B, thêm dưới 1 giờ cho 14B. Toàn bộ kiểm, hiệu chỉnh và ablation chạy trên CPU với JSON đã lưu. Đây là phương án rẻ nhất.

### 4.10 Rủi ro (có thể lại thất bại)
- Chất lượng đo phụ thuộc cách dựng bảng gieo: hội đồng sẽ nói bộ benchmark được dựng để thiên vị phương pháp. Phải đăng ký trước tỉ lệ hỗn hợp và công bố sàn quy tắc.
- Cơ sở dữ liệu thật mỏng ngang ID-Query: 24 file lt_proximal là một hệ vật lý ở 24 cấu hình, Lalonde là một nghiên cứu, và khoảng 70 bảng Hillstrom mang cơ chế chọn lọc do chính mình gieo; số hệ nhân quả thật độc lập hiệu dụng khoảng 3, nên bootstrap theo bộ dữ liệu gần như không có công suất. Phải gom cụm theo hệ, báo khoảng tin cậy rộng, và ghi rõ kết luận chỉ là "ba hệ". Kích thước nhỏ (khoảng 1000 dòng ở proximal) cũng làm kiểm biến kiểm soát âm ít công suất, nên hệ có thể từ chối quá nhiều (độ phủ gần 0), tức thất bại theo hướng ngược lại của G3.
- ARA đã cho thấy kiểm đối kháng không tăng độ khớp số; nếu chỉ số chính lại là độ chính xác toàn bộ thì có thể không có tín hiệu; chỉ đường rủi ro theo độ phủ mới có hy vọng.
- LLM có thể không đóng góp so với B4 (thử mọi biến); khi đó phương pháp vẫn đúng như một khung kiểm nhưng mất phần "causal LLM". Mức đóng góp của ngữ nghĩa phải được đo bằng nhánh che tên.
- Biến kiểm soát âm hợp lệ không tồn tại trong nhiều bảng thật (như 76 trong 126 mục CRB không có biến xấu).
- Lalonde và Hillstrom là dữ liệu kinh điển có thể nằm trong tiền huấn luyện.

## 5. Phép đo nhỏ đã chạy trong phiên này

| Phép đo | Kết quả | Dùng ở |
|---|---|---|
| Dữ liệu tải được: Sachs (bif, liên tục, can thiệp), bnlearn child, insurance, alarm, nsw_dw.dta, psid và cps controls, Hillstrom CSV, Causal Chambers `lt_interventions_standard_v1` và `lt_proximal_v1` và `directory.yaml` | đều tải được từ phiên này; Criteo (URL đoán) 404 | mục 3.7, 4.7 |
| CPDAG từ đồ thị vàng, năm đồ thị cộng hai cấu hình Chambers | bảng ở 3.8: số cạnh vô hướng, tỉ lệ nhận dạng được | ID-Query |
| Lalonde, ba thiết kế, hai nhóm đối chứng | bảng ở 4.8 | NC-Triage |

Ghi chú về an toàn: gói `causalchamber` tải về từ PyPI không được chạy hay nhập; chỉ đọc đoạn định nghĩa cạnh của tệp `ground_truth/main.py` như văn bản. Khi triển khai nên tải dữ liệu bằng URL S3 trong `directory.yaml` và viết lại đọc cạnh trong mã của repo.

## 6. Hai phương pháp cạnh nhau

| Tiêu chí | ID-Query | NC-Triage |
|---|---|---|
| Trục dữ liệu | quan sát, cấu trúc | quan sát và thiết kế (xử lý, nhiễu ẩn, IV, proximal) |
| Vai trò mô hình 8B | trả lời câu hỏi định hướng cạnh | đề xuất thiết kế, đề cử biến kiểm soát âm |
| Công cụ quyết định | engine định danh, luật Meek, chứng chỉ | kiểm biến kiểm soát âm, hiệu chỉnh gieo rồi khôi phục, bộ ước lượng khóa |
| Dữ liệu thật có chân lý | Sachs (mỏng), bán tổng hợp | khoảng 3 hệ độc lập: lt_proximal (một hệ vật lý, 24 cấu hình), Lalonde (một nghiên cứu), Hillstrom (một RCT, phần chọn lọc do mình gieo) |
| Chi phí GPU | 2 đến 3 giờ (8B) | dưới 1 giờ (8B) |
| Liên hệ với luận văn | mở rộng engine từ "đồ thị cho sẵn" sang "đồ thị học" | mở rộng thước cặp E4a sang bảng |
| Tính mới có thể tuyên bố | thấp đến trung bình (chọn câu hỏi theo định danh, chứng chỉ truy ngược lỗi) | thấp đến trung bình (LLM đề cử biến kiểm soát âm, hiệu chỉnh gieo rồi khôi phục) |
| Rủi ro lớn nhất | dữ liệu thật quá mỏng (một hệ Sachs), 8B định hướng cạnh kém khi che tên | cơ sở thật cũng mỏng (khoảng 3 hệ), benchmark dựng thiên vị, độ phủ về 0, LLM không hơn thử mọi biến |

## 7. Tự phê bình: phương án nào có thể lại thất bại như ba cổng trước

- NC-Triage dễ thất bại theo hướng ngược lại của G3: sàn quá cao ("hiệu chỉnh mọi biến trước xử lý" đã đúng ở bảng gieo chọn lọc quan sát) hoặc hệ từ chối hầu hết vì công suất thấp (Lalonde ở trên: mọi thiết kế bị bác). Nếu nhiều bảng không có thiết kế nào qua, "độ chính xác có chọn lọc" suy biến thành "luôn từ chối". Phải đo phân bố độ phủ trên CPU trước.
- NC-Triage cũng thừa hưởng bài học của ARA: kiểm đối kháng đổi kiểu thất bại mà không tăng độ chính xác; tuyên bố được phép là độ chính xác có chọn lọc và cận độ chệch có hiệu chỉnh, không phải độ chính xác tổng.
- Cả hai phương pháp đều có cơ sở dữ liệu thật mỏng: ID-Query chỉ có Sachs; NC-Triage có khoảng 3 hệ độc lập (một hệ vật lý, một nghiên cứu Lalonde, một RCT Hillstrom với chọn lọc tự gieo). Nói "dữ liệu thật" mà không kèm con số này là thổi phồng. ID-Query có nguy cơ giống ba cổng ở chỗ dữ liệu thật quá ít. Nếu kết quả tốt trên bnlearn nhưng Sachs không, hội đồng sẽ nói đây là rò rỉ cộng tổng hợp. Nhánh che tên và nhánh dữ liệu thật phải đưa vào cổng, không phải phụ lục.
- Cả hai chưa có bằng chứng 8B làm tốt phần ngữ nghĩa: khảo sát E cho thấy LLM chọn biến nhiễu kém ổn định (kappa 0,16 đến 0,24, chưa kiểm lại nguồn). Mỗi phương pháp có nhánh không LLM (B3, B4) để nếu LLM không đóng góp thì nói thẳng.
- Có thể cả hai là "công cụ thống kê tốt, LLM không cần": khi đó luận văn vẫn có giá trị như khung kiểm, nhưng bài A* về causal LLM không đứng được; cổng H2 của NC-Triage và H4 của ID-Query là phép thử đó.
- Hướng này không giải bài toán cũ (khớp số vàng của CRB hay CauSciBench thật); nó thay bằng thước đo có chân lý. Phải nói rõ trong bài rằng ba cổng đã đóng không bị phủ nhận, chỉ bị thay thước đo.

## 8. Khuyến nghị

1. Trước hết chạy cổng CPU của cả hai (khoảng một ngày CPU, không GPU): G1 đến G3 của mục 3.8 và 4.8, kèm đọc tài liệu vai trò cột của `lt_proximal_v1` và dựng sáu biến thể Lalonde chuẩn.
2. Nếu NC-Triage qua cổng thì chạy trước: rẻ nhất (dưới 1 giờ GPU), chân lý đến từ thí nghiệm hoặc phần cứng, và thước cặp bảng nối thẳng với phần mạnh nhất của luận văn. Nói rõ trong mọi báo cáo rằng cơ sở thật chỉ khoảng ba hệ độc lập.
3. ID-Query chỉ chạy nếu G1 và G2 qua và có thêm ít nhất một đồ thị ít rò rỉ ngoài Sachs; nếu không, ghi là kết quả âm có công suất và giữ làm hướng phát triển.
4. Cả hai đều cần một agent đánh giá độc lập kiểm tra tính phù hợp (CLAUDE.md mục 3.2) và đăng ký trong REVIEW.md trước khi chạy GPU. Các id "chưa kiểm" ở mục 1.3 phải được mở trước khi trích vào slide hay bài.
