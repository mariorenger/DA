# J3. Nhân quả trong ngôn ngữ đời thường và tri thức phụ: khảo sát và hai đề xuất phương pháp

Ngày viết: 18/12/2026. Góc: ngôn ngữ đời thường và tri thức phụ, mô hình 8B trở lên, 2×T4. Không chạy GPU, không dùng token Kaggle. Các phép đo CPU nhỏ chạy trong thư mục tạm của phiên (không ghi vào repo).

Quy ước độ tin cậy. "Đã mở" nghĩa là đã tải trang arXiv (abs hoặc html) hoặc trang dữ liệu trong phiên này và số liệu lấy từ đó. "Chưa kiểm" nghĩa là chỉ thấy trong kết quả tìm kiếm hoặc từ trí nhớ, không dùng làm căn cứ; arXiv id ghi kèm "chưa kiểm". Giấy phép chỉ ghi khi đã thấy ở trang dữ liệu; giấy phép bài báo (CC BY trên arXiv) không đồng nghĩa giấy phép bộ dữ liệu.

## 0. Tóm tắt và khuyến nghị

1. Ba kết luận từ khảo sát. (a) Tri thức phụ dạng truy hồi từ đồ thị tri thức nhân quả ngoài (CauseNet, ConceptNet) không có chỗ đứng ở 8B trên văn bản đời thường: mô hình 8B đã gần trần ở COPA (0,937) và RAG làm e-CARE giảm 1,8 điểm (số của G²-Reasoner, đọc lại từ `B_aux_knowledge.md`), và phép đo CPU mới ở mục 2 cho thấy CauseNet chỉ phủ 17% câu hỏi ngoại sinh của WIQA ở mức một bước (so với 9,8% khi ghép bừa đoạn văn) và 2 bước hoàn toàn ở mức nhiễu. (b) Khoảng trống thật ở ngôn ngữ đời thường nằm ở cấu trúc ẩn trong văn bản, không phải ở thiếu sự kiện: CausalNarrative (4/12/2026) báo độ đúng phản thực tế giảm từ 97,38% khi luật nêu tường minh xuống 32,46% khi cùng bài toán được kể thành truyện, và mức giảm không do độ dài. (c) Hệ đọc cộng luật của chúng ta mở rộng được đúng ở những chỗ văn bản mã hóa một cấu trúc có ngữ nghĩa tính được (đồ thị ảnh hưởng có dấu, mô hình nhân quả Boolean), và không mở rộng được khi đáp án chỉ là phán đoán hợp lý (COPA, e-CARE) hoặc khi chính việc đọc đồ thị từ văn bản dài thật đã là nút thắt (ReCITE: Llama-3.1-8B chỉ đạt F1 0,295).
2. Hai đề xuất. **Phương pháp A, ASIR**: một lần đọc mỗi đoạn văn thành đồ thị ảnh hưởng có dấu, phép tính dấu tất định trả lời hàng trăm câu hỏi "nếu... thì ảnh hưởng thế nào" trên WIQA (văn bản thủ tục do người viết, dữ liệu tải được). **Phương pháp B, NSR**: đọc truyện thành mô hình nhân quả cấu trúc Boolean rồi suy diễn bằng liệt kê chính xác (kể cả trường hợp "không xác định"), thang độ kể chuyện và nhánh luật phản trực giác; dữ liệu của CausalNarrative chưa tải được nên phải tự sinh, đây là điểm yếu chính.
3. Khuyến nghị: chạy A trước (pilot dưới 2 giờ, dữ liệu sẵn, cổng CPU rẻ), song song dựng bộ sinh và bộ giải của B trên CPU. Nếu A không hơn CoT thinking cùng token trên tập con more/less thì rẽ sang B. Tri thức phụ ngoài chỉ giữ như nấc ablation với dự đoán âm có công suất, không làm trung tâm.

## 1. Khảo sát 2024 đến 2026

### 1.1 Bộ dữ liệu nhân quả ngôn ngữ

| Bài / bộ | Nơi, năm, arXiv | Dữ liệu và kết quả chính | Khả thi 8B, 2×T4 | Giấy phép dữ liệu | Độ tin cậy |
|---|---|---|---|---|---|
| CausalNarrative (Deng, Yang, Li) | arXiv 2612.07472, v1 4/12/2026 | 1000 bài toán từ mô hình nhân quả Boolean (10 biến ngoại sinh, một chế độ vận hành nhị phân, AND/OR/XOR/NOT), đáp án Yes/No/Unknown bằng liệt kê chính xác 1024 trạng thái (326/326/348); mỗi bài một văn bản luật và ba truyện khoảng 900 từ do ba mô hình biên viết. Trung bình đúng 97,38% (luật) so với 32,46% (truyện), luật dài tương đương 97,01%; người duyệt 600 truyện, 92,17% giữ nguyên đáp án. Ba mô hình thử nghiệm là mô hình biên có suy luận | Đọc truyện 900 từ (khoảng 1,3k token) khả thi | Dữ liệu CC BY 4.0 theo trang bài; **không có URL dữ liệu hay mã** (kiểm cả mã nguồn TeX trên arXiv: chỉ có tex và hình), Hugging Face không có | Đã mở abs và html |
| CounterBench (Chen, Singh, Ma, Tang) | arXiv 2502.11008 (v1 16/2/2025, v2 11/4/2026); bản AAAI theo kết quả tìm kiếm, trang arXiv không ghi hội nghị | 1000 câu phản thực tế tất định, tên vô nghĩa, bốn loại basic, joint, conditional, nested; mô hình hiện hành gần ngẫu nhiên, phương pháp CoIn (suy luận lặp có quay lui) báo gần 90% (số lấy từ kết quả tìm kiếm, trang abs không nêu số) | Rất khả thi | MIT (đã thấy ở thẻ Hugging Face `CounterBench/CounterBench`); đã tải 1000 câu | Đã mở abs và dữ liệu |
| ReCITE (Saklad, Chadha, Pavlov, Moraffah; trước đây ReCAST) | arXiv 2505.18931 (v4 12/4/2026); bản ACL 2026 theo kết quả tìm kiếm, chưa kiểm | 292 bài báo MDPI và PLOS có sơ đồ vòng nhân quả, đồ thị trung bình 25 nút 37,4 cạnh, văn bản trung bình khoảng 40 nghìn ký tự; chấm bằng LLM judge (DeepSeek v3.2) cộng SHD. F1 trung bình: Claude Opus 4.5 0,535; GLM 4.7 0,493; QwQ 32B 0,432; Qwen 2.5 32B 0,386; Llama 3.1 8B 0,295 | Văn bản dài (khoảng 10k token), phải cắt đoạn; người chấm là mô hình 685B nên không tái lập được ở nhà | Bài CC BY 4.0; trang nói dữ liệu đầy đủ "phát hành khi công bố", README GitHub 404 khi thử; **chưa tải được** | Đã mở abs và html (đọc 100k ký tự đầu) |
| CausalFlip (Wang, Zhu, Li) | arXiv 2602.20094 (v1 23/2/2026, v2 25/6/2026) | Bộ ba sự kiện (X, Y, Z) đời thường dạng confounder, chain, collider; mỗi cặp hai câu gần giống nhau, nhãn đảo; 1000 cặp mỗi cấu trúc, 250 cặp mỗi nhóm B_D, B_A, O_D, O_A; chỉ thử Llama-3.2-3B: CoT tường minh 0,892, 0,690, 0,856 (confounder, chain, collider), không CoT 0,52 đến 0,66 | Rất khả thi (3000 cặp, câu ngắn) | Chưa rõ giấy phép dữ liệu (README không nêu); đã tải ba CSV từ GitHub raw | Đã mở abs, html, README, CSV |
| WIQA (Tandon và cộng sự) | EMNLP 2019, arXiv 1909.04739 (id lấy từ thẻ Hugging Face `allenai/wiqa`, chưa mở trang arXiv) | 379 đoạn văn thủ tục, khoảng 40,7 nghìn câu hỏi "giả sử... xảy ra thì ảnh hưởng thế nào đến...", nhãn more, less, no_effect; bản Hugging Face: train 29808 câu (261 đoạn), validation 6894 (77 đoạn), test 3003 (41 đoạn) | Khả thi (đoạn 5 đến 10 bước) | Thẻ Hugging Face không ghi giấy phép (chưa rõ) | Đã tải ba tách và đo thống kê |
| e-CARE | arXiv 2205.05849 (chưa kiểm) | Chọn nguyên nhân hoặc hệ quả kèm giải thích; 8B vanilla 0,778, RAG 0,760 (G²-Reasoner, `B_aux_knowledge.md`) | Gần trần | Chưa rõ | Số từ khảo sát trước |
| COPA, CRASS | COPA (Roemmele 2011); CRASS arXiv 2112.11941 (chưa kiểm) | COPA 8B vanilla 0,937; Caliper (2606.04915, đã kiểm ở `EVAL_2.md`) báo mức giảm +29,6 và +18,0 điểm trên CRASS và e-CARE khi ẩn danh hóa, nghĩa là điểm cao một phần đến từ tên có nghĩa | Gần trần, ít chỗ cải thiện | Chưa rõ | Từ khảo sát trước |
| CausalT5k (Geng và cộng sự) | arXiv 2602.08939 (v2 16/6/2026) | 5147 ca, 10 lĩnh vực, ba bậc Pearl, gán nhãn "bẫy" Sheep/Wolf, tỷ lệ lật đáp án khi bị gây áp lực (Bad Flip Rate), chất lượng từ chối. Là bộ chẩn đoán, không phải phương pháp sửa | Chưa rõ | Không có URL dữ liệu trên trang | Đã mở abs |
| Context-aware reasoning on parametric knowledge (Sheth, Abdelnabi, Fritz) | EMNLP 2025 Findings, arXiv 2409.02604 | Hơn 4000 truy vấn hoàn thành đồ thị nhân quả bằng biến back-door giả định; tóm tắt nêu LLM làm tốt, không nêu số | Chưa rõ | Bài CC BY-SA 4.0; không có URL dữ liệu | Đã mở abs |
| CausalQuest / NatQuest | arXiv 2405.20318 (chưa kiểm) | 13500 câu hỏi nhân quả tự nhiên từ mạng xã hội, công cụ tìm kiếm, trợ lý AI; 42% là câu hỏi nhân quả theo kết quả tìm kiếm | Không có đáp án vàng (chỉ phân loại) | Chưa rõ | Chưa kiểm |
| CLEAR (Chen và cộng sự) | EMNLP 2024 Findings, arXiv 2406.16605 (chưa mở abs; README GitHub đã mở) | 20 tác vụ trên đồ thị cho sẵn, 2808 câu, ba mức; tác vụ ký hiệu, ít ngôn ngữ đời thường | Khả thi | Chưa rõ | README đã mở |
| NoisyCausal, CausalPitfalls, 2601.15479 (phát hiện cặp nhân quả từ văn bản, 13 mô hình mở, tốt nhất khoảng 49,6% phát hiện) | arXiv 2605.04313, 2505.13770, 2601.15479 | Chỉ thấy tiêu đề và đoạn trích tìm kiếm | Chưa rõ | Chưa rõ | Chưa kiểm cả ba |

### 1.2 Bổ sung tri thức nhân quả

| Hướng | Bài | Kết quả hoặc nhận xét | Độ tin cậy |
|---|---|---|---|
| Đồ thị tri thức nhân quả lớn | CauseNet (Heindorf, Scholten, Wachsmuth, Ngonga Ngomo, Potthast; CIKM 2020) | Khoảng 11 triệu quan hệ nhân quả cào từ web, độ chính xác ước 83%; bản độ chính xác cao 197806 quan hệ (96%). Zenodo bản ghi 3876154 (đã xác minh bằng API): CC BY 4.0, ba tệp 1,85 GB, 137,9 MB, 55 KB. Không có dấu (tăng hay giảm) trên cạnh | Đã mở bản ghi Zenodo và đã tải bản chính xác cao |
| Causal RAG chung | CDF-RAG (arXiv 2504.12560), CC-RAG (arXiv 2506.08364) | Truy hồi đồ thị nhân quả cộng tinh chỉnh truy vấn bằng RL, hoặc DAG theo chủ đề với suy diễn tiến và lùi bằng GPT-4o; chấm bằng Ragas, LLM judge | Chỉ thấy tìm kiếm, chưa kiểm cả hai |
| Đồ thị nhân quả y khoa | Causal Graphs Meet Thoughts (Luo, Zhang, Li; arXiv 2501.14892, đã mở abs) | Lọc đồ thị tri thức chỉ giữ cạnh nhân quả, khớp truy hồi với chuỗi suy luận; tăng tối đa 10% tuyệt đối trên hỏi đáp y khoa; trang không nêu bộ dữ liệu hay cỡ mô hình | Đã mở abs, thiếu chi tiết |
| Hỏi đáp y khoa dùng đồ thị nhân quả khai từ văn bản | "Trust the Edge, Doubt the Arrow" (arXiv 2610.24390) | Kiểm định tín hiệu xác thực của đồ thị nhân quả lâm sàng khai từ văn bản; benchmark hạ nguồn "không chứng minh sự thật nhân quả" | Chỉ thấy tìm kiếm, chưa kiểm |
| Kiểm chứng cạnh trước khi dùng | Causal-Audit (Findings của ACL 2026, theo `A_cladder_scale.md`) | Bốn bước dựng đồ thị theo biến đích, kiểm cạnh, gộp theo đường; WIQA hơn baseline mạnh nhất 11,8, 23,6, 4,3 điểm ở ba backbone 7B đến 8B; trên lát 650 câu 67,54 so với 53,69 của Direct; số báo ở thiết lập "tốt nhất trong nhiều lần thử" | Số từ khảo sát trước, chưa kiểm lại trong phiên này |
| G²-Reasoner và CausalProbe-2024 | Chi và cộng sự, NeurIPS 2024, arXiv 2506.21215 (đã mở abs) | Cho rằng LLM chỉ suy luận nhân quả mức "level-1" nhờ tri thức trong tham số; bộ CausalProbe-2024 (dữ liệu mới); thêm tri thức chung và prompt định hướng mục tiêu; trên LLaMA 3 8B: COPA 0,937 lên 0,948, e-CARE 0,778 lên 0,779, CausalProbe-H 0,652 lên 0,658 (số từ `B_aux_knowledge.md`, đọc từ bảng). Trang không nêu cỡ hay giấy phép bộ dữ liệu | Đã mở abs |
| Tiền huấn luyện tiếp trên văn bản nhân quả, chỉnh sửa tri thức | Không tìm thấy bài 2024 đến 2026 cho mô hình ngôn ngữ lớn với e-CARE hoặc COPA; tiền lệ thời BERT là ATOMIC2020 hóa thành văn bản (Hosseini và cộng sự) | Gợi ý rằng hiệu quả đến từ bước huấn luyện tiếp, không phải kiến trúc; chi phí tiền huấn luyện tiếp ở 8B vượt ngân sách và e-CARE đã gần trần | Chỉ qua tìm kiếm; chưa kiểm |

### 1.3 Ảo giác nhân quả và chấm khi không có đồ thị vàng

Ảo giác "nhầm tương quan với nhân quả": Corr2Cause (arXiv 2306.05836, đã đóng trong `benchmark_axes.md` vì bước dịch chỉ là biểu thức chính quy), CausalFlip (bẫy confounder, mục 1.1), CausalT5k (bẫy Sheep/Wolf, sự nịnh bợ khi bị gây áp lực). Cách chấm khi không có đồ thị vàng trong các bài đã mở: ReCITE dùng LLM judge cộng SHD tính từ nhãn cạnh của judge và chính tác giả nói độ đo F1 khớp chuỗi chính xác là chưa đủ; CausalFlip chấm bằng cặp câu đảo nhãn (một mô hình bám theo ngữ nghĩa bề mặt bị phạt có hệ thống); CausalNarrative chấm bằng liệt kê chính xác trên mô hình tự sinh, nhãn không phụ thuộc người. Với hệ của chúng ta, hai cách đứng vững là nhãn từ đồ thị sinh có kiểm soát và cặp đảo một yếu tố (đã có ở E4a); cách dùng LLM judge không tái lập được ở 8B.

## 2. Kiểm tra CPU trong phiên này (số liệu thật, thư mục tạm, không ghi vào repo)

| Phép đo | Kết quả | Hệ quả |
|---|---|---|
| CounterBench: bộ phân tích biểu thức chính quy dài khoảng 60 dòng cộng engine Boolean, lần thử đầu, chưa sửa lỗi | Khớp nhãn 855 trên 1000 (basic 230/250, joint 225/250, nested 230/250, conditional 170/250); 85 lỗi phân tích cú pháp, 50 sai nhãn, 10 mơ hồ | Nấc "luật nêu tường minh" của CounterBench là phân tích mẫu câu (cùng kết luận với Corr2Cause); 85,5% là cận dưới của một bộ phân tích viết vội, không phải trần. Chỉ dùng làm nấc kiểm tra, không làm thí nghiệm chính |
| CauseNet bản chính xác cao: phủ cụm danh từ sự kiện của CausalFlip | Khớp nguyên cụm 1,8% (confounder), 0,9% (chain), 7,6% (collider); khớp danh từ chính 79 đến 83% nhưng quá lỏng, không có ý nghĩa | CauseNet không thể làm tri thức cho các sự kiện sinh bằng LLM kiểu "kiln malfunction reports" |
| CauseNet phủ WIQA (validation cộng test, 118 đoạn): tồn tại cạnh trực tiếp giữa khái niệm khớp ở nguyên nhân và ở đoạn văn | Câu ngoại sinh (n = 4159): 1 bước 17,0%, đối chứng ghép bừa đoạn 9,8%; 2 bước 57,4% so với đối chứng 52,5%. Câu trong đoạn (n = 2185): 1 bước 27,1% so với 11,7%; 2 bước 58,5% so với 53,1%. Câu gây nhiễu: 9,3% so với 10,1% (không khác đối chứng) | Phần dư tín hiệu một bước chỉ cỡ 5 đến 15 điểm và không có dấu; hai bước hoàn toàn ở mức nhiễu. Kết luận: tri thức nhân quả ngoài không thể là cơ chế chính ở ngôn ngữ đời thường; khớp khái niệm dạng n-gram đã lỏng nên con số là cận trên |
| WIQA: sàn bề mặt | Tỷ lệ nhãn đều 1/3 trong train và validation, test lệch (no_effect 41,8%). Ba loại câu: ngoại sinh 42,2%, trong đoạn 24,5%, gây nhiễu ngoài đoạn 33,3% (nhãn luôn no_effect). Trùng từ giữa cụm nguyên nhân và đoạn văn phát hiện được no_effect với độ đúng 73,3%, thu hồi 91,3%, độ chính xác 56,1% (ngưỡng 0,1); phân biệt more với less bằng dấu "ít hơn/không" ở nguyên nhân và hệ quả chỉ được 54 đến 55% | Mọi kết quả WIQA phải báo riêng trên tập con more/less (ngoại sinh và trong đoạn), vì lớp no_effect gần như đọc được bằng độ trùng từ |
| WIQA: phân bố | Chỉ 118 đoạn ở validation cộng test (6344 câu more/less), train 261 đoạn; trung bình khoảng 114 câu mỗi đoạn; 57% nhóm (đoạn, hệ quả) có hơn một câu thì có cả hai nhãn | Phải bootstrap theo cụm đoạn văn; công suất theo cụm thấp hơn nhiều so với số câu (cần đo khi đăng ký) |
| Tải được hay không | WIQA (ba tách, parquet): có. CounterBench (MIT): có. CausalFlip (3 CSV): có. CauseNet bản chính xác: có (CC BY 4.0). CausalNarrative: không (mã nguồn TeX arXiv chỉ có văn bản và hình; Hugging Face rỗng). ReCITE: không. Đồ thị ảnh hưởng vàng của WIQA: không có trong bản Hugging Face; bản gốc AI2 chưa kiểm | A có thể chạy ngay; cổng trần của A phải dùng phép thay thế (mục 4.5). B phải tự sinh dữ liệu |

## 3. Hệ đọc cộng luật mở rộng ra ngôn ngữ đời thường ở đâu và không ở đâu

Mở rộng được khi bốn điều kiện cùng đúng: văn bản mã hóa một cấu trúc hữu hạn (đồ thị có dấu, mô hình Boolean, tập điều chỉnh); có ngữ nghĩa tính được (tính dấu, liệt kê, back-door); bước đọc là việc đọc hiểu chứ không là điền tri thức thế giới; nhãn khớp với tính toán của luật. Các chỗ đã thấy:
1. WIQA: đoạn văn thủ tục là chuỗi bước có thể đọc thành đồ thị ảnh hưởng có dấu; nhãn more/less/no_effect là tích dấu dọc đường (cần kiểm bằng cổng 4.5).
2. CausalNarrative và các bộ phản thực tế kể chuyện: truyện là biểu diễn che của một mô hình Boolean; engine liệt kê chính xác kể cả "Unknown".
3. CLEAR, CausalFlip ở phần cấu trúc cho sẵn trong câu hỏi: việc đọc tầm thường (cấu trúc nằm ngay trong câu), nên chỉ đóng vai trò đối chứng.

Không mở rộng được:
1. COPA, e-CARE, CRASS, CausalProbe: đáp án là phán đoán hợp lý hoặc kiến thức; không có phép tính nào để giao cho luật; 8B đã gần trần, RAG không giúp (mục 1.2).
2. ReCITE: đây chính là bài toán đọc, nút thắt nằm ở bước đọc đồ thị 25 nút từ 40 nghìn ký tự (Llama-3.1-8B 0,295; mô hình 32B mở 0,386 đến 0,432); không có truy vấn tính được hạ nguồn; phải chấm bằng LLM judge cỡ lớn. Có thể là nguồn dữ liệu huấn luyện bộ đọc, không phải bộ đánh giá của ta.
3. Câu hỏi đòi hỏi độ lớn hiệu ứng bằng số khi văn bản chỉ nói định tính.
4. CausalFlip ở phần nhãn: nhãn thực chất là "cạnh X→Y có thật trong thế giới không" (Base so với Opposite); luật chỉ tra bảng, kiến thức mới là phần quyết định, và CauseNet không phủ (mục 2). Chỉ dùng làm bộ phụ báo cáo độ chính xác theo cặp (hằng số bằng 0), không là hướng chính.

## 4. Phương pháp A: ASIR, đọc đồ thị ảnh hưởng có dấu một lần mỗi đoạn văn, phép tính dấu tất định

### 4.1 Ý tưởng và thành phần mới
Nút là các bước của đoạn văn (5 đến 10). Bộ đọc (LLM, ví dụ mẫu, không huấn luyện) viết một lần mỗi đoạn một đồ thị có dấu: cạnh i→j với dấu + (tăng i làm tăng j), − (tăng i làm giảm j), hoặc không cạnh. Mỗi câu hỏi qua một bước nối đất ngắn: gán cụm "giả sử A xảy ra" thành (nút, hướng) hoặc "ngoại sinh", gán cụm đích thành (nút, hướng). Engine tính dấu bằng phép nhân dấu dọc mọi đường có hướng từ nút nguyên nhân đến nút đích, tổng hợp các đường (cùng dấu thì lấy dấu đó; trái dấu thì theo quy tắc báo "không xác định" và quy tắc dự phòng đường ngắn nhất, báo cáo riêng); không có đường thì no_effect. Câu ngoại sinh cần một "cạnh cầu" từ nguyên nhân ngoài đoạn tới một bước: bộ đọc đề xuất qua truy vấn cặp ngắn (nguyên nhân với mỗi bước), cùng bộ lọc đồng thuận K mẫu.
Thành phần mới (ghép được, kiểm bằng ablation): (i) bù trừ chi phí: một lần đọc cho khoảng 114 câu hỏi cùng đoạn, token mỗi câu bằng khoảng một phần nhỏ của CoT; (ii) tính nhất quán chéo câu hỏi theo cấu tạo (cặp more/less của cùng đường phải đảo dấu), đo được vì WIQA có cặp đảo; (iii) đáp ứng liều theo độ dài đường đi (metadata `metadata_path_len` 2, 3, 4 có sẵn): kỳ vọng CoT giảm theo độ dài như đã thấy ở CaLM, engine không giảm.

### 4.2 Đối chứng cùng chi phí
1. Trực tiếp (không CoT) và CoT thường; CoT thinking (Qwen3-8B chế độ suy nghĩ) là đối chứng mạnh nhất, theo CLAUDE.md mục 3b.
2. Tự nhất quán m = 3 và m khớp token với ASIR.
3. RAG văn bản thường: truy hồi câu nguồn của CauseNet (mỗi quan hệ có câu Wikipedia gốc) theo cụm nguyên nhân và hệ quả, thêm vào prompt, kèm tự nhất quán.
4. Đồ thị đưa vào prompt không qua engine (tách tác dụng của engine khỏi tác dụng của việc "viết đồ thị ra").
5. Causal-Audit như đối thủ gần nhất nếu chạy lại được (mã chưa kiểm).

### 4.3 Thang ablation (6 bậc)
1. Tự nhất quán CoT m = 3 (đối chứng).
2. Đọc đồ thị theo từng câu hỏi, LLM tự đọc đồ thị rồi tự trả lời (không engine).
3. Đồ thị theo từng câu hỏi cộng engine dấu.
4. Đồ thị theo đoạn một lần (bù trừ chi phí) cộng engine.
5. Cộng bỏ phiếu cạnh K = 3 mẫu, ràng buộc không chu trình và quy tắc đường xung đột.
6. Cộng cạnh cầu cho câu ngoại sinh từ truy vấn cặp tự sinh; nhánh phụ 6b: cộng ưu tiên CauseNet (dự đoán không đổi trong khoảng ±1 điểm, báo cáo như kết quả âm có công suất).

### 4.4 Giả thuyết và ngưỡng (đề xuất, đăng ký ở REVIEW.md trước khi chạy)
- H-A1: trên tập con more/less của validation cộng test (6344 câu, 118 đoạn), bậc 4 hơn bậc 1 và CoT thinking cùng token ít nhất +6 điểm, khoảng tin cậy bootstrap theo cụm đoạn văn không chứa 0; ở hai họ mô hình (Qwen3-8B và Llama-3.1-8B), không tính Phi-4.
- H-A2: chênh lệch với CoT ở độ dài đường 4 lớn hơn ở độ dài 2 ít nhất +5 điểm (đáp ứng liều).
- H-A3: token mỗi câu của bậc 4 không quá 35% token của tự nhất quán m = 3, độ đúng không thấp hơn.
- H-A4: tỷ lệ vi phạm đảo dấu trên cặp more/less cùng đường: engine bằng 0 theo cấu tạo, CoT từ 12% trở lên (chỉ là mô tả, không tính là giả thuyết).
- H-A5 (dự đoán âm): bậc 6b không hơn bậc 6 quá 1 điểm.
Điều kiện loại: H-A1 dưới +4 hoặc bậc 2 đã bằng bậc 4 (nghĩa là chỉ là prompt đồ thị, không phải engine).

### 4.5 Cổng CPU (đặt trước)
1. Sàn bề mặt (đã đo, mục 2): báo cáo luôn tách no_effect và more/less.
2. Trần của luật: nếu gói gốc AI2 có đồ thị vàng thì đo tỷ lệ câu mà phép tính dấu trên đồ thị vàng trùng nhãn, ngưỡng từ 90%. Nếu không có, dùng cổng thay thế: ghép nút bằng độ tương đồng chuỗi và tìm đồ thị có dấu khớp nhãn nhiều nhất (bài toán thỏa ràng buộc nhỏ mỗi đoạn); độ khớp tối ưu thấp hơn 90% trên câu trong đoạn thì nhãn không tuân theo tính dấu và A bị loại trước khi dùng GPU.
3. Tỷ lệ cặp đảo more/less ghép được bằng chuỗi: cần để đo nhất quán chéo.

### 4.6 Chi phí GPU (ước lượng, chưa đo)
Pilot: 1500 câu validation, Qwen3-8B, vLLM: khoảng 1 đến 1,5 giờ cho cả bậc 1 đến 4 (đọc đồ thị 77 đoạn chỉ vài phút). Chạy đầy đủ 6344 câu hai họ mô hình, ba mẫu CoT và thinking: khoảng 6 đến 8 giờ. Thêm 14B NF4: khoảng 6 giờ. Tổng khoảng 14 giờ nếu qua pilot.

### 4.7 Rủi ro và tự phê bình
- Tiền lệ gần nhất là Causal-Audit (đồ thị theo biến đích, kiểm cạnh, gộp theo đường, WIQA, 7B đến 8B). Phần có thể tuyên bố khác: đồ thị theo đoạn một lần cho nhiều câu hỏi, luật dấu tất định kèm báo cáo đường, đáp ứng liều theo độ dài đường, thước đo nhất quán chéo. Không tuyên bố mới về ý tưởng đồ thị cộng luật.
- Nguy cơ chỉ là prompt đồ thị: nếu bậc 2 không kém bậc 4 thì cơ chế nằm ở prompt, không ở engine (đây là điều kiện loại ở trên). Nguy cơ chỉ là RAG thông thường: thấp, vì tri thức ngoài đã bị đo là yếu.
- Nhiễu nhãn của WIQA do cộng đồng chú thích: trần của mọi hệ thấp hơn 100%, chưa có số trần người ở nguồn đã mở (chưa kiểm). Điều này làm hẹp khoảng cách có thể đo.
- Công suất: chỉ 118 đoạn ở validation cộng test; có thể dùng thêm train (261 đoạn) cho chọn ví dụ mẫu và dev nhưng không đưa vào số cuối.
- Tính tổng quát: một bộ dữ liệu, một họ truy vấn (dấu); bộ thứ hai cần đến nhánh B hoặc dữ liệu thật.

## 5. Phương pháp B: NSR, đọc truyện thành mô hình nhân quả cấu trúc, suy diễn bằng liệt kê chính xác

### 5.1 Ý tưởng và thành phần mới
Bài toán: truyện kể khoảng 900 từ che một mô hình nhân quả Boolean và một câu hỏi phản thực tế; đáp án Yes, No hoặc Unknown (Unknown khi các trạng thái ngoại sinh tương thích với quan sát cho đáp án khác nhau). Bộ đọc viết ra một mô hình có cấu trúc (biến ngoại sinh, biến trung gian, phương trình AND/OR/XOR/NOT, quan sát, can thiệp). Engine làm ba bước abduction, action, prediction bằng liệt kê tất cả trạng thái ngoại sinh (1024 trạng thái, trên CPU dưới một mili giây). Thành phần mới: (i) thang độ kể chuyện có kiểm soát (luật tường minh, đoạn ngắn, truyện dài) với cùng mô hình gốc để tách lỗi đọc khỏi lỗi suy diễn; (ii) độ đo trung thực cấu trúc: so khớp bảng chân trị của mô hình đọc được với mô hình gốc, độc lập với đáp án; (iii) nhánh luật phản trực giác (truyện mà luật trái thường thức, như đã làm với CLadder anticommonsense) để đo ai sao chép luật từ ngữ cảnh và ai dùng ưu tiên trong tham số; (iv) bước xác minh luật: với mỗi luật đọc được, một câu hỏi đúng/sai ngắn "truyện có nêu luật này không", loại luật không được truyện ủng hộ.
Quan hệ với tri thức phụ: mô hình cấu trúc trích từ ngữ cảnh chính là tri thức phụ có cấu trúc; nhánh phản trực giác kiểm tra việc tri thức ngữ cảnh thắng tri thức tham số.

### 5.2 Dữ liệu (điểm yếu chính)
Dữ liệu của CausalNarrative chưa tải được (mục 2). Phương án: tự sinh theo giao thức đã công bố (bộ sinh mô hình Boolean, giải liệt kê chính xác, cân bằng nhãn 326/326/348), nấc luật tường minh dùng mẫu câu (có thể đặt cạnh CounterBench, MIT, để đối chiếu định dạng), truyện do hai mô hình viết thuộc hai họ mở (từ 8B trở lên) khác với họ bộ đọc, kiểm trung thực bằng đọc lại và người duyệt mẫu 100 truyện. Phải nói thẳng: đây là dữ liệu tự sinh, cùng loại hạn chế với Round 90 (cách diễn đạt do mình viết); khi tác giả phát hành dữ liệu thì thay vào. Truyện do mô hình viết dễ đọc hơn truyện người viết nên kết quả đọc là cận trên.

### 5.3 Đối chứng và thang ablation (6 bậc)
Đối chứng cùng chi phí: CoT thường, CoT thinking, tự nhất quán m = 3 và m khớp token, program-of-thought (mô hình viết mã giải truyện), RAG văn bản thường chỉ là nấc phụ vì không có tri thức ngoài để truy hồi.
1. CoT hoặc thinking (đối chứng).
2. Program-of-thought.
3. Bộ đọc tạo mô hình có cấu trúc, tự suy ra đáp án (không engine).
4. Bộ đọc cộng engine liệt kê.
5. Cộng xác minh luật theo truyện và bỏ phiếu K = 3 bản đọc.
6. Cộng xử lý Unknown đúng (cùng bộ ba lớp) và nhánh phản trực giác.

### 5.4 Giả thuyết và ngưỡng (đề xuất)
- H-N1: nhánh truyện dài, bậc 5 đạt từ 85% với khoảng cách so với nhánh luật tường minh không quá 10 điểm; CoT thinking cùng token cách xa nhánh luật tường minh ít nhất 30 điểm (tái hiện hiệu ứng CausalNarrative ở 8B).
- H-N2: bậc 5 hơn program-of-thought ít nhất +15 điểm ở nhánh truyện dài.
- H-N3: trên nhánh phản trực giác, CoT giảm ít nhất 8 điểm so với nhánh thường thức, bậc 5 giảm không quá 3 điểm.
- H-N4 (cặp đổi một luật): đảo đúng một luật trong truyện, độ đúng cặp (cả hai đúng, hằng số bằng 0) của bậc 5 từ 75%, CoT dưới 25%.
Điều kiện loại: bộ đọc khớp bảng chân trị dưới 60% ở truyện dài (lỗi đọc thống trị thì không còn lợi thế engine); hoặc hai mô hình viết khác họ cho kết quả đọc chênh trên 15 điểm (dữ liệu quá phụ thuộc người viết).

### 5.5 Cổng CPU và chi phí
Cổng CPU: dựng bộ sinh và bộ giải, tái lập tỷ lệ Yes/No/Unknown; hiệu lực của độ đo bảng chân trị; kiểm tra rằng một bộ phân loại bề mặt trên truyện không đoán được nhãn quá 50% (sàn lớp Unknown lớn nhất là 34,8%). Pilot GPU: 200 bài, hai người viết, ba mức kể chuyện, đọc bởi Qwen3-8B: khoảng 1,5 đến 2 giờ. Chạy đầy đủ 1000 bài ở hai họ: khoảng 8 giờ ước lượng.

### 5.6 Rủi ro và tự phê bình
- Tính mới: CausalNarrative chỉ vừa công bố nên chưa có tiền lệ phương pháp; tiền lệ gần là Logic-LM, LINC, program-of-thought (đã ghi ở khảo sát trước) và các bài dịch sang biểu diễn hình thức; phần dịch là việc đọc hiểu thật ở ngữ cảnh truyện, khác với CounterBench và Corr2Cause nơi dịch chỉ là biểu thức chính quy (đã đo ở mục 2).
- Nguy cơ chỉ là prompt engineering: thấp nếu bậc 3 (không engine) kém rõ bậc 4; cần kết quả này để chứng minh phần engine.
- Dữ liệu tự sinh là phản biện chắc chắn. Giảm nhẹ: hai họ người viết, người duyệt mẫu, thay bằng dữ liệu tác giả khi có.
- Xa thực tế: truyện có cấu trúc Boolean gọn; ứng dụng thật (y khoa, kinh tế) mô hình không tự có dạng đó. Kết luận chỉ cho phép nói về khả năng đọc cấu trúc ẩn trong truyện, không về văn bản thật.

## 6. So sánh và khuyến nghị

| Tiêu chí | A (ASIR trên WIQA) | B (NSR trên truyện) |
|---|---|---|
| Dữ liệu | Có sẵn, người viết, nhãn cộng đồng | Phải tự sinh, truyện do mô hình viết |
| Độ mới | Vừa; tiền lệ Causal-Audit | Cao hơn; khoảng trống vừa được công bố |
| Rủi ro nhãn | Nhiễu nhãn, 118 đoạn kiểm | Nhãn chính xác, nhưng tính hợp lệ của truyện |
| Rủi ro "chỉ prompt hoặc RAG" | Trung bình (bậc 2 so với bậc 4) | Thấp nếu bậc 3 kém bậc 4 |
| Tri thức phụ ngoài | Bậc 6b, dự đoán âm | Không có; tri thức là mô hình trích từ ngữ cảnh |
| Chi phí GPU | khoảng 14 giờ | khoảng 8 đến 10 giờ |

Khuyến nghị: chạy A trước vì dữ liệu thật tải được, cổng CPU rẻ và đáp ứng liều theo độ dài đường là thước đo sạch; đồng thời dựng bộ sinh và bộ giải của B trên CPU. Quy tắc rẽ nhánh: nếu cổng 4.5(2) hỏng hoặc pilot A cho H-A1 dưới +4 thì chuyển hẳn sang B. Cả hai đều thuộc họ "đọc rồi tính"; nếu cần một hướng khác họ thì phải đổi bài toán chứ không đổi dữ liệu, ví dụ nhân quả có số (bảng), mà `HUONG_DOT_PHA.md` đã ghi là thất bại ở dữ liệu thật.

## 7. Điều chưa kiểm hoặc chưa làm
1. Trang arXiv của WIQA (1909.04739), e-CARE (2205.05849), CRASS (2112.11941), CausalQuest (2405.20318), CLEAR (2406.16605), CDF-RAG (2504.12560), CC-RAG (2506.08364), 2601.15479, 2605.04313, 2505.13770, 2610.24390 chưa mở; số của Causal-Audit lấy từ khảo sát trước.
2. Giấy phép dữ liệu WIQA, e-CARE, CausalFlip, CLEAR chưa rõ; chỉ CauseNet (CC BY 4.0) và CounterBench (MIT) đã thấy.
3. Chưa có số baseline 8B của WIQA ở thiết lập greedy một lần; trần người cho WIQA chưa kiểm.
4. Bản gốc WIQA của AI2 (đồ thị vàng) chưa kiểm.
5. Mọi ước lượng giờ GPU là ước lượng thô, phải ghi sổ ở `docs/gpu_budget.md` trước khi chạy.
