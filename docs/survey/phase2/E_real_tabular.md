# Survey giai đoạn 2, chủ đề E: LLM cho suy luận nhân quả trên dữ liệu bảng thật hoặc có đồ thị phải suy ra

Ngày viết: 09/12/2026. Người viết: agent khảo sát E. Phạm vi: LLM làm prior cho khám phá nhân quả, LLM chọn thiết kế định danh và bộ ước lượng (agent phân tích nhân quả), kiểm tra giả định bằng công cụ, LLM làm expert prior đo bằng ngân sách dữ liệu; benchmark thật có mô hình không quá 14B; cơ chế có ablation; thiết kế dưới 15 giờ GPU trên 2 T4 cho Qwen3-8B và Qwen3-14B; rủi ro trần công cụ và rò rỉ.

Quy ước kiểm chứng. Mục 7 ghi trạng thái từng nguồn theo ba mức: "đọc" nghĩa là đã tải bản toàn văn hoặc HTML về và đọc phần nêu số liệu; "đọc một phần" nghĩa là chỉ lấy được trang tóm tắt, một phần văn bản hoặc bảng do công cụ trích xuất; "chưa kiểm" nghĩa là chỉ thấy qua đoạn trích của máy tìm kiếm. Mọi con số về CausalReasoningBenchmark (CRB) ở mục 3 do chính phiên này tải dữ liệu, bộ chấm gốc và đặc tả vàng rồi đo trên CPU (`tools/case_study/floor_crb.py`).

## 0. Kết luận ngắn

Bằng chứng cấp A* về LLM trên dữ liệu bảng thật là mỏng, và đó là một phát hiện của khảo sát này. Những bài thật sự ở hội nghị chính của danh sách đã xác nhận được gồm AutoElicit (ICML 2025, prior chuyên gia cho mô hình dự báo tuyến tính, không phải ước lượng nhân quả), CausalPFN (NeurIPS 2025, không dùng LLM, chỉ có đoạn trích tìm kiếm), DataMind (ICLR 2026, agent phân tích dữ liệu, chỉ có đoạn trích) và CauSciBench (ICML 2026, theo khảo sát D). Phần còn lại của mảng "LLM cộng khám phá nhân quả" và "agent nhân quả" là bản thảo arXiv, workshop hoặc tạp chí IEEE. QRData là Findings của ACL 2024, không phải hội nghị chính.

Không có benchmark thật nào báo điểm nền cho mô hình từ 8B đến 14B với đầy đủ giao thức mạnh. Điểm gần nhất là QRData (các mô hình 7B đạt 3.2 đến 37.0% tổng, nhân quả tối đa 32.3%), DataMind-14B (62.04% pass@1 trên QRData, chỉ thấy trong đoạn trích) và Qwen3-8B, Qwen3-14B làm baseline LLM-only cho khám phá cấu trúc trên đồ thị ít rò rỉ (mục 2.1). Trên CRB và CauSciBench phần thật chưa có số cho mô hình dưới 32B.

Đo trên CPU cho thấy chỉ số định danh của CRB không rỗng nhưng có sàn thấp theo hướng ngược với dự đoán: cho đúng mọi trường trừ `controls = []` thì bộ chấm gốc cho 94 trên 174 mục đạt `identification_spec_correct`, vì chỉ 80 mục có tập kiểm soát tối thiểu. Với RDD, 34 trên 44 cutoff bằng 0 và một heuristic hai dòng chọn đúng biến chạy 30 trên 44 mục, nên công cụ dữ liệu hầu như không đóng góp cho RDD; cái khó của RDD nằm ở ngữ nghĩa (biến xử lý, biến kết quả). Công cụ có giá trị rõ ở DiD (quét cấu trúc bảng tìm lại đúng cặp đơn vị và thời gian trong top 5 ở 56 trên 63 mục), ở lựa chọn biến kiểm soát (520 biến xấu trong 51 mục, chỉ 17 trùng tên biến xử lý) và ở biến công cụ.

Xếp hạng ba đề xuất: (1) kiểm chứng đặc tả định danh bằng công cụ dữ liệu trên CRB, tập trung DiD, IV và CE (129 mục); (2) prior LLM cho khám phá cấu trúc kết hợp PC hoặc GES trên đồ thị ít rò rỉ, đo theo ngân sách mẫu và chuyển thành sai số ATE; (3) prior LLM về hiệu ứng theo ngân sách dữ liệu trên CRB, đặt cuối vì baseline "luôn dương" đã đúng dấu 78% số hiệu ứng có ý nghĩa.

## 1. Bức tranh tài liệu

### 1.1 LLM làm prior cho khám phá nhân quả

Hướng này có ba cách tích hợp. Cách thứ nhất là cộng một số hạng phạt vào điểm số: Li et al. (arXiv 2411.17989) thêm S(G) = S_score(G) + λ P(G) với P là khoảng cách l1 hoặc l2 giữa ma trận kề ứng viên và ma trận kề do nhiều LLM đề xuất, trọng số mỗi LLM tỉ lệ với điểm số của đồ thị nó đề xuất trên dữ liệu, áp cho GES và NOTEARS; phần phương pháp đã đọc, phần kết quả chưa đọc. Cách thứ hai dùng xác suất token làm prior mềm: Darvariu, Hailes, Musolesi (arXiv 2405.13551) hỏi ba lựa chọn cho mỗi cặp biến, lấy xác suất chuẩn hóa làm prior cho tìm kiếm cây Monte Carlo CD-UCT, thử LLaMA2-7B, LLaMA3-8B, Mistral-7B ở 6 bit trên Asia, Child, Insurance (n = 1000). Trên Asia, SHD từ top-m cạnh là 12.62 cho prior đều, 7.02 cho thông tin tương hỗ, 8.37 cho riêng LLaMA3 và 6.24 cho tích Hadamard của hai thứ; lợi ích lớn nhất ở ngân sách mô phỏng thấp, mức tin cậy trung gian tốt nhất, mô hình 70B chỉ hơn 7B vài điểm trong khám phá đầy đủ. Cách thứ ba dùng LLM để kiểm chứng và giải xung đột: Batool et al. (arXiv 2611.37328) lập lược đồ truy vấn, đo bất định bằng semantic entropy và giải xung đột giữa đồ thị LLM và đồ thị GES; trên năm đồ thị cấu trúc LLM-CR đạt F1 0.805, 0.683, 0.978, 0.871, 0.881 (CP, Gait, Coma, Agro, Alzheimer), tốt nhất ở bốn trong năm, và ablation F1 trên Alzheimer/CP là 0.881/0.805 đầy đủ, 0.651/0.690 bỏ metadata, 0.567/0.714 bỏ lược đồ, 0.741/0.783 bỏ hiệu chỉnh entropy, 0.335/0.502 chỉ dữ liệu. Backbone LLM-CR là GPT-4o; Qwen3-8B và Qwen3-14B chỉ là baseline LLM-only, trong đó Qwen3-8B có metadata đạt 0.733 trên Alzheimer và 0.567 trên CP.

Mặt phê phán: Wu et al. (arXiv 2506.00844) lập luận rằng LLM không nên quyết định sự tồn tại hay hướng của cạnh, và thử điểm mềm với GPT-4 trên 14 đồ thị bnlearn nhỏ để cho thấy prior sai vẫn tồn tại; con số cụ thể ở phụ lục chưa đọc được. Srivastava et al. (arXiv 2510.16530, bài quan điểm) chỉ ra rò rỉ: trên các đồ thị bnlearn, LLM tái dựng gần hoàn hảo cấu trúc (Cancer F1 1.00, Asia 1.00 ở một phép thử), còn trên bốn đồ thị tạo từ công bố sau 2021 thì điểm tái dựng ở mức 0% ngữ cảnh đều bằng 0.00 và F1 của LLM-BFS chỉ 0.54 trên Alzheimer (so với 0.93 trên Asia); kết hợp prior LLM với PC cải thiện (Alzheimer 0.66 với Fisher-z, 0.73 với KCI), nhưng bảng và phần giới thiệu không khớp nhau ở một số số liệu và dữ liệu của các đồ thị này phần lớn do chính tác giả sinh bằng phương trình cấu trúc, nên không phải dữ liệu thật hoàn toàn. Batool et al. cũng đo rò rỉ: Sachs bị Qwen3-14B nhớ tên 8 trên 11 biến, nên được tách riêng. Hệ quả: mọi đánh giá khám phá phải dùng đồ thị ít rò rỉ hoặc ẩn tên biến, và mọi số trên bnlearn chỉ có giá trị tham khảo.

### 1.2 LLM chọn định danh và ước lượng (agent nhân quả)

Causal-Copilot (Wang et al., arXiv 2504.13263) tự động hóa chuỗi khám phá, suy luận, chọn thuật toán và siêu tham số cho dữ liệu bảng và chuỗi thời gian với hơn 20 phương pháp; đánh giá chủ yếu trên dữ liệu mô phỏng (bảng 2: ví dụ kịch bản "Dense" F1 0.78 so với 0.45 của GPT-4o chọn thuật toán và 0.41 của PC; kịch bản lâm sàng mô phỏng 0.69 so với 0.04 của GPT-4o), backbone là GPT-4o hoặc DeepSeek-R1, không có mô hình dưới 14B. Điều rút ra cho luận văn là lợi ích đến từ chẩn đoán thống kê trước khi chọn thuật toán, tức một thành phần công cụ chứ không phải suy luận của LLM. Causal Agent (Han et al., arXiv 2408.06849) gắn công cụ, bộ nhớ và mô-đun suy luận cho LLM trên CausalTQA (khoảng 1.4 nghìn câu tổng hợp, bốn mức) và báo cao hơn SOTA 6% trên một tập con của QRData bằng GPT-4 hoặc GLM-4-plus; venue chưa kiểm. CATE-B (Berrevoets et al., arXiv 2508.10581) dùng LLM định hướng cạnh, chọn tập hiệu chỉnh theo tiêu chí "Minimal Uncertainty Adjustment Set" và chọn hồi quy; chỉ đọc trang tóm tắt, chưa có số. Causal Discovery Bench (arXiv 2611.09934) cho 13 mô hình thiết kế thí nghiệm: 94.4% lỗi quy cho thiết kế thí nghiệm ở bối cảnh tuyến tính, và khi có sẵn dữ liệu quan sát, agent không dựng được bộ ước lượng trong 80% trường hợp tuyến tính; công cụ thống kê cơ bản giúp nhiều họ mô hình, công cụ nâng cao ít thêm nếu mô hình thiếu nền tảng. Số liệu này ủng hộ ý tưởng đưa chẩn đoán và dựng ước lượng vào công cụ thay vì để LLM tự viết.

Trên dữ liệu thật, CRB (arXiv 2602.20571) và CauSciBench đã được khảo sát D: GPT-5.3 có code interpreter đạt đúng chiến lược 81.0% nhưng đúng toàn bộ đặc tả chỉ 37.9% (RDD 11.4%, DiD 59.7%); Qwen3-Next-80B chỉ đạt 10.8 đến 18.0% độ chính xác hiệu ứng trên phần thật của CauSciBench. CausalDS (Leban và Sun, arXiv 2607.08093, đọc một phần trang tóm tắt) sinh 953 cảnh từ mô hình cấu trúc có câu chuyện thực tế và tầng quan sát nhiễu; mô hình mở nhỏ nhất được báo là Gemma 4 26B (CausalDSScore 0.644, pass rate 55.9%) và Qwen 3.6 35B (0.447, 63.2%), độ phủ khoảng tin cậy 95% của ATE chỉ 20 đến 71.4%. Đây là dữ liệu tổng hợp có thể tính trần chính xác nhưng không phải dữ liệu thật.

### 1.3 Post-training mô hình nhỏ và expert prior

Chen et al. (arXiv 2602.06337, không rõ venue) huấn luyện DeepSeek-R1-Distill-Qwen-14B bằng SFT rồi GRPO trên bảy đại lượng nhân quả dạng bài toán chữ có sẵn xác suất, đạt trung bình 93.5% trên Lite CaLM so với 27.2% của mô hình gốc và 55.4% của o3; trên CLadder tăng từ 0.577 lên 0.719. Đây là kết quả tương tự dòng CLadder của luận văn chứ không phải dữ liệu bảng. AutoElicit (Capstick, Krishnan, Barnaghi, ICML 2025) trích prior trung bình và độ lệch chuẩn cho hệ số hồi quy tuyến tính từ LLM (GPT-3.5, GPT-4-turbo, DeepSeek-R1-32B 4 bit); trên bộ dữ liệu riêng không thể nằm trong dữ liệu huấn luyện (UTI trong chăm sóc sa sút trí tuệ, 78 người, 371 nhãn) prior đạt độ chính xác đỉnh sau khoảng 15 nhãn; trên dữ liệu tổng hợp MSE thấp hơn prior đều một bậc sau 5 mẫu. Bài không ước lượng hiệu ứng nhân quả và chính tác giả lưu ý khó đánh giá khi dữ liệu công khai có thể đã bị nhớ.

Về độ tin cậy của LLM với nhãn nhiễu: Huntington-Klein và Murray (arXiv 2412.10635) cho GPT-4o, o1-preview, Claude 3.5 phân loại 172 biến nhiễu và 60 biến không nhiễu của Coronary Drug Project; kappa giữa hai cách hỏi chỉ 0.16 đến 0.24, lặp lại 10 lần chỉ giữ 63 đến 65% biến giống nhau, nên LLM không đủ tin cậy để tự chọn biến kiểm soát. Bordt et al. (COLM 2024, đoạn trích) cho thấy GPT-4 tái tạo nguyên bộ Iris và Wine, và hiệu năng few-shot trên bảng chủ yếu đến từ tri thức thế giới, một cảnh báo trực tiếp cho mọi thiết kế dùng prior LLM trên dữ liệu công khai. Kiểm tra giả định bằng công cụ (overlap, parallel trends) chưa có benchmark nào chấm xem agent có hành động đúng theo chẩn đoán hay không; chỉ có thư viện `causal_agent` có mô-đun kiểm định xu hướng song song và placebo (đoạn trích). Đây là chỗ trống có thể xây trên cặp bộ chấm tách bạch của CRB và các chẩn đoán CPU.

## 2. Điểm nền cho mô hình dưới hoặc bằng 14B

### 2.1 Bảng số liệu đã thấy

| Benchmark | Dữ liệu | Mô hình nhỏ đã chạy | Điểm | Trạng thái |
|---|---|---|---|---|
| QRData (ACL Findings 2024), 411 câu, 269 nhân quả | thật, bảng | Deepseek-coder-instruct 6.7B PoT | 37.0 tổng, 32.3 nhân quả | đọc bảng 2 |
| QRData | thật, bảng | các mô hình 7B khác, CoT/PoT/ReAct | 3.2 đến 27.3 tổng | đọc bảng 2 |
| QRData, DataMind (ICLR 2026) | thật, bảng | DataMind-14B, DataMind-7B | 62.04 pass@1; 57.66 pass@1 | chưa kiểm (đoạn trích) |
| CRB | thật, 174 câu | không có | GPT-5.3: đúng toàn đặc tả 37.9% | theo D, đã đọc HTML |
| CauSciBench phần thật | thật, 175 câu | không có dưới 80B | Qwen3-Next-80B 10.8 đến 18.0 | theo D, đã đọc PDF |
| CausalDS | tổng hợp có câu chuyện | không có dưới 26B | Gemma 4 26B pass 55.9% | đọc một phần |
| Khám phá, đồ thị ít rò rỉ (2611.37328) | cấu trúc có chân lý | Qwen3-8B, Qwen3-14B LLM-only | 8B có metadata: 0.733 Alzheimer, 0.567 CP | đọc một phần |
| Sachs (cùng bài) | thật, có rò rỉ | Qwen3-8B, Qwen3-14B | 0.19; 0.33 | chưa kiểm (đoạn trích) |
| Khám phá bnlearn (2405.13551) | tổng hợp, rò rỉ | LLaMA2-7B, LLaMA3-8B, Mistral-7B | SHD Asia 8.37 (riêng LLaMA3) | đọc một phần |

Hệ quả cho câu hỏi (1): không có điểm nền nào cho Qwen3-8B hoặc 14B trên dữ liệu bảng thật; mọi con số mạnh hơn 37% trên QRData của mô hình nhỏ đến từ huấn luyện riêng. Khoảng trống này nghĩa là baseline mạnh phải tự dựng (PoT, PoT có truy hồi, tự nhất quán cùng token) và phải đo trước.

## 3. Kiểm tra CPU trên CRB trong phiên này

Dữ liệu: `causal_queries.json` (174 mục), 174 file `identification.json` vàng, bộ chấm `evaluation_scripts/evaluate_result.py` gốc, CSV của các mục RDD, DiD; script ở `tools/case_study/floor_crb.py`. Tất cả đo bằng hàm `evaluate_identification` của bộ chấm gốc.

Sàn của chỉ số định danh. Chỉ 80 trên 174 mục có `minimal_controlling_set`, 51 mục có `bad_controls` với tổng 520 biến xấu, và 62 mục không ràng buộc nào về biến kiểm soát. Khi mọi trường khác đúng vàng và `controls = []`, số mục đạt `identification_spec_correct` là 94 trên 174: DiD 41 trên 67, IV 9 trên 22, RDD 43 trên 44, CE 0 trên 40, RCT 1 trên 1. Nghĩa là với RDD, biến kiểm soát gần như không quyết định kết quả, và điểm tối đa của một chính sách "không kiểm soát" là 54%. Điều này giống bẫy "luôn trả 0" của chỉ số ước lượng, vì vậy báo cáo phải tách theo chiến lược và nêu rõ sàn. Bộ chấm tự chấm vàng 171 trên 174 trong adapter này (do trường `controls` gốc của ba mục không chứa đủ tập tối thiểu); đây là lỗi adapter chứ không phải bộ chấm, cần sửa khi dùng thật.

RDD. Cutoff bằng 0 ở 34 trên 44 mục (0.5 ở 8 mục, 1 mục thiếu), và heuristic "cột số có cả giá trị âm lẫn dương, tên khớp margin, run, forc, score, days…" chọn đúng biến chạy ở 30 trên 44 mục. Vậy công cụ quét gián đoạn không thêm nhiều cho RDD; phần khó nằm ở biến xử lý (12 mục có danh sách `treatments` rỗng, một số có dạng "a/b" tương đương) và biến kết quả.

DiD. Quét mọi cặp (cột đơn vị, cột thời gian) và xếp theo tỉ lệ dòng trùng, chỉ dùng cấu trúc bảng: cặp vàng nằm trong top 1 ở 41 trên 63 mục và top 5 ở 56 trên 63 (89%), cặp vàng định danh gần duy nhất dòng (trùng dưới 5%) ở 61 trên 63. Đây là loại kiểm chứng mà LLM có thể hỏi công cụ thay vì đoán.

Dấu hiệu. Trong 124 hiệu ứng có ý nghĩa (|effect| > 1.96 SE), 97 dương (78%). Prior "luôn dương" đã cho độ chính xác dấu 78% trên tập này.

Biến xấu. Chỉ 17 trên 520 biến xấu có tên chứa tên biến xử lý (9 trên 51 mục), nên không phát hiện được bằng so khớp từ vựng; chưa đo AUC của kiểm định cân bằng hay phụ thuộc vào xử lý, đây là cổng CPU của đề xuất 1.

## 4. Ba đề xuất xếp hạng

### 4.1 Hạng 1: kiểm chứng đặc tả định danh bằng công cụ dữ liệu trên CRB (DiD, IV, CE)

Giả thuyết. Một vòng đề xuất rồi kiểm chứng, trong đó LLM đưa K đặc tả ứng viên và công cụ CPU chấm điểm nhất quán với dữ liệu (cấu trúc bảng đơn vị và thời gian cho DiD; F bậc nhất và tương quan với phần dư cho IV; kiểm định cân bằng hoặc phụ thuộc vào biến xử lý để loại biến kiểm soát sau xử lý), tăng `identification_spec_correct` so với tự nhất quán cùng token. Đây không phải prompt: có thành phần kiểm chứng được và ablation riêng. Phạm vi bỏ RDD khỏi chỉ số chính vì mục 3 cho thấy công cụ dữ liệu không thêm giá trị; RDD vẫn báo cáo ở chỉ số phụ. Số mục dùng: DiD 67, IV 22, CE 40 (129).

Arms. B1 suy nghĩ rồi JSON; B2 PoT (viết script pandas hoặc statsmodels, tối đa 2 lần sửa); B3 JSON có K = 4 demo truy hồi theo bài báo khác; B4 tự nhất quán K bản, bầu theo đặc tả chuẩn hóa, cùng số token với arm chính; M1 như B3 cộng kiểm chứng công cụ và chọn lại theo điểm nhất quán (cùng token); M0 placebo: công cụ trả kết quả xáo trộn (hoán vị giữa các mục cùng chiến lược) để tách tác dụng của thông tin dữ liệu khỏi tác dụng của vòng lặp. Mô hình Qwen3-8B fp16 trên hai T4, Qwen3-14B 4 bit lặp lại nếu đạt ở 8B.

Chỉ số và ngưỡng. Chính: `identification_spec_correct` của bộ chấm gốc, cụm bootstrap theo bài báo. Giả thuyết đăng ký: M1 trừ max(B2, B3, B4) từ +8 điểm trở lên với cận dưới 95% lớn hơn 0; M1 trừ M0 từ +5 điểm trở lên. Với 129 mục, nửa độ rộng của hiệu số ghép cặp khoảng 6 đến 8 điểm, nên ngưỡng +8 là mức tối thiểu phát hiện được; nếu kết quả thật gần ngưỡng thì ghi nhận không kết luận. Phụ: `strategy_correct`, `controls_correct`, tách `research_papers` và `textbook`, câu hỏi `vague_question`.

Cổng CPU (chạy trước GPU, bằng công cụ chuẩn). G1: quét DiD đạt top 5 từ 85% trở lên (hiện 89% trên 63 mục, đạt). G2: kiểm định phụ thuộc vào xử lý trên các biến kiểm soát phải đạt AUC từ 0.70 trở lên khi phân biệt 520 biến xấu với các biến thuộc `minimal_controlling_set` và `controls` vàng; chưa đo. G3: một baseline không LLM (quy tắc cộng quét) với t và y vàng phải còn dưới 40% đúng toàn đặc tả, nếu cao hơn thì công cụ đã giải quyết mục đó mà không cần LLM và phải báo cáo như vậy. Nếu G2 dưới 0.60 thì bỏ thành phần kiểm soát và chỉ giữ DiD và IV.

GPU. Prompt 3 đến 5 nghìn token. B1, B2, B3 và M1 trên 129 mục cho cả hai phiên bản câu hỏi, cộng B4 và M0 cùng token, khoảng 6 đến 8 giờ GPU cho 8B, thêm khoảng 5 giờ cho 14B 4 bit nếu đạt; tổng dưới 15 giờ, pilot tối đa 1 giờ.

Rủi ro. Chỉ số định danh phụ thuộc phần lớn vào việc đọc đúng ngữ nghĩa t và y; công cụ chỉ hỗ trợ cấu trúc, nên mức tăng có thể nhỏ. Bộ chấm yêu cầu tập biến kiểm soát chứa tối thiểu và loại biến xấu, tức chính sách ít biến kiểm soát thắng ở DiD và RDD; phải báo cáo kèm sàn 54%. Tên cột nhiều mục viết tắt nên LLM phải dựa vào metadata.

### 4.2 Hạng 2: prior LLM cộng PC hoặc GES trên đồ thị ít rò rỉ, đo theo ngân sách mẫu và theo ATE

Giả thuyết. Prior mềm từ xác suất token ba lựa chọn của Qwen3-8B hoặc 14B, nhân với điểm dữ liệu, làm tăng F1 cạnh có hướng so với PC hoặc GES chỉ dữ liệu ở n nhỏ, và lợi thế co lại khi n tăng. Cơ chế có ablation: trọng số tin cậy τ chọn trên đồ thị phát triển; prior ẩn tên biến (đổi tên thành X1, X2… cộng mô tả không có từ khóa định danh) để loại tác động nhớ; prior xáo trộn tên giữa các biến làm placebo; LLM-only; dữ liệu chỉ. Hạ tầng: PC, GES, NOTEARS của thư viện chuẩn (causal-learn hoặc gcastle), CI test chạy CPU.

Dữ liệu. Bốn đồ thị của Srivastava et al. (Alzheimer 11 nút 19 cạnh, COVID-19 Respiratory 11 nút 20 cạnh, Sweden Transport 11 nút 10 cạnh, COVID-19 Complications 63 nút 138 cạnh) và năm đồ thị cấu trúc của Batool et al. (CP, Alzheimer, Coma, Agro, Gait); hai bài này đều có phần dữ liệu sinh từ phương trình cấu trúc, nên đây là khám phá trên đồ thị ít rò rỉ chứ chưa phải dữ liệu thật. Cần xác nhận khả năng tải cả đồ thị lẫn dữ liệu trước (chưa kiểm). Sachs chỉ là phụ lục vì Qwen3-14B nhớ 8 trên 11 tên biến.

Chỉ số. F1 cạnh có hướng và SHD trên mỗi n thuộc {50, 100, 500, 2000}; sai số ATE khi dùng đồ thị khám phá để chọn tập hiệu chỉnh cửa sau rồi ước lượng, so với ATE thật của mô hình sinh; điều này nối khám phá với mục tiêu "tri thức nhân quả giúp trả lời". Ngưỡng đăng ký: lai trừ max(PC, GES, LLM-only) từ +0.05 F1 trở lên ở n = 100 với cận dưới 95% trên 0, và trừ placebo từ +0.03.

Cổng CPU. G1: F1 của PC và GES dữ liệu chỉ ở n = 100 và 2000; nếu dữ liệu chỉ đã đạt 0.85 ở n = 100 thì không còn chỗ cho prior. G2: trần prior nhiễu ("oracle" với 80% cạnh đúng hướng, 20% sai) phải nâng F1 ở n = 100 thêm 0.10 trở lên, nếu không thì cơ chế không đáng thử. G3: kiểm tra nhớ tên theo cách của Batool et al. (hỏi tên biến từ tên bộ dữ liệu và tiêu đề bài) cho Qwen3-8B và 14B trên từng đồ thị.

GPU. Chỉ truy vấn ba lựa chọn cho mỗi cặp: 11 nút cần 55 cặp mỗi hướng, 63 nút cần 1953 cặp; tổng dưới 4 giờ cho cả 8B và 14B.

Rủi ro. Đây là đề tài đã bão hòa với nhiều bài cùng ý; luận văn khó nêu tính mới nếu không có thành phần ATE; dữ liệu tổng hợp. Cổng dữ liệu thật yếu.

### 4.3 Hạng 3: prior LLM về hiệu ứng theo ngân sách dữ liệu trên CRB

Giả thuyết. Một prior hiệu ứng thu hẹp (shrinkage) do LLM đưa dấu và bậc độ lớn, kết hợp chuẩn–chuẩn với ước lượng từ n mẫu con của chính bộ dữ liệu, giảm RMSE tương đối so với ước lượng không prior khi n nhỏ (50 đến 500), đo bằng khoảng cách với hiệu ứng vàng của script tham chiếu. Baseline cùng chi phí không dùng LLM: prior quần thể về độ lớn chuẩn hóa (James–Stein, empirical Bayes xếp chéo theo bài báo) và prior dấu "luôn dương". Placebo: prior của mục khác cùng chiến lược. Ablation: chỉ dấu, dấu cộng bậc độ lớn.

Điểm yếu đã đo. Baseline dấu "luôn dương" đạt 78% (97 trên 124) trên các hiệu ứng có ý nghĩa, nên LLM phải đúng dấu trên 78% với khoảng tin cậy loại trừ 78% mới có giá trị thêm; với 124 mục, nửa độ rộng khoảng tin cậy nhị thức khoảng 7 điểm, nên chỉ phát hiện được độ chính xác từ khoảng 86% trở lên. AutoElicit là mô hình dự báo tuyến tính chứ không phải hiệu ứng nhân quả, nên chuyển sang CRB là một suy rộng chưa có tiền lệ. Rò rỉ nghiêm trọng vì nhiều mục lấy từ bài nổi tiếng (Card, LaLonde…) và giáo trình; phải ẩn tên biến và báo riêng theo nhóm.

Cổng CPU. G1: trần prior hoàn hảo dấu và bậc độ lớn phải giảm RMSE ở n = 100 từ 25% trở lên so với không prior, đo bằng mẫu con và ước lượng của engine hiện có; G2: baseline quần thể (không LLM) cho phép giảm bao nhiêu; chênh lệch G1 và G2 là phần tối đa còn lại cho LLM. Pilot GPU ≤ 1 giờ trên 40 mục CE và IV để đo độ chính xác dấu trước khi chạy đủ; dừng nếu dưới 85% trên các mục có ý nghĩa.

GPU. Chỉ lượt suy diễn ngắn cho 174 mục nhiều phiên bản, dưới 2 giờ. Vì chi phí thấp, đề xuất này phù hợp làm thí nghiệm phụ khi quota dư.

## 5. Rủi ro chung

Trần công cụ. Khảo sát D đo engine 40 dòng trên đặc tả vàng của CRB chỉ khớp 34 trên 174 trong sai lệch 5% và 90 trên 174 trong CI vàng, nên mọi đề xuất dùng chỉ số định danh làm chỉ số chính; chỉ số ước lượng chỉ báo cáo cho tập con có trần cao (CE, IV, theo D). Mục 3 cho thấy sàn của chỉ số định danh là 54% nếu chính sách bỏ qua biến kiểm soát, nên mọi so sánh phải kèm sàn theo chiến lược. Các bộ tổng hợp (CausalDS, phần tổng hợp của CauSciBench) có trần tính được nhưng hội đồng sẽ xem là bán thực tế.

Rò rỉ dữ liệu huấn luyện. Qwen3 ra đời trước CRB nhưng các bài nguồn của CRB (73 bài và ba giáo trình Mixtape, The Effect, What If) có thể đã nằm trong dữ liệu huấn luyện, nhất là phần giáo trình. Biện pháp bắt buộc: báo riêng `research_papers` và `textbook`; dùng `vague_question`; ẩn hoặc hoán vị tên cột trong một nhánh đối chứng; và một phép thử nhớ ở bước pilot (đưa tên bài hoặc tên bộ dữ liệu, hỏi biến xử lý, biến kết quả và cutoff; so với điểm khi hỏi trên bộ không có tên). Với khám phá cấu trúc, ưu tiên đồ thị sau 2021 và dùng phép thử nhớ tên của Batool et al.

Giới hạn thiết bị. Qwen3-14B trên T4 phải 4 bit; sổ công việc của luận văn đã dùng AWQ, nên mọi so sánh 14B ghi rõ lượng tử hóa. DataMind-14B có thể là baseline PoT cùng cỡ nếu trọng số công khai (chưa kiểm).

## 6. Quyết định gợi ý

Làm đề xuất 1 làm thí nghiệm dữ liệu thật chính, đã có sẵn khung `hgcd/cladder4.py` cho arms và bootstrap; chạy trước các cổng G1 đến G3 trên CPU (G2 chưa đo, cần một buổi CPU). Đề xuất 2 là phương án rẽ hướng nếu G2 của đề xuất 1 thất bại, và có giá trị riêng vì nối khám phá với ATE. Đề xuất 3 chỉ chạy nếu pilot dấu vượt 85%.

## 7. Trạng thái nguồn

Đọc (toàn văn hoặc phần kết quả, đã tải về hoặc HTML): Li et al. 2411.17989 (phương pháp, không đọc kết quả); Causal-Copilot 2504.13263 (bảng 2 và mô tả); QRData 2402.17644 (bảng 2, qua công cụ trích xuất); CRB dữ liệu, bộ chấm, đặc tả vàng (đo trực tiếp).

Đọc một phần (trang tóm tắt hoặc một phần văn bản qua công cụ trích xuất): Darvariu et al. 2405.13551; Srivastava et al. 2510.16530; Batool et al. 2611.37328 (100 nghìn ký tự đầu của 157 nghìn); Wu et al. 2506.00844 (phụ lục C, D, E chưa đọc); Huntington-Klein và Murray 2412.10635; AutoElicit 2411.17284 (100 nghìn ký tự đầu của 182 nghìn); Chen et al. 2602.06337; CausalDS 2607.08093; Causal Discovery Bench 2611.09934; CATE-B 2508.10581; Causal Agent 2408.06849 (tóm tắt và bảng); InferenceEvolve 2604.04274 (chỉ trang tóm tắt, không có số).

Chưa kiểm (chỉ thấy qua đoạn trích tìm kiếm): DataMind 2509.25084 (con số 62.04, 57.66 và venue ICLR 2026); CausalPFN 2506.07918 (NeurIPS 2025, chưa đọc số); Bordt et al. 2404.06209 (COLM 2024); Kıcıman et al. 2305.00050; LLM-Lasso 2502.10648; LLM-Select 2407.02694; ILS-CSL 2311.11689 (chưa rõ venue); Jiralerspong et al. 2402.01207 (ICLR 2024, workshop); Ban et al. 2306.16902 (IEEE TAI); DMCD 2602.20333; CauTion 2606.03602; InterveneBench 2603.15542; Chou et al. 2607.22443 (đang xét duyệt); Causalista-4B; Sequential Causal Discovery with Noisy LM Priors 2506.16234; điểm Qwen3-8B 0.19 và Qwen3-14B 0.33 trên Sachs; tính mới nhất định của các bài preprint 2026 được thấy trong kết quả tìm kiếm.

Venue đã xác nhận ở hội nghị chính trong danh sách: AutoElicit (ICML 2025, từ trang proceedings của PMLR), CauSciBench (ICML 2026, theo D). Chưa xác nhận bằng nguồn chính: CausalPFN, DataMind. Không phải hội nghị chính: QRData (ACL Findings), Bordt (COLM), Jiralerspong (workshop ICLR), Ban (IEEE TAI). Không gán venue cho 2602.06337.
