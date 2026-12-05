# Đánh giá độc lập các đề xuất giai đoạn 2 (EVAL_1)

Ngày viết: 05/12/2026. Người đánh giá: agent đánh giá độc lập, theo bước 2 của quy trình trong `CLAUDE.md`. Tài liệu đã đọc: `CLAUDE.md`, `docs/goals_phase2.md`, phần cuối `REVIEW.md` (verdict Round 59 và mục Correction ngày 05/12/2026 rút lại số liệu dịch của Round 54 đến 56), ba survey `A_causal_qa_tools.md`, `B_aux_knowledge.md`, `C_intervention_gains.md`. Mọi kiểm tra dưới đây chạy trên CPU, không dùng GPU, không đụng Kaggle, không sửa code của repo. Script kiểm tra nằm trong `/tmp/claude-0/s/820112132341/scratchpad/eval1/` (c1.py đến c4.py; bản sao các module `hgcd` nằm trong thư mục con `pk/hg/` vì `hgcd/cladder3.py` hiện không import được, xem mục 0).

## 0. Những điểm cần sửa trước mọi lần chạy

1. **`hgcd/cladder3.py` đang có lỗi cú pháp ở dòng 265** trong bản sửa chưa commit: `pool = pool[pool.question_property == args.demo_split]: stories outside ...` (phần chú thích bị dán vào cuối câu lệnh). Mọi kernel dùng module này sẽ hỏng ngay lúc import. Phải sửa và chạy lại `python -c "import hgcd.cladder3"` trước khi sinh notebook.
2. **`docs/goals_phase2.md` mục 4 vẫn ghi các con số đã bị rút lại** của Round 54 đến 56 (loại truy vấn 28.7 đến 30%, engine hơn plain +0.3 đến +2.0). Cần thêm một dòng trỏ tới mục Correction của `REVIEW.md`, nếu không người đọc sau sẽ tiếp tục suy luận từ số sai.
3. **Survey B dựa một phần vào số liệu đã rút lại.** Lập luận chính của đề xuất 1 trong survey B ("loại truy vấn và hướng là hai phân loại ngắn mà 8B làm ở mức ngẫu nhiên, nên cần LoRA dạy bước dịch") không còn đứng: kiểm tra trên CPU ở mục 2.1 cho thấy khi có câu hỏi thì loại truy vấn lấy được 100% bằng truy hồi skeleton và hướng xác định được 99.2% chỉ từ từ khóa trong câu hỏi. Động cơ của Stage 2 (QLoRA bộ dịch) vì vậy phải được thiết lập lại từ dữ liệu của Stage 1, không phải từ survey B.

## 1. Đối chiếu với bốn mục tiêu

| Đề xuất | Mục tiêu 1: mô hình trên 7B | Mục tiêu 2: causal LLM | Mục tiêu 3: cải thiện thực tế đo được | Mục tiêu 4: không chạy chỉ để xác nhận hiện tượng | Kết luận phù hợp |
|---|---|---|---|---|---|
| P1 CLadder anticommonsense, truy hồi demo, LLM dịch, engine nhân quả, vote | Đạt: Qwen3-8B fp16, Qwen3-14B NF4 | Đạt rõ nhất: câu hỏi nhân quả ba rung, engine định danh do-calculus | Đạt dạng 3(a): tri thức phụ là demo đã giải cộng engine ngoài; có trần đo được và có khoảng trống so với baseline | Đạt: mọi arm phục vụ một phép so sánh cải thiện; ceiling đã đo, không chạy lại | Phù hợp |
| P2 QRData tập con causal, API công cụ thống kê nhân quả | Đạt: Qwen2.5-14B hoặc Qwen3-14B NF4 | Đạt | Đúng dạng 3(b) nhưng thiết kế lệch với thành phần thật của tập dữ liệu (mục 3.1), công suất thấp | Đạt về hình thức | Phù hợp về mục tiêu, không phù hợp về thiết kế hiện tại |
| P3 GSM-Plus counterfactual-consistency vote | Đạt | Yếu: tác vụ là toán lời văn; phần nhân quả chỉ nằm ở phép can thiệp dùng làm verifier | Gần như chắc không đạt: trần oracle trừ majority 5.3 điểm ở 14B (R59), chính survey C ước +0.5 đến +1.5 trên GSM-Plus numeric | Vi phạm một phần: hướng chọn đáp án label-free trên GSM-Plus đã đóng ở R59 với kết quả âm có công suất | Không phù hợp |

## 2. P1: CLadder anticommonsense với câu hỏi

### 2.1 Kiểm tra trên CPU

Dữ liệu: `causal-nlp/CLadder`, `data/full_v1.5_default.csv` (bản cache HF trong máy), 10,112 item.

* **Kích thước và phân bố.** 3,129 item `question_property == anticommonsense`, 37 story, 10 graph. Theo loại: marginal 500, backadj 497, correlation 458, ate 441, ett 392, det-counterfactual 345, nie 262, nde 120, exp_away 57, collider_bias 57. Theo rung: rung 1 1,015, rung 2 995, rung 3 1,119. Nhãn: yes 1,588, no 1,541. Mỗi story có 48 đến 188 item (trung vị 80).
* **Story của anticommonsense xuất hiện ở các question_property khác.** Cả 37 story anticommonsense cũng có item ở commonsense, easy hoặc hard. Do đó tách tập phải theo `story_id` trên toàn bộ file, không chỉ trong tập anticommonsense. Đề xuất của survey A đã làm đúng điều này; phải giữ nguyên trong code.
* **Tách story hai nửa (seed 0 trên 47 story).** Nửa A chứa 18 story anticommonsense với 1,319 item; pool demo là 5,491 item của 24 story còn lại (mọi property). Nửa B chứa 1,810 item anticommonsense.
* **Trần của engine trên gold parse, toàn bộ 3,129 item anticommonsense, gồm cả backadj và det-counterfactual qua `engine3`.** Engine trả lời 2,672 item (85.4%), đúng 2,640, tức precision 98.8%. Không trả lời: exp_away 57 và collider_bias 57 (toàn bộ), ate trên IV 55 và frontdoor 29, ett trên confounding 60 và frontdoor 27, nde trên arrowhead 63, nie trên arrowhead 75 và frontdoor 32, correlation trên fork 2. Độ phủ theo rung: 94.2% (rung 1), 85.8% (rung 2), 77.0% (rung 3). Trần toàn hệ với bản dịch hoàn hảo phụ thuộc độ đúng của fallback trên 14.6% item không phủ: 91.7% nếu fallback 50%, 93.1% nếu 60%, 94.6% nếu 70%, 96.1% nếu 80%. **Hệ quả quan trọng: trần thực tế của P1 nằm khoảng 92 đến 95%, không phải 99.5%.** Nếu plain thinking của Qwen3-8B đạt từ 90% trở lên thì ngưỡng +5 không thể đạt về mặt số học.
* **Loại truy vấn.** Truy hồi k = 4 theo skeleton câu hỏi đã che tên biến (TF-IDF 1 đến 3-gram, pool khác story): láng giềng thứ nhất cùng loại truy vấn ở 100% của 1,319 item nửa A, và cả bốn láng giềng đều cùng loại. Xác nhận kết quả của survey A.
* **Hướng (yes_if).** Với các loại số, cặp (loại truy vấn, từ khóa hướng trong câu hỏi: increase hoặc decrease, larger hoặc smaller, more likely hoặc less likely, positively hoặc negatively) xác định yes_if của gold parse trong 2,212 trên 2,230 item (99.2%); các ngoại lệ là item có giá trị gold gần 0. Lưu ý quy ước đảo ở ett: "more likely ... if the person did not" ứng với yes_if = less. Như vậy cảnh báo "quy ước hướng có thể không suy ra được từ câu hỏi" của Round 56 là hệ quả của input thiếu câu hỏi, không phải giới hạn của dữ liệu.
* **Truy hồi không làm lộ đồ thị.** Láng giềng thứ nhất cùng graph_id chỉ ở 20.5% item, ít nhất một trong bốn cùng graph ở 31.7%, cả bốn cùng graph ở 13.6%. Mô hình vẫn phải đọc đồ thị từ phần bối cảnh. Đây là điểm tốt cho tính hợp lệ, nhưng arm ngoài phân phối theo graph (mục 2.4) vẫn cần.
* **Shortcut nhãn bề mặt.** Đoán nhãn theo đa số của (loại truy vấn), (loại, từ khóa hướng), (loại, graph, từ khóa) học trên nửa khác story chỉ đạt 51.1 đến 51.6%. Ở anticommonsense, nhãn không đoán được từ cấu trúc câu hỏi; mọi mức tăng phải đến từ việc tính trên các xác suất. Con số 86.8% của random forest trong 2610.38100 dùng cả đặc trưng số, không mâu thuẫn với kiểm tra này.

### 2.2 Đánh giá khoa học

**Kỳ vọng có đáng tin không.** Phần đáng tin: bước dịch nay có câu hỏi, loại truy vấn và hướng gần như được cho sẵn, và phép phân rã hợp lệ còn lại của Round 56 (bản dịch đồ thị và xác suất của chính Qwen3-8B, thay loại truy vấn và hướng vàng, engine đúng 97.8% trên 134 item được trả lời) cho thấy phần còn lại của bản dịch đủ tốt. Phần không chắc chắn lớn nhất là **baseline plain thinking chưa bao giờ được đo trên dữ liệu có câu hỏi**. Với các câu anticommonsense mà mọi xác suất cần thiết đều được cho sẵn, một mô hình thinking có thể tự tính đúng phần lớn rung 1 và rung 2. Nếu Qwen3-8B thinking đạt 85% thì khoảng trống tới trần 92 đến 95% chỉ còn 7 đến 10 điểm, và ngưỡng +5 trở thành sát. Vì vậy P1 bắt buộc phải có một pilot đo plain thinking trước khi chạy đầy đủ (cổng G0 ở mục 4).

**Baseline hội đồng sẽ đòi.** Đề xuất của phiên chính có bốn baseline đúng hướng. Tôi yêu cầu thêm và làm rõ:
1. B1 plain không thinking, CoT 1,500 token, có forced answer.
2. B2 plain thinking, ngân sách đủ lớn để không cắt cụt quá 5% item (đặt theo pilot, dự kiến 4,096 token), có forced answer.
3. B3 thinking với **tổng token sinh khớp với phương pháp**: self-consistency trên m chuỗi thinking với m chọn sao cho tổng token trung bình mỗi item của B3 không nhỏ hơn của phương pháp (gồm cả token fallback). Nếu phương pháp tốn ít hơn một chuỗi thinking, B3 là một chuỗi thinking bị cắt ở ngân sách token của phương pháp rồi forced answer. Đây là baseline "cùng chi phí" mà mục tiêu 3 đòi.
4. B4 cùng bốn demo truy hồi nhưng lời giải là chuỗi suy luận vàng dạng văn bản (trường `reasoning`, gồm estimand và phép tính), không có engine. B4 tách đóng góp của engine khỏi đóng góp của demo. Nếu ngân sách cho phép, chạy B4 ở cả chế độ thinking.
5. Nên có (không bắt buộc): B5 PoT với cùng demo, mô hình tự viết biểu thức estimand và Python tính, không engine; B5 tách tri thức định danh nhân quả của engine khỏi việc chỉ chuyển số học ra ngoài. B6 prompt CausalCoT của bài CLadder gốc như mốc văn liệu.
6. Mốc tham chiếu không cần GPU: gold JSON cộng engine (trần) và trần với fallback.

**Rủi ro rò rỉ và kiểm soát bắt buộc.**
1. Tách theo `story_id` trên toàn file (mục 2.1): pool demo không chứa bất kỳ story nào của tập báo cáo, ở mọi question_property.
2. Với item đánh giá, code chỉ được đọc cột `prompt`. Các cột `reasoning`, `formal_form`, `label`, `graph_id` của item đánh giá phải bị loại khỏi DataFrame trước khi dựng prompt và trước khi gọi engine; thêm một assert trong code. Trong gate cũ, biến điều kiện của exp_away và collider_bias lấy từ `formal_form`, còn `gold_backadj` lấy đồ thị từ `reasoning` của các item anh em; cả hai không được dùng cho item đánh giá.
3. `yes_if` của demo suy từ nhãn của chính demo (`demo_json`), hợp lệ vì demo thuộc story khác; không được tính `yes_if` từ bất cứ thứ gì của item đánh giá.
4. Bước lọc "engine-accepted" chỉ dùng tín hiệu không nhãn (JSON hợp lệ, đồ thị không chu trình, đủ xác suất, định danh được). Không được dùng độ khớp với gold làm bộ lọc.
5. Mọi tham số chọn theo dữ liệu (K, nhiệt độ, câu nhắc, ngân sách thinking, ngưỡng fallback) chỉ được chọn trên pilot, và pilot tách story khỏi tập báo cáo.
6. Tập báo cáo không được chứa 300 item của Round 54 đến 56 làm tập phát triển; nếu trùng thì chỉ là trùng ngẫu nhiên do lấy mẫu, chấp nhận được vì các round đó dùng input khác, nhưng phải ghi rõ.

**Công suất.** Với tỉ lệ cặp bất đồng giữa hai arm 25%, nửa độ rộng khoảng tin cậy 95% của hiệu ghép cặp là 4.0 điểm ở n = 600, 3.1 ở n = 1,000, 2.7 ở n = 1,319. Xác suất cận dưới trên 0 khi hiệu thật là +5: 0.69, 0.89, 0.95 tương ứng; khi hiệu thật là +3: 0.31, 0.48, 0.59. Kết luận: n = 600 như survey A đề xuất là thiếu; cần **ít nhất 1,000 item**, tốt nhất toàn bộ 1,319 item anticommonsense của nửa A. Item trong cùng story tương quan; chỉ có 18 story trong nửa A nên ngoài bootstrap theo item phải báo bootstrap theo cụm story làm kiểm tra bền.

### 2.3 Stage 2 (QLoRA bộ dịch so với SFT đầu cuối trên chuỗi vàng, đồ thị giữ lại)

Câu hỏi khoa học có giá trị và đúng mục tiêu 2, nhưng động cơ ban đầu dựa trên số đã rút lại. Chỉ chạy khi Stage 1 cho thấy một trong hai điều: (i) khoảng cách giữa engine trên gold JSON và engine trên JSON của mô hình, tính trên các item gold phủ, lớn hơn 5 điểm, tức bản dịch còn là nút thắt; hoặc (ii) arm đồ thị giữ lại (H-P1d dưới đây) mất quá nửa mức tăng. Nếu chạy, baseline bắt buộc là SFT đầu cuối cùng dữ liệu, cùng r, cùng số bước; split train phải loại mọi story của tập đánh giá ở cả v1 và v1.5; đồ thị giữ lại phải còn ít nhất một đồ thị có biến ẩn trong train. Tài liệu (2610.38100) cho thấy SFT nhãn đạt trên 94% trong phân phối, nên chỉ split đồ thị giữ lại mới mang thông tin.

### 2.4 Verdict P1: GO, có cổng pilot

## 3. P2: QRData tập con causal

### 3.1 Kiểm tra trên CPU

QRData tải được từ `github.com/xxxiaol/QRData` (giấy phép CC BY-NC 4.0, dùng cho nghiên cứu được). `benchmark/QRData.json` có 411 câu; `data.zip` 195 file CSV (khoảng 313 MB khi giải nén). Bộ chấm gốc `eval.py`: câu số đúng khi nằm trong ±3% đáp án, trắc nghiệm so tiền tố. Tập con causal (từ khóa `Causality`) đúng 269 câu, 205 trắc nghiệm và 64 câu số. **Thành phần thực tế của 269 câu:**

* 150 câu causal discovery toàn đồ thị, trắc nghiệm 3 đến 4 lựa chọn ("Which cause-and-effect relationship is more likely?"), dữ liệu Neuropathic (mô phỏng, 16,384 dòng, hơn 200 cột), Sachs flow cytometry (11 cột) và Arctic sea ice (12 cột). Đáp án C "No causal relationship exists" chiếm 75 trên 150, tức **luôn chọn C đạt 50%**. 18 câu của Flow có hai lựa chọn suy biến kiểu "p44/42 causes p44/42".
* 50 câu pairwise causal discovery (Neuropathic), hai lựa chọn; đáp án B chiếm 30 trên 50, **luôn chọn B đạt 60%**.
* 69 câu còn lại, trong đó 64 câu số: ATE, ATT, ATC trên IHDP (30 câu, 10 file), Jobs (10), các bảng của sách causal inference (IV, DiD, RDD, matching), và 5 câu trắc nghiệm.

Baseline hằng số theo nhóm đạt khoảng (75 + 30) / 269 = 39%, cao hơn mức ngẫu nhiên 27.2 mà bài QRData báo và gần GPT-4 CoT (42.8).

### 3.2 Đánh giá

* **Thiết kế lệch thành phần dữ liệu.** API bọc DoWhy, statsmodels với bước chọn phương pháp và cross-check bằng estimator thứ hai chỉ tác động lên khoảng 64 câu số (24% tập). 200 câu còn lại là causal discovery, nơi công cụ cần là kiểm định độc lập có điều kiện hoặc PC, FCI, LiNGAM (causal-learn), không phải ước lượng hiệu ứng. Đề xuất hiện tại không có các công cụ đó.
* **Cross-check theo estimator mâu thuẫn với cách chấm.** Đáp án số được chấm trong ±3% so với một giá trị gold cụ thể; hai estimator hợp lệ (hồi quy, IPW, matching) thường lệch nhau quá 3% trên IHDP và Jobs. Tín hiệu "hai estimator lệch nhau" vì vậy sẽ bật ở phần lớn câu, kể cả câu đúng, và không phân biệt được đúng sai. Chưa kiểm chứng gold của IHDP là hiệu ứng thật của mô phỏng hay giá trị của một estimator; nếu là hiệu ứng thật thì độ đúng phụ thuộc may rủi của estimator.
* **Công suất.** n = 269, tỉ lệ bất đồng 25%: nửa độ rộng khoảng tin cậy 6.0 điểm; xác suất cận dưới trên 0 khi hiệu thật +5 chỉ 0.37. Trên 64 câu số, nửa độ rộng khoảng 12 điểm. Không có cách tăng n vì QRData là tập cố định.
* **Baseline.** Plain CoT, PoT, ReAct, PoT majority cùng token là đúng; phải thêm baseline hằng số theo nhóm (39%) và báo theo ba nhóm.
* **Chi phí và hạ tầng.** Phải viết mới sandbox thực thi, loader, chấm điểm; đóng gói 313 MB dữ liệu thành Kaggle dataset; cài DoWhy và causal-learn trong kernel. Đây là hướng xa code hiện có nhất.

### 3.3 Verdict P2: NO-GO ở dạng hiện tại; hoãn

Chỉ xem xét lại sau khi P1 có verdict, và chỉ với thiết kế lại: (a) bộ công cụ có hai nhánh, discovery (kiểm định độc lập có điều kiện, PC hoặc FCI trên các cột được hỏi) và estimation (API ước lượng có bước chọn phương pháp); (b) bỏ cross-check bằng estimator thứ hai, thay bằng tín hiệu lỗi cứng (traceback, đáp án không parse được, vi phạm định dạng); (c) giả thuyết chính trên toàn 269 câu với ngưỡng ít nhất +8 điểm so với baseline mạnh nhất cùng token, vì công suất không cho phép phát hiện +5; (d) báo theo ba nhóm và so với baseline hằng số. Nếu được chạy, đây là kết quả dạng 3(b) bổ sung, không phải điều kiện để đạt mục tiêu.

## 4. P3: GSM-Plus counterfactual-consistency vote

Verdict: **NO-GO.** Tác vụ không phải câu hỏi nhân quả; R59 đã đóng hướng chọn đáp án label-free ở 14B với kết quả âm có công suất (+0.48 [−0.44, +1.47]); khoảng oracle trừ majority chỉ 5.3 điểm ở N = 16; survey C tự ước +0.5 đến +1.5 trên GSM-Plus numeric và xác suất đạt +3 trên tập khó 20 đến 25%; chi phí khoảng 18 giờ kernel. Theo mục tiêu 4, không chạy. Ý tưởng can thiệp lên câu hỏi làm verifier có thể nhắc trong phần hướng phát triển của luận văn.

## 5. Đăng ký trước cho P1 (đề xuất nội dung cho mục Round mới trong REVIEW.md)

### 5.1 Dữ liệu và tách tập
* Nguồn: `full_v1.5_default.csv`, chỉ item anticommonsense, prompt có câu hỏi (assert mọi prompt chứa "?").
* Tách story: hoán vị seed 0 trên toàn bộ 47 `story_id` của file, nửa đầu là nửa A. **Tập báo cáo R**: toàn bộ 1,319 item anticommonsense của nửa A (tối thiểu 1,000 item lấy mẫu phân tầng theo loại truy vấn nếu ngân sách không đủ; quyết định trước khi chạy, không sau). **Pool demo P**: mọi item, mọi property, của các story không thuộc nửa A.
* **Pilot**: 150 item anticommonsense của nửa B, demo lấy từ các story nửa B khác story của item pilot. Pilot chỉ dùng để sửa định dạng, chọn ngân sách token và K; không báo như kết quả.

### 5.2 Arm, mô hình Qwen3-8B fp16 trên hai T4
B1, B2, B3, B4 như mục 2.2 (B5, B6 tùy ngân sách); M1 `ret1`: truy hồi k = 4 theo skeleton đã che tên biến, dịch greedy không thinking, engine (`causalengine` cộng `causalengine2`), fallback là đáp án B1 của cùng item với token của B1 được cộng vào chi phí của M1; M2 `retK`: K = 8 bản dịch ở T = 0.7, majority trên các bản engine nhận, fallback như M1; M2-OOD: như M2 nhưng pool loại mọi item có cùng `graph_id` với item đánh giá; trần: gold JSON cộng engine, không mô hình. Ghi số token sinh mỗi item cho mọi arm.

### 5.3 Cổng G0 (pilot, trước khi chạy tập báo cáo)
* JSON hợp lệ ở ít nhất 95% bản dịch greedy; engine trả lời ít nhất 70% item; khi trả lời, đúng ít nhất 90%.
* Plain thinking B2 trên pilot: nếu từ 90% trở lên thì H-P1a không còn khả thi về số học (trần khoảng 92 đến 95%). Khi đó dừng chạy đầy đủ P1 ở dạng này, ghi verdict pilot, và chỉ chạy tiếp nếu đăng ký mới một giả thuyết trên rung 3 với n đủ lớn (rung 3 của toàn bộ 3,129 item là 1,119 item, đủ khi dùng cả hai nửa theo kiểu cross-fitting: chạy nửa B với pool là nửa A).
* Nếu một trong ba điều kiện đầu không đạt, sửa câu nhắc trên pilot một lần; không đạt lần hai thì dừng và ghi verdict.

### 5.4 Giả thuyết
* **H-P1a (chính).** Trên R, acc(M2) trừ acc của baseline mạnh nhất trong {B2, B3, B4} (baseline có accuracy cao nhất trên R, chọn sau khi chạy, nghiêng về phía baseline nên bảo thủ) ít nhất +5.0 điểm, cận dưới khoảng paired bootstrap 95% theo item (10,000 lần lặp) trên 0; đồng thời tổng token sinh trung bình mỗi item của M2 không vượt B3.
* **H-P1b (nguồn của mức tăng).** acc(M2) trừ acc(B4) ít nhất +3.0, cận dưới trên 0. Nếu H-P1a đạt mà H-P1b không, mức tăng không được quy cho engine nhân quả.
* **H-P1c (chọn bản dịch).** acc(M2) trừ acc(M1) ít nhất +2.0, cận dưới trên 0. Phụ.
* **H-P1d (đồ thị chưa thấy trong demo).** acc(M2-OOD) trừ baseline mạnh nhất ít nhất +3.0, cận dưới trên 0.
* **H-P1e (lặp ở mô hình thứ hai).** Chỉ chạy khi H-P1a đạt. Qwen3-14B NF4, cùng R, arm B2, B3, B4, M2: acc(M2) trừ baseline mạnh nhất ít nhất +3.0, cận dưới trên 0.
* **Mô tả (không kiểm định).** Theo loại truy vấn và theo rung; tỉ lệ JSON hợp lệ, loại truy vấn đúng, hướng đúng, cạnh đúng, xác suất đúng, độ phủ engine, tỉ lệ fallback; bootstrap theo cụm story cho H-P1a.

### 5.5 Quy tắc đọc, viết trước
H-P1a đạt nghĩa là ở 8B, truy hồi demo đã giải cộng engine nhân quả tổng quát cải thiện độ đúng trên câu hỏi nhân quả mà thường thức không trả lời được, so với baseline mạnh nhất cùng chi phí. H-P1a không đạt trong khi trần cao và bản dịch tốt thì nguyên nhân là baseline thinking đã gần trần; báo như vậy, không chạy 14B. Một thất bại ở n từ 1,000 trở lên là "không có mức tăng phát hiện được ở ngưỡng +5", với khoảng tin cậy làm cận.

### 5.6 Ngân sách ước lượng
Theo log R55 (165 phút cho 300 item, plain 1,500 token cộng phân loại cộng dịch) và ước lượng của survey A, Qwen3-8B trên khoảng 1,300 item: B1 khoảng 5 giờ, B2 khoảng 8 đến 9 giờ, B3 phụ thuộc pilot, B4 khoảng 4 giờ, M2 khoảng 6 giờ, M1 và M2-OOD khoảng 4 giờ; tổng khoảng 30 giờ kernel cho 8B, chia bốn đến năm kernel trên hai tài khoản ưu tiên. Pilot khoảng 2 giờ. Nếu thư viện vLLM chạy được trên T4 của Kaggle thì thời gian giảm nhiều; nên thử trong pilot. Qwen3-14B khoảng 1.5 lần. Nếu phải cắt, giữ thứ tự ưu tiên B2, M2, B4, B3, B1, M2-OOD, M1.

## 6. Thứ tự chạy

1. CPU, không GPU: sửa lỗi cú pháp của `hgcd/cladder3.py`; thêm loader lọc anticommonsense từ file full với assert có câu hỏi, tách story, assert không đọc cột vàng của item đánh giá; chạy lại gate của engine trên đúng tập R (kỳ vọng như mục 2.1: độ phủ khoảng 85%, precision khoảng 98.8%); ghi mục pre-registration vào `REVIEW.md`; cập nhật mục 4 của `goals_phase2.md`.
2. Pilot G0 với Qwen3-8B (B2, M1, M2 trên 150 item).
3. Nếu G0 qua: chạy đầy đủ P1 Stage 1 với Qwen3-8B.
4. Nếu H-P1a đạt: H-P1e với Qwen3-14B NF4. Nếu không: viết verdict, không chạy 14B.
5. Stage 2 chỉ theo điều kiện ở mục 2.3.
6. P2 thiết kế lại chỉ sau bước 4, và chỉ khi còn quota.
7. P3 không chạy.

## 7. Tiêu chí "mục tiêu giai đoạn 2 đã đạt"

Luận văn được phép tuyên bố một cải thiện thực tế cho causal LLM khi và chỉ khi đồng thời:
1. H-P1a đạt trên Qwen3-8B với tập báo cáo ít nhất 1,000 item tách story, đúng như đăng ký trước, không đổi ngưỡng hay tập sau khi xem kết quả;
2. cận dưới của bootstrap theo cụm story cho hiệu ở H-P1a cũng trên 0;
3. H-P1e đạt trên Qwen3-14B NF4, tức mức tăng lặp lại ở mô hình thứ hai lớn hơn 7B;
4. các kiểm soát rò rỉ ở mục 2.2 được xác nhận bằng assert trong code đã commit và được ghi trong verdict.

H-P1b quyết định cách diễn đạt nguồn gốc: đạt thì luận văn được nói engine nhân quả ngoài là nguồn của mức tăng; không đạt thì chỉ được nói hệ truy hồi cộng dịch cộng engine tốt hơn các baseline, và đóng góp riêng của engine chưa được chứng minh. H-P1d quyết định phạm vi: đạt thì mức tăng giữ trên đồ thị không có trong demo; không đạt thì tuyên bố giới hạn ở đồ thị đã xuất hiện trong pool demo. Nếu chỉ điều 1 đạt mà điều 3 không, mục tiêu được xem là đạt một phần, giới hạn ở một mô hình. Một mức tăng chỉ so với B1 (không thinking) không đủ để tuyên bố đạt mục tiêu, vì không phải baseline mạnh cùng chi phí.

## 8. Tóm tắt verdict
* P1: **GO**, chạy trước, với cổng pilot G0, n ít nhất 1,000, baseline B3 khớp token và B4 cùng demo không engine. Stage 2: hoãn, có điều kiện.
* P2: **NO-GO** ở dạng hiện tại (200 trên 269 câu là causal discovery mà API đề xuất không phục vụ; cross-check estimator mâu thuẫn với chấm ±3%; công suất ±6 điểm). Hoãn, chỉ xét lại với thiết kế mới.
* P3: **NO-GO** (không phải câu hỏi nhân quả, trần 5.3 điểm, hướng đã đóng ở R59).
