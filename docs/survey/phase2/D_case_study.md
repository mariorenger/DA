# Survey giai đoạn 2, chủ đề D: case study ứng dụng thực tế cho phương pháp "LLM dịch câu hỏi sang JSON, engine nhân quả tính đáp án"

Ngày viết: 05/12/2026. Người viết: agent khảo sát D. Phạm vi: tìm một tập câu hỏi nhân quả trên dữ liệu thật, có đáp án vàng chính xác để đo accuracy, dùng lại được thiết kế translate-then-compute của Round 61 (truy hồi demo đã giải, LLM điền JSON, engine tính), chạy được trên Kaggle 2×T4 dưới 6 giờ GPU và có ít nhất 150 item chấm được.

Quy ước kiểm chứng giống survey A: "đã kiểm tra" nghĩa là đã tải file thật về (HF hub API, git clone, PDF rồi `pdftotext`) và đếm hoặc chạy trên CPU trong phiên này. "Chưa kiểm chứng" là chỉ thấy qua trang tóm tắt.

## 0. Kết luận ngắn

Ứng viên tốt nhất là **CausalReasoningBenchmark** (Sawarni, Tan, Syrgkanis; arXiv 2602.20571; HF `syrgkanislab/CausalReasoningBenchmark`, giấy phép MIT): 174 câu hỏi nhân quả trên 139 bộ dữ liệu thật lấy từ 73 bài báo có bình duyệt và ba sách giáo khoa (Mixtape, The Effect, What If). Mỗi item có câu hỏi ngôn ngữ tự nhiên, file metadata mô tả biến, file CSV, **đặc tả định danh vàng dạng JSON** (strategy, causal_quantity, treatments, outcomes, controls, instrument, running_variable, cutoff, time_variable, group_variable) và **hiệu ứng vàng kèm standard error** do một script tham chiếu tính ra. Định dạng đầu ra mà benchmark chấm chính là một JSON có cùng trường; đây là trùng khớp gần như hoàn toàn với thiết kế "LLM điền JSON, engine tính" của luận văn, chỉ khác là engine ở đây là bộ ước lượng thống kê (OLS có hiệu chỉnh, 2SLS, TWFE DiD, RDD local linear) thay cho engine do-calculus trên bảng xác suất. Mô hình tham chiếu duy nhất được báo là GPT-5.3 có code interpreter: đúng strategy 81.0%, **đúng toàn bộ đặc tả định danh chỉ 37.9%**, ước lượng nằm trong khoảng tin cậy 95% của vàng 83.3%. Không có số nào cho mô hình mở 7 đến 14B: khoảng trống này chính là chỗ luận văn có thể đóng góp. Rủi ro chính đã đo trên CPU (mục 1.2): một engine 40 dòng chạy trên đặc tả vàng chỉ cho 90/174 ước lượng trong CI vàng và 34/174 trong sai lệch 5%, và một hệ luôn trả lời 0 đã đạt 50/174 trong CI. Phải xây engine giàu hơn (DiD theo cửa sổ, RDD có chọn băng thông, lọc mẫu) và đạt cổng trần trước khi tốn GPU.

Hạng hai là **CauSciBench** (Acharya et al., ICML 2026; github `causalNLP/CauSciBench`, HF `causal-nlp/causcibench`): 175 truy vấn trên dữ liệu bài báo thật, 39 truy vấn QRData-CI, 143 truy vấn tổng hợp, chấm effect accuracy (sai lệch tương đối tối đa 5%). Mô hình biên giới chỉ đạt 5 đến 25% effect accuracy trên phần dữ liệu thật; Qwen3-Next-80B đạt 10.8 đến 18.0%. Nhược điểm: đặc tả vàng trong metadata không đủ để tái tạo đáp án (kiểm tra CPU ở mục 2.2 cho trần ngây thơ 23%), vì script tái lập của từng bài có bước lọc mẫu, biến đổi biến và fixed effect riêng.

Hạng ba là **phần có đáp án tính lại được của CauSciBench** (143 tổng hợp cộng 39 QRData-CI, 182 item): dữ liệu tổng hợp nhưng ngữ cảnh mô phỏng nghiên cứu thật (RCT nhà ở, chương trình việc làm), trần của engine cao, mô hình biên giới đạt 45 đến 70%. Đây là bản dự phòng an toàn nếu hạng một gặp trần thấp, nhưng hội đồng sẽ xem nó là "bán thực tế".

Các ứng viên bị loại được tóm tắt ở mục 4.

## 1. Hạng 1: CausalReasoningBenchmark (CRB)

### 1.1 Dữ liệu (đã kiểm tra)

* Tải được không cần đăng nhập: `https://huggingface.co/api/datasets/syrgkanislab/CausalReasoningBenchmark` trả `gated: False`; `resolve/main/data/ds_0001/data/data.csv` trả HTTP 302 tới CDN (HEAD thành công). Tải toàn bộ 174 CSV và 174 file `identification.json` mất khoảng 1 phút, 722 MB (cần đóng gói thành Kaggle dataset; vài file lớn có thể lấy mẫu con khi không ảnh hưởng ước lượng, nhưng tốt nhất giữ nguyên). Giấy phép repo: MIT.
* Thành phần theo strategy: Difference-in-Differences 67, Regression Discontinuity 44, Conditional Exogeneity 40, Instrumental Variable 22, RCT 1. Theo nguồn: 120 câu từ bài báo (62 DiD, 39 RDD, 19 IV), 54 câu từ sách (40 CE, 5 DiD, 5 RDD, 3 IV, 1 RCT).
* Mỗi câu có hai phiên bản câu hỏi: `causal_question` (chính thức, đôi khi gợi ý estimand) và `vague_question` (diễn đạt thông thường). Phiên bản vague cho một kiểm tra độ bền tự nhiên mà không tốn thêm dữ liệu.
* Đặc tả vàng có thêm `minimal_controlling_set` (111 câu), `bad_controls` (62), `post_treatment_variables` (8), cùng lý do bằng lời. Bộ chấm `evaluation_scripts/evaluate_result.py` (907 dòng) tính các chỉ số nhị phân: `strategy_correct`, `causal_quantity_correct`, `treatments_correct`, `outcomes_correct`, `controls_correct` (chứa tập tối thiểu, không chứa bad control), `strategy_specific_fields_correct`, `identification_spec_correct` (tất cả cùng đúng), `estimate_within_solution_ci`, `null_hypothesis_decision_correct`, `ci_overlap`.
* Kết quả tham chiếu (đã đọc HTML arXiv): GPT-5.3 có reasoning và code interpreter, theo strategy: DiD đúng strategy 94.0% và đúng toàn đặc tả 59.7%; RDD 95.5% và 11.4%; IV 86.4% và 36.4%; CE 40.0% và 30.0%; tổng 81.0% và 37.9%; sai số tương đối trung vị 13.5%; trong CI vàng 83.3%; cùng quyết định null 79.3%.

### 1.2 Kiểm tra CPU trong phiên này

* **Baseline hằng số 0.** Hiệu ứng vàng không có ý nghĩa thống kê (0 nằm trong CI 95% vàng) ở 50 trên 174 câu (DiD 32/67, RDD 11/44, IV 5/22, CE 2/40). Một hệ luôn trả lời 0 vì vậy đạt 28.7% trên `estimate_within_solution_ci`. Chỉ số này không được làm chỉ số chính nếu không báo kèm baseline hằng số.
* **Trần ngây thơ của engine trên đặc tả vàng.** Engine tối giản viết trong 40 dòng (statsmodels và linearmodels; CE và RCT: OLS của outcome theo treatment cộng `minimal_controlling_set`; IV: 2SLS; DiD: TWFE với fixed effect group và time; RDD: local linear với băng thông bằng trung vị khoảng cách tới cutoff, chia cho bước nhảy của treatment nếu fuzzy) cho số câu nằm trong CI vàng, và trong ngoặc vuông số câu sai lệch tương đối tối đa 5%: CE 30/40 [19], RCT 1/1 [1], IV 11/22 [7] (9 lỗi, chủ yếu do tên cột ghép kiểu `afreq/atot` là các biến thay thế), RDD 11/44 [3] (29 lỗi cùng loại), DiD TWFE bằng PanelOLS 37/67 [4] (20 lỗi do file lớn hơn 60 MB bị bỏ qua hoặc tên biến thay thế). Tổng 90/174 trong CI, 34/174 trong 5%. Con số trong CI của DiD bị thổi phồng vì 32 trên 67 hiệu ứng vàng của DiD không có ý nghĩa và CI rộng; chỉ 4 câu DiD khớp trong 5%. Kết luận: phần CE và IV gần với trần cần thiết; RDD và DiD cần engine giàu hơn (chọn băng thông theo `rdrobust`, đa cutoff, DiD 2×2 theo cửa sổ thời gian, xử lý tên biến thay thế), và một số câu có script tham chiếu mã hóa cứng cửa sổ năm hoặc lọc mẫu (ví dụ câu 1: DiD 2×2 với tiền kỳ 1997 đến 1999 và hậu kỳ 2000 đến 2002), nên JSON phải có thêm trường `sample_filter` hoặc `pre_period` và `post_period`.
* Hệ quả cho thiết kế: chỉ số chính nên là **`identification_spec_correct`** (đúng toàn bộ đặc tả, chấm bằng bộ chấm gốc, không phụ thuộc engine) cùng với một chỉ số ước lượng chặt hơn CI: sai số tương đối tối đa 10% so với vàng hoặc nằm trong CI vàng và khác 0 khi vàng có ý nghĩa. Engine quyết định chỉ số thứ hai, nên phải đo trần của engine trên đặc tả vàng trước khi chạy GPU, đúng như trần 84% và 98.8% đã đo cho CLadder ở Round 61.

### 1.3 Thiết kế thí nghiệm

* **Item.** Toàn bộ 174 câu, mỗi câu hai phiên bản (`causal_question` là chính, `vague_question` là phụ), tức 348 lượt chấm, 174 item độc lập cho bootstrap. Nếu cần n lớn hơn 150 cho mỗi phiên bản: 174 đã vượt.
* **Truy hồi demo.** Leave-one-dataset-out: demo của một câu chỉ lấy từ các câu thuộc bộ dữ liệu khác (và tốt nhất là bài báo khác) có cùng strategy dự đoán; demo gồm câu hỏi, đoạn metadata rút gọn và JSON vàng. Đây là phiên bản trực tiếp của leakage control trong Round 61. Bản OOD: demo chỉ từ nhóm `textbook` khi item thuộc `research_papers` và ngược lại.
* **Đầu vào mô hình.** Câu hỏi, metadata (bảng biến, ngữ cảnh), danh sách cột thật của CSV với kiểu dữ liệu và 3 dòng mẫu. Không đưa toàn bộ dữ liệu vào prompt.
* **Arms, Qwen3-8B fp16 trên hai T4 (chính) và Qwen3-14B NF4 (lặp lại nếu đạt).**
  * B1 plain thinking: mô hình suy nghĩ rồi trả JSON đầy đủ kể cả `effect_estimate` và `standard_error` mà không chạy code. Baseline này kiểm tra xem mô hình có đoán được con số hay không; dự kiến gần baseline hằng số trên ước lượng nhưng là baseline hợp lệ cho phần định danh.
  * B2 program-of-thought cùng mô hình: mô hình viết một script pandas, statsmodels hoặc linearmodels, script chạy trong sandbox trên CPU của kernel, tối đa 2 lần sửa lỗi theo traceback; đây là giao thức PoT của CauSciBench và giao thức code interpreter của bài CRB. Đây là baseline mạnh mà hội đồng sẽ đòi.
  * B3 PoT với cùng 4 demo truy hồi, mỗi demo kèm script tham chiếu `estimation.py` của nó thay cho JSON. B3 tách tác dụng của demo khỏi tác dụng của engine, tương tự B4 ở Round 61.
  * M1 translate-then-compute: mô hình nhận 4 demo truy hồi, chỉ điền JSON đặc tả (strategy, causal_quantity, treatments, outcomes, controls, các trường riêng của strategy, cộng `sample_filter` và `period` tùy chọn); engine mới `hgcd/estengine.py` tính hiệu ứng và SE. Mô hình không viết code.
  * M2 như M1 với K = 8 bản dịch ở T = 0.7; bầu theo đặc tả đã chuẩn hóa (strategy, treatment, outcome, tập control đã sắp xếp), engine tính trên đặc tả thắng. Tie-break bằng số lần xuất hiện của strategy.
  * B4 self-consistency PoT với K bằng số token của M2, để so cùng chi phí.
* **Chỉ số.** Chính: `identification_spec_correct` và chỉ số ước lượng chặt (sai lệch tương đối tối đa 10%, hoặc nằm trong CI vàng với điều kiện không phải trường hợp hằng số 0). Phụ: `strategy_correct`, `controls_correct`, sai số tương đối trung vị, tỉ lệ thực thi thành công. Paired bootstrap 10000 lần trên item; cluster bootstrap theo bài báo (85 nhóm) cho kết luận chính.
* **Giả thuyết đăng ký trước (đề xuất).** H-D1: M2 trừ max(B2, B3, B4) trên chỉ số ước lượng chặt ít nhất +8 điểm, cận dưới 95% trên 0. Ngưỡng +8 chứ không phải +5 vì n = 174 cho nửa độ rộng khoảng tin cậy hiệu số ghép cặp khoảng 6 đến 7 điểm khi tỉ lệ bất đồng 25 đến 30%. H-D2: M2 trừ B3 ít nhất +5 trên `identification_spec_correct` (nguồn lợi là JSON có cấu trúc cộng engine, không phải demo).
* **Lợi ích kỳ vọng và căn cứ.** Trên CauSciBench phần thật, mô hình 80B chỉ đạt 11 đến 18% effect accuracy và nút thắt là chọn phương pháp và viết code đúng; GPT-5.3 với code đạt 37.9% đúng toàn đặc tả. Mô hình 8B viết PoT trên dữ liệu bảng có tỉ lệ lỗi code cao (DataMind: Qwen2.5-14B lỗi code 29.9% trên QRData). Engine loại bỏ toàn bộ lỗi thực thi và lỗi cài đặt ước lượng; demo truy hồi theo strategy đưa mẫu `minimal_controlling_set` và `bad_controls` vào ngữ cảnh. Ước lượng thận trọng: B2 ở 8B khoảng 10 đến 20% trên chỉ số ước lượng chặt, M2 khoảng 25 đến 35% nếu trần engine trên đặc tả vàng đạt ít nhất 70%. Đây là ước lượng, chưa có số đo.
* **GPU.** Prompt dài khoảng 3 đến 5 nghìn token (metadata dài). Với vLLM hoặc HF generate trên 2×T4, Qwen3-8B fp16: B1 174 × 1 chuỗi thinking khoảng 2 nghìn token; B2 và B3 174 × tối đa 3 lượt khoảng 800 token; M1 174 × 400 token; M2 174 × 8 × 400 token; B4 cùng token với M2. Tổng khoảng 4.5 đến 5.5 giờ GPU cho 8B; 14B NF4 thêm khoảng 6 giờ cho bốn arm chính. Pilot 30 câu không báo cáo (từ nhóm textbook CE và IV, nơi trần engine đã cao) tối đa 1 giờ.
* **Code mới.** (a) `hgcd/estengine.py`, khoảng 300 đến 400 dòng: OLS hoặc logit có hiệu chỉnh, IPW và matching cho CE, 2SLS (linearmodels), TWFE và DiD 2×2 theo cửa sổ, RDD local linear với băng thông `rdrobust` (gói Python `rdrobust` có trên PyPI) hoặc băng thông cố định có trong JSON, cluster SE; (b) loader và adapter chấm gọi trực tiếp `evaluate_result.py` gốc; (c) prompt builder và truy hồi, dùng lại `hgcd/cladder4.py` (khung arms, `boot`, `summarize`, ghi token, deadline) và lớp `LM`; (d) sandbox PoT cho B2 đến B4 (subprocess có timeout, không mạng). Bước CPU bắt buộc trước GPU: đo trần của `estengine` trên 174 đặc tả vàng; cổng G0: trần ít nhất 70% trên chỉ số ước lượng chặt, nếu không thì giới hạn tập báo cáo vào các strategy đạt trần và ghi rõ.
* **Rủi ro.** Trần của engine ở DiD và RDD thấp nếu script tham chiếu mã hóa cứng cửa sổ thời gian hoặc biến đổi biến; một phần câu CE là IHDP và LaLonde, có thể đã thấy trong dữ liệu tiền huấn luyện; 722 MB dữ liệu cần đóng gói Kaggle dataset; metadata dài làm prompt dài.

## 2. Hạng 2: CauSciBench, phần dữ liệu thật

### 2.1 Dữ liệu (đã kiểm tra)

* Repo `github.com/causalNLP/CauSciBench` (code MIT) có `data/metadata_json/real_input.json` (175 truy vấn trên 101 file CSV, 96 bài báo), `qr_input.json` (39), `synthetic_input.json` (143). Trường vàng: `method` (real: ols 59, iv 43, did 32, rdd 24, matching 11, glm 6), `treatment_var`, `outcome_var`, `control_variables`, `instrument_var`, `running_var`, `temporal_var`, `state_var`, `effect`, `std_error`, `is_significant`. CSV nằm trên HF `causal-nlp/causcibench` (không gated; 101 file realdata, 824 MB, file lớn nhất 371 MB). Giấy phép dữ liệu theo từng nguồn, phần lớn CC0 trên Dataverse; hai file (`card_minimum_wages.csv`, `ho_matching.csv`) không được phân phối lại. Đường dẫn trong `qr_input.json` trỏ `data/qrdata/` trong khi HF đặt ở `csv_files/qrdata/`, cần ánh xạ lại.
* Thư mục `replications/real/paper1.py` đến `paper96.py` tái tạo đáp án bằng statsmodels và linearmodels; nhiều file có bước lọc mẫu, fixed effect và cluster riêng.
* Kết quả tham chiếu (đã đọc PDF, Bảng 3): effect accuracy trên Real, bốn cách prompt Direct, CoT, PoT, ReAct: GPT-5-mini 13.4, 25.3, 21.6, 21.9; OpenAI-o3 24.5, 23.5, 18.5, 12.2; Qwen3-Next-80B-Instruct 18.0, 12.2, 12.4, 10.8. Method correctness trên Real 41 đến 73% với mô hình mạnh. Khi chọn đúng phương pháp, effect accuracy của Qwen3-Next-80B là 17.95% so với 7.06% khi chọn sai.

### 2.2 Kiểm tra CPU trong phiên này

Engine ngây thơ cùng kiểu mục 1.2 trên đặc tả vàng của metadata, chỉ các câu ols, iv, did có CSV nhỏ hơn 15 MB: ols 17/53, iv 12/42, did 0/30 trong ngưỡng 5%, tổng 29/125 (23%). Đặc tả trong metadata thiếu thông tin để tái tạo con số (lọc mẫu, biến hạng mục nhiều mức như `treatment` gồm năm nhóm ở Gerber et al., fixed effect, cluster). Muốn dùng CauSciBench thật phải mở rộng JSON và engine theo từng script tái lập, hoặc chấm chủ yếu bằng method và variable selection, nơi engine không đóng góp. Ngưỡng 5% cũng rất chặt với những lựa chọn hợp lệ khác nhau về control.

### 2.3 Thiết kế thí nghiệm (nếu chọn)

* Item: 175 real cộng 37 QRData-CI tải được (212). Arms giống mục 1.3 (B1 thinking, B2 PoT, B3 PoT có demo, M1, M2, B4 SC-PoT cùng token). Chỉ số: effect accuracy 5% (chuẩn của bài), method accuracy, TVSA, OVSA, CVSA.
* Kỳ vọng: baseline 8B có lẽ dưới 10% effect accuracy trên Real; M2 bị chặn bởi trần engine. Nếu không mở rộng engine, trần khoảng 23 đến 30%, nên mức tăng tối đa khoảng +10 đến +15 điểm; nếu mở rộng (thêm `sample_filter`, `fixed_effects`, `cluster`, mã hóa treatment nhiều mức) thì trần có thể lên 50 đến 60%, nhưng là công việc nặng theo từng bài.
* GPU khoảng 5 đến 6 giờ cho 8B (prompt dài hơn CRB). Code: như mục 1.3 cộng bộ ánh xạ đường dẫn và bộ chấm của `evaluation/metrics.py`.

## 3. Hạng 3: CauSciBench tổng hợp cộng QRData-CI (182 item, đáp án tính lại được)

* Dữ liệu: 143 truy vấn tổng hợp (iv 37, did 31, ols 20, matching 20, rdd 20, frontdoor 15) do sinh từ mô hình cấu trúc có hiệu ứng đã biết, ngữ cảnh mô phỏng nghiên cứu thật; cộng 39 QRData-CI (ols 20, matching 13, các loại khác 6; IHDP, Jobs, các bảng sách của Facure và Mixtape). CSV tổng hợp giấy phép MIT.
* Kết quả tham chiếu: effect accuracy trên Synthetic: GPT-4o 50.7 đến 55.5, GPT-5-mini 64.0 đến 69.4, Qwen3-Next-80B 44.8 đến 59.9; trên QRData-CI 23 đến 47.
* Ưu: trần engine cao vì dữ liệu được sinh theo đúng phương pháp nhãn; frontdoor có liên hệ trực tiếp với engine do-calculus của luận văn. Nhược: dữ liệu không phải dữ liệu thật; QRData-CI chồng lên tập đã bị đánh giá NO-GO trong `EVAL_1.md`.
* Thiết kế: arms như mục 1.3; chỉ số effect accuracy 5% và method accuracy; giả thuyết +8 điểm so với max(PoT, SC-PoT cùng token). GPU khoảng 3 giờ cho 8B vì metadata ngắn. Code: chung với hạng 2.

## 4. Các ứng viên bị loại

| Ứng viên | Lý do loại |
|---|---|
| QRData tập con causal (269) | Đã NO-GO trong `EVAL_1.md` mục 3: 200 câu là discovery trắc nghiệm có baseline hằng số 50 và 60%, chỉ 64 câu số |
| CausalDS (arXiv 2607.08093; github andleb/causalds) | 953 cảnh nhưng dữ liệu sinh từ SCM tổng hợp; bài thi thực tế 100 task; không có số cho mô hình 7 đến 14B |
| CLEAR, CaLM, CLadder | Bảng xác suất và đồ thị tổng hợp; không phải dữ liệu thật; CLadder đã là tác vụ chính của Round 61 |
| CausalQuest | Câu hỏi nhân quả thật của người dùng nhưng chỉ có nhãn phân loại, không có đáp án số vàng |
| Tübingen cause-effect pairs | 108 cặp (dưới 150), là bài toán discovery hai lựa chọn; LLM trả lời bằng tri thức tên biến, engine ước lượng không có vai trò |
| IHDP, LaLonde, Card riêng lẻ | Đã nằm trong CRB và CauSciBench; một mình mỗi bộ chỉ cho vài câu hỏi |
| CARL-GT, Linear-LLM-SCM | Dữ liệu tổng hợp; không có dữ liệu thật kèm câu hỏi số |

## 5. Đề xuất thứ tự

1. CPU, trước mọi GPU: viết `hgcd/estengine.py` và đo trần trên 174 đặc tả vàng của CRB với cả `estimate_within_solution_ci` lẫn sai lệch tương đối 10%; đặt cổng G0 là trần ít nhất 70% trên tập báo cáo.
2. Pilot 30 câu (không báo cáo) với Qwen3-8B, tối đa 1 giờ GPU, để cố định định dạng JSON và số demo.
3. Chạy đầy đủ CRB với Qwen3-8B (khoảng 5 giờ), lặp ở Qwen3-14B NF4 nếu H-D1 đạt.
4. CauSciBench tổng hợp cộng QRData-CI chỉ dùng làm kiểm tra chuyển giao, không làm điều kiện đạt mục tiêu.

Case study CRB bổ sung cho Round 61 thay vì thay thế: Round 61 kiểm định phương pháp trên câu hỏi nhân quả hình thức với engine do-calculus; CRB kiểm định cùng kiến trúc trên câu hỏi chính sách và y tế thật, với engine ước lượng thống kê, và trả lời đúng mục tiêu 3(b) của `goals_phase2.md`.

## Nguồn

* CausalReasoningBenchmark: arXiv 2602.20571 (https://arxiv.org/abs/2602.20571); dữ liệu https://huggingface.co/datasets/syrgkanislab/CausalReasoningBenchmark
* CauSciBench: PMLR v306, https://proceedings.mlr.press/v306/acharya26a.html; code https://github.com/causalNLP/CauSciBench; dữ liệu https://huggingface.co/datasets/causal-nlp/causcibench
* CausalDS: https://huggingface.co/papers/2607.08093
* Script kiểm tra CPU của phiên khảo sát (không commit): `/tmp/claude-0/s/820112132341/scratchpad/code/ceil_crb.py`, `/tmp/claude-0/s/820112132341/scratchpad/code/ceil.py`
