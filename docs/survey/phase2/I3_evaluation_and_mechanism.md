# I3: Giao thức đánh giá, tổng quát hóa và cơ chế cho bài "chưng cất engine nhân quả vào trọng số"

Ngày viết: 17/12/2026. Góc: đánh giá, tổng quát hóa, cơ chế. Không chạy GPU, không dùng token. Mọi mục "mở abs" nghĩa là đã tải trang arXiv abstract (hoặc trang GitHub, Hugging Face) trong phiên này; số liệu chỉ lấy từ trang đó. Mục ghi "chưa kiểm" chưa được đọc ở nguồn gốc và phải đọc lại trước khi trích vào REVIEW.md hoặc slide. Các phép tính công suất ở mục 5 là tính tay xấp xỉ, chưa chạy bằng mã.

## 0. Tóm tắt và khuyến nghị

1. Benchmark thứ hai phải khớp loại truy vấn, không phải khớp độ nổi tiếng. Mức tăng đo được nằm ở backadj (Qwen3-8B 77 đến 85 so với 50; Llama 87 đến 90 so với 47), ate gần như phẳng. Chỉ một bộ có câu hỏi định danh hoặc chọn tập điều chỉnh, viết bằng mẫu câu khác CLadder, mới phân biệt được "học định danh" với "học khuôn mẫu CLadder". Ứng viên khớp loại nhất đã tìm thấy: nhánh backdoor adjustment (BAS) và ATE của CaLM (Lite, Apache-2.0), tác vụ BA của arXiv 2410.11385 (chưa rõ dữ liệu có công bố), NoisyCausal (chưa rõ dữ liệu). CounterBench, CRASS, e-CARE, CausalProbe là phản thực tế hoặc thường thức, nên chỉ đo độ rộng và sự quên, không đo chuyển giao; kết quả không tăng ở đó là điều kỳ vọng, không phải kết quả âm.
2. Corr2Cause không nên là benchmark thứ hai dù đề xuất kiến trúc còn nhắc: `docs/benchmark_axes.md` đã đóng trục này vì bước dịch là biểu thức chính quy và các bản nhiễu loạn chỉ đổi cách nói của giả thuyết. Nó chỉ hữu ích như bằng chứng rằng fine-tune trên dữ liệu khuôn mẫu không chuyển giao (chính bài gốc báo điều đó).
3. Bằng chứng mạnh nhất cho "cấu trúc chứ không phải bề mặt" là các thử nghiệm đối chứng trên cặp tối thiểu, không phải điểm trung bình: cặp đảo một cạnh với số liệu cố định (floor của chỉ số "cả hai câu đúng" là 0 cho mô hình bỏ qua đồ thị), cùng cấu trúc viết bằng mẫu câu chưa từng thấy (do LLM diễn đạt, có kiểm trung thực), tách đo "đọc đồ thị" khỏi "suy luận" (chẩn đoán ngày 17/12 cho thấy đây là biến gây nhiễu chính), độ nhạy với tên biến.
4. Cơ chế: probe có control task và baseline là bộ phân loại khuôn mẫu 75,4% đã có (R71 từng thua đúng baseline này), interchange intervention (DAS) trên cặp đảo cạnh cho cùng ba mô hình (gốc, ans, trace), kiểm tra subspace tìm được có thật sự nhân quả bằng ablation và kiểm tra ngoài phân phối (phản biện Makelov), thử nghiệm sửa lỗi chuỗi suy luận kiểu Lanham. Mọi adapter cần đã có sẵn trong `results/kaggle_out_R82_p1`, `R83_a`, `R84_a`, `R84_b`, nên phần cơ chế không cần huấn luyện mới, ước lượng 3 đến 5 giờ T4.
5. Điều kiện loại khỏi đường A* nằm ở mục 7. Tóm lại: mức tăng trên bộ khớp loại có mẫu câu khác dưới khoảng +5 điểm hoặc khoảng tin cậy theo cụm chứa 0; mô hình trace không hơn cả mô hình gốc lẫn mô hình ans về độ đúng cặp đảo cạnh; probe và patching không hơn đối chứng khuôn mẫu; hoặc kết quả chỉ có ở một họ mô hình.
6. Định vị: tính mới không nằm ở việc fine-tune trên dữ liệu SCM tổng hợp, vì CauGym và CauSim đã làm. Phần có thể bảo vệ là: đồ thị chưa từng thấy theo đồng phạm vi (role-labelled graph không đẳng cấu với đồ thị đánh giá), đối chứng chỉ-đáp-án, đo quên theo loại, và bằng chứng cơ chế. Nếu không có phần cơ chế và phần đối chứng cấu trúc, bài là "tăng điểm trên CLadder bằng fine-tune", mức hội nghị thấp hơn A*.

## 1. Benchmark văn bản nhân quả ngoài CLadder

Cột "khớp loại" so với bộ đã chưng cất (ate, backadj; nhóm mở rộng ett, nde, nie, collider, exp_away, phản thực tất định ở R84). "Không cần lược đồ" nghĩa là chấm được một mô hình trả lời văn bản thuần, không cần đặc tả hay dữ liệu bảng.

| Bộ | Bài gốc, nơi, năm, arXiv | Kích thước | Mẫu câu so với CLadder | Giấy phép | Khớp loại | Vai trò đề xuất |
|---|---|---|---|---|---|---|
| CLadder | Jin et al., NeurIPS 2023, 2312.04350 (mở abs) | khoảng 10K; GitHub ghi 10.112 câu cân bằng (5056 yes, 5056 no); thẻ HF ghi 20.224 dòng trong hai file (v1 và v1.5); repo này dùng 3129 câu có câu hỏi ở `full_v1.5_default` | Gốc | GitHub: MIT (LICENSE đã mở); thẻ HF không ghi | Cả mười loại | Bộ phát triển. Có sẵn các split commonsense, counterintuitive, anti-commonsense, nonsense dùng cho độ nhạy tên biến |
| CaLM | Chen et al., 2024, 2405.00622 (mở abs; trang không nêu venue) | 126.334 mẫu, 92 mục tiêu nhân quả, 9 cách thích nghi, 28 mô hình; CaLM Lite khoảng 9200 câu có đáp án trong repo | Mẫu riêng, nhiều tác vụ và kịch bản; có nhánh BAS, ATE, CDE, ETT, NDE, NIE, PS, PN (README GitHub đã mở). Quan hệ nguồn gốc mẫu câu với CLadder chưa kiểm | Apache-2.0 (repo đã mở). Bộ đầy đủ không công bố đáp án, phải gửi `responses.json` cho tác giả; chỉ Lite có đáp án | Cao ở BAS và ATE | Ứng viên chính cho benchmark thứ hai. Tên đầy đủ của BAS và số câu mỗi nhánh trong Lite chưa kiểm; đọc `documents/tasks.md` của repo trước |
| Làm rõ khả năng tổng quát hóa suy luận nhân quả | Wang et al., 2024, 2410.11385 (mở abs; chưa thấy venue) | không nêu | Bốn tác vụ: tìm đường nhân quả, backdoor adjustment (BA), suy luận thực tế, phản thực tế; kết luận mô hình khó nhất ở BA; tên hiện tượng lạ vẫn hại nếu chứa từ quen | chưa kiểm; chưa rõ dữ liệu có công bố | Cao ở BA | Ứng viên nếu có dữ liệu. Nếu không công bố, dùng như ghi chú rằng loại BA khó với mọi mô hình |
| NoisyCausal | Xu và Fu, 2026, 2605.04313 (mở abs; trang ghi ACL oral) | không nêu trên abs | Sinh từ đồ thị thật, thêm nhiễu có kiểm soát: biến thừa, đảo giá trị, quan sát một phần, nhiễu ẩn; tác giả báo phương pháp của họ cũng chuyển sang CLadder | chưa kiểm | Chưa kiểm | Bộ kiểm tra độ bền; đọc toàn văn để biết loại truy vấn và dữ liệu có công bố không |
| CausalNarrative | Deng et al., 4/12/2026, 2612.07472 (mở abs; chưa venue) | 1000 bài toán từ SCM, mỗi bài một văn bản luật và ba văn bản kể chuyện, tổng 4000 văn bản; người duyệt 600 mẫu, 92,17% giữ đúng đáp án | Cùng SCM, viết dạng luật tường minh và dạng truyện. Độ đúng trung bình ba LLM: 97,38% trên luật, 32,46% trên truyện; luật dài tương đương vẫn 97,01% | chưa kiểm | Phản thực tế (ngoài loại đã huấn luyện) | Mẫu thiết kế đối chứng bề mặt/cấu trúc đúng loại ta cần, và bằng chứng độc lập rằng hiệu năng trên dạng luật không chuyển sang truyện. Nên tự dựng bản tương tự cho backadj và ate (mục 4) |
| Caliper | Yu và Zhou, 3/6/2026, 2606.04915 (mở abs; chưa venue; đã kiểm ở EVAL_2) | chín mô hình 3,8B đến 671B; CLadder, CRASS, e-CARE | Thay tên biến bằng token giữ chỗ, giữ đồ thị và đặc tả xác suất; độ đúng giảm +7,6; +27,0; +11,1 điểm ở tập cục bộ (3,8B đến 14B) | chưa kiểm | CLadder | Mẫu thiết kế độ nhạy tên biến. Chỉ hành vi, không có phân tích bên trong |
| Vernier | Yu, 14/6/2026, 2606.15733 (mở abs; chưa venue) | Qwen-7B, Qwen-14B, Llama-3.1-8B; CRASS và e-CARE | Cặp prompt gốc và giữ chỗ | chưa kiểm | CRASS, e-CARE | Gần nhất về phương pháp cơ chế (probe tên biến, activation patching tại token quyết định). Mô hình 7B đến 14B, nên là bài đối chiếu trực tiếp cho phần cơ chế |
| CounterBench | Chen et al., AAAI 2026 theo kết quả tìm kiếm, 2502.11008 (mở abs: nộp 16/2/2025, sửa 11/4/2026; trang arXiv không ghi venue) | 1K câu theo abs, 1,2K theo thẻ HF; bốn dạng basic, joint, conditional, nested | Tên biến vô nghĩa; luật hình thức; hầu hết mô hình gần ngẫu nhiên. Trường meta có story_id, rung, query_type, graph_id, giống CLadder; quan hệ nguồn gốc chưa kiểm | MIT (thẻ HF đã mở) | Phản thực tế, ngoài loại huấn luyện | Chỉ đo độ rộng và sự quên; không kỳ vọng tăng |
| CausalProbe-2024 | Chi et al., NeurIPS 2024, 2506.21215 (mở abs: nộp lên arXiv 26/6/2025) | 6922 câu theo kết quả tìm kiếm, chưa kiểm trên trang abs | Hỏi đáp nhân quả từ bài báo mới (1/1/2024 đến 29/4/2024), ba biến thể E, H, M; kiến thức thường thức, không phải tính định danh | chưa kiểm | Không | Bộ kiểm tra "dùng như LLM bình thường": mô hình sau chưng cất có làm hỏng hỏi đáp nhân quả đời thường không |
| QRData và QRText | Liu et al., Findings ACL 2024, 2402.17644 (mở abs) | 411 câu có dữ liệu bảng; 290 câu chỉ văn bản (QRText) | QRText trộn thống kê và nhân quả bằng văn bản; loại câu chi tiết chưa kiểm | chưa kiểm | Chưa kiểm | Nên mở QRText và đếm câu nhân quả có đáp án rời rạc, đã bị bỏ sót trong các vòng trước. Phần có dữ liệu bảng thì đóng (trần 26% với QRData-CI, 16/12) |
| CRASS | Frohberg và Binder, LREC 2022, 2112.11941 (mở abs) | không ghi trên trang | Điều kiện phản thực tế bằng ngôn ngữ thường thức, trắc nghiệm | chưa kiểm | Không | Chỉ đo độ rộng |
| e-CARE | Du et al., 2022, 2205.05849 (mở abs; chưa venue) | hơn 21K | Thường thức có giải thích | chưa kiểm | Không | Chỉ đo độ rộng |
| Corr2Cause | Jin et al., ICLR 2024, 2306.05836 (mở abs) | hơn 200K mẫu theo abs; thẻ HF: train 206K, validation 1,08K, test 1,16K, 4 đến 6 biến theo thẻ HF (kiểm CPU 5/12 ghi 2 đến 6 và nhãn hợp lệ 15,5%) | Ba kiểu phát biểu, sáu mẫu giả thuyết; fine-tune chỉ giúp trong phân phối, không chuyển sang bản nhiễu loạn (theo abs) | GitHub: MIT; thẻ HF không ghi | Khám phá cấu trúc, không phải định danh | Đã đóng (benchmark_axes.md). Không dùng làm benchmark thứ hai |
| CausalBN-Bench (trước đó tên CausalBench) | Wang et al., IEEE TAI, 2404.06349 (mở abs; bản sửa 7/9/2026) | không nêu | Học cấu trúc từ dữ liệu mạng Bayes, không phải hỏi đáp định danh | chưa kiểm | Không | Ngoài phạm vi |
| Intervention reasoning | Kasetty et al., 2024, 2404.05545 (mở abs; chưa venue) | không nêu | Đổi đồ thị và tên biến để tách lập luận khỏi bộ nhớ | chưa kiểm | Chưa kiểm | Mẫu đối chứng "ghi nhớ so với suy luận"; chưa rõ dữ liệu công bố |
| Failure modes on narratives | Yamin et al., workshop ICML 2025, 2410.23884 (mở abs) | không nêu | Chuỗi, rẽ nhánh, collider trong truyện; LLM dùng thứ tự sự kiện và kiến thức nhớ | chưa kiểm | Cấu trúc tổng quát | Bằng chứng độc lập cho phản biện "đọc truyện khác đọc luật" |
| CausalPitfalls | tác giả chưa kiểm, 2505.13770 (mở abs; chưa venue) | 75 câu theo kết quả tìm kiếm | Bẫy thống kê (Simpson, thiên lệch chọn mẫu); chấm bằng rubric | chưa kiểm | Một phần | Quá nhỏ và chấm bằng rubric; chỉ tham khảo |
| Bộ bảng thật | CausalReasoningBenchmark, 2602.20571 (mở abs; 174 câu, 139 bộ dữ liệu); CauSciBench, ICML 2026, PMLR 306:332-384 (arXiv chưa kiểm); QRData-CI | 174; hơn 300; 39 | Cần chạy mã trên dữ liệu bảng | CRB: MIT theo khảo sát trước, chưa kiểm lại | Không (cần engine) | Ngoài phạm vi của một mô hình trọng số thuần; ba cổng đã thất bại (trần 26 đến 29% với đặc tả vàng) |

Kết luận chọn bộ.
- Bộ thứ hai (khớp loại, mẫu câu độc lập): CaLM Lite nhánh BAS và ATE; thêm NoisyCausal hoặc tác vụ BA của 2410.11385 nếu dữ liệu công bố. Khớp loại là điều kiện, vì mức tăng có ở backadj.
- Bộ thứ ba (đối chứng bề mặt/cấu trúc, đúng loại): bản tự dựng theo mẫu CausalNarrative cho backadj và ate (một SCM, ba cách diễn đạt do LLM viết, kiểm trung thực), cộng cặp đảo cạnh và bản tên biến giữ chỗ theo mẫu Caliper. Bộ này không cần dữ liệu ngoài và nhãn đúng theo cấu tạo.
- Bộ đo độ rộng và quên: CounterBench, CausalProbe-2024, CRASS hoặc e-CARE, cộng một bộ năng lực chung (đã có harness cho bộ hội thoại chung theo H-A2 của đề xuất).
- Cảnh báo ô nhiễm: CaLM, CLadder, Corr2Cause công bố từ 2023 đến 2024 nên có thể đã nằm trong dữ liệu tiền huấn luyện của Qwen3 và Llama-3.1; CauGym huấn luyện trực tiếp trên CaLM (xem mục 3), nên so sánh với CauGym trên CaLM là cùng phân phối với nó, không phải ngoài phân phối. Điều này buộc phải có bộ sinh mới sau ngày cắt dữ liệu của mô hình (bộ thứ ba).

## 2. Kỹ thuật cơ chế để chứng minh "tính định danh" thay vì khuôn mẫu

| Kỹ thuật | Bài gốc (nơi, năm, arXiv) | Cho ta điều gì | Giới hạn phải thừa nhận |
|---|---|---|---|
| Causal abstraction | Geiger et al., 2301.04709 (mở abs: arXiv, bản 4 ngày 8/5/2025, không ghi venue) | Khung hình thức: mô hình mạng thực hiện mô hình nhân quả mức cao (ở đây: đồ thị, đường back-door, tập điều chỉnh) nếu can thiệp trao đổi ở biến tương ứng cho kết quả khớp | Là lý thuyết; cần chọn ánh xạ biến mức cao sang vị trí trong mạng |
| Interchange intervention training | Geiger et al., 2112.00826 (mở abs; chưa venue) | Huấn luyện mạng mô phỏng hành vi phản thực tế của mô hình nhân quả; khả năng dùng làm baseline "chưng cất có cấu trúc" thay vì chỉ SFT | Cần cặp đầu vào có nhãn biến mức cao; ta có (engine) |
| DAS | Geiger et al., 2303.02536 (mở abs; chưa venue) | Tìm không gian con phân tán căn chỉnh với một biến nhân quả bằng gradient | Tìm được "alignment" ngay cả khi không có cơ chế thật (xem Makelov) |
| Boundless DAS | Wu et al., NeurIPS 2023, 2305.08809 (mở abs) | Thực hiện DAS ở quy mô 7B (Alpaca) cho tác vụ số học đơn giản | Chỉ một tác vụ rất đơn giản |
| Illusion của subspace patching | Makelov et al., workshop NeurIPS 2023, 2311.17030 (mở abs) | Cảnh báo: subspace patching có thể cho thấy mô hình "dùng đặc trưng" trong khi một đường khác tách rời mới tạo ra hành vi | Bắt buộc có kiểm tra bổ sung (mục 4.3) |
| Activation patching: thực hành tốt | Zhang và Nanda, ICLR 2024, 2309.16042; Heimersheim và Nanda, 2404.15255 (cả hai mở abs) | Chọn metric, cách làm hỏng (corruption) ảnh hưởng kết luận | Kết quả nhạy với lựa chọn |
| Probe với control task | Hewitt và Liang, EMNLP 2019, 1909.03368 (mở abs); Belinkov, Computational Linguistics, 2102.12452 (mở abs) | Selectivity = độ đúng probe trên tác vụ thật trừ độ đúng trên tác vụ nhãn ngẫu nhiên theo loại từ | Probe đọc ra được không có nghĩa mô hình dùng |
| Amnesic probing | Elazar et al., TACL, 2006.00995 (mở abs) | Xóa thuộc tính khỏi biểu diễn rồi đo ảnh hưởng đến tác vụ: chuyển từ "đọc được" sang "cần dùng" | Xóa không hoàn hảo |
| Latent causal probing | Jin và Rinard, COLM 2024, 2407.13765 (mở abs) | Dùng SCM của dữ liệu để chính thức hóa khi nào probe chứng minh mô hình học biến ẩn | Thử trên grid-world tổng hợp |
| Quan điểm: nhân quả quyết định liệu tuyên bố diễn giải có khái quát | Joshi et al., 2602.16698 (mở abs; v2 18/3/2026) | Probe là ước lượng liên kết, patching hỗ trợ tuyên bố về hiệu ứng trung bình trên tập prompt; tuyên bố phản thực tế cho từng prompt cần giám sát có kiểm soát | Là bài quan điểm; dùng để đặt đúng mức tuyên bố |
| Benchmark nội bộ | CausalGym, 2402.12560 (mở abs; chưa venue); MIB, ICML 2025, 2504.13151 (mở abs) | DAS tốt nhất cho định vị biến nhân quả (MIB, CausalGym) | Tác vụ cú pháp, IOI, số học; chưa có tác vụ định danh nhân quả |
| Cơ chế bên trong dự đoán OOD | tác giả chưa kiểm, ICML 2025, 2505.11770 (mở abs) | Đặc trưng có vai trò nhân quả trong hành vi dự đoán đúng sai ngoài phân phối: value probing và counterfactual simulation | Chỉ cho dự đoán đúng sai, không chứng minh thuật toán |
| Thư viện | pyvene, 2403.07809 (mở abs; chưa venue) | Cài đặt can thiệp, DAS trên mô hình PyTorch/HF | Cần kiểm tương thích với NF4 và LoRA |
| Tính trung thực của chuỗi suy luận | Lanham et al., 2307.13702; Turpin et al., NeurIPS 2023, 2305.04388; Arcuschin et al., ICML 2026, 2503.08679; 2412.01113 (tác giả chưa kiểm) (cả bốn mở abs) | Cắt, sửa, chèn lỗi vào chuỗi để xem đáp án có đổi theo; 2412.01113 cho thấy ở số học nhiều bước mô hình tính kết quả trung gian trong lúc sinh chuỗi | Hành vi trên chuỗi, không là cơ chế; kết quả khác nhau theo tác vụ và mô hình |
| Đối chứng bề mặt | McCoy et al., ACL 2019, 1902.01007 (HANS); Ribeiro et al., ACL 2020, 2005.04118 (CheckList); Mirzadeh et al., GSM-Symbolic, ICLR, 2410.05229; Wu et al., NAACL 2024, 2307.02477; RE-IMAGINE, ICML 2025, 2506.15455; Lost in Serialization, ICML 2026 workshop, 2511.10234 (tất cả mở abs) | Phương pháp luận: bộ kiểm hành vi, thay số và mệnh đề thừa, bản "phản thực tế" của tác vụ, biến thể sinh từ biểu diễn ký hiệu, độ nhạy với cách tuần tự hóa; fine-tune giảm nhạy với đổi nhãn nút nhưng có thể tăng nhạy với đổi cấu trúc | Hầu hết ở NLI, toán, đồ thị; ít cho nhân quả |
| Thống kê đánh giá | Miller, 2411.00640 (mở abs) | Sai số chuẩn theo cụm, so sánh cặp, thiết kế công suất cho đánh giá LLM | Cần áp cho cụm câu chuyện và đồ thị |
| Nhân quả trên mô hình thế giới | Causal Tongue-Tie, 2605.25891 (đã kiểm ở EVAL_2) | Probe đạt khoảng 0,97 nhưng nhãn là hướng cạnh trực tiếp, bị lẫn với khuôn câu; chính tác giả gọi ma trận chuyển giao là FRAGILE | Cảnh báo cụ thể: probe trên CLadder dễ đọc khuôn câu |

Điều rút ra cho dự án: các bài mở trong khảo sát này chỉ cung cấp phương pháp luận. Không bài nào đã áp causal abstraction cho suy luận định danh nhân quả đa bước ở mô hình 8B. Đó vừa là khoảng trống (có thể là đóng góp) vừa là rủi ro (không có tiền lệ về việc kỹ thuật này cho kết quả sạch). Vernier là bài gần nhất nhưng ở CRASS và e-CARE, mô hình 7B đến 14B, không có định danh.

## 3. Phản biện A* thường gặp với bài "dữ liệu tổng hợp + fine-tune", và cách trả lời

Bài đối thủ trực tiếp đã có: CauGym (Chen, Chen, Lu, 2602.06337, mở abs; ngày 6/2/2026, sửa 5/8/2026; chưa venue trên trang; bản ACL Findings 2026 là theo kết quả tìm kiếm, chưa kiểm): SFT, DPO, KTO, PPO, GRPO trên bảy tác vụ nhân quả tổng hợp, mô hình 14B đạt 93,5% trên CaLM so với 55,4% của o3, báo cáo khái quát hóa dưới dịch chuyển phân phối và nhiễu. CauSim (Astorga, Kriz, van der Schaar, 2605.09079, mở abs; chưa venue): LLM dựng SCM thực thi có độ phức tạp tăng dần, sinh dữ liệu có đáp án kiểm chứng được, khái quát sang biểu diễn khác. "Revisiting Causal Reasoning in Language Models through Controlled Synthetic Worlds" (ICLR 2026, trang hội nghị; arXiv chưa kiểm): kết quả mang tính âm, mô hình học cơ chế cục bộ nhưng khó ghép chuỗi nhân quả mới, cấu trúc kịch bản mới, chuyển giao sang tác vụ liên quan, và nhóm tác giả kết luận chúng "hấp thụ thông tin nhân quả cục bộ mà không hình thành mô hình nhân quả nội bộ chính xác". Ngoài ra "Quest for the right mediator" và các bài diễn giải khác chỉ thấy trong kết quả tìm kiếm, chưa mở.

| Phản biện | Vì sao nguy hiểm với ta | Cách trả lời và bằng chứng cần có |
|---|---|---|
| 1. "Mô hình học khuôn mẫu của bộ sinh" | Dữ liệu huấn luyện và đánh giá đều có mẫu câu cố định; hiệu quả trên CLadder có thể là khớp mẫu. R71 đã cho thấy bộ phân loại khuôn mẫu 75,4% hơn probe | Cặp đảo cạnh với số liệu cố định (mục 4.1), mẫu câu chưa từng thấy do LLM diễn đạt, bộ khớp loại độc lập (CaLM), cùng cấu trúc ở dạng truyện |
| 2. "Đối chứng chỉ-đáp-án cũng chuyển giao ở Llama" | Làm yếu luận điểm chuỗi suy luận; không phân biệt học thuật toán với học heuristic | Báo cáo trung thực: nguồn của gain là dữ liệu. Phân biệt bằng so sánh ans với trace trên cặp đảo cạnh và bằng patching trên cả hai. Nếu ans đạt ngang trace về cấu trúc thì luận điểm chuyển thành "dữ liệu engine đủ", và trace là phụ |
| 3. "Đã có CauGym và CauSim" | Tính mới thuật toán gần như không có | So sánh cùng ngân sách trên cùng bộ đánh giá: huấn luyện trên dữ liệu CauGym công bố cùng số bước. Tính mới có thể là: đồ thị chưa từng thấy, đối chứng ans, quên theo loại, cơ chế. CLAUDE.md đã cấm tuyên bố tính mới thuật toán |
| 4. "Rò rỉ tiền huấn luyện" | CLadder, CaLM, Corr2Cause công bố trước ngày cắt dữ liệu của mô hình | Bộ sinh mới và tên biến giữ chỗ; đo gap tên thật và giữ chỗ (Caliper); báo cáo trên split nonsense có sẵn trong CLadder |
| 5. "Quên và mất tính 'LLM dùng như bình thường'" | Qwen3-8B mất 8 đến 10 điểm tổng; mục tiêu người dùng là mô hình tổng quát | Đo MMLU nhẹ, hỏi đáp thường, CausalProbe, CounterBench trước và sau; báo định tuyến theo loại và LoRA có/không. Nếu Qwen quên không sửa được, nói thẳng đó là tính chất của mô hình |
| 6. "Engine tốt hơn, sao phải chưng cất" | Hệ engine 90,3% hơn mọi mô hình chưng cất | Chi phí token, không cần công cụ ngoài, độ trễ; đường cong độ đúng theo chi phí. Không tuyên bố hơn engine |
| 7. "Công suất thống kê thấp" | ans của Qwen một hạt giống; confounding và diamondcut n=11 mỗi đồ thị; giải mã tham lam | Ít nhất ba hạt giống mỗi arm, khoảng tin cậy theo cụm đồ thị và câu chuyện, bootstrap cụm, mục 5 |
| 8. "Probe đọc được không có nghĩa là dùng" | Hewitt và Liang, Belinkov, Joshi | Control task, amnesic, patching nhân quả (mục 4.3) |
| 9. "Subspace patching có thể là ảo giác" | Makelov et al. | Ablate subspace tìm được, kiểm tra rằng ablate làm hỏng chính cặp đảo cạnh; rotation ngẫu nhiên cùng chiều làm đối chứng; kiểm tra chuyển sang đồ thị chưa từng thấy |
| 10. "Chuỗi suy luận không trung thực" | Lanham, Turpin, Arcuschin | Sửa dòng tập điều chỉnh trong chuỗi và xem đáp án có đi theo; nếu không, chuỗi là trang trí |
| 11. "Bước đọc đồ thị, không phải suy luận, quyết định kết quả" | Chẩn đoán 17/12: confounding và diamondcut 0 đến 36% vì mô hình bỏ cạnh trong câu ghép | Tách độ đúng có điều kiện trên đọc đúng; điều kiện câu ghép riêng; bộ sinh v3 phải qua cổng 100% trên nhãn vàng CLadder |
| 12. "Chỉ hai họ mô hình, cỡ 8B" | Kết quả Qwen và Llama trái nhau (quên, ans) | Báo cáo từng họ riêng, không gộp; thêm họ thứ ba (Granite hoặc Nemo) nếu ngân sách cho; nêu điều kiện phụ thuộc họ như một phát hiện |
| 13. "Chọn checkpoint, siêu tham số trên tập kiểm" | Rò rỉ chọn lọc | Đăng ký ngưỡng trước (REVIEW.md); tách rõ tập phát triển và tập niêm phong; một lần chạy trên tập niêm phong |
| 14. "Nhãn paraphrase do LLM sai" | CausalNarrative: chỉ 92,17% giữ đáp án | Kiểm trung thực: mô hình thứ hai dịch ngược về cấu trúc, so khớp tự động, cộng kiểm tay 100 mẫu; chỉ giữ câu qua kiểm; báo tỷ lệ giữ |
| 15. "Kết quả thật đã thất bại" | Ba cổng dữ liệu thật hỏng với hệ engine | Nói rõ phạm vi: định danh đã cho trong văn bản; không tuyên bố cho dữ liệu bảng thật |
| 16. "Nhị phân, sàn 50%" | Chênh nhỏ khó phân biệt | Báo kèm sàn, sai số chuẩn, và chỉ số cặp (sàn 0) |

## 4. Giao thức đề xuất

Giao thức không phụ thuộc kiến trúc: áp cho mô hình gốc, mô hình ans, mô hình trace, bản định tuyến, bản vòng kín. Cùng prompt thường "think step by step", không engine, không JSON. Mọi bộ đối chứng sinh bằng `hgcd/synth.py` (hoặc phần mở rộng) trên CPU, nhãn bằng `hgcd.cladder4.run_engine`, và phải qua cổng bộ phân loại khuôn mẫu rời đồ thị (không vượt 55%).

### 4.1 Đối chứng hành vi (CPU để dựng, GPU chỉ để suy luận)

Mỗi đối chứng có chỉ số sàn rõ ràng.

| Mã | Đối chứng | Cách dựng | Chỉ số và sàn |
|---|---|---|---|
| C1 | Cặp đảo một cạnh, số liệu cố định | Lấy một mục backadj hoặc ate; sửa đúng một câu cạnh (thêm hoặc bỏ V→Y; đảo hướng X→V để V thành hậu duệ của X; thêm collider) sao cho đáp án engine đổi; giữ nguyên mọi số liệu và tên biến | Độ đúng cặp (cả hai câu đúng): mô hình bỏ qua đồ thị đạt 0 (luôn một đáp án), đoán ngẫu nhiên khoảng 25%. Độ nhất quán đổi đáp án: tỉ lệ cặp có đáp án khác nhau. Báo theo kiểu sửa cạnh |
| C2 | Mẫu câu chưa từng thấy | Cùng cấu trúc và số liệu, viết lại bằng (a) câu ghép, bị động; (b) văn bản do LLM khác viết rồi qua kiểm trung thực (mục 3, dòng 14); (c) thứ tự câu hoán vị; (d) chèn mệnh đề thừa kiểu GSM-Symbolic | Độ đúng, và hiệu độ đúng so với mẫu gốc cùng cấu trúc; so sánh cặp đôi (McNemar) |
| C3 | Tách đọc đồ thị khỏi suy luận | Từ chuỗi trace, trích danh sách cạnh mô hình viết (regex), so với đồ thị vàng; độ đúng đọc cạnh theo kiểu câu; độ đúng đáp án có điều kiện trên đọc đúng; thêm một điều kiện đưa danh sách cạnh vàng ngay trong prompt để đo suy luận thuần | Hai thành phần độc lập: độ đúng đọc, độ đúng có điều kiện. Việc này có thể làm ngay trên CPU với `items_cladder.csv` đã lưu của R83 và R84 |
| C4 | Độ nhạy tên biến | Tên thật; vô nghĩa; token giữ chỗ (V1, V2); tên bị đảo nghĩa (anticommonsense); cùng cấu trúc và số liệu | Hiệu độ đúng giữa các điều kiện, báo theo mô hình. Dùng sẵn split nonsense và anticommonsense của CLadder; chênh nonsense của engine +0,60 (R69) là mốc |
| C5 | Số liệu có nghĩa | Đổi một xác suất làm đổi dấu hiệu ứng (ate) trong khi đồ thị giữ nguyên | Nhất quán đổi đáp án với thay đổi số; kiểm mô hình có dùng số hay chỉ đồ thị |
| C6 | Đồ thị trái phiên bản | Ghép số liệu của đồ thị A với mô tả đồ thị B cùng vai X, Y | Nhãn theo B; mô hình học khuôn mẫu số liệu sẽ trả theo A |
| C7 | Tách theo cụm | Bất kỳ báo cáo nào cũng chia theo kiểu đồ thị (confounding, mediator, collider, diamondcut, IV) và theo câu chuyện, không gộp để che phương sai | Bảng đủ n mỗi ô |

### 4.2 Hai bộ ngoài CLadder và bộ độ rộng

1. B2, khớp loại: CaLM Lite nhánh BAS và ATE; NoisyCausal hoặc BA của 2410.11385 nếu có dữ liệu. Giả thuyết đăng ký: mô hình sau chưng cất hơn mô hình gốc ít nhất +5 điểm với cận dưới khoảng tin cậy theo cụm lớn hơn 0 ở hai họ mô hình.
2. B3, đối chứng cấu trúc: bộ tự dựng gồm C1, C2, C4 cho backadj và ate cộng bản dạng truyện theo mẫu CausalNarrative; mỗi SCM có ba văn bản do LLM viết.
3. B4, độ rộng và quên: CounterBench, CausalProbe-2024, CRASS hoặc e-CARE, bộ năng lực chung; báo hiệu trước-sau mỗi bộ, không kỳ vọng tăng.

### 4.3 Thí nghiệm cơ chế (không huấn luyện mới; dùng adapter đã lưu)

Đối tượng: mô hình gốc, ans, trace của cùng họ (Qwen3-8B R83, Llama R84), cùng hạt giống nếu có. Công cụ: pyvene hoặc hook thủ công trên mô hình NF4 với LoRA; kiểm tương thích trước (chưa kiểm). Dùng cặp C1 làm vật liệu: hai câu chỉ khác nhau một câu cạnh.

1. M1, faithfulness của chuỗi (Lanham): với mô hình trace, (a) cắt chuỗi ở các điểm; (b) sửa dòng tập điều chỉnh hoặc dòng "đường back-door mở" thành giá trị sai; (c) chèn một lỗi vào bước đọc cạnh. Chỉ số: tỉ lệ đáp án đổi theo chuỗi sửa. Đối chứng: sửa một dòng không liên quan. Mô hình ans không có chuỗi, nên chỉ M2 đến M4 áp dụng.
2. M2, probe có kiểm soát: mục tiêu là các biến mức cao của engine, không phải đáp án: "tồn tại đường back-door mở", "tập điều chỉnh có hậu duệ của X", "cạnh V→Y có hay không". Đặc trưng: hidden state ở token cuối prompt và ở token cuối câu cạnh, từng lớp. Chia: rời đồ thị và rời câu chuyện. Control task kiểu Hewitt: gán nhãn ngẫu nhiên theo loại cạnh, tính selectivity. Baseline bắt buộc: bộ phân loại khuôn mẫu 75,4% đã có (cùng split) và probe trên mô hình gốc không huấn luyện; bài phải cho thấy probe của mô hình chưng cất hơn cả hai. R71 thua đúng baseline này (−11,98), nên đây là cổng, không phải phần trang trí.
3. M3, interchange intervention: lấy cặp C1 (base, source). Thay hidden state tại các vị trí (token cuối câu cạnh khác nhau; token cuối prompt) từ source vào base, ở từng lớp, rồi xem đáp án có đổi theo nhãn của biến "đường back-door mở" (IIA, interchange intervention accuracy). So sánh: (a) mô hình gốc, ans, trace; (b) rotation ngẫu nhiên cùng chiều làm đối chứng; (c) DAS học trên một tập đồ thị, đánh giá trên đồ thị chưa từng thấy. Ghi chú: DAS đã thấy ở MIB là phương pháp định vị biến tốt nhất và đã chạy ở 7B (Boundless DAS), nên khả thi về mặt phương pháp; chạy trên T4 NF4 cần kiểm tra bộ nhớ (ước lượng, chưa đo).
4. M4, kiểm tra nhân quả của subspace tìm được (chống ảo giác Makelov): ablate hoặc đặt về trung bình subspace và đo (i) độ đúng backadj giảm, (ii) độ đúng ate không giảm (độ chọn lọc), (iii) hiệu ứng tồn tại ngoài prompt dùng để học subspace. Nếu ablate không phá hành vi mà patch vẫn đổi đáp án, đường tách rời là nghi ngờ chính, và phải nói rõ trong bài.
5. M5, đọc đồ thị so với suy luận trong mạng (tùy chọn): patching tại các token cạnh cho thấy lớp nào mang thông tin cạnh; so với trace để định vị lỗi bỏ cạnh trong câu ghép (17/12). Đây có thể thành một phát hiện riêng.
6. Hạn chế phải ghi trước: theo Joshi et al., probe chỉ là liên kết; patching hỗ trợ tuyên bố về hiệu ứng trung bình trên tập prompt, không chứng minh thuật toán từng prompt. Tuyên bố cho phép: "biến X được biểu diễn tuyến tính và can thiệp được ở lớp L, chọn lọc cho backadj", không phải "mô hình chạy thuật toán back-door".

### 4.4 Thống kê

1. Đơn vị: cụm theo câu chuyện và theo đồ thị; bootstrap cụm (đã dùng ở R69, khoảng theo cụm [+2,4; +12,1] rộng hơn khoảng theo câu).
2. So sánh cặp (McNemar hoặc bootstrap cặp) giữa các arm trên cùng câu; mọi arm cùng harness (`--arm base`).
3. Hiệu chỉnh nhiều so sánh: Holm trên họ giả thuyết đăng ký (khoảng sáu đến tám đối chiếu); báo cả p chưa hiệu chỉnh.
4. Hạt giống: ít nhất ba mỗi arm, kể cả ans (hiện Qwen3-8B ans chỉ một hạt giống, nên H-X2 và mọi so sánh trace so với ans ở Qwen3 có tính sơ bộ). Báo sai số giữa hạt giống như mức nhiễu và dùng để hiệu chuẩn ngưỡng.
5. Giải mã: tham lam là một hạt; thêm ít nhất một cấu hình lấy mẫu nhỏ trên bộ B3 để chắc kết quả không phụ thuộc cấu hình.
6. Báo cáo sàn: 50% cho nhị phân, 0 cho độ đúng cặp, và tỷ lệ nhãn yes theo bộ.

## 5. Công suất (tính tay xấp xỉ, chưa chạy mã)

Giả định hai phía, công suất 80%, tỉ lệ cặp bất đồng ψ khoảng 0,30; Holm trên khoảng 6 đối chiếu nên mức α hiệu quả khoảng 0,0083 (z khoảng 2,64).
- Phát hiện chênh +10 điểm giữa hai arm cặp đôi: khoảng 360 mục độc lập; với hiệu ứng cụm (design effect khoảng 1,5 đến 2) khoảng 540 đến 720.
- Phát hiện chênh +5 điểm: khoảng 1450 mục độc lập; khoảng 2200 đến 2900 với hiệu ứng cụm. Với CaLM Lite chưa biết số câu BAS và ATE, nên đếm trước khi đăng ký ngưỡng +5; nếu thiếu, ngưỡng +5 không kiểm được và phải đổi thành ngưỡng +8 hoặc +10.
- Độ đúng cặp C1, chênh +15 điểm giữa hai mô hình, ψ khoảng 0,35: khoảng 190 cặp mỗi điều kiện, tức ít nhất khoảng 30 đồ thị khác nhau và khoảng 8 cặp mỗi đồ thị để cụm không chi phối.
- Hiện tại confounding và diamondcut chỉ có n=11 mỗi đồ thị trong tập 1100 câu, nên mọi kết luận theo đồ thị ở đó chỉ là mô tả; kết luận theo đồ thị phải dựa trên bộ sinh mới có đủ n.
- Probe: huấn luyện ít nhất vài nghìn mục, thử rời đồ thị ít nhất vài trăm mục trên đồ thị chưa thấy.

## 6. Thứ tự làm (cổng CPU trước, GPU sau)

1. CPU, ngay: C3 trên `items_cladder.csv` của R83 và R84 (đo độ đúng đọc cạnh theo kiểu câu, độ đúng có điều kiện). Kết quả cho biết phần nào của gain là đọc và phần nào là suy luận, và quyết định bộ sinh v3 cần phủ gì.
2. CPU: dựng bộ cặp đảo cạnh C1, C2, C4; qua cổng bộ phân loại rời đồ thị; đo nhãn bằng engine; kiểm bộ sinh trên nhãn vàng CLadder (đề xuất kiến trúc mục 4.1).
3. CPU: đọc `documents/tasks.md` của CaLM, đếm số câu BAS và ATE trong Lite và đọc mẫu; mở QRText; đọc NoisyCausal và 2410.11385 xem dữ liệu có công bố; kiểm tương thích pyvene với NF4 và LoRA ở mức tải mô hình nhỏ.
4. GPU pilot ≤ 2 giờ: suy luận C1 và B2 trên các adapter đã lưu (không huấn luyện), kèm mô hình gốc cùng harness.
5. GPU 3 đến 5 giờ T4 (ước lượng): M2 đến M4.
6. Mọi bước đăng ký giả thuyết và ngưỡng trong REVIEW.md trước, ghi verdict sau.

## 7. Điều kiện bài không nên đi A*

Bài phải xuống mức hội nghị nhỏ hơn hoặc viết lại thành bài phân tích (tiêu đề kiểu "phạm vi của chưng cất engine") nếu có bất kỳ điều kiện nào dưới đây, đăng ký ngưỡng trước khi chạy:
1. Mức tăng trên B2 (khớp loại, mẫu câu độc lập) nhỏ hơn khoảng +5 điểm, hoặc cận dưới khoảng tin cậy theo cụm bao gồm 0, ở một trong hai họ mô hình.
2. Độ đúng cặp C1 của mô hình trace không hơn cả mô hình gốc lẫn mô hình ans một cách có ý nghĩa (khoảng +15 điểm đề xuất). Khi đó mô hình không nhạy với cạnh.
3. Probe M2 không hơn đối chứng khuôn mẫu 75,4% và mô hình gốc; hoặc M3 IIA không hơn rotation ngẫu nhiên; hoặc M4 ablate không phá chọn lọc backadj. Khi đó không có bằng chứng cơ chế, chỉ còn bằng chứng hành vi.
4. Kết quả chỉ có ở một họ mô hình (hiện Qwen3 và Llama trái nhau về quên và về ans).
5. Độ nhạy tên biến hoặc mẫu câu (C2, C4) làm mất phần lớn gain, như Caliper và CausalNarrative báo cho các mô hình khác (giảm từ khoảng 97% xuống 32% trên truyện).
6. Không thể chứng minh khác biệt với CauGym hoặc CauSim cùng ngân sách và cùng bộ.
Nếu 1 đến 2 đạt nhưng 3 hỏng, bài vẫn có thể là bài thực nghiệm mạnh nhưng không phải bài cơ chế; hạ mục tiêu xuống hội nghị EMNLP hoặc ACL Findings là hợp lý.

## 8. Nguồn đã mở và chưa kiểm

Đã mở abs arXiv trong phiên này: 2306.05836, 2405.00622, 2404.06349, 2402.17644, 2311.04284, 2402.12560, 2301.04709, 2303.02536, 2305.08809, 2404.15255, 2311.17030, 1909.03368, 2307.13702, 2305.04388, 2309.16042, 2410.05229, 2411.00640, 1902.01007, 2005.04118, 2102.12452, 2503.08679, 2305.00050, 2602.06337, 2605.09079, 2612.07472, 2506.21215, 2606.04915, 2606.15733, 2605.04313, 2404.05545, 2410.23884, 2602.16698, 2312.04350, 2602.20571, 2504.13151, 2307.02477, 2112.00826, 2006.00995, 2403.07809, 2505.13770, 2410.11385, 2112.11941, 2205.05849, 2412.01113, 2505.11770, 2502.11008, 2506.15455, 2407.13765, 2511.10234. Giấy phép đã mở: GitHub CLadder (MIT), GitHub Corr2Cause (MIT), GitHub CaLM (Apache-2.0), HF CounterBench (MIT); thẻ HF của CLadder và Corr2Cause không ghi giấy phép.
Chưa kiểm hoặc chỉ thấy qua kết quả tìm kiếm: arXiv id của "Controlled Synthetic Worlds" (chỉ có trang ICLR 2026) và của CauSciBench (chỉ có trang PMLR 306:332-384 và trang ICML); quy mô 6922 của CausalProbe-2024; venue AAAI 2026 của CounterBench; venue ACL Findings của CauGym; giấy phép của hầu hết bộ mới (CausalNarrative, NoisyCausal, Caliper, Vernier, CausalProbe, QRData, CRASS, e-CARE, CRB); số câu BAS, ATE trong CaLM Lite; quan hệ nguồn gốc mẫu câu CaLM và CounterBench với CLadder; nội dung của QRText; tác giả của CausalPitfalls, 2412.01113 và 2505.11770 vì trang abs không trả về tên trong phiên này.
Các câu trích số liệu từ agent haiku ở các khảo sát trước (H1 đến H3) vẫn cần kiểm lại nguồn trước khi dùng trong slide.
