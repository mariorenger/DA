# Các trục đánh giá cần chạy đủ (ghi ngày 05/12/2026 theo yêu cầu của người dùng)

Mục đích: phương pháp chính (mô hình dịch câu hỏi sang biểu diễn hình thức, engine nhân quả tính đáp án) phải được thử trên nhiều trục dữ liệu, không dừng ở một bộ. Có thể kết quả tốt nhất nằm ở một lĩnh vực mà ta chưa đoán trước, nên mọi trục dưới đây đều phải có ít nhất một pilot nhỏ, rồi chạy đầy đủ trục nào có tín hiệu. Phần tổng quát của phương pháp là kiến trúc; phần đổi theo trục là lược đồ biểu diễn và bộ ước lượng.

Quy tắc chung cho mọi trục: mô hình chỉ từ 8B trở lên; đăng ký giả thuyết và ngưỡng trong REVIEW.md trước khi chạy; baseline thinking, thinking cùng chi phí, lời giải mẫu dạng văn bản không engine; tách tập theo nhóm tương quan (câu chuyện, bài báo, bộ dữ liệu); pilot tối đa 2 giờ; báo cả kết quả âm. Số liệu trong file này đến từ khảo sát `docs/survey/phase2/`; mục nào ghi "chưa kiểm" thì phải đọc lại nguồn trước khi trích.

## Trục 1. Suy luận nhân quả hình thức theo thang Pearl (đang làm)
- **CLadder v1.5, anticommonsense**, file `full_v1.5_default.csv` (3129 câu có câu hỏi). Tổng hợp, biến nhị phân, 10 đồ thị, 10 loại truy vấn. Engine trần 95.8% trên biểu diễn đúng. Thiết kế và giả thuyết H-P1a đến H-P1e ở REVIEW.md, mục "Round 61"; mã `hgcd/cladder4.py`, phân tích `tools/analyze_r61.py`; pilot đang chạy trên mario123475.
- **CaLM** (chưa kiểm): nhiều tác vụ và kịch bản theo thang nhân quả; ứng viên để chứng tỏ không phụ thuộc khuôn mẫu của CLadder.
- Việc còn lại: chạy đầy đủ 1319 câu trên Qwen3-8B, sau đó Qwen3-14B NF4; thêm biến thể bản dịch huấn luyện bằng QLoRA (`hgcd/cltrain.py`, đã có mã, chưa chạy GPU) nếu khoảng cách giữa engine trên biểu diễn đúng và engine trên bản dịch của mô hình lớn hơn 5 điểm.

## Trục 2. Khám phá cấu trúc nhân quả
- **Corr2Cause** (chưa kiểm số liệu và định dạng): từ các phát biểu tương quan suy ra có quan hệ nhân quả hay không. Engine tương ứng là bộ suy diễn cấu trúc (d-separation, thuật toán kiểu PC trên tập phát biểu độc lập có điều kiện). Phần việc: viết bộ suy diễn này, đo trần trên CPU trước khi dùng GPU.
- **Kiểm tra CPU ngày 05/12 (HF `causalnlp/corr2cause`, tập test 1162 câu, nhãn hợp lệ chỉ 15.5%, 2 đến 6 biến):** mọi câu chỉ có ba kiểu phát biểu ("A correlates with B", "A is independent of B", "A and B are independent given C") và sáu mẫu giả thuyết (parent, child, non-parent ancestor, non-child descendant, has_collider, has_confounder). Một bộ phân tích cú pháp bằng biểu thức chính quy cộng suy diễn lớp tương đương Markov sẽ giải gần như hoàn toàn mà không cần mô hình ngôn ngữ, nên mức tăng trên tập gốc là hệ quả của ngôn ngữ khuôn mẫu, đúng loại cải thiện quá dễ mà người dùng đã cảnh báo. Kết luận: **hạ ưu tiên**; chỉ đáng chạy trên các tập nhiễu loạn có sẵn (`perturbation_by_paraphrasing_*`, `perturbation_by_refactorization_*`), nơi bước dịch không còn tầm thường. Việc cần làm trước khi quyết định: đọc tập paraphrase, đo bằng CPU xem biểu thức chính quy còn parse được bao nhiêu phần; chỉ khi dưới 80% thì bước dịch bằng mô hình mới có nội dung nghiên cứu.
- **Cặp nhân quả Tübingen** đã bị loại ở khảo sát D (108 cặp, tác vụ khám phá), chỉ giữ làm phụ lục nếu cần.

## Trục 3. Câu hỏi nhân quả trên dữ liệu thật
- **CausalReasoningBenchmark** (arXiv 2602.20571; HF `syrgkanislab/CausalReasoningBenchmark`; giấy phép MIT): 174 câu từ 73 bài báo và 3 giáo trình, gồm DiD 67, RDD 44, hiệu ứng nhân quả có điều chỉnh 40, biến công cụ 22, RCT 1; mỗi câu có đặc tả định danh vàng, hiệu ứng vàng kèm sai số chuẩn và bộ chấm chính thức. Mới có GPT-5.3 có chạy mã được báo cáo; chưa có mô hình 7B đến 14B, đây là khoảng trống. Trần của bộ ước lượng 40 dòng trên đặc tả vàng: 90 trên 174 nằm trong khoảng tin cậy vàng, chỉ 34 trên 174 sai số dưới 5%; luôn trả lời 0 đã được 50 trên 174, nên chỉ số chính phải là đặc tả định danh đúng cộng ước lượng sai số dưới 10%, luôn kèm baseline hằng số 0. Cần viết `hgcd/estengine.py` (khoảng 300 đến 400 dòng: DiD, RDD với băng thông, IV hai giai đoạn, hồi quy có điều chỉnh) và môi trường chạy mã an toàn. Cổng CPU: trần engine trên đặc tả vàng từ 70%. Giả thuyết đề xuất: hơn baseline mạnh nhất ít nhất 8 điểm (n = 174 cho nửa độ rộng khoảng tin cậy 6 đến 7 điểm). Chi phí ước lượng 5 giờ GPU ở 8B, thêm 6 giờ ở 14B.
- **CauSciBench** (ICML 2026; `causalNLP/CauSciBench`, HF `causal-nlp/causcibench`): 175 câu dữ liệu thật và 39 câu QRData-CI, chấm hiệu ứng sai số dưới 5%. Mô hình lớn chỉ đạt 5 đến 25% phần dữ liệu thật. Đặc tả vàng trong siêu dữ liệu không tái tạo được đáp án (trần đơn giản 29 trên 125, vì mỗi bài có kịch bản lọc mẫu, hiệu ứng cố định và mã hóa lại biến), nên khó cho engine tổng quát. Xếp sau CausalReasoningBenchmark. Phần tổng hợp 143 câu cộng QRData-CI 39 câu có trần engine cao và có frontdoor; dùng như kiểm tra chuyển miền.
- **QRData**: thiết kế "công cụ nhân quả cho mô hình" đã bị loại (NO-GO) vì 200 trên 269 câu nhân quả là chọn đáp án về khám phá, chỉ 64 câu số. Chỉ xem lại nếu thiết kế lại và yêu cầu mức tăng từ 8 điểm.

## Trục 4. Hỏi đáp nhiều bước có tri thức phụ (không phải nhân quả, dự phòng nếu cần rẽ hướng)
- **CLUTRR ở 8B đến 14B**: bộ trích fact bằng LoRA cộng bảng luật hợp thành, thử tổng quát sang chuỗi dài (train k = 2 đến 4, test k = 5 đến 8). Từ vòng trước, bảng luật hơn self-consistency 21 đến 37 điểm ở mô hình nhỏ. Hạn chế: bảng luật chỉ phủ 53 đến 75% chuỗi vàng; không phải nhân quả. Ước lượng 12 đến 14 giờ GPU.
- **Hỏi đáp trên đồ thị tri thức** (WebQSP, CWQ): ở khảo sát B các hệ có cấu trúc sạch cộng bộ thực thi hoặc bộ truy hồi huấn luyện được tăng mạnh ở 7B đến 8B. Chỉ làm nếu mục tiêu "causal" được nới.
- Đã loại: COPA và e-CARE với RAG (tăng dưới 1 điểm ở 8B), bầu chọn có trọng số trên GSM-Plus (đóng bằng kết quả âm có công suất), Graph-RAG trên MuSiQue và HotpotQA.

## Trục 5. Chẩn đoán trên chuỗi suy luận (đã xong, làm nền)
GSM8K cho can thiệp có đáp án ngụ ý chính xác, tám mô hình ba họ từ 1.5B đến 14B. Nếu cần một tác vụ ngôn ngữ tự nhiên thứ hai có phương trình (MATH rút gọn hoặc bài toán đổi đơn vị) để trả lời phản biện về tính tổng quát của phát hiện chẩn đoán, đây là việc phụ có chi phí thấp. Hạn chế đã biết: mọi tiền tố bị can thiệp là off-policy; thí nghiệm so khớp can thiệp với giá trị mô hình tự viết (`hgcd/matched.py`, `docs/prereg/R60_D.md`) có mã, chưa chạy.

## Thứ tự và cách quyết định
1. Trục 1 (CLadder) đầy đủ trên 8B, rồi 14B nếu H-P1a đạt.
2. Trục 3 (CausalReasoningBenchmark): viết bộ ước lượng trên CPU trong lúc chờ GPU, đo trần, chạy pilot 30 câu, rồi chạy đầy đủ nếu trần từ 70%.
3. Trục 2 (Corr2Cause): đọc lại nguồn, viết bộ suy diễn, đo trần trên CPU, pilot.
4. Trục 1 mở rộng (CaLM) và QLoRA bản dịch nếu còn quota.
5. Trục 4 chỉ khi các trục nhân quả không cho mức tăng, theo mục 3c của CLAUDE.md (được rẽ hướng).
Mỗi trục có tín hiệu tốt (mức tăng đạt ngưỡng đã đăng ký) được ghi vào luận văn như một kết quả riêng; trục không có tín hiệu vẫn ghi lại như kết quả âm có công suất, kèm giới hạn của phương pháp ở trục đó. Không bỏ trục nào mà không có pilot hoặc lý do bằng số.
