# EVAL 5: đánh giá độc lập sáu phương pháp của vòng khảo sát J

Ngày 18/12/2026. Người viết: agent đánh giá (vai trò Area Chair kiêm kiểm tra tính phù hợp theo CLAUDE.md mục 2, 3c, 3d, 3e). Đầu vào: `docs/proposal_synthesis_J.md`, `docs/survey/phase2/J1`, `J2`, `J3`, `docs/HUONG_DOT_PHA.md`, `docs/PAPER_OUTLINE.md`, `docs/KET_QUA_TONG_HOP.md`. Không chạy GPU, không dùng token Kaggle. Một phép đo CPU mới (mục 3.2), mã ở scratchpad của phiên, chạy trên `tools/gate_j2/graphs_all.pkl`.

Kết luận một dòng: **sửa rồi đi tiếp**. Đầu tư vào J1-A ID-Query, chuyển phần đánh giá từ Sachs sang các mạng chuyên gia bnrep, và ghép tối đa một thành phần là posterior chính xác của J2-B, chỉ áp cho các thành phần chuỗi kề biến xử lý. Bỏ ngay J3-B, J3-A và J1-B. Với J2-A chỉ giữ cổng 0, gộp vào cùng kernel sinh đáp án của ID-Query.

## 1. Phương pháp nào thực sự khác các hướng đã thất bại

Ba họ hướng đã thất bại hoặc bị người dùng chê là: can thiệp nội tại (IIT), tín hiệu huấn luyện (dữ liệu cặp, SFT, chưng cất), và thước đo (cặp đổi một cạnh). Thêm hai thứ đã có và bị chê là độ phức tạp thấp: hệ bộ-đọc-cộng-luật trên văn bản, và ba cổng dữ liệu bảng thật (CRB, CauSciBench, QRData). Ba cổng này hỏng vì vàng lấy từ mã tái lập của từng bài, trần chỉ 26 đến 29%, và sàn quy tắc đã đạt 61,1%.

| Mã | Bản chất | Khác các hướng hỏng? | Biến thể của bộ-đọc-cộng-luật? | Đạt mục tiêu mục 2? |
|---|---|---|---|---|
| J1-A ID-Query | LLM là nguồn tri thức thế giới, có thể sai, về hướng cạnh. Engine định danh chọn câu hỏi theo truy vấn X lên Y, dữ liệu có quyền phủ quyết | **Có.** LLM không đọc văn bản mà cung cấp tri thức bị dữ liệu ràng buộc. Không huấn luyện, không IIT, không phải thước đo | Không. Engine dùng lại được, nhưng vai trò của LLM và nguồn bằng chứng đều khác | **Có tiềm năng**, ở cả hai dạng ưu tiên: dùng tri thức phụ, và suy luận nhân quả trên bảng. Chân lý là ATE can thiệp chính xác tính từ CPD, tránh được kiểu hỏng của ba cổng trước |
| J1-B NC-Triage | LLM đề xuất thiết kế và biến kiểm soát âm, công cụ kiểm | Có về cơ chế | Không | **Không đo được.** Chỉ khoảng 3 hệ độc lập, nên bootstrap theo hệ không có công suất. Ở Lalonde mọi thiết kế đều bị bác (p dưới 1e−4), tức có nguy cơ thật là luôn từ chối. ARA (2607.21173) đã cho thấy kiểm đối kháng không tăng độ khớp số |
| J2-A SemDir | LoRA học tiên nghiệm ngữ nghĩa từ nhiều mạng, cộng vào BIC | Một nửa. Phần LoRA chính là họ "tín hiệu huấn luyện" đã hỏng | Không | Yếu. MiniLM chỉ chuyển giao 55,6% [52,7; 59,1]. Lợi trong mô phỏng chỉ có khi ρ từ 0,8 và n nhỏ. Bước hợp nhất đã có ở Kitson và Constantinou (2608.27472) |
| J2-B MEC-Post | Posterior chính xác trên các hướng hóa của thành phần chuỗi | Có, nhưng chỉ là một mô-đun | Không | Không làm riêng được. Chính J2 chỉ ra mâu thuẫn: cổng đòi ρ từ 0,75, còn lợi so với greedy chỉ có khi ρ từ 0,75 trở xuống |
| J3-A ASIR | Đọc đoạn văn thành đồ thị có dấu, rồi nhân dấu | **Không** | **Có, nguyên vẹn**: chỉ đổi bộ dữ liệu | Có thể hơn CoT, nhưng đúng là mẫu "độ phức tạp thấp" người dùng đã chê |
| J3-B NSR | Đọc truyện thành SCM Boolean, rồi liệt kê | **Không** | **Có** | Dữ liệu tự sinh, cùng điểm yếu với Round 90 |

Trả lời thẳng: chỉ J1-A thật sự khác về cơ chế mà vẫn có đường đo được cải thiện. J1-B khác nhưng không đo được. J3-A và J3-B là bộ-đọc-cộng-luật thay áo. J2-A là họ tín hiệu huấn luyện thay áo. J2-B là một mô-đun.

## 2. Phê bình độ mới

Ký hiệu: [đã mở] nghĩa là agent J đã mở nguồn. [chưa kiểm] nghĩa là lấy từ trí nhớ của người đánh giá, phải mở trước khi trích.

**J1-A ID-Query.** Có ba tiền lệ đã mở mà J1 trích: Long và cộng sự (2307.02390) hỏi LLM hướng cạnh trong CPDAG và sửa bằng nhất quán; Vashishtha và cộng sự (2310.15117) dùng truy vấn bộ ba, 8B dùng được; Clivio và cộng sự (2502.13132) học khi nào tin chuyên gia. J1 bỏ sót hai tiền lệ mà J2 đã mở. Một là BLANCE của Verma và cộng sự (2506.16234, TMLR 2026), làm active querying theo thông tin với tiên nghiệm LM có nhiễu trên PAG. Hai là Zanna và Sano (2503.17569), chấm truy vấn theo thông tin. Ngoài ra còn một mảng không dùng LLM mà J1 không nhắc, gồm thiết kế can thiệp hướng tới một đại lượng đích thay vì cả đồ thị: Agrawal và cộng sự 2019 (ABCD-Strategy) và Toth và cộng sự 2022 (Active Bayesian Causal Inference, NeurIPS) [chưa kiểm cả hai]. Lý thuyết nền (IDA của Maathuis và cộng sự; tiêu chí điều chỉnh tổng quát trên CPDAG và MPDAG của Perković và cộng sự) [chưa kiểm] là chuẩn, không phải đóng góp.

Mức tuyên bố chấp nhận được: "chọn câu hỏi cho một mô hình mở 8B đến 14B theo hệ quả định danh của một truy vấn cụ thể, có quyền phủ quyết của dữ liệu, kèm chứng chỉ truy ngược lỗi; đánh giá bằng ATE can thiệp chính xác trên các mạng chuyên gia ít nổi tiếng, có kiểm soát ghi nhớ". Không được tuyên bố mới về active querying, về LLM làm chuyên gia sai được, hay về định danh trên CPDAG. Nếu BLANCE đã chọn truy vấn theo thông tin về estimand chứ không về đồ thị (phải mở bản HTML để kiểm), phần mới chỉ còn: mô hình mở, mạng chưa thấy, giao thức chống ghi nhớ, và chứng chỉ. Đó là mức workshop cộng một chương luận văn, chưa phải A*. **Việc 0 của pilot là mở BLANCE.**

**J1-B NC-Triage.** MENTOR (medRxiv 2026) [đã mở] đã dùng LLM đề cử biến kiểm soát âm. Hiệu chỉnh thực nghiệm bằng biến kiểm soát âm của OHDSI [chưa kiểm] đã có từ lâu. Phần mới còn lại là hiệu chỉnh độ chệch bằng gieo rồi khôi phục cộng chỉ số AURC, mỏng và không có công suất.

**J2-A SemDir.** Đông người làm: ILS-CSL, Darvariu, Takayama, MosaCD (2509.23570, GPT-4o-mini, F1 0,87 đến 0,93 trên bnlearn), Kitson và Constantinou (26 mạng, +0,056 F1), CARE (2511.16016) [đã mở]. Phần mới chỉ là SFT tách theo họ mạng trên bnrep với mô hình 8B. Mức chấp nhận: giao thức đánh giá, không phải phương pháp.

**J2-B MEC-Post.** Long, MosaCD, Baldo và cộng sự (2412.14019) đã có. Không tuyên bố gì riêng.

**J3-A ASIR.** Causal-Audit (Findings ACL 2026) đã làm đồ thị cộng kiểm cạnh cộng gộp theo đường trên WIQA ở 7B đến 8B (số lấy từ khảo sát trước, chưa mở lại). Phần mới chỉ là "đọc một lần cho cả đoạn" và "đáp ứng liều theo độ dài đường". Đó là kỹ thuật, không phải đóng góp phương pháp.

**J3-B NSR.** Khoảng trống có thật (CausalNarrative 2612.07472, chưa kiểm). Nhưng cơ chế là Logic-LM, LINC, hoặc bộ-đọc-cộng-luật áp vào truyện, trên dữ liệu tự sinh. Hội đồng sẽ coi đây là bộ đánh giá tự dựng.

## 3. Chọn một phương pháp: ID-Query trên bnrep, ghép posterior cục bộ

### 3.1 Cấu hình đầu tư

Gồm hai thành phần, không hơn.

1. **ID-Query** (J1-A mục 3.2): PC hoặc hill-climbing có bootstrap tạo CPDAG; engine IDA và tiêu chí điều chỉnh đưa ra tập hiệu ứng khả dĩ; bộ chọn câu hỏi theo truy vấn (X, Y) với ngân sách B; LLM trả lời m mẫu, hỏi theo bộ ba; luật Meek, rồi phủ quyết bằng dữ liệu; cuối cùng là chứng chỉ.
2. **Posterior chính xác cục bộ** (J2-B), chỉ trên các thành phần chuỗi kề X. Nó thay việc định hướng tham lam từng cạnh bằng phân phối trên các hướng hóa hợp lệ. Mô phỏng của J2 cho +7,1 điểm so với greedy ở ρ = 0,6 và +4,2 ở ρ = 0,7, đúng vùng mà 8B trên tên lạ nhiều khả năng rơi vào. Ở ρ từ 0,8, thành phần này gần như không thêm gì (+2,1), nên ablation tự cho biết nó có cần hay không.

Không đưa LoRA của SemDir vào. Đó là họ tín hiệu huấn luyện, và chưa có tín hiệu chuyển giao (55,6%).

### 3.2 Lý do định lượng

**Cỡ mẫu và công suất.** Tôi đo trên CPDAG vàng của 216 mạng bnrep (159 họ), với tiêu chí bảo thủ: X không có cạnh vô hướng nào kề X. Kết quả: 14065 truy vấn (X, Y), trong đó Y là hậu duệ của X. 8212 truy vấn (58,4%) định danh được từ CPDAG, còn **5853 truy vấn (41,6%) chưa định danh**, nằm ở 157 mạng thuộc 116 họ. Số cạnh vô hướng kề X có trung vị 2 và p90 là 5, nên B từ 2 đến 5 câu hỏi là đủ, so với hỏi cả đồ thị. Khoảng 29,6% tên nút là viết tắt (C, FPR, DAM, GRO). Sau khi lọc mạng có ít nhất 80% tên có nghĩa, còn **151 mạng, 111 họ, 4214 truy vấn chưa định danh, ở 84 họ**.

Ước lượng công suất: lấy khoảng 40 họ làm tập kiểm niêm phong, và giả định độ lệch chuẩn của hiệu số theo họ khoảng 20 điểm (chưa đo). Khi đó sai số chuẩn khoảng 3,2 điểm, nên hiệu +10 điểm phát hiện được với công suất khoảng 0,85 khi bootstrap theo cụm họ. So sánh với các phương án khác: WIQA có 118 đoạn và nhãn nhiễu; NC-Triage có khoảng 3 hệ, công suất gần bằng 0; Sachs chỉ là một hệ.

**Cảnh báo về con số 41,6%.** Tiêu chí "X không có cạnh vô hướng" là quá khắt khe, nên nó **thổi phồng** chỗ trống. Theo tiêu chí điều chỉnh tổng quát (tính amenable của Perković), cộng với phép kiểm "mọi tập cha IDA cho cùng hiệu ứng", sẽ có thêm truy vấn giải được mà không cần LLM. Phân bố theo mạng cũng lưỡng cực: trung vị 63%, tứ phân vị từ 0 đến 100%. Đây đúng là cái bẫy "sàn quá cao" của CRB-G3, vì vậy nó là cổng C0.

**Chi phí GPU.** Theo nguyên tắc chạy một lần rồi lưu: hỏi mọi cạnh vô hướng hoặc kém ổn định trong CPDAG học được của các mạng kiểm, hai thứ tự hiển thị, ba chế độ tên (gốc, đồng nghĩa, xáo), m = 5. Tổng khoảng 2 đến 3 triệu token, dưới 1,5 giờ cho Qwen3-8B trên 2×T4. Cổng 0 của J2-A nằm luôn trong kernel này. Baseline PoT và CoT thinking chọn tập điều chỉnh thêm khoảng 1 giờ. Nhân bản ở Qwen3-14B AWQ hoặc Llama-3.1-8B thêm khoảng 2 giờ. **Tổng dưới 5 giờ GPU**, mọi ablation chạy trên CPU. Rẻ hơn ASIR (khoảng 14 giờ) và SemDir (6 đến 8 giờ).

**Rủi ro tái thất bại như ba cổng trước.** Thấp hơn hẳn ở khâu vàng: ATE can thiệp tính chính xác từ CPD bằng do-calculus trên mạng đã biết, không phụ thuộc mã tái lập của bài nào. Trần của engine bằng 100% theo cấu tạo khi CPDAG đúng. Rủi ro còn lại chuyển sang hai chỗ, mục 5.

**Điều phải nói thẳng (mục 3d).** bnrep là bán tổng hợp: đồ thị và CPD do chuyên gia công bố, nhưng dữ liệu lấy mẫu từ CPD. Đó không phải dữ liệu bảng thật. Sachs có can thiệp chỉ là một ca minh họa dữ liệu thật và đã bị nhớ, không phải bằng chứng. Chân lý vẫn đến từ mô hình đã biết, tốt hơn ba cổng trước nhưng chưa phải "dữ liệu thật thứ hai".

### 3.3 Bỏ ngay

1. J3-B: dữ liệu tự sinh, cùng cơ chế cũ.
2. J3-A: cơ chế cũ, có tiền lệ Causal-Audit, nhãn nhiễu, khoảng 14 giờ GPU.
3. J1-B: khoảng 3 hệ nên không có công suất, có nguy cơ luôn từ chối, có tiền lệ MENTOR.
4. Phần LoRA của J2-A.
5. J2-B như một bài riêng.

## 4. Pilot tối thiểu

### 4.1 Thứ tự cổng

| Bước | Loại | Nội dung | Luật dừng (đăng ký trước) |
|---|---|---|---|
| V0 | đọc | Mở BLANCE (2506.16234), ABCD-Strategy, ABCI, và Perković về MPDAG. Ghi mức độ mới còn lại | Nếu BLANCE đã chọn truy vấn theo estimand cho một mô hình mở thì hạ mục tiêu xuống workshop cộng chương luận văn, không dừng |
| V1 | dữ liệu | Kiểm giấy phép bnRep (gói R và kho GitHub của Leonelli, chưa kiểm) và giấy phép phân phối qua pgmpy/HF. Lưu cache pickle CPD một lần, vì HF trả 429 khi tải ẩn danh. Đóng băng tách theo họ: khoảng 40 họ kiểm niêm phong, phần còn lại để dev và chọn ví dụ mẫu | Giấy phép cấm dùng cho nghiên cứu thì dừng |
| C0 | CPU | Sàn: trên CPDAG vàng của các mạng sau lọc tên, tính tỉ lệ truy vấn giải được theo tiêu chí điều chỉnh tổng quát và theo phép kiểm "mọi tập cha IDA cho cùng ATE" (cần CPD) | Dừng nếu dưới 15% truy vấn hoặc dưới 50 họ còn nhập nhằng thật |
| C1 | CPU | Trần có dữ liệu hữu hạn: chạy PC và hill-climbing ở n = 1000 và 5000 trên khoảng 60 mạng phân tầng theo họ. So ID-Query với oracle trả lời đúng (ε = 0) với data-only IDA trên tỉ lệ tập điều chỉnh hợp lệ và sai số ATE | Dừng nếu lợi của oracle dưới +10 điểm, vì khi đó lỗi do dữ liệu (v-structure giả, cạnh bắt buộc sai) lấn át và LLM không còn tác dụng |
| C2 | CPU | Mô phỏng oracle có nhiễu: ε từ 0,1 đến 0,4, gồm cả **lỗi cố định theo cạnh** (cả m mẫu đều sai cùng chiều, mô phỏng lỗi có hệ thống của LLM). So chọn theo engine, B ngẫu nhiên, hỏi tất cả, greedy kiểu MosaCD và posterior cục bộ. Suy ra ρ* là độ chính xác hướng tối thiểu để H1 đạt | Dừng nếu ρ* trên 0,85, vì 8B trên tên lạ khó đạt mức đó |
| G0 | GPU, dưới 1,5 giờ | Qwen3-8B sinh đáp án cho mọi cạnh cần hỏi, ba chế độ tên, hai thứ tự, m = 5, kèm probe ghi nhớ (cho tên mạng và k cạnh, đòi phần còn lại) và baseline PoT/CoT. Lưu `.gz` | Đạt nếu ρ trên cạnh cần hỏi ở họ kiểm có cận dưới khoảng tin cậy từ ρ* |
| A1 | CPU | Toàn bộ chính sách, ablation và H1 đến H5 trên đáp án đã lưu | Theo H1 |
| G1 | GPU, khoảng 2 giờ | Nhân bản ở họ thứ hai (Llama-3.1-8B hoặc Qwen3-14B AWQ) và chạy niêm phong | Chỉ chạy khi A1 đạt H1 |

### 4.2 Đối chứng cùng chi phí bắt buộc

Mọi đối chứng dùng cùng mô hình, cùng ngân sách gọi B × m, trừ những dòng ghi khác.

1. **Data-only**: PC hoặc HC, rồi lấy trung vị IDA, và quy tắc "điều chỉnh mọi biến không phải hậu duệ". Không gọi LLM. Đây là sàn.
2. **B cạnh ngẫu nhiên × m mẫu**: tách tác dụng của việc chọn câu hỏi khỏi tác dụng của bỏ phiếu.
3. **Hỏi mọi cạnh, mỗi cạnh một mẫu, khớp token**; và hỏi mọi cạnh với m = 5 như một cận trên tốn kém hơn.
4. **Greedy kiểu MosaCD** với 8B ở ngân sách B.
5. **Trộn 50/50 kiểu Kitson và Constantinou** với cùng đáp án đã lưu.
6. **LLM-only**: CoT thinking chọn tập điều chỉnh từ tên biến; PoT viết mã causal-learn hoặc DoWhy trên bảng, tự nhất quán khớp token.
7. **Oracle**: đáp án đúng, làm cận trên.

Luận điểm đăng ký là **hiệu quả theo ngân sách cộng chứng chỉ**, không phải độ chính xác thô khi ngân sách không giới hạn. Nếu hỏi mọi cạnh với m = 5 đã bằng ID-Query, phải ghi đúng như vậy.

### 4.3 Giả thuyết và ngưỡng đề nghị đăng ký (REVIEW.md, Round 96)

Các số dưới đây tính trên các truy vấn chưa định danh theo C0, tập kiểm niêm phong khoảng 40 họ, n = 1000, khoảng tin cậy 95% bootstrap theo họ. Luôn báo kèm sàn data-only và báo riêng theo n và theo mạng.

1. **H1**: ID-Query ở B = 4 đạt tỉ lệ tập điều chỉnh hợp lệ (kiểm bằng d-separation trên đồ thị thật) cao hơn data-only ít nhất +10 điểm, và cao hơn max(đối chứng 2, 3 khớp token, 4) ít nhất +5 điểm; cận dưới của cả hai hiệu số lớn hơn 0.
2. **H2**: sai số tương đối trung vị của ATE (so với do-calculus trên CPD) giảm ít nhất 20% so với data-only.
3. **H3** (tri thức, không phải may mắn): ở chế độ tên bị xáo, lợi giảm còn không quá +2 điểm. Cổng an toàn không làm tệ hơn data-only quá 1 điểm.
4. **H4** (ghi nhớ): lợi trên các họ ít nổi tiếng không nhỏ hơn 0,5 lần lợi trên sáu mạng bnlearn nổi tiếng. Các mạng bị probe gắn cờ ghi nhớ báo riêng.
5. **H5** (thành phần ghép): posterior cục bộ hơn greedy ít nhất +3 điểm về hướng trên cạnh kề X khi ρ đo được không quá 0,75. Nếu ρ lớn hơn 0,75 thì H5 không áp dụng và thành phần này bị bỏ khỏi bài.
6. **H6** (kiểm toán, mô tả): ít nhất 70% ca sai truy ngược được về một đáp án LLM nằm trong chứng chỉ.

**Điều kiện đóng hướng**: H1 không đạt ở cả hai họ mô hình, hoặc đối chứng 2 (B cạnh ngẫu nhiên) đạt ngang ID-Query. Khi đó việc chọn câu hỏi không có tác dụng và chỉ còn tác dụng của bỏ phiếu.

### 4.4 Việc phải kiểm trước

1. bnRep: giấy phép (chưa kiểm), số mạng có CPD đầy đủ (agent J2 tải được 230 mạng), cache cục bộ.
2. Rò rỉ: bnrep là các mạng đã công bố trong bài báo, nên có thể đã nằm trong dữ liệu tiền huấn luyện. Phải có probe hoàn thành danh sách cạnh và nhánh đồng nghĩa. Nhánh xáo tên chỉ cho biết mô hình có dùng tên hay không, nó không kiểm soát ghi nhớ.
3. Họ trùng: agropastoral1 đến 5, algal1 và 2, soilliquefaction2 đến 4. Tách theo họ, đã có quy tắc bỏ số cuối tên.
4. Sachs có can thiệp (`sachs.interventional.txt.gz`) chỉ dùng làm ca minh họa, ghi rõ là đã bị nhớ.

## 5. Hai rủi ro chết người và phép thử CPU rẻ nhất

**Rủi ro 1: sàn quá cao.** Phần lớn truy vấn đã định danh được nhờ tiêu chí điều chỉnh tổng quát, hoặc vì mọi tập cha cho cùng ATE, nên LLM không có việc để làm. Đây là kiểu hỏng G3 của CRB.
- Phép thử: cổng C0, chạy trên `graphs_all.pkl` cộng CPD, chỉ cần CPU, khoảng nửa ngày.
- Đã có một nửa số liệu: theo tiêu chí bảo thủ còn 41,6%, sau lọc tên còn 4214 truy vấn ở 84 họ. Con số thật chắc chắn thấp hơn.
- Ngưỡng dừng: dưới 15% truy vấn hoặc dưới 50 họ.

**Rủi ro 2: lỗi dữ liệu lấn át.** Ở n hữu hạn, phần lớn cạnh sai hướng là cạnh bắt buộc do v-structure giả. J2 mục 3.2 ghi: alarm n = 1000 có 14,7 trên 16,7 cạnh sai hướng là cạnh bắt buộc; insurance n = 500 thiếu 28 trên 52 cạnh. ID-Query chỉ hỏi cạnh vô hướng nên không sửa được loại lỗi này, và quyền phủ quyết lại tin vào chính các v-structure sai đó.
- Phép thử: cổng C1, so oracle ID-Query với data-only, khoảng một ngày CPU.
- Nếu thất bại, phương án sửa duy nhất được phép thử là cho LLM chất vấn các v-structure có độ ổn định bootstrap thấp, làm thành một nấc trong C1. Nấc đó phải qua cổng +10 điểm của chính nó.

**Rủi ro thứ ba (cần GPU nhưng rẻ):** ρ của 8B trên tên lạ, với lỗi tương quan. C2 cho ngưỡng ρ*, G0 đo ρ thật. MiniLM đạt 55,6%, Kitson và Constantinou báo LLM thương mại đạt 96%. 8B nằm ở đâu thì chưa ai đo.

## 6. Kết luận

**Sửa rồi đi tiếp**: ID-Query trên bnrep, ghép posterior cục bộ; bỏ J3-A, J3-B, J1-B và phần LoRA của J2-A.

Ba việc đầu tiên, đều trên CPU:
1. V0 và V1: mở BLANCE, ABCD và ABCI để chốt mức độ mới; kiểm giấy phép bnRep và cache CPD.
2. C0: sàn theo tiêu chí điều chỉnh tổng quát và theo IDA trên CPDAG vàng sau lọc tên.
3. C1 và C2: lợi của oracle khi dữ liệu hữu hạn, và mô phỏng lỗi cố định theo cạnh để ra ρ*. Đăng ký H1 đến H6 với ρ* vào `REVIEW.md` trước G0.

Mức sẵn sàng A* nếu mọi thứ đạt: trung bình. Phần mới bị giới hạn bởi BLANCE và mảng thiết kế can thiệp hướng đích. Dữ liệu là bán tổng hợp. Nếu muốn đạt A* cần thêm một hệ dữ liệu thật có chân lý can thiệp, ngoài Sachs. Dù vậy đây là hướng duy nhất trong sáu hướng vừa khác cơ chế cũ, vừa có công suất, vừa có vàng chính xác.
