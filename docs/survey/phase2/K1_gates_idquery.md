# K1: cổng CPU của ID-Query trên bnrep (V0, V1, C0, C1, C2)

Ngày 18/12/2026. Người thực hiện: agent kỹ sư (sonnet), theo `docs/EVAL_5_proposal_J.md` mục 4.1, ngưỡng không đổi. Không chạy GPU, không dùng token Kaggle. Mã ở `tools/gate_idq/`, số liệu từng bản ghi ở `tools/gate_idq/results/` (nén, dưới 2,5 MB), cache CPD ở scratchpad của phiên và không commit.

**Kết luận.** V0, V1, C0 và C1 qua. C2 dừng: độ chính xác hướng tối thiểu ρ* để H1 đạt là 0,92 (trung bình bốn cấu hình), cao hơn ngưỡng 0,85, và nhánh thứ hai của H1 (hơn đối chứng cùng chi phí ít nhất +5 điểm) không đạt ngay cả khi oracle không nhiễu. Không chạy G0. Phương án rẽ nhánh ở mục 6.

## 1. V0: mức độ mới còn lại (chỉ ghi điều đã mở trang)

1. BLANCE (2506.16234v2, TMLR 2026, đã mở bản HTML đầy đủ). Câu hỏi được chọn bằng điểm kiểu UCB trên từng cạnh PAG: entropy histogram đáp án LM, độ gần ngưỡng đưa vào tri thức nền, và thưởng khám phá (phụ lục D.1, công thức A5). Điểm không phụ thuộc truy vấn (X, Y). LM thử: GPT-3.5, GPT-4.1 nano, Llama-3.1-8B, Qwen3-4B; dữ liệu Earthquake, Asia, Child, Alarm và hai bảng người dùng. Có ước lượng tham số và SID, nhưng truy vấn chọn theo đồ thị, không theo estimand.
2. ABCD-Strategy (1902.10347, đã mở trang tóm tắt): thiết kế thực nghiệm Bayes cho khám phá có đích, đích là một hàm của đồ thị như tập hậu duệ của một nút; dùng can thiệp, không dùng LLM.
3. ABCI (2206.02063, đã mở trang tóm tắt): suy luận nhân quả chủ động nhắm theo truy vấn (đồ thị hoặc một hiệu ứng), không cần đồ thị đầy đủ; dùng can thiệp, không dùng LLM.
4. Perković và cộng sự, tiêu chí điều chỉnh tổng quát (1606.06903, đã mở trang tóm tắt): đầy đủ và đúng cho DAG, MAG, CPDAG, PAG; là nền, không là đóng góp. Về MPDAG chỉ thấy tiêu đề 2507.15842 (Identifying Conditional Causal Effects in MPDAGs), chưa mở; các bài MPDAG khác của Perković: chưa kiểm.
5. Phần mới còn lại về mặt lý thuyết: chọn câu hỏi định hướng theo hệ quả định danh của một truy vấn cụ thể, cho LLM mở cỡ 8B đến 14B, trên mạng chưa thấy. BLANCE không chọn theo estimand nên luật hạ mục tiêu của EVAL_5 không bị kích hoạt.
6. C2 (mục 5) cho thấy ở B = 4 việc chọn câu hỏi theo engine không tăng độ chính xác so với hỏi mọi cạnh trong thành phần chuỗi của X hoặc greedy trong thành phần đó; phần mới còn lại chủ yếu là hiệu quả chi phí và chứng chỉ.

## 2. V1: giấy phép và đóng băng tách theo họ

Giấy phép, kiểm ngày 18/12/2026. Gói R bnRep 0.0.6 (CRAN, công bố 26/10/2025, tác giả Manuele Leonelli, trích dẫn doi:10.1016/j.neucom.2025.129502): `License: MIT + file LICENSE`, `LICENSE` ghi YEAR 2024, COPYRIGHT HOLDER bnRep authors (nguồn: trang CRAN `DESCRIPTION` và `LICENSE`). Kho GitHub `manueleleonelli/bnRep` không mở được trong phiên này (không có quyền GitHub), nên chưa kiểm trực tiếp. Bản phân phối `pgmpy/example_models` trên Hugging Face không khai báo trường giấy phép (API trả `license: null`, sửa lần cuối 26/03/2026). Giấy phép MIT cho phép dùng trong nghiên cứu; bản quyền của từng mạng gốc nằm ở bài báo nguồn và chưa kiểm từng mạng. Kết luận: không cấm nghiên cứu, tiếp tục; luận văn phải trích dẫn bnRep và ghi rõ mạng lấy qua pgmpy.

Dữ liệu: 240 mạng sau khi bỏ `bnrep/transport` trùng đồ thị bnlearn, trong đó 226 mạng rời rạc có CPD tải được (19 mạng liên tục lỗi `Cardinality is not defined`, chỉ giữ đồ thị từ cache cũ). Họ là tên mạng bỏ chữ số cuối. Lọc tên: giữ mạng có ít nhất 80% tên nút "có nghĩa" (có từ chữ cái dài từ 4 ký tự và có nguyên âm; `nets.meaningful`) và ít nhất 5 cạnh. Còn **136 mạng, 98 họ** (EVAL_5 ước 151 mạng, 111 họ với quy tắc lọc khác). Tách theo họ, seed 20261218, `tools/gate_idq/split.json`: **40 họ niêm phong** (45 mạng, ngẫu nhiên trong họ bnrep), **52 họ dev** (81 mạng), **6 họ bnlearn** (10 mạng, đồ thị nổi tiếng, báo riêng cho H4). C1 và C2 chỉ chạy trên dev; tập niêm phong chỉ được dùng để đếm cấu trúc ở C0 (không chạy bộ học, không gọi LLM).

## 3. C0: sàn, tỉ lệ truy vấn chưa định danh

Truy vấn là mọi cặp (X, Y) với Y là hậu duệ thật của X. Ba thước đo, cả ba trên CPDAG vàng:

- bảo thủ: X có ít nhất một cạnh vô hướng (cách đếm của EVAL_5);
- tổng quát: không tồn tại tập điều chỉnh hợp lệ theo tiêu chí điều chỉnh tổng quát của Perković 2017. Cài đặt: không amenable, hoặc tập Adjust(X, Y) = PossAn(X ∪ Y) \ Forb không hợp lệ ở ít nhất một trong 30 DAG lấy mẫu ngẫu nhiên từ MEC (kiểm tiêu chí điều chỉnh trên DAG). Lấy mẫu chỉ có thể làm lộ vi phạm nên đây là cận dưới của nhập nhằng; toàn bộ ca nhập nhằng hóa ra là không amenable (3654 ca) chứ không phải tập không hợp lệ;
- IDA có CPD: với mọi tập cha khả dĩ của X trong CPDAG (cục bộ, mỗi tập được kiểm bằng định hướng cộng Meek R1 đến R4), tính ATE chính xác bằng suy diễn chính xác (variable elimination tự viết, đã kiểm trùng do-calculus trên cắt cạnh), ATE = P(Y = trạng thái 0 | x = 1, điều chỉnh) trừ P(Y = trạng thái 0 | x = 0, điều chỉnh); nhập nhằng nếu khoảng cách max trừ min giữa các tập cha là ít nhất 0,02 (báo thêm 0,01 và 0,05). Chỉ chạy trên tập con 106 mạng rời rạc có tối đa 60 nút (80 họ).

Với mỗi mạng lấy tối đa 150 truy vấn nhập nhằng (có trọng số bù); truy vấn của X không có cạnh vô hướng được tính là định danh được (tập cha duy nhất). Sáu mạng trên 150 nút (munin, andes) bị loại khỏi mẫu số vì chiếm 59 970 trong 70 846 truy vấn và không dùng được ở các cổng sau. Mẫu số: 130 mạng, 96 họ, 10 876 truy vấn.

| nhóm | thước đo | tỉ lệ không định danh [CI95 bootstrap theo họ] | truy vấn | mạng | họ |
|---|---|---|---|---|---|
| tất cả (≤150 nút) | bảo thủ | 43,4% [34,8; 53,2] | 10 876 | 130 | 96 |
| tất cả | tổng quát | 39,1% [30,7; 49,0] | 10 876 | 130 | 96 |
| tất cả | IDA, chênh ≥ 0,01 | 29,2% [20,4; 39,2] | 6 198 | 106 | 80 |
| tất cả | IDA, chênh ≥ 0,02 | **25,3% [17,2; 35,0]** | 6 198 | 106 | 80 |
| tất cả | IDA, chênh ≥ 0,05 | 18,4% [12,4; 25,6] | 6 198 | 106 | 80 |
| dev | tổng quát | 43,5% [33,2; 56,7] | 6 492 | 81 | 52 |
| dev | IDA ≥ 0,02 | 24,0% [14,6; 36,5] | 4 128 | 71 | 47 |
| niêm phong | tổng quát | 34,8% [21,2; 53,8] | 3 121 | 45 | 40 |
| niêm phong | IDA ≥ 0,02 | 25,0% [12,2; 41,9] | 1 838 | 33 | 31 |
| bnlearn | tổng quát | 27,4% [16,1; 77,6] | 1 263 | 4 | 4 |

Số họ còn nhập nhằng thật. Theo tiêu chí tổng quát: 77 trên 96 họ có ít nhất một truy vấn nhập nhằng, 72 họ có từ năm truy vấn, 73 họ có từ 10% truy vấn. Theo IDA chênh ≥ 0,02: 60 trên 80 họ đánh giá được có ít nhất một truy vấn, 50 họ có từ năm truy vấn, 51 họ có từ 10% truy vấn; bỏ 2 họ bnlearn (hai họ này nằm trong số trên) còn **58** họ có ít nhất một truy vấn nhập nhằng thật (dev 34, niêm phong 24) và **48** họ có từ năm truy vấn, trên 78 họ bnrep đánh giá được. Trên tập niêm phong: tổng quát 33 trên 40 họ (29 họ từ năm truy vấn); IDA 24 trên 31 họ (18 họ từ năm truy vấn). Trung bình vi mô theo họ (mỗi họ một phiếu): tổng quát 50,6% (trung vị 47,1%, tứ phân vị 12 đến 100), IDA 38,2% (trung vị 29,4%, tứ phân vị 2 đến 73). Phân bố rất lưỡng cực giữa các họ.

Đối chiếu hai tiêu chí trên 2734 truy vấn có cả hai: không có truy vấn nào được tiêu chí tổng quát cho là định danh được mà IDA lại chênh ≥ 0,02 (0 mâu thuẫn, là kiểm tra đúng đắn của cài đặt); 1448 truy vấn nhập nhằng ở cả hai, 1084 truy vấn nhập nhằng đồ thị nhưng ATE chênh dưới 0,02 (hiệu ứng nhỏ hoặc các tập cha cho cùng số), 202 cả hai đều nhỏ.

**Verdict C0: qua** (ngưỡng đăng ký: dừng nếu dưới 15% truy vấn hoặc dưới 50 họ). Ba thước đo cho 18% đến 43%, cận dưới CI95 của thước đo chặt nhất là 17,2%, sát ngưỡng 15%. Số họ bnrep nhập nhằng thật là 58 (ít nhất một truy vấn nhập nhằng thật, cách đọc thường dùng làm verdict) hoặc 48 (từ năm truy vấn, cách đọc chặt, dưới ngưỡng 50) trên 78 họ đánh giá được; theo tiêu chí tổng quát là 77 trên 96 họ. Verdict qua dựa trên cách đọc thường. Hệ quả cho công suất: trên tập niêm phong chỉ khoảng 18 đến 24 họ có nhập nhằng thật đo được qua IDA, ít hơn 40 họ mà EVAL_5 giả định; khoảng tin cậy của hiệu ở H1 sẽ rộng hơn ước lượng sai số chuẩn 3,2 điểm.

## 4. C1: trần có dữ liệu hữu hạn

Thiết lập. 50 mạng dev, 34 họ (mạng rời rạc từ 4 đến 60 nút có ít nhất 3 truy vấn nhập nhằng thật, tức tổng quát nhập nhằng và IDA chênh ≥ 0,02; ít hơn mục tiêu khoảng 60 mạng vì điều kiện này), 744 truy vấn (tối đa 40 mỗi mạng). PC-stable (G², alpha 0,01, độ sâu 3) và hill-climbing BIC (tối đa 4 cha) tự viết bằng numpy, ba hạt giống dữ liệu, n = 1000 và 5000. Học CPDAG; mỗi chính sách chọn một tập điều chỉnh; hợp lệ được kiểm bằng tiêu chí điều chỉnh của Perković trên **DAG thật**; sai số ATE là sai số tuyệt đối so với ATE tính chính xác từ CPD.

- DO_ida: data-only, chọn tập cha IDA có ATE ước lượng là trung vị trên CPDAG học được.
- DO_nd: data-only, điều chỉnh mọi nút không phải hậu duệ khả dĩ của X trong CPDAG học được.
- Sàn data-only là max của hai chính sách trên mỗi cấu hình (cách đọc chặt nhất của EVAL_5 mục 4.2).
- O3: ORACLE đúng mọi cạnh vô hướng trong thành phần chuỗi của X (hướng thật, hoặc "không có cạnh" thì xóa), Od: chỉ hướng, Ov: Od có quyền phủ quyết của dữ liệu (bỏ qua đáp án tạo v-structure mới hoặc chu trình).

Tỉ lệ tập điều chỉnh hợp lệ (%), trung bình theo họ, [CI95 bootstrap theo 34 họ]:

| bộ học | n | DO_ida | DO_nd | sàn | O3 | O3 − sàn | Od − sàn | Ov − sàn |
|---|---|---|---|---|---|---|---|---|
| PC | 1000 | 43,1 [35; 52] | 11,2 [5; 20] | 43,1 | 50,9 [42; 61] | +7,8 [+3; +14] | +7,8 | +7,7 |
| PC | 5000 | 46,0 [36; 56] | 23,2 [13; 34] | 46,0 | 58,1 [47; 69] | +12,1 [+7; +18] | +12,1 | +11,7 |
| HC | 1000 | 55,5 [47; 64] | 41,2 [30; 53] | 55,5 | 73,6 [65; 82] | +18,1 [+13; +24] | +17,1 | +17,1 |
| HC | 5000 | 54,2 [44; 65] | 50,7 [39; 63] | 54,2 | 73,4 [63; 83] | +19,2 [+12; +25] | +18,2 | +18,2 |

Trung bình bốn cấu hình: O3 − sàn = **+14,3**, Od − sàn = +13,8, Ov − sàn = +13,7 điểm. Sai số tuyệt đối ATE trung vị (DO_ida, DO_nd, O3): PC n = 1000 là 0,045, 0,061, 0,042; PC n = 5000 là 0,030, 0,038, 0,023; HC n = 1000 là 0,032, 0,035, 0,029; HC n = 5000 là 0,018, 0,017, 0,014. Lỗi cấu trúc trung bình mỗi bản ghi: cạnh thiếu (FN) 13,6 và 6,9 (PC), 11,1 và 6,4 (HC) ở n = 1000 và 5000; cạnh thừa dưới 2.

**Verdict C1: qua**, nhưng với ba lưu ý. (a) Điều kiện qua được hiểu là trung bình bốn cấu hình ≥ +10 (đặt trong mã trước khi xem kết quả, không ghi sẵn ở EVAL_5); nếu đọc chặt theo từng cấu hình thì C1 đã dừng ở PC n = 1000 (+7,8, dưới 10). Dù đọc cách nào, hướng vẫn dừng ở C2. (b) Trần tuyệt đối thấp: ngay cả oracle đúng mọi cạnh chỉ cho 51% đến 74% tập điều chỉnh hợp lệ, vì cạnh thiếu và cạnh bắt buộc sai hướng do dữ liệu, loại lỗi mà ID-Query không sửa (rủi ro 2 của EVAL_5 mục 5). (c) Ov ≈ Od ≈ O3 nên quyền phủ quyết của dữ liệu không làm hại khi đáp án đúng; chưa đo khi đáp án sai. Sàn mạnh hơn dự đoán: DO_ida đã đạt 43% đến 55% hợp lệ; DO_nd rất yếu ở PC (11% đến 23%) vì CPDAG của PC thiếu nhiều cạnh nên "không phải hậu duệ" chứa hậu duệ thật.

## 5. C2: oracle có nhiễu, suy ra ρ*

Thiết lập. Cùng 50 mạng, 744 truy vấn, một hạt giống dữ liệu, PC và HC, n = 1000 và 5000. Oracle nhiễu: mỗi cạnh có một cờ lỗi cố định (rút một lần cho mỗi bản lặp, tương quan hoàn toàn giữa mọi mẫu của cạnh đó, cờ dùng chung cho mọi chính sách để so sánh ghép cặp); đáp án sai là đảo hướng; cạnh không có thật bị trả lời "không có cạnh" với xác suất 1 − ε, ngược lại trả hướng ngẫu nhiên. ε ∈ {0; 0,1; 0,15; 0,2; 0,3; 0,4}, 6 bản lặp cho mỗi ε > 0; ngân sách B = 4 cạnh. Chính sách, tất cả cùng quyền phủ quyết của dữ liệu:

- engine: hỏi lần lượt cạnh kề X làm giảm nhiều nhất số tập cha khả dĩ (thích ứng sau mỗi đáp án);
- random-B: B cạnh ngẫu nhiên trong thành phần chuỗi của X;
- ask-all: mọi cạnh của thành phần, mỗi cạnh một lần, duyệt BFS từ X;
- greedy: cạnh có lan truyền Meek lớn nhất, chỉ tìm trong thành phần chuỗi của X (nên đã biết X, mềm hơn greedy kiểu MosaCD toàn đồ thị);
- posterior: engine chọn B cạnh không thích ứng, suy diễn MAP của tập cha trên 300 hướng hóa lấy mẫu (bản thô của J2-B, không phải posterior chính xác).

Lỗi cố định theo cạnh là kịch bản chặt: bỏ phiếu m = 5 không giúp. Với lỗi i.i.d. giữa các mẫu, bỏ phiếu m = 5 biến ε thành 0,058 (ε = 0,2), 0,163 (0,3), 0,317 (0,4); kịch bản đó nằm giữa ε = 0 và hàng cố định tương ứng, không cần mô phỏng riêng.

Trung bình bốn cấu hình (34 họ), tỉ lệ hợp lệ (%) và hiệu (điểm, [CI95 theo họ]):

| ε | ρ | engine | sàn | random-B | ask-all | greedy | posterior | engine − sàn (cần ≥ +10) | engine − max(random, ask-all, greedy) (cần ≥ +5) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1,00 | 64,0 | 49,9 | 59,6 | 64,2 | 63,5 | 62,3 | +14,2 [+9; +19] | −0,2 [−1; 0] |
| 0,10 | 0,90 | 58,6 | 49,9 | 54,4 | 58,7 | 58,2 | 55,6 | +8,7 [+5; +13] | −0,1 |
| 0,15 | 0,85 | 56,4 | 49,9 | 52,4 | 56,3 | 56,0 | 51,8 | +6,5 [+3; +10] | −0,1 |
| 0,20 | 0,80 | 54,6 | 49,9 | 50,1 | 54,5 | 54,4 | 48,8 | +4,7 [+1; +8] | 0,0 |
| 0,30 | 0,70 | 50,1 | 49,9 | 45,8 | 50,0 | 50,3 | 43,5 | +0,2 [−3; +3] | −0,2 |
| 0,40 | 0,60 | 45,6 | 49,9 | 42,0 | 45,6 | 45,9 | 38,1 | −4,3 [−8; −2] | −0,3 |

ρ* (nội suy tuyến tính theo ε) cho nhánh một của H1 (engine hơn sàn data-only ít nhất +10): **0,923** trung bình bốn cấu hình; theo cấu hình: PC n = 1000 không đạt ngay cả ở ε = 0 (+6,8), PC n = 5000 0,948 (+12,1 ở ε = 0), HC n = 1000 0,902, HC n = 5000 0,858 (+21,0 ở ε = 0). Nhánh hai của H1 (hơn max đối chứng cùng chi phí ít nhất +5): không đạt ở mọi ε và mọi cấu hình, vì ask-all và greedy ngang engine (chênh trong khoảng ±0,8 điểm) trong khi cả ba hơn random-B chỉ ở ε nhỏ (engine − random-B = +4,4 điểm ở ε = 0, +6 đến +12 ở HC, 0 ở PC). Posterior thô kém engine ở mọi ε (−1,8 đến −7,5 điểm), nên H5 không được ủng hộ; cần lưu ý đây là cài đặt xấp xỉ (lấy mẫu 300 hướng hóa, chọn câu hỏi không thích ứng), kết luận chưa đủ để bác posterior chính xác.

**Verdict C2: dừng** (ρ* = 0,92 trên 0,85 đã đăng ký). Dừng chỉ cần nhánh một của H1: ρ* = 0,923 trung bình và mọi cấu hình đều từ 0,858 trở lên, trên 0,85, trong khi 8B trên tên lạ có nhiều khả năng thấp hơn mức đó (chưa đo; Kitson và Constantinou báo 96% cho LLM thương mại). Ngoài ra nhánh hai của H1 (hơn max đối chứng cùng chi phí ít nhất +5) không đạt ngay cả ở ε = 0, vì ask-all và greedy ngang engine. Điều kiện đóng hướng của EVAL_5 mục 4.3 (random-B đạt ngang ID-Query) chưa đúng: engine hơn random-B +4,4 điểm trung bình ở ε = 0, +6 đến +12 ở HC, 0 ở PC. Cần đọc thận trọng: ở B = 4 phép thử không tách được việc chọn câu hỏi của engine khỏi việc hỏi toàn bộ thành phần chuỗi của X (trung vị 2, p90 5 cạnh vô hướng kề X nên B = 4 gần như hỏi hết), và greedy ở đây chỉ tìm trong thành phần chuỗi của X nên không phải greedy kiểu MosaCD không biết X. Vì vậy kết quả không chứng minh chọn câu hỏi vô ích, chỉ cho thấy nó không thêm độ chính xác ở ngân sách này.

## 6. Phương án rẽ nhánh

Trần của ID-Query nằm ở sai sót cấu trúc do dữ liệu (cạnh thiếu 6 đến 14 cạnh mỗi mạng, hướng bắt buộc sai) chứ không ở các cạnh vô hướng, và hỏi theo cạnh không hơn hỏi theo propagation. Nhánh ngắn đề nghị: đổi đơn vị câu hỏi từ cạnh sang nút, tức LLM chỉ phân loại mỗi biến V là trước hoặc sau X theo thứ tự thời gian và cơ chế (gán tầng), O(p) câu hỏi mỗi truy vấn, rồi điều chỉnh mọi biến được phân loại là không phải hậu duệ; tập này hợp lệ theo tiêu chí điều chỉnh bất kể độ chính xác của skeleton, nên bỏ qua đúng nút thắt mà C1 chỉ ra (DO_nd của PC chỉ 11% đến 23% hợp lệ). Cổng CPU rẻ trước khi xin GPU: mô phỏng phân loại nút có nhiễu ε từ 0,1 đến 0,4 (gồm lỗi cố định theo nút, ưu tiên lỗi làm một hậu duệ thật bị coi là tiền xử lý) trên đúng 50 mạng dev, so với sàn data-only ở mục 4, với ngưỡng cần đăng ký trước; dữ liệu vẫn có quyền phủ quyết qua kiểm định độc lập có điều kiện của X với từng nút bị gán tầng. Lưu ý đây gần với kỹ thuật tri thức nền theo tầng đã có tiền lệ (cần kiểm trước khi tuyên bố mới) và gần đối chứng "LLM chọn tập điều chỉnh từ tên biến" của EVAL_5 mục 4.2.

## 7. Hạn chế đã biết

Tập con có CPD đủ nhỏ (IDA): 106 mạng tối đa 60 nút; mạng liên tục (19) và mạng trên 60 nút chỉ có thước đo đồ thị. Tiêu chí tổng quát dùng 30 DAG lấy mẫu từ MEC nên là cận dưới của nhập nhằng. Tập cha cục bộ khớp lấy mẫu MEC ở 867 trên 868 trường hợp thử (một trường hợp tập cục bộ có thêm một tập chưa gặp trong 3000 mẫu). ATE định nghĩa trên cặp trạng thái 0 và 1 của X và trạng thái 0 của Y, sàn chênh 0,02 là chọn của người làm, báo thêm 0,01 và 0,05. PC và hill-climbing tự viết bằng numpy (không dùng pgmpy vì chậm gấp hàng chục lần ở 27 nút) và chưa đối chiếu với bản tham chiếu; PC đặt các cạnh thiếu nhiều hơn HC. C1 có 3 hạt giống dữ liệu, C2 có 1 hạt giống và 6 bản lặp nhiễu; cờ lỗi theo cạnh ở C2 được gieo theo (mạng, X), nên cùng một cạnh có thể mang cờ khác nhau giữa các X khác nhau của cùng mạng. Ước lượng ATE bằng đếm có hiệu chỉnh tầng, tầng thiếu một trong hai mức của X bị bỏ; sàn DO_nd chịu ảnh hưởng của kích thước tập điều chỉnh lớn (trung bình 9,9 biến so với 1,1 của DO_ida). Cả C1 và C2 dùng đáp án oracle mô phỏng, chưa có số liệu LLM thật nào. bnrep là bán tổng hợp (đồ thị và CPD từ bài báo, dữ liệu lấy mẫu), không phải dữ liệu bảng thật.

## 8. Tái lập

`python -I tools/gate_idq/make_split.py` (V1), `gate_c0.py results/c0_rows.json` rồi `agg_c0.py`, `gate_c1.py results/c1_rows.json.gz` rồi `agg_c1.py`, `gate_c2.py results/c2_rows.json.gz` rồi `agg_c2.py`. Cần cache CPD: `python -I load_cpds.py <đường dẫn>.pkl` (khoảng 3 phút, sau đó chỉnh `CPD_PKL` trong `nets.py`). Thời gian: C0 11 giây, C1 41 giây, C2 406 giây trên 4 nhân.
