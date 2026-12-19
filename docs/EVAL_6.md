# Đánh giá độc lập lần 6 (19/12/2026, agent opus, vai Area Chair, chỉ đọc và kiểm CPU)

Phạm vi đọc: CLAUDE.md, `docs/EVAL_3.md`, `docs/HUONG_DOT_PHA.md`, `docs/PAPER_OUTLINE.md`, `docs/KET_QUA_TONG_HOP.md`, REVIEW.md từ "Round 85 registration" đến hết (Rounds 85 đến 98). Ngoài phần đọc, tôi chạy ba phép kiểm CPU trên đầu ra đã lưu (`results/kaggle_out_R96_b`, `results/kaggle_out_R97_b`, `results/calm/*.json.gz`); không chạy GPU, không sửa file nào khác. Các con số mới trong file này đến từ ba phép kiểm đó và được đánh dấu là "kiểm CPU của EVAL_6".

## 0. Ba phát hiện mới từ kiểm CPU (đọc trước phần chấm điểm)

**Phát hiện 1: ATE-P và NDE-P có sàn 33% và lợi thế so với PoT tập trung ở câu hiệu ứng bằng 0.** Ở cả bốn tập CaLM P, đúng 33 trên 100 câu có đáp án vàng bằng 0 (|gold| < 0,001), tức không có đường có hướng từ biến điều trị tới biến kết quả, hoặc hiệu ứng triệt tiêu theo cấu trúc. Một hệ luôn trả lời 0 đạt 33%. Tách theo nhóm trên 400 câu:

| Mô hình, nhánh | Toàn bộ | Gold = 0 (n = 132) | Gold khác 0 (n = 268) | ATE-hard, gold khác 0 (n = 67) | NDE-hard, gold khác 0 (n = 67) |
|---|---|---|---|---|---|
| Qwen3-8B bộ đọc + engine | 91,5 | 93,9 | 90,3 | 98,5 | 76,1 |
| Qwen3-8B CoT | 58,5 | 75,0 | 50,4 | 65,7 | 38,8 |
| Qwen3-8B PoT | 59,0 | 17,4 | 79,5 | 95,5 | 67,2 |
| Llama bộ đọc + engine | 66,8 | 47,0 | 76,5 | 71,6 | 62,7 |
| Llama CoT | 43,3 | 43,9 | 42,9 | 62,7 | 31,3 |
| Llama PoT | 27,8 | 6,1 | 38,4 | 52,2 | 29,9 |

Hệ quả. Ở Qwen3-8B trên câu có hiệu ứng khác 0 của ATE-hard, PoT (95,5) và bộ đọc (98,5) gần như bằng nhau; phần lớn mức "+29 so với PoT" của Round 97 đến từ một phần ba số câu có hiệu ứng bằng 0, nơi chương trình của PoT vẫn tính ra một hiệu số khác 0 từ các xác suất được cho. Có hai cách đọc và bài phải nêu cả hai: đây đúng là chỗ định danh có giá trị (nhận ra rằng không có đường nhân quả là một phán đoán cấu trúc mà PoT bỏ qua), nhưng đó cũng là một tỉ lệ do bộ sinh CaLM cố ý đặt, nên độ lớn của lợi thế phụ thuộc vào thiết kế bộ dữ liệu. Trên câu có hiệu ứng khác 0, lợi thế thật của bộ đọc so với PoT ở Qwen3-8B chỉ còn ở NDE-hard (+8,9 điểm, chưa có khoảng tin cậy, n = 67).

**Phát hiện 2: con số post hoc 79,5% của Llama ở Round 97 bị thổi phồng có hệ thống và không được trích dẫn.** Bộ phân tích dung sai đổi danh sách xác suất trống thành hiệu ứng 0. Trong 118 đầu ra trống của Llama, 70 câu có gold bằng 0 (ở Qwen3-8B là 8 trên 28). Phép đổi này cho đúng miễn phí đúng nhóm câu mà mô hình bỏ trống nhiều nhất, nên 79,5 không phải ước lượng của năng lực đọc. Con số đăng ký 66,8 là con số duy nhất được dùng; đề nghị xóa 79,5 và 92,0 khỏi `KET_QUA_TONG_HOP.md` và mọi slide, hoặc ghi rõ là cận trên bị lệch.

**Phát hiện 3: CEI-B không bị nhóm câu dễ chi phối, nhưng sàn là 53,6% chứ không phải 50%.** 27 trên 400 câu có biến điều trị trùng biến kết quả và đều có gold "định danh được". Bỏ nhóm này (n = 373): bộ đọc Qwen3-8B 99,2, Llama 98,7; CoT 50,4 và 48,3; tỉ lệ "có" của gold 46,4%, nên luôn trả lời "không" đạt 53,6%. CoT của cả hai mô hình nằm dưới sàn hằng số, kết luận của Round 96 đứng vững.

**Lệch đọc ngưỡng ở H-97b.** Lời đăng ký viết "the better of CoT and PoT at most 70% on ATE-P hard and NDE-P hard", tức theo từng tập; chỉ vế hiệu số mới gộp hai tập. Verdict gộp cả vế đầu (60,5). Theo từng tập, CoT của Qwen3-8B ở ATE-hard là 72%, vượt 70, nên vế đầu của H-97b không đạt ở ô này. Vế hiệu số (+29,0 [+22; +36]) vẫn đạt. Cần sửa verdict Round 97 thành "H-97b đạt một phần" và ghi lệch này vào REVIEW.md.

## 1. Mục tiêu giai đoạn 2 đã đạt chưa: chấm từng điều kiện

| Điều kiện | Chấm | Bằng chứng và lý do |
|---|---|---|
| Mục 2.1: chỉ mô hình lớn hơn 7B | Đạt | Mọi Round 61 đến 98 dùng Qwen3-8B, Llama-3.1-8B, Granite-3.1-8B, Mistral-Nemo 12B, Phi-4 14B, Qwen3-14B AWQ. Không có kết luận mới nào từ mô hình nhỏ hơn. |
| Mục 2.2: causal LLM, dùng tri thức nhân quả để trả lời tốt hơn | Đạt | Hệ dịch sang đặc tả, engine định danh tính, LLM viết lời là đúng dạng "dùng engine nhân quả để trả lời tốt hơn". |
| Mục 2.3: cải thiện đo được so với baseline mạnh cùng chi phí, trên CLadder | Đạt | Round 79 đến 81 trên 1100 câu chưa từng dùng: hơn tự nhất quán m = 3 (+13,7 đến +18,1), PoT (+11,1 đến +14,6), RAG kèm tự nhất quán (+15,2 đến +20,9) ở bốn họ với 44 đến 63% token; hơn suy nghĩ đầy đủ của Qwen3-8B +11,1 [+8,6; +13,8] (Round 62) và +7,0 [+4,8; +9,2] trên tập kiểm chứng chéo, ở khoảng một phần ba số token. Không đạt ở Phi-4 (−0,5 so với PoT). |
| Mục 2.3 trên bộ thứ hai CaLM | Đạt có điều kiện | Rounds 92, 94, 96, 97: bộ đọc cộng engine hơn CoT 16 đến 60 điểm ở 10 trên 10 ô. Điều kiện: mọi CoT ở CaLM và E4a đều tắt thinking, nên với Qwen3-8B đó chưa phải baseline mạnh nhất; so sánh có engine và không có engine là ablation hơn là đối chứng cùng chi phí; số token sinh ra ở CaLM chưa được báo cáo (CSV chỉ giữ 400 ký tự đầu); ở P-task lợi thế so với PoT phần lớn nằm ở nhóm hiệu ứng bằng 0 (Phát hiện 1); ở IV của Qwen3-8B chỉ +16, dưới ngưỡng +20. |
| Mục 2.4 và 3c: không phải cải thiện quá dễ, có cơ chế và ablation | Đạt có điều kiện | Phần CLadder có nội dung nghiên cứu: engine định danh tổng quát, lớp quy ước, ablation thay engine bằng lời giải mẫu văn bản (+15,6, Round 69), thước đo cặp đổi một cạnh tách ba loại hệ thống. Phần CaLM thì yếu về mặt này: đồ thị được cho sẵn ở dạng "A causes D, …" và các lựa chọn ở dạng trường riêng, nên bước đọc gần như là sao chép định dạng; trần "bộ đọc hoàn hảo" của mọi cổng CPU chính là một parser tất định chạy trên các trường đó (97,7; 99; 94; 100). Ở đó đóng góp là engine, và kết luận "engine hơn CoT trên bài ký hiệu" là luận điểm đã biết (PAL, Logic-LM, CausalCoT). |
| Mục 3d: không tuyên bố tổng quát chỉ từ CLadder, cần bộ thứ hai | Đạt cho bộ thứ hai tổng hợp | CaLM độc lập với CLadder về định dạng, cỡ đồ thị (5 đến 20 đỉnh), thuật toán (ID đầy đủ ở CEI-B); BAS-B đã bị loại đúng vì trùng CLadder. |
| Mục 3d và 3e: bộ thứ hai trên dữ liệu thật | Chưa đạt | Ba cổng dữ liệu thật đều đóng: CausalReasoningBenchmark (AUC 0,513), CauSciBench thật (trần 29% với đặc tả vàng), QRData-CI (trần 26%). CaLM là tổng hợp và không thay được điều kiện này. Theo mục 3e đây là điều kiện giới hạn phạm vi tuyên bố, không phải cổng chặn kết luận. |
| Mục 3e: báo cáo trung thực với sàn, công suất, tách nhóm | Đạt có điều kiện | Tốt: sàn của thước đo cặp nêu rõ (0 và 25), khoảng bootstrap theo cụm câu chuyện, cặp niêm phong 1000 đến 1414 chấm một lần và xác nhận (Round 98: 98,1 và 98,8; SFT 67,5; dữ liệu cặp +20,2 [+12,3; +28,6]), kết quả âm ghi đủ. Thiếu: sàn 33% ở P-task chưa nêu, tách theo gold = 0 chưa làm, con số post hoc 79,5 lệch, H-97b đọc gộp trái lời đăng ký, sàn hằng số của CEI-B là 53,6 chứ không phải 50, tỉ lệ không trả lời của CoT BAS-C (20%) chưa kèm độ đúng trên câu đã trả lời (63%). Hầu hết các ô chính là một lần chạy (giải mã tham lam, nên phương sai hạt giống chỉ đáng kể ở các nhánh tinh chỉnh). |

## 2. Nội dung khoa học: đủ cho luận văn, chưa đủ cho A*

**Phần vững.** (1) Hệ engine trên CLadder: kết quả đăng ký trước, nhân bản trên bốn họ, đối chứng cùng hoặc nhiều chi phí hơn (tự nhất quán, PoT, RAG kèm tự nhất quán, thinking ở Qwen3). Đây là kết quả chính của luận văn. (2) Thước đo cặp đổi một cạnh E4a: nhãn khớp 1580/1580, giao thức niêm phong được tuân thủ, kết quả xác nhận trên 415 cặp chưa từng chấm. Nó tách ba loại hệ thống mà độ đúng CLadder không tách: CoT 9 đến 10% (dưới sàn ngẫu nhiên 25, tức không phản ứng với cạnh), SFT đầu cuối 64 đến 67,5% dù CLadder backadj 93 đến 96%, bộ đọc cộng rule 98 đến 99%. (3) Phát hiện về dữ liệu đối lập: +16,8 và +20,2 ở Qwen3-8B qua ba hạt giống và hai lát, không nhân bản ở Llama (+4,8 [−3,1; +13,2]). (4) Kết quả âm có kỷ luật: IIT hai lần thử theo luật dừng, tinh chỉnh bộ đọc không hơn prompting, K = 3 đối ứng kém hơn, ID-Query dừng ở cổng C2. (5) CEI-B: thuật toán ID đầy đủ (hedge criterion) với trần 100%, bộ đọc 98,8 và 99,2, CoT dưới sàn hằng số ở cả hai họ.

**Đánh giá tổng.** Đủ để viết luận văn thạc sĩ tự tin, với luận điểm chính là hệ engine trên CLadder cộng thước đo cặp như công cụ chẩn đoán. Chưa đủ cho A* main track: mọi bộ đều tổng hợp, phần CaLM là bài ký hiệu nơi bước đọc gần như tầm thường, baseline của bộ thứ hai không có thinking, và hiệu ứng dữ liệu cặp chỉ có ở một họ. Mức hợp lý là workshop của NeurIPS hoặc ICLR, hoặc một hội nghị chuyên đề, với thước đo cặp là đóng góp chính.

**Các đòn tấn công mạnh nhất, theo thứ tự nguy hiểm.**

1. "Bộ đọc chỉ là parser." Repo tự cung cấp bằng chứng: Round 85 dựng lại văn bản CLadder từ cấu trúc đã parse khớp 1580/1580, tức có parser tất định cho văn bản CLadder; ở CaLM, đồ thị và lựa chọn là chuỗi khuôn mẫu. Khi đó "bộ đọc cộng engine hơn CoT" thu về "solver ký hiệu hơn CoT trên bài ký hiệu". Phòng thủ có sẵn một phần: Round 90 cho thấy bộ đọc giữ 94,4 và 96,8% trên ba cách diễn đạt mới, nhưng ba cách đó do tác giả viết bằng luật, nên một regex mới cũng giải được. Phòng thủ đúng là câu viết lại tự do do một LLM khác sinh (thí nghiệm 4 bên dưới), và với CLadder là phần câu chuyện có xác suất bằng lời mà Round 61 đến 81 đã phải dịch. Cách đóng khung trung thực: ở CaLM đóng góp là engine quyết định, không phải bộ đọc.
2. "Baseline CoT quá yếu." Mọi CoT ở E4a và CaLM tắt thinking, trong khi Qwen3-8B có thinking và ở CLadder thinking là baseline mạnh nhất (78,7 so với 76,6). Đây là lỗ hổng cùng chi phí rõ nhất của phần mới, và kiểm được dưới 2 giờ GPU.
3. "Mọi dữ liệu đều tổng hợp." Không phòng thủ được bằng thí nghiệm rẻ; ba cổng thật đã đóng với lý do có số liệu. Chỉ có thể nêu trong tóm tắt và giới hạn phạm vi.
4. "Lợi thế ở P-task là tạo tác của tỉ lệ câu hiệu ứng 0." Phát hiện 1 cho thấy lời buộc tội này đúng một phần với PoT. Phòng thủ là báo cáo bảng tách ở mục 0, không cần GPU.
5. "Ví dụ mẫu lấy từ chính bộ dữ liệu." Ví dụ mẫu CaLM lấy từ tệp đầy đủ của cùng bộ (không nằm trong Lite), hai đến bốn mẫu mỗi họ. Đây là chi phí chú thích theo miền đã nêu ở Round 65, nhưng reviewer sẽ hỏi chuyển giao chéo bộ.
6. "Llama yếu ở FAS, IV và P-task." Đây là giới hạn thật: Llama 74 và 68 ở FAS, 73 và 84 ở IV, 66,8 ở P-task, đều do đọc sai lựa chọn hoặc bỏ trống xác suất. Tuyên bố cho FAS và IV phải giới hạn ở Qwen3-8B, như Round 95 đã ghi.
7. "Một lần chạy mỗi ô." Ít nguy hiểm vì giải mã tham lam và các khoảng tin cậy rộng hơn nhiều so với hiệu; chỉ quan trọng cho nhánh tinh chỉnh, nơi đã có ba hạt giống ở Qwen3-8B.

**Phòng thủ rẻ nhất.** Trên CPU, không tốn GPU: bảng tách gold = 0 và sàn 33% ở P-task; sửa verdict H-97b; bỏ con số 79,5; nêu sàn 53,6 của CEI-B; độ đúng CoT trên câu đã trả lời; đếm token sinh ra từ `raw_*.json` để có cột chi phí cho mọi ô CaLM. Dưới 2 giờ GPU: Qwen3-8B thinking ở CEI-B, BAS-C và E4a.

## 3. Kết luận: (a), mục tiêu đã đạt ở phạm vi hẹp, chuyển sang viết slide

Lý do chọn (a) chứ không phải (b): các điều kiện bắt buộc của mục 2 (mô hình trên 7B, causal LLM, cải thiện đo được so với baseline mạnh cùng chi phí, có nội dung nghiên cứu) đã đạt trên CLadder với đối chứng đầy đủ và nhân bản bốn họ, như EVAL_3 đã kết luận; Rounds 85 đến 98 bổ sung bộ thứ hai tổng hợp độc lập và một thước đo đã xác nhận trên dữ liệu niêm phong. Điều kiện dữ liệu thật của mục 3d chưa đạt, nhưng theo mục 3e nó giới hạn phạm vi tuyên bố chứ không chặn kết luận, và ba cổng thật đã đóng có lý do. Các việc CPU ở mục 0 phải làm trước khi đưa số vào slide; thí nghiệm thinking (mục 4, thí nghiệm 1) nên chạy song song với viết slide và ảnh hưởng tới câu chữ, không ảnh hưởng tới kết luận đạt.

**Phạm vi được phép tuyên bố.**
1. Trên CLadder tổng hợp, hệ LLM dịch, engine định danh tính, LLM viết hơn baseline tốt nhất đã đo (tự nhất quán, PoT, RAG kèm tự nhất quán, và thinking ở Qwen3-8B) từ 7 điểm (so với thinking trên tập kiểm chứng chéo, +7,0 [+4,8; +9,2]) đến 21 điểm (so với RAG kèm tự nhất quán) ở Qwen3-8B, Llama-3.1-8B, Granite-3.1-8B và Mistral-Nemo 12B, với chi phí token bằng hoặc thấp hơn; không đạt ở Phi-4 do bước dịch.
2. Thước đo cặp đổi một cạnh, xác nhận trên 415 cặp niêm phong: độ đúng CLadder backadj của mô hình tinh chỉnh đầu cuối (93 đến 96%) che việc không đọc cạnh (64 đến 67,5% trên cặp), CoT không thinking không phản ứng với cạnh (9 đến 10%), hệ bộ đọc cộng rule đạt 98 đến 99% ở hai họ.
3. Dữ liệu đối lập tối thiểu nâng độ đúng cặp của SFT đầu cuối ở Qwen3-8B (+16,8 và +20,2), không nhân bản ở Llama-3.1-8B.
4. Trên bộ thứ hai tổng hợp CaLM, engine định danh (back-door, ID đầy đủ ở CEI-B) với đầu vào do LLM chuyển định dạng hơn CoT không thinking ở hai họ; front-door, biến công cụ và P-task chỉ ở Qwen3-8B, P-task kèm bảng tách hiệu ứng bằng 0.
5. Kết quả âm: IIT không học được ở 8B với công thức đã thử; tinh chỉnh bộ đọc không hơn prompting.

**Cấm tuyên bố.** Hiệu quả trên dữ liệu thật hoặc tổng quát cho mọi miền; tính mới về thuật toán; rằng LLM "hiểu" hay "suy luận" nhân quả nhờ bộ đọc (ở CaLM bước đọc là chuyển định dạng); ưu thế so với thinking ngoài Qwen3-8B, hoặc ở bất kỳ bộ nào ngoài CLadder cho tới khi thí nghiệm thinking có kết quả; hiệu ứng dữ liệu cặp độc lập họ mô hình; front-door, biến công cụ và P-task ở Llama; con số post hoc 79,5 và 92,0 của Round 97; "+29 so với PoT" mà không kèm bảng tách gold = 0; kết quả ở mô hình dưới 8B; "bộ đọc bền với câu chữ tự nhiên" (Round 90 chỉ là ba cách viết lại theo luật).

## 4. Năm thí nghiệm bổ sung có giá trị cao nhất cho độ vững chắc

Thứ tự theo giá trị trên chi phí. Mọi thí nghiệm GPU đăng ký ngưỡng trong REVIEW.md trước khi chạy, gộp vào ít kernel nhất có thể, dùng nguyenpn và ngpnguyen cho tới khi hai tài khoản ưu tiên có quota.

1. **Qwen3-8B thinking làm baseline ở CEI-B, BAS-C và E4a** (khoảng 2 giờ GPU; 400 + 300 câu và 200 cặp, ngân sách thinking 4000 token, bằng hoặc hơn tổng token của hệ). Giá trị cao nhất vì vá đòn tấn công số 2. Luật dừng: ở tập nào thinking cách bộ đọc không quá 10 điểm, bỏ tuyên bố "hơn CoT" ở tập đó và ghi là "ngang thinking với ít token hơn"; nếu thinking dưới 70% ở CEI-B và dưới 25% cặp ở E4a thì tuyên bố mục 3 điểm 2 và 4 được mở rộng sang "kể cả thinking".
2. **Câu viết lại tự do bởi một LLM khác** cho 200 cặp E4a và 100 câu CEI-B (sinh viết lại bằng một mô hình khác họ, kiểm bằng parser đặc tả rằng cấu trúc không đổi, loại câu đổi nghĩa; chấm bằng bộ đọc Qwen3-8B và Llama; dưới 1 giờ GPU). Vá đòn số 1: nếu bộ đọc giữ từ 90% trong khi một parser khuôn mẫu rơi xuống gần 0, vai trò của LLM là có thật. Luật dừng: bộ đọc dưới 85% thì tuyên bố bộ đọc giới hạn ở văn bản khuôn mẫu, không chạy thêm sửa chữa.
3. **Ví dụ mẫu chéo bộ** (ví dụ mẫu từ bộ sinh v3 hoặc CLadder cho BAS-C và CEI-B, không ví dụ nào của CaLM; Qwen3-8B và Llama; khoảng 1 giờ GPU). Vá đòn số 5. Luật dừng: giảm không quá 5 điểm thì nêu chi phí chú thích theo miền bằng 0 cho các họ này; giảm hơn 10 điểm thì giữ nguyên tuyên bố "cần hai đến ba lời giải mẫu mỗi miền" và không thử thêm.
4. **Qwen3-14B ở CEI-B, BAS-C và E4a**, bộ đọc và CoT (thinking nếu thí nghiệm 1 cho thấy nó mạnh hơn; khoảng 2 giờ GPU với AWQ). Trả lời câu hỏi về cỡ mô hình trong mục 2.1 ("8B, 14B, 32B") và việc CoT có bắt kịp ở cỡ lớn hơn không. Luật dừng: một lần chạy; nếu CoT 14B cách bộ đọc dưới 10 điểm ở một tập thì tuyên bố khoảng cách ở tập đó giới hạn ở 8B.
5. **Hạt giống thứ hai cho Llama SFT kèm dữ liệu cặp trên lát niêm phong đã mở** (khoảng 2 giờ GPU). Chỉ chạy nếu luận văn muốn giữ tuyên bố về dữ liệu đối lập; nếu hạt giống thứ hai cũng dưới +10 thì đóng hẳn và ghi "chỉ Qwen3-8B". Ưu tiên thấp nhất vì kết luận hiện tại đã đủ trung thực.

Các việc CPU (không tính vào năm thí nghiệm, làm trước): bảng tách gold = 0 và sàn 33% cho P-task; sửa verdict H-97b thành đạt một phần; bỏ 79,5 và 92,0; sàn 53,6 cho CEI-B; độ đúng CoT trên câu đã trả lời cho BAS-C, FAS, IV; đếm token sinh ra ở mọi ô CaLM và E4a từ `raw_*.json`.

Tổng GPU cho thí nghiệm 1 đến 4: khoảng 6 giờ, trong ngân sách còn lại của nguyenpn và ngpnguyen tuần này nếu `docs/gpu_budget.md` xác nhận.
