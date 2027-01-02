# Hướng đột phá và mức sẵn sàng A* (cập nhật 17/12/2026)

File này là chỗ duy nhất ghi các hướng đột phá đang theo, trạng thái và điều kiện đóng. Cập nhật sau mỗi round. Nguồn chi tiết: `docs/proposal_synthesis.md`, `docs/EVAL_4_proposal.md`, `docs/survey/phase2/I1` đến `I3`, `REVIEW.md` (Rounds 82 đến 84).

## 1. Trả lời ngắn (cập nhật 18/12/2026, sau Round 89)

Chưa đủ A*. Có một luận điểm đã được số liệu ủng hộ và một luận điểm bị bác.

Được ủng hộ: trên cặp đổi đúng một cạnh với câu chữ giữ nguyên (E4a, dựng từ chính văn bản CLadder, loại backadj), bộ đọc cấu trúc cộng back-door rule đạt 98,4 đến 99,7% mà không cần huấn luyện (mô hình gốc prompted với bốn ví dụ). CoT thường chỉ đạt 9 đến 10% (Qwen3-8B và Llama, hiệu +89 đến +90 điểm, khoảng tin cậy hẹp), mô hình đầu cuối đã tinh chỉnh đạt 59 đến 64%, và độ đúng CLadder của chúng (86 đến 96%) che mất khác biệt này. Nói theo hệ sản phẩm: engine cộng bộ đọc là hệ giải được định danh trên cặp, CoT thì không phản ứng với cạnh. Round 90: bộ đọc vẫn đạt 94,4% (Qwen3-8B) và 96,8% (Llama) khi câu chữ đổi sang ba cách diễn đạt ngoài CLadder (do mình viết bằng luật, chưa phải văn bản độc lập).

Bộ thứ hai (Rounds 91 và 92, CaLM Lite BAS-C: chọn tập điều chỉnh tối đa, tối thiểu hoặc bất kỳ, đồ thị 5 đến 20 đỉnh, định dạng và câu chữ khác CLadder): bộ đọc cộng rule đạt 97,7% (Qwen3-8B) và 95,3% (Llama), CoT 50,3% và 35,7%, hiệu +47,3 và +59,7, không huấn luyện, ba ví dụ mẫu; CoT giảm theo cỡ đồ thị, bộ đọc không. Giới hạn: vẫn là dữ liệu tổng hợp, một họ câu hỏi. Rounds 93 và 94 thêm front-door và biến công cụ: Qwen3-8B 98,0% và 94,0% (CoT 60,0% và 78,0%), Llama 74,0% và 73,0% (CoT 46,0% và 45,0%; lỗi ở việc đọc các lựa chọn, chưa sửa). Bộ đọc hơn CoT ở cả sáu ô nhưng chỉ +16 ở biến công cụ của Qwen3-8B. Còn thiếu: dữ liệu thật, họ câu hỏi ngoài định danh bằng đồ thị.

Bị bác hoặc đóng: IIT chế độ chỉ đáp án (hai lần thử, loss sụp hoặc không học, IIA 0,14 đến 0,15); tinh chỉnh bộ đọc không hơn prompting; ba câu đối ứng mỗi câu gốc không hơn một câu và hay sụp; hiệu ứng dữ liệu cặp (64 lên 81) có ở Qwen3-8B nhưng không nhân bản ở Llama (+4,8 [-3,1; +13,2]).

Còn thiếu cho A*: bộ thứ hai là dữ liệu thật hoặc có câu hỏi khác họ back-door (CaLM BAS-C đã xong ở dạng tổng hợp); mở rộng cặp sang loại truy vấn khác ngoài backadj (ví dụ ate); đo quên; hạt giống thứ hai và cặp niêm phong 1000 đến 1414 cho kết luận cuối; đối chứng với dữ liệu của đối thủ trực tiếp (CauGym, CauSim).

Đề cương bài khả dĩ: (1) độ đúng CLadder thổi phồng năng lực, thước đo cặp đổi một cạnh tách được CoT, mô hình đầu cuối và hệ engine; (2) hệ engine cộng bộ đọc đạt gần tuyệt đối với bốn ví dụ mẫu; (3) phân tích âm: dữ liệu đối lập giúp một họ mô hình, can thiệp hidden state (IIT) không học được; (4) giới hạn: một loại truy vấn, một bộ dữ liệu.

Cập nhật 22/12/2026, Round 108, nhánh `claude/crb-spec-selection`: hướng chọn đặc tả bằng kiểm định dữ liệu trên nghiên cứu thật ĐÓNG. Trên 124 câu niêm phong, mức tăng so với bầu đa số là +12,1 [+0,9; +25,4] ở Qwen3-8B và +3,2 [-2,4; +9,8] ở Llama, không nhân bản; 12 trong 15 câu thắng của Qwen3-8B là một bộ dữ liệu IHDP. Điều kiện dữ liệu thật cho A* vẫn thiếu.

Cập nhật 25/12/2026, Round 115: hướng chính hiện nay là **mô hình tự suy luận bằng tìm kiếm viết ra từng bước**, engine chỉ viết dữ liệu huấn luyện. Trên cặp cùng số liệu khác một mũi tên, 7 đến 9 biến, mô hình viết tìm kiếm đạt 67,5% cặp, mô hình nêu thẳng công thức 7,5%, chỉ đáp án 2,5% (H-115a, b, c đều đạt, Qwen3-8B seed 0). Trên 440 câu CLADDER đủ mười loại đạt 91,1, hơn mô hình chưa huấn luyện +17,3 [12,4; 21,7] và ngang engine kèm bộ đọc (88,6). Lỗi lớn nhất còn lại: 68 trên 400 câu mô hình bỏ hẳn phần tìm kiếm rồi đoán, chiếm 37 trên 69 câu sai; đây là chỗ cải tiến kế tiếp. Giới hạn: chỉ hơn quy tắc đơn giản tốt nhất 8,3 điểm; tổng hợp; đồ thị được nêu trong đề. Không gọi là đóng góp có nhân bản nếu Llama (R115_d) hoặc seed 1 (R115_e) không đạt +10 với cận dưới trên 0. Lần lặp Llama-3.1-8B đạt: 89,0 so với 21,5 (+67,5 [61,0; 74,0]), hơn quy tắc đơn giản +29,8, CLADDER 90,2 so với engine cùng Llama 79,5. Qwen3-8B seed 1 cũng đạt: 80,5 so với 5,0 (+75,5 [69,5; 81,5]), agree 98,7, CLADDER 91,4. Cả ba lần chạy đạt nên phần tìm kiếm viết ra **được gọi là đóng góp có nhân bản, trên tập phát triển tổng hợp**. Lỗi bỏ tìm kiếm phụ thuộc seed (68, 13 và 6 trên 400 câu). Round 116 (đo một lần trên tập niêm phong 100 cặp chính, 100 cặp khó, 75 câu kiểm soát, thêm 660 câu CLADDER) chạy từ 11:51 UTC 25/12 trên mario123475 và m81extend. **Kết quả Round 116 (niêm phong, 15:28 UTC): cả bốn giả thuyết đạt ở cả hai mô hình**, cặp chính +58,0 và +58,0, cặp khó +54,0 và +49,0. Phạm vi: dữ liệu tổng hợp có nêu đồ thị. Chỉ Llama hơn engine, và mức hơn đến từ khâu đọc; Qwen ngang engine. Collider_bias giảm ở cả hai mô hình và là lỗi suy luận (gộp 1100 câu: 26,3 và 31,6 so với 52,6 và 47,4 lúc chưa huấn luyện). Dữ liệu thật: cổng 3a (tập hiệu chỉnh trên CRB) và 3b (mạng công bố) đều không đạt trên CPU nên đã đóng; bước hỏng đầu tiên ở nghiên cứu thật là chọn thiết kế, nhưng cổng 3c cho bước đó cũng không đạt: túi từ học trên 47 câu đúng 75,0%, mô hình 8B 59,7%. Còn thiếu cho A*: một kết quả dương trên dữ liệu thật.

Cập nhật 28/12/2026: ba phần của luận văn gộp vào một mạch, đồ thị -> công thức viết ra -> đáp án, cùng hai mô hình và cùng bốn bộ câu hỏi (`docs/KE_HOACH_HOAN_THIEN.md`, `docs/quy_trinh_danh_gia.md`). Round 117 đạt trên tập niêm phong: `local` 67,0 và 87,0 cặp chính, `direct3` 24,0 và 28,0. Rounds 118 đến 120 lấp ma trận, chỉ suy luận. Sau khi viết lại báo cáo, hướng tự suy luận tiếp tục với bài cần hiệu chỉnh hai biến (`hgcd/twopair.py`).

## 2. Đã có (vững, dùng cho luận văn)

1. Hệ LLM dịch sang biểu diễn hình thức, engine định danh tính đáp án, LLM viết lời: trên 1100 câu CLadder chưa thấy đạt 90,3 (Qwen3-8B), 80,4, 79,5, 82,1 (ba họ khác), hơn RAG kèm tự nhất quán +15,2 đến +20,9 điểm ở token thấp hơn. Giới hạn: dữ liệu tổng hợp, ba cổng dữ liệu thật đã thất bại.
2. Chưng cất engine vào trọng số (Rounds 83, 84): backadj tăng từ 50 lên 77 đến 85 (Qwen3-8B) và từ 47 lên 87 đến 90 (Llama). Giới hạn: đối chứng chỉ-đáp-án cũng chuyển giao ở Llama; đầu phụ rỗng; Qwen3-8B quên các loại khác; độ đọc cạnh chỉ 32 đến 61%.

## 3. Các hướng đột phá, theo thứ tự đi

| Thứ tự | Hướng | Luận điểm | Trạng thái | Đóng nếu |
|---|---|---|---|---|
| 1 | Bộ sinh v3 và bộ cặp đổi cạnh E4a | Sửa độ phủ câu ghép, thước đo chính là cặp đổi một cạnh cùng văn bản | Xong. v3 và E4a dùng được; v3 nâng CLadder backadj lên 92 đến 94 nhưng cặp chỉ 59 đến 64 (Round 85): sửa độ phủ chưa đủ | Đã không đóng: cổng 90% cặp không đạt |
| 1b | Bộ đọc cấu trúc chuyên biệt (người dùng đề xuất 17/12): một LoRA chỉ làm việc đọc văn bản sang đặc tả (đồ thị, truy vấn, bảng xác suất), engine tính, LLM viết lời; thay bước dịch bằng ví dụ truy hồi | Hệ A với bộ dịch được tinh chỉnh; nhãn đọc cạnh chính xác nên huấn luyện được bằng dữ liệu sinh v3; đo bằng khớp đặc tả trên 1580 câu CLadder (cạnh, truy vấn, số) | ĐÓNG ở Round 85: ft 100,0% đáp án và 99,7% cặp, prompted 99,6% và 98,3%; ft không hơn prompted. Ban đầu: nếu khớp đặc tả từ 95% thì hệ A không cần ví dụ truy hồi và lỗi đọc cạnh của hướng B cũng được giải thích | Khớp đặc tả không hơn dịch bằng ví dụ truy hồi (Qwen3-8B: JSON hợp lệ, loại đúng, engine trả lời) |
| 2 | Interchange Intervention Training ở chế độ chỉ đáp án (hướng chính) | Mô hình trả lời trực tiếp mà biến "có đường back-door mở" và "tập hiệu chỉnh hợp lệ" là biến can thiệp được, chung cho đồ thị chưa thấy | Round 85 thất bại; Round 86 thất bại; thay bằng hướng 2b bên dưới | ĐÓNG sau hai lần thử (Round 85 sụp về mức ngẫu nhiên, Round 86 khởi động ấm vẫn không học: IIA 0,14 và 0,15, cặp 57,8 so với đối chứng 64,0) |
| 2b | Dữ liệu đối lập tối thiểu (cặp đổi một cạnh) ở chế độ chỉ đáp án | Mỗi câu huấn luyện kèm câu đối ứng khác đúng một cạnh có nhãn đổi; mô hình học đọc cạnh thay vì khuôn mẫu theo đồ thị | Round 86: cặp 64 lên 81 (hai hạt giống), chưa đạt 85. Round 87: Llama và K=3 câu đối ứng | Không nhân bản trên Llama |
| 3 | Bằng chứng cơ chế (IIA, đối chứng xoay và nhãn xáo, ablate không gian con) | Chứng minh mô hình tính định danh, không học khuôn mẫu | Thiết kế trong I3 | Probe không hơn bộ phân loại khuôn mẫu 75,4% |
| 4 | Step-DPO bằng bộ kiểm engine | Cặp ưu tiên theo bước sai có hậu quả đầu tiên | Dự phòng (phần dư sau SFT v3 dưới mức đo được) | Chỉ mở nếu SFT v3 không sửa được lỗi đọc cạnh |
| 5 | aLoRA tự gọi chuyên gia, định tuyến | Dùng như LLM thường, không quên theo cấu tạo | Hướng mở, không vào bài chính | Độ mới thấp (tiền lệ aLoRA, LoRAMoE) |

Đã loại: graph encoder và hypernetwork (cần đồ thị lúc suy luận), Huginn, memory layers, Titans (cần tiền huấn luyện), Coconut (8B gần như không đổi: 43,6 so với 42,2), GRPO trực tuyến (chỉ pilot một giờ có luật dừng), đầu phụ trace_aux (rỗng ở R83).

## 4. Danh sách kiểm A*

| Điều kiện | Trạng thái |
|---|---|
| Một luận điểm duy nhất có thể sai | Có, nhưng chưa đăng ký (mục 3 thứ tự 2) |
| Hơn đối chứng mạnh cùng chi phí | Có cho hệ engine (RAG tự nhất quán); chưa có cho hướng chưng cất (đối chứng SFT cùng thời gian GPU) |
| Thước đo không bị sàn bề mặt | Có: E4a (cặp đổi một cạnh); độ đúng CLadder không tách mô hình đầu cuối khỏi engine, cặp thì tách (59 đến 64 so với 98 đến 100) |
| Bộ dữ liệu thứ hai khớp loại, mẫu câu khác | Chưa: ứng viên CaLM Lite BAS và ATE (số câu chưa đếm) |
| Hai họ mô hình trở lên | Có cho chưng cất mức SFT (Qwen3-8B, Llama); chưa có cho IIT |
| Bằng chứng cơ chế | Chưa |
| Đối chứng với đối thủ trực tiếp (CauGym, CauSim) | Chưa |
| Khẳng định độ mới thận trọng | Chỉ được nói: đồ thị chưa thấy, đối chứng ans, đo quên theo loại, bằng chứng cơ chế; không nói mới về thuật toán |

## 5. Điều kiện loại khỏi A* (đặt trước)

Bài không đi A* nếu xảy ra một trong các điều sau: gain trên bộ khớp loại dưới khoảng +5 điểm hoặc khoảng tin cậy theo cụm chứa 0; độ đúng cặp đổi cạnh của mô hình không hơn cả mô hình gốc lẫn ans; probe hoặc patching không hơn đối chứng khuôn mẫu; kết quả chỉ ở một họ mô hình; gain mất khi đổi mẫu câu hoặc tên biến. Khi đó đổi sang bài phân tích hoặc workshop, và luận văn vẫn đứng vững nhờ mục 2.

## 6. Việc kế tiếp (theo thứ tự)

1. Cổng C1: IIT không suy biến (ít nhất 30% cặp backadj có đích khác cả nhãn nguồn lẫn nhãn nền); bảng phần dư theo hạt giống và đồ thị; xác minh ngày đặt lại quota Kaggle.
2. Cổng C2: dựng bộ sinh v3 đầy đủ và bộ cặp E4a niêm phong (khoảng 1415 câu backadj ngoài tập 1100), kiểm nhãn vàng và bộ phân loại bề mặt trên cặp; smoke test mã IIT trên mô hình khởi tạo ngẫu nhiên.
3. Đăng ký Round 85 trong `REVIEW.md` (H1 đến H6 và quy tắc đọc ở `docs/EVAL_4_proposal.md` mục 4.5), rồi pilot A (ans-v3 và trace-v3) và pilot B (IIT và SFT trên cặp), mỗi pilot tối đa 2 giờ.
4. Sau pilot: nhân bản Llama, bộ thứ hai CaLM Lite, phân tích cơ chế.

Quota: mario123475 và m81extend hết tuần này; nguyenpn và ngpnguyen còn khoảng 27 giờ mỗi tài khoản. Tên "Verified Interchange Distillation" trùng DIITO (2112.02505, chưa mở nguồn kiểm), cần đổi tên khi viết bài.


## 7. Vòng khảo sát J (19/12/2026): hướng mới sau khi các hướng huấn luyện thất bại

Ba agent sonnet đề xuất sáu phương pháp (`docs/proposal_synthesis_J.md`); agent opus đánh giá (`docs/EVAL_5_proposal_J.md`): chọn **J1-A ID-Query ghép posterior chính xác của J2-B**, đánh giá trên các mạng chuyên gia bnrep (216 mạng, 159 họ) thay vì Sachs đã bị nhớ. Cơ chế: engine định danh chọn các câu hỏi hướng cạnh quyết định tập điều chỉnh của truy vấn, chỉ hỏi LLM những câu đó, dữ liệu có quyền phủ quyết, chân lý là ATE tính chính xác từ CPD. Bỏ: J3-A, J3-B, J1-B, phần LoRA của J2-A. Số đo CPU của agent: 5853 trên 14065 truy vấn (41,6%) chưa định danh được từ CPDAG, trung vị 2 câu hỏi mỗi truy vấn; sau lọc tên biến viết tắt còn 4214 truy vấn ở 84 họ. Cổng dừng: C0 (sàn quá cao: dưới 15% truy vấn hoặc dưới 50 họ thì dừng), C1 (oracle hơn data-only dưới +10 điểm thì dừng). Độ mới chấp nhận được: chọn câu hỏi cho mô hình mở 8B theo truy vấn định danh, kèm chứng chỉ và kiểm soát ghi nhớ, không mới về thuật toán; mức A* trung bình nếu đạt hết vì bnrep là bán tổng hợp. Chưa đăng ký, chưa chạy.

## 8. Khối trạng thái cho lần kiểm tra tiến độ (cập nhật 19/12/2026 10:40 giờ VN)

Quyết định đêm 18 đến 19/12 (hỏi advisor theo yêu cầu người dùng): dừng khảo sát, chạy mã; mở rộng bộ đọc cộng engine sang các họ còn lại của CaLM Lite với engine không còn là luật ngắn; củng cố bằng chứng bằng hạt giống thứ hai và cặp niêm phong; rồi nhờ agent opus kết luận mục tiêu (EVAL_6) và viết slide. Bỏ nhánh hỏi theo nút (heuristic điều chỉnh biến trước can thiệp, đối chứng đơn giản đã ngang nhau ở cổng C2).

Đã chạy và xong: Rounds 85 đến 95 (xem REVIEW.md); cổng CPU của ID-Query dừng ở C2 (`docs/survey/phase2/K1_gates_idquery.md`). Cổng CPU mới: CaLM CEI-B với thuật toán ID đầy đủ (y0) khớp vàng 400/400; CaLM ATE-P và NDE-P qua engine CLadder khớp 100/100, 100/100, 93/100, 95/100 (ETT-P 66% và NIE-P 12%: engine cần sửa quy ước, không chạy).
Đang chạy (19/12 13:15): Round 96 (CaLM CEI-B, reader và CoT, kernel nguyenpn hgcd-causal-k2; lần đầu sập do lỗi đường notebook, đã sửa); Round 97 (CaLM ATE-P và NDE-P, reader, CoT, PoT, kernel ngpnguyen hgcd-causal-l2; cũng chạy lại); Round 98 (mở niêm phong cặp E4a 1000 đến 1414: bộ đọc, SFT đối chứng và SFT cặp hạt giống 2, kernel nguyenpn hgcd-causal-m2). Ngưỡng và quy tắc đọc đã đăng ký trong REVIEW.md.
Hàng đợi: hạt giống thứ hai cho các ô chính (bộ đọc CLadder trên cặp, CaLM back-door, CoT); mở niêm phong cặp E4a 1000 đến 1414 một lần (đăng ký xác nhận trước); EVAL_6 (opus) theo CLAUDE.md mục 2 và 3d; nếu kết luận đạt thì viết lại slide theo mục 4. m81extend và mario123475 vẫn hết quota tuần (thử 19/12), dùng nguyenpn và ngpnguyen.

Cập nhật 19/12 10:15 giờ VN: Rounds 96 và 97 xong (CEI-B: bộ đọc 99,2 và 98,8, CoT ở mức ngẫu nhiên; ATE-P và NDE-P: bộ đọc hơn CoT và PoT, có đính chính về 33% đáp án vàng bằng 0). Round 98 xác nhận thước đo cặp trên cặp niêm phong. EVAL_6 (opus) kết luận (a): mục tiêu đạt ở phạm vi hẹp, chuyển sang slide; dữ liệu thật vẫn chưa đạt và chỉ giới hạn phạm vi. Đang chạy: Round 99 (baseline thinking Qwen3-8B, kernel nguyenpn hgcd-causal-n2); agent opus đang viết bộ slide mới slides/slides_luanvan2.tex. Hàng đợi sau Round 99: câu viết lại tự do bởi LLM khác, ví dụ mẫu chéo bộ, Qwen3-14B, hạt giống thứ hai của SFT cặp trên Llama (ưu tiên thấp nhất).

## 9. Trạng thái cuối (19/12/2026 16:50 giờ VN)

Mục tiêu giai đoạn 2 đã được agent opus kết luận là đạt ở phạm vi hẹp (docs/EVAL_6.md, kết luận a), bộ slide đã viết lại theo CLAUDE.md mục 4 (slides/slides_luanvan2.pdf, 42 trang). Không còn kernel nào chạy. Các kết quả sau EVAL_6: Round 98 (cặp niêm phong xác nhận), 99 và 101 (baseline thinking bị cắt cụt ở 4000 token, vẫn cách bộ đọc 31 đến 49 điểm ở 8000 token; Qwen3-14B giữ khoảng cách), 100 (ví dụ mẫu chéo họ). Giới hạn không đổi: dữ liệu tổng hợp, một họ benchmark, hai họ mô hình (một họ cho dữ liệu cặp), chưa có dữ liệu thật.
Việc còn lại có thể làm nếu muốn tăng độ vững chắc: viết lại câu tự do bằng LLM khác (phản biện "bộ đọc chỉ sao chép", cần bước kiểm nghĩa không dùng parser vì regex không đọc được văn bản tự do), hạt giống thứ hai của SFT kèm cặp trên Llama (ưu tiên thấp nhất), một bộ dữ liệu thật có chú thích cấu trúc (các cổng trước đều thất bại). Theo CLAUDE.md mục 3 bước 4, nghiên cứu liên tục dừng khi agent đánh giá kết luận đạt; lịch kiểm tra hằng giờ vẫn bật và mỗi lượt chỉ ghi worklog khi không có gì thay đổi.

## 10. Trạng thái 21/12/2026 15:40 giờ VN (người dùng yêu cầu tự nghiên cứu tự chạy; quota Kaggle đã đầy lại)
Chưa có đột phá mới. Hai thí nghiệm đang chạy, cả hai đã đăng ký trong REVIEW.md trước khi chạy. Round 102 (m81extend hgcd-causal-w2): LLM viết lại tự do 120 cặp E4a, thẩm phán họ khác kiểm giữ nguyên quan hệ, bộ đọc Llama và Qwen3-8B đọc văn bản viết lại; trả lời phản biện "bộ đọc sao chép khuôn câu". Round 103 (mario123475 hgcd-causal-x2 và y2): Qwen3-32B trên CEI-B và BAS-C, kích thước thứ ba trong mục tiêu. Mỗi kết quả quyết định bước kế: R102 qua thì tuyên bố độ bền với cách diễn đạt được ghi vào slide; R102 hỏng thì rút tuyên bố và ghi bộ đọc phụ thuộc khuôn câu. Hướng còn thiếu cho A* vẫn là một bộ dữ liệu thật có chú thích cấu trúc (CRB, CauSciBench đã đóng bằng cổng CPU âm).

## 11. Trạng thái 21/12/2026 23:30 giờ VN
Bốn round mới sau khi quota đầy lại, mọi round đều đăng ký trước và ghi verdict trong REVIEW.md. Round 102 (văn bản viết lại tự do bởi LLM): bộ đọc mất 9 đến 34 điểm, tuyên bố bền với cách diễn đạt tự do bị rút. Round 103 (Qwen3-32B): bộ đọc vẫn hơn CoT ở CEI-B (+48,3) và cửa sau (+18,3), nhưng khoảng cách cửa sau thu hẹp theo cỡ mô hình (+47,3, +36,7, +18,3). Round 104 (cú pháp sinh theo luật, đúng theo cấu tạo): Qwen3-8B bền, Llama mất 23 đến 28 điểm ở câu hướng kết quả trước, ví dụ mẫu đa cú pháp không sửa. Round 105 (bộ đọc huấn luyện có và không có cú pháp đa dạng): cú pháp giữ ngoài chỉ tăng một phần (+33 đến +35), kém bộ đọc prompted; bộ đọc huấn luyện trên câu chữ gốc hơn prompted trên văn bản tự do của Llama (+15,0 và +8,3) nhưng sụp ở thứ tự từ đảo. Kết luận chung: tuyên bố được giữ ở dữ liệu tổng hợp, ba cỡ mô hình, bộ đọc chính xác trên các cách viết đã đo; không tuyên bố độ bền với diễn đạt tự do. Slide 45 trang đã cập nhật. Không có kernel nào đang chạy. Hướng còn lại nếu muốn: huấn luyện với hỗn hợp có một cú pháp hướng kết quả trước, nhiều bước hơn, rồi đo lại trên văn bản tự do; một miền thật có đầu vào có cấu trúc.

## 12. Trạng thái 22/12/2026 00:10 giờ VN (sau Round 106)
Round 106: bộ đọc QLoRA huấn luyện một giờ trên 1200 câu sinh với hỗn hợp bốn cú pháp trong đó có một cú pháp hướng kết quả trước đọc đúng mọi cú pháp sinh theo luật, kể cả cách phát biểu giữ ngoài (92,5 ở Qwen3-8B, 95,8 ở Llama; bộ đọc prompted của Llama chỉ 71,7). Đây là kết quả cải thiện mô hình đo được, có đối chứng (không tăng cường, tăng cường một hướng, prompted) và có giới hạn: một hạt giống, 120 cặp, cách phát biểu giữ ngoài cùng thứ tự từ với một cú pháp trong hỗn hợp. Mất mát trên văn bản viết lại tự do do Llama viết (72 đến 77) không sửa được bằng cú pháp, thuộc về người viết và văn phong. Việc có thể làm tiếp: hạt giống thứ hai cho aug2, văn bản tự do có người kiểm, miền thật. Slide 45 trang đã cập nhật. Không có kernel nào đang chạy.

## 13. Quyết định 22/12/2026 (sau Rounds 108 và 109)
Chưa có đột phá, chưa đủ A*. Đóng: chọn đặc tả bằng kiểm định dữ liệu (Round 108), BayesFalsify (đối chiếu pilot v2), huấn luyện bộ đọc trên văn bản tự do (Round 109 vào vùng giữa của luật đã đăng ký). Không mở: ReCITE vì đồ thị có vòng lặp và văn bản dài; NoisyCausal vì là dữ liệu tổng hợp và cùng ý tưởng.
Đi tiếp: chốt luận văn trên kết quả mạnh nhất, hệ đọc cộng engine trên CLadder, E4a và CaLM, kèm các kết quả âm có đăng ký trước. Không mở thêm hướng mới có GPU trước khi bản thảo xong. Dữ liệu thật vẫn là giới hạn phải nêu.
Chỉ mở lại nếu có bộ văn bản thật ngắn, đồ thị không vòng lặp và do người chú thích.

## 14. Hướng đang theo từ 24/12/2026: LLM tự suy luận nhân quả
Người dùng không nhận engine làm phần suy luận. Engine chỉ còn là baseline và là người viết lời giải huấn luyện, không có mặt lúc trả lời. Mục 13 về việc không mở hướng GPU mới được thay bằng mục này.
Điểm tựa: mô hình đã huấn luyện chép cạnh đúng nhưng đọc thuộc bước liệt kê đường, sai 13/13 câu ở đúng bước đó; đồ thị nhiễu cơ bản có thêm cạnh X->Y chỉ đúng 3%, bỏ cạnh đó thì 96%.
Đang chạy: Round 110, chuỗi suy luận mà mỗi dòng chỉ phụ thuộc các dòng ngay trước nó, so với chuỗi liệt kê đường, cùng dữ liệu cặp đổi cạnh.
Bước sau nếu còn khoảng trống: đối lập phản thực ở mức bước, câu bị từ chối là lời giải của đồ thị đổi một cạnh kể từ dòng đầu tiên hai lời giải khác nhau.
Điều kiện để gọi là đột phá: không dùng engine lúc trả lời, đạt ở cả Qwen và Llama, giữ được trên đồ thị 7 đến 10 biến khi chỉ học đồ thị 4 đến 6 biến, hơn thinking ngân sách dài, và không làm giảm điểm CLADDER toàn bộ. Chưa điều kiện nào được kiểm.
Khảo sát miền khác (`docs/survey/phase2/M_other_domains_for_reasoning.md`) cho ba thành phần có thể thêm: học qua bộ nhớ bằng mặt nạ attention, phản thực trên trạng thái đã viết, và thầy chính xác trên lỗi thật của mô hình. Chỉ thêm khi Round 110 còn khoảng trống.

### Đối chiếu với mục tiêu gốc (24/12/2026)
- Causal LLM: đúng, mô hình tự suy luận lúc trả lời, không có engine.
- Tổng quát: chưa có. Round 110 chỉ là một loại câu (chọn tập hiệu chỉnh), dữ liệu tổng hợp, đồ thị nêu sẵn trong đề, một họ mô hình.
- Dùng thực tế: chưa có. Khi đồ thị đã nêu sẵn thì engine giải được rẻ hơn, nên giá trị thực tế chỉ xuất hiện ở nơi engine không chạy được: đề không nêu đồ thị rõ ràng.
Không gọi là đạt mục tiêu nếu chỉ thắng ở loại câu này. Ba cửa phải qua, theo thứ tự: (1) đồ thị lớn hơn và Llama; (2) nhiều loại câu, đo trên CLADDER toàn bộ và CaLM, bộ không dùng để huấn luyện; (3) dữ liệu thật, đo trên 47 câu phát triển của CausalReasoningBenchmark, so với chính mô hình trước huấn luyện. Tập 124 câu niêm phong đã dùng, nên muốn xác nhận trên dữ liệu thật phải có tập mới.

Năm hướng mở rộng đã khảo sát kèm code và luật chọn: `docs/proposals5/README.md`. Thứ tự hiện tại: sửa weight ở head đọc cạnh, DAG trong attention, module khe nhớ, DAG thành weight, soft token trước infer. Cả năm chưa giải trường hợp đề không nêu đồ thị.

### Sau Round 110 (24/12/2026)
Mô hình tự viết suy luận, không engine khi trả lời: 91,3% cặp E4a (một seed, tập phát triển), 55,0% cặp trên đồ thị 7 đến 10 biến. Nút thắt đã chuyển từ suy luận sang đọc đồ thị. Cổng 1 chưa qua. Round 111 dạy đọc ở cỡ lớn mà không dạy suy luận ở cỡ đó, để đo xem suy luận có tự khái quát theo cỡ không. Năm hướng P1 đến P5 tạm hoãn vì đều coi dòng cạnh là đúng.

### Sau Round 111 (24/12/2026)
Kết quả đáng giữ nhất tới nay của hướng này: chỉ dạy suy luận trên đồ thị 4 đến 6 biến, chuỗi mà mỗi dòng chỉ cần vài dòng ngay trước đạt 79,3% cặp trên đồ thị 7 đến 10 biến, còn chuỗi liệt kê đường chỉ đạt 50,0%, hiệu +29,3 [20,0, 38,7] ở cùng câu hỏi và cùng số bước. Chưa phải đột phá: một seed, một mô hình, một loại câu, dữ liệu tổng hợp, thiếu baseline chỉ đáp án ở cỡ này, CLADDER giảm còn 94,5, và 54% chuỗi trên đồ thị lớn có ít nhất một dòng sai. Ba ngưỡng a, d, e hỏng nên cổng 1 chưa qua. Round 112 áp cùng nguyên lý cho phần đọc, kèm baseline chỉ đáp án. Nếu đọc vẫn dưới ngưỡng thì dừng làm phần đọc trên dữ liệu tổng hợp, chuyển sang nhiều loại truy vấn và dữ liệu thật.

### Sau Round 112 (24/12/2026)
Lần đầu qua mốc 80 trên đồ thị 7 đến 10 biến: 86,0% cặp [80,0, 91,3] với Qwen3-8B, suy luận chỉ dạy ở 4 đến 6 biến, không engine khi trả lời; E4a 96,0 và CLADDER 100,0. Chưa được tuyên bố hơn baseline vì baseline chỉ đáp án bị sập khi huấn luyện. Đang chạy: baseline mạnh hơn với hai seed, Llama-3.1-8B và seed thứ hai của Qwen. Chỉ khi cả bốn giả thuyết đạt mới mở 300 cặp niêm phong, rồi sang nhiều loại truy vấn và dữ liệu thật.

### Sau Round 112b và 113 (24/12/2026)
Cửa 1 (đồ thị lớn hơn và Llama) đạt trên tập phát triển: Qwen3-8B 86,0 và 91,3 (hai seed), Llama-3.1-8B 92,0 trên cặp 7 đến 10 biến; CLADDER back-door 95,8 đến 100. Đọc đồ thị tốt hơn 9 điểm nhưng điểm trả lời gần như không đổi (+1,3 [-5,3, 8,0]), nên không tối ưu phần đọc thêm. Mức hơn baseline (+34) chưa được trích dẫn vì baseline chỉ đáp án còn yếu. Round 114 huấn luyện baseline mạnh hơn và đo thinking; chỉ mở tập niêm phong sau đó. Song song trên CPU: cửa 2 (nhiều loại truy vấn) và cửa 3 (47 câu dữ liệu thật).

Chuẩn bị cửa 2 và 3 trên CPU (24/12/2026). Cửa 2 khả thi: `hgcd/alltrace.py` sinh chuỗi suy luận cho 8 loại câu, công thức chỉ được nêu sau khi bước tìm kiếm cho phép, và khớp dấu với can thiệp thật. Cửa 3 như đã viết thì không đo được hướng này, vì không câu nào trong 47 câu thật nêu đồ thị. Phương án thay thế để xét sau Round 114: (a) đồ thị đã công bố trong tài liệu với tên biến thật và văn bản diễn đạt tự do; (b) mô hình tự viết bảng vai trò và thời điểm của biến từ mô tả nghiên cứu, rồi suy luận trên bảng đó.

### Sau Round 114 (24/12/2026)
Với baseline chỉ đáp án được huấn luyện đủ, Qwen3-8B chỉ còn hơn 13,3 điểm [5,3, 21,3] trên đồ thị lớn, dưới ngưỡng 15 đã đăng ký; ở cỡ đã học và trên CLADDER thì hai bên ngang nhau. Llama hơn 34,7 điểm. Bỏ tuyên bố tăng độ chính xác cho Qwen ở loại câu này; tập niêm phong vẫn đóng. Con số +34 của Round 112b không được trích dẫn. Hướng kế tiếp cần loại câu mà đáp án một từ không học thẳng được, tức là phải chọn công thức rồi tính.

## Cập nhật 24/12/2026 (23:45 UTC): Round 115 đang chạy, và một giả thuyết mới
- Cửa 2 đang được thử bằng Round 115. Đối thủ quyết định là chuỗi nêu thẳng công thức mà không viết tìm kiếm (`direct`), không phải baseline chỉ đáp án. Phép đo là cặp câu có số liệu giống hệt nhau, khác một mũi tên và đáp án ngược nhau. Không đạt H-115a thì bỏ tuyên bố rằng tìm kiếm cục bộ là đóng góp và chuyển sang cửa 3.
- Trong nde và nie, chuỗi huấn luyện chỉ kiểm biến trung gian là con của X, không kiểm nhiễu. Câu "công thức chỉ được nêu sau khi bước tìm kiếm cho phép" không áp dụng cho hai loại này.
- Giả thuyết ứng viên, chưa đăng ký: mô hình chỉ học đáp án dựa vào một dấu hiệu gần với quy tắc "X có cha hay không", còn chuỗi suy luận giúp tránh dấu hiệu đó. Bằng chứng hiện có là hậu nghiệm, trên 64 cặp lớn mà quy tắc sai: +34,4 với Qwen3-8B, +71,9 với Llama. Muốn dùng phải đăng ký trước trên cặp mới, với cách tách cố định.

## Cập nhật 26/12/2026 (13:40 UTC): Round 117 đạt cả ba giả thuyết, đã đóng
- Hai câu hỏi còn lại của Round 116: nhánh nêu thẳng công thức có thua vì thiếu dữ liệu không (cho nó gấp ba số câu), và `collider_bias` kém đi có phải do dữ liệu lệch không (cân bằng bốn ô rồi huấn luyện lại). Tập niêm phong mới, hai mô hình, ngưỡng ở REVIEW.md.
- Kết quả nào cũng chỉ chốt phạm vi của kết luận trên dữ liệu tổng hợp. Khoảng cách tới A* không đổi: chưa có kết quả dương trên dữ liệu thật.
- Kết quả: cho nhánh nêu thẳng công thức gấp ba số câu vẫn thua viết tìm kiếm 43,0 điểm [31,0, 55,0] ở Qwen3-8B và 59,0 điểm [48,0, 69,0] ở Llama trên cặp chính; chỉ khép 28% và 6% khoảng cách. Đây là tập niêm phong thứ hai cho cùng kết luận. Phản biện "chỉ vì thiếu dữ liệu" bị loại tới mức gấp ba.
- `collider_bias` được sửa bằng cân bằng dữ liệu: từ 80% trở lên trên cả ba tập ở hai mô hình. Llama ở nửa "không gây ra" đạt 84,0 với cận dưới 74,0.
- Mức sẵn sàng: đủ cho luận văn; A* vẫn thiếu kết quả dương trên dữ liệu thật. Không chạy thêm vòng nào trên cặp tổng hợp.

## Round 119_a và cổng Round 122 (28/12/2026)
- Huấn luyện chỉ đáp án: đúng 1 đến 4 trên 100 cặp song sinh nhưng 98,7% câu đồng thuận. Đây là bằng chứng mạnh nhất cho luận điểm điểm cao không đồng nghĩa với dùng đồ thị.
- Câu cần hai biến là bước nâng độ khó kế tiếp. Cặp ngẫu nhiên không dùng được vì một quy tắc đơn giản đúng 94%; phải lọc cặp khó và mở rộng danh sách quy tắc trước khi đăng ký.
- R119_b: trên toàn CLADDER phép tìm kiếm không hơn rõ đối chứng nêu thẳng công thức (+4,1 [−0,7; 11,0]); nó chỉ hơn ở loại câu phải chọn biến chia nhóm (+47,7). Phạm vi tuyên bố phải thu về đúng loại câu này.

## Sau nhận xét chéo thứ hai (28/12/2026): việc cần cho một bài báo từ giai đoạn 3
Vai trò: giai đoạn 2 chỉ là baseline và ứng dụng trong luận văn, không đưa vào bài báo như một đóng góp. Bài báo, nếu viết, chỉ gồm thước đo cặp song sinh và phép tìm kiếm viết ra.
Thứ tự, mỗi việc đăng ký trong REVIEW.md trước khi chạy:
1. Nhiều lần huấn luyện (Round 123, đã đăng ký): ba seed `local` và hai seed `direct3` cho mỗi mô hình 8B. Dùng `direct3` thay cho `direct` vì đây là đối chứng mạnh hơn. Báo cáo mọi seed, không chọn.
2. Hai biến: `twins3` phải qua cổng CPU trước (quy tắc mạnh nhất hiện còn 76,2 cặp).
3. Đối chứng học theo đáp án cuối. GRPO trên hai T4 cần pilot để biết có chạy được không. Phương án rẻ hơn là huấn luyện trên chính các lời giải mô hình tự viết mà đáp án đúng; phương án này phải gọi đúng tên, không được gọi là so sánh với Lu et al. (2026).
4. Mô hình suy luận lớn hơn: 14B và 32B chưa huấn luyện (R120_b, R120_c đã đẩy), thêm chế độ suy nghĩ của Qwen3-8B (trong R118_a; tập phát triển trước đây 2,0 cặp [0,0; 6,0] trên 50 cặp).
5. Dạng viết của phép tìm kiếm: so trạng thái từng dòng với cách liệt kê đường đi, cùng câu hỏi. Mệnh đề 2 chỉ chặn độ dài lời giải, chưa giải thích vì sao học ở 3 đến 6 biến lại dùng được ở 7 đến 9 biến; không được viết như một giải thích khi chưa có ablation này.

## Cập nhật 28/12/2026, 08:05 UTC
- Round 121 đạt ở cả bốn mô hình đã huấn luyện: đáp án đi theo dòng công thức ở 96,5 đến 100,0% số câu. Dòng công thức khớp với kết luận của phần tìm kiếm mà mô hình tự viết ở 96,0% (Qwen3-8B) và 98,7% (Llama), đây là tương quan chứ chưa phải can thiệp.
- Điểm yếu mới biết: mô hình không phát hiện công thức mâu thuẫn với phần tìm kiếm; Qwen3-8B bỏ phần tìm kiếm ở 73 trên 400 câu. Cho mô hình tự đối chiếu công thức với phần tìm kiếm là một thành phần có thể thêm vào phương pháp.
- Round 122 đã có bộ sinh qua cổng mới. Định nghĩa cổng được đổi sau khi cổng đầu trượt, phải nêu khi báo cáo.

## Cập nhật 28/12/2026, 19:20 UTC: cách ghi phép tìm kiếm
Mục 5 của danh sách việc cho bài báo đã có phép so đăng ký trước ở Round 111 (H-111c), bị bỏ sót khi viết danh sách. Tính lại theo đúng dữ liệu gốc (`tools/r111_path_vs_state.py`): ghi trạng thái hơn liệt kê đường 12,0 điểm [4,7; 18,2] ở cỡ đã học, 29,3 [20,0; 38,7] ở đồ thị 7 đến 10 biến, và 46,7 [34,7; 58,7] khi đồ thị được chép sẵn đúng. Vì vậy lợi thế nằm ở bước suy luận chứ không ở bước đọc. Giới hạn: Qwen3-8B, một lần huấn luyện, tập phát triển, câu chọn phương pháp không có số liệu.

Đính chính cùng ngày: Round 111 không khớp hoàn toàn giữa hai cách ghi. Ở đồ thị 7 đến 10 biến, cách ghi trạng thái còn được dạy viết hai bảng nguyên nhân và hệ quả, cách liệt kê thì không, nên chưa thể quy toàn bộ mức hơn cho bước suy luận. Round 124 bỏ khác biệt này: hai cách ghi có cùng câu hỏi, phần mở đầu, công thức, phép tính và độ dài, chỉ khác phép tìm kiếm. Nếu H-124a không đạt thì đóng góp phải thu hẹp thành việc viết phép tìm kiếm ra, không phải cách ghi từng trạng thái.

## Cập nhật 28/12/2026, 21:10 UTC: mô hình chưa huấn luyện lấy tương quan làm tác động
Qwen3-14B và Qwen3-32B trả lời trùng phép so P(Y | X=1) với P(Y | X=0) ở 79,5% số câu và chỉ đúng 19,0% ở câu cần hiệu chỉnh. Học viết tìm kiếm kéo tỉ lệ trùng về 56,0% ở Llama (đúng hoàn toàn là 50) và 64,5% ở Qwen3-8B. Đây là một thước đo chung cho giai đoạn 1 và giai đoạn 3, đọc được mà không cần kiến thức AI. Giới hạn: phép đo đặt ra sau khi có số liệu 14B và 32B; H-118e đăng ký cho 8B.

## Cập nhật 29/12/2026: sau Round 118, 122 và 123
- Mức hơn của lời giải viết tìm kiếm lặp lại ở cả sáu lần huấn luyện của hai mô hình (nhỏ nhất +27,0 [14; 40] cặp chính so với lần đối chứng tốt nhất). Độ lớn chưa ổn định: Llama từ 55 đến 87.
- Lỗi cắt ký tự xuống dòng trong dữ liệu huấn luyện ảnh hưởng mọi lần chạy từ Round 111. Trước khi nói về độ lớn, phải huấn luyện lại (Round 126, từ 02/01).
- Câu hai biến: 40,0% số cặp sau pilot 2, dưới ngưỡng 50, dừng. Ở loại bước từng gần như vắng mặt trong dữ liệu, độ đúng là 4 trên 17 trước và 20 trên 22 sau khi dữ liệu có đủ ví dụ, trên hai bộ cặp khác nhau.
- Mức sẵn sàng cho bài A*: chưa đủ. Còn thiếu lần chạy đã sửa lỗi, đối chứng học từ đáp án cuối, câu hai biến và dữ liệu thật. Bộ phân loại đếm vẫn ngang hoặc hơn ở ba trong sáu lần trên cặp khó.

## Cập nhật 29/12/2026, 03:15 UTC: mô hình không tự viết ra được ví dụ về phép tìm kiếm
Cho sẵn định nghĩa và tám lần thử, hai mô hình 8B chưa huấn luyện không tìm ra đúng độ lớn của tác động ở câu cần hiệu chỉnh nhiều hơn mức ngẫu nhiên (Llama 19,6% số câu so với mức sàn 12,6; Qwen3-8B 3,6% so với 7,9), dù đáp án có hoặc không thì đúng 39,5% và 57,1% số lời giải. Đây là lý do cho việc dạy bằng lời giải có phép tìm kiếm viết sẵn: chọn lời giải đúng do chính mô hình viết không cung cấp ví dụ nào về bước này. Giới hạn: 56 và 28 câu, 8 lần thử, chưa chạy học tăng cường nên không nói gì về phương pháp đó.

Cập nhật 29/12/2026 sau Round 124: H-124a, b, c không đạt. Đóng góp của giai đoạn 3 thu hẹp thành việc viết phép tìm kiếm ra, không phải cách ghi theo trạng thái. Liệt kê từng đường đạt 84,0 cặp chính ở cả hai mô hình, hơn đối chứng tốt hơn 60,0 [48; 71] và 56,0 [46; 66]. Kết quả tạm thời cho tới khi huấn luyện lại không có lỗi cắt ký tự (Round 126).

## Cập nhật 29/12/2026: vì sao mô hình tự suy luận còn sai
Nhánh nào của phép tìm hiếm trong dữ liệu huấn luyện thì mô hình làm sai nhánh đó, ở cả hai mô hình 8B: đường đi tiếp qua collider đã mở có 34 ví dụ, đúng 39,9% và 48,9%; collider đóng có 811 ví dụ, đúng 99,4% và 99,2%. Mô hình viết biến là "không phải hậu duệ của X" dù biến đó nằm trong danh sách hậu duệ nó vừa viết. Đây mới là tương quan. Round 127 kiểm bằng dữ liệu cân bằng nhánh so với đối chứng cùng độ dài, chỉ chạy sau Round 126 và chỉ là một mục trong 6.3. Năm hướng thay kiến trúc (`docs/proposals5`) đóng lại.

Cập nhật 29/12/2026 sau giai đoạn A của Round 126. Cả hai mô hình 8B huấn luyện bằng dữ liệu đã sửa đều hết chữ thừa, được đi tiếp B và C từ 02/01. Lỗi không nhận ra biến hậu duệ vẫn còn: Llama 10 trên 35, Qwen3-8B 6 trên 32, nên lý do chạy Round 127 còn nguyên. Có thêm một giới hạn mới: Qwen3-8B sau fine-tune giảm 16,8 điểm [11,3; 22,3] trên 256 câu MATH-500, kết quả tạm. Nếu Llama cũng giảm thì phải thử cách giữ năng lực gốc trước khi viết bài, vì J. Chen et al. (2026) chỉ báo cáo dưới 2 điểm.

## Cập nhật 02/01/2027: fine-tune làm giảm khả năng chung, và cách sửa đang chạy
MATH-500 sau khi fine-tune giảm 18,6 điểm [14,6; 22,6] ở Qwen3-8B và 25,8 điểm [21,4; 30,4] ở Llama-3.1-8B, mỗi mô hình 500 câu. Nguyên nhân nhìn thấy được: 68% và 71% lời giải toán thường mở đầu theo đúng mẫu lời giải huấn luyện, trước đó không câu nào. Đây là giới hạn thật của `local` và phải ghi trong báo cáo dù cách sửa có tác dụng hay không. Round 129 trộn 1:1 câu nhân quả với hội thoại mô hình tự viết trước khi fine-tune, kỹ thuật của bài SA-SFT, không tuyên bố là mới. Đối chứng không cần huấn luyện là chỉ bật LoRA khi câu hỏi là nhân quả, ý của người dùng ngày 29/12. Kết luận theo cách đọc đã đăng ký trong REVIEW.md. Không đổi đóng góp chính: `local` vẫn là lần chạy dùng để so với `direct3`.

## Cập nhật 02/01/2027, 10:23 UTC: kết quả chính của giai đoạn 3 được xác nhận sau khi huấn luyện lại
Huấn luyện lại từ dữ liệu đã sửa lỗi, chấm trên 100 cặp chính và 100 cặp khó giữ kín. Trung bình ba lần huấn luyện `local` đúng cả hai câu 79,7 và 77,3 ở Qwen3-8B, 83,7 và 81,0 ở Llama-3.1-8B; đối chứng `direct3` 19,0 và 12,0, 28,5 và 34,0. Hiệu +60,7 [52,3; 69,0] và +65,3 [57,5; 72,8], +55,2 [47,2; 63,0] và +47,0 [38,7; 55,0]. Cả ba giả thuyết đạt ở cả hai mô hình, nên mức tăng không do lỗi dữ liệu. Ba lần huấn luyện chênh nhau tối đa 9 điểm ở cặp chính, trước khi sửa là 32.

Ba điều phải viết cạnh kết quả này. Ở cặp khó, `local` hơn bộ phân loại dựa trên số đếm của đồ thị 13,3 [2,0; 24,7] và 17,0 [6,3; 27,7], nhưng ở cặp chính thì ngang. Với Qwen3-8B, `local` chưa hơn rõ quy tắc đơn giản tốt nhất ở cặp chính, +8,7 [-1,3; 19,3]. Đồ thị trong các cặp này là tổng hợp và cho sẵn trong đề.

Mức sẵn sàng cho bài A*: lần chạy đã sửa lỗi không còn thiếu. Còn thiếu cách giữ khả năng chung sau fine-tune (Round 129) và dữ liệu thật cho giai đoạn 3.

## Cập nhật 02/01/2027, 15:03 UTC: Round 128 đủ, báo cáo đã dùng số của lần huấn luyện đã sửa
H-128a và H-128b đạt ở cả hai mô hình. Trên CLADDER, mức hơn nằm đúng ở 107 câu hỏi về việc chọn biến: +39,4 [30,1; 48,9] ở Qwen3-8B và +54,5 [42,1; 66,5] ở Llama-3.1-8B. Tính cả 660 câu thì Llama hơn 8,2 [4,8; 11,8], còn Qwen3-8B hơn 2,2 [−0,8; 5,7], chưa đủ để kết luận, vì kém 5,0 điểm ở 553 câu còn lại. Khi công thức được viết sẵn, mô hình đã fine-tune đi theo công thức ở 97,0% đến 100% số câu, nên chỗ khác nhau giữa phương pháp và đối chứng là bước chọn công thức.

Còn thiếu để thành bài A*: giữ được khả năng chung sau fine-tune (Round 129 đang chạy), và dữ liệu thật cho giai đoạn 3.
