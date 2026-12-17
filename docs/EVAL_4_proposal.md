# EVAL 4: Đánh giá độc lập đề xuất "Verified Interchange Distillation" (17/12/2026)

Người đánh giá: agent opus, vai Area Chair kiêm cố vấn tính phù hợp mục tiêu (CLAUDE.md mục 3 bước 2). Đã đọc `docs/proposal_synthesis.md`, `docs/proposal_r85_architecture.md`, I1, I2, I3, `docs/KET_QUA_TONG_HOP.md`, REVIEW.md Round 82 đến 84 và ghi chú chẩn đoán, `docs/worklog.md` phần cuối, `docs/gpu_budget.md`. Không chạy GPU, không dùng token. Các phép tính ở mục 4 và 5 là tính tay trên số liệu đã lưu; chỗ nào là kiến thức nền chưa mở nguồn thì ghi "chưa kiểm".

Kết luận một dòng: **sửa rồi đi tiếp**. Bỏ T3, hạ T1 xuống phương án dự phòng, giữ T0 làm baseline và cổng. Luận điểm chính là IIT trong chế độ không viết chuỗi (`ans`), có hai cổng CPU và một pilot GPU quyết định trước khi chi quota lớn.

## 0. Hai số liệu quyết định toàn bộ đánh giá

**Số 1: trần phần dư sau T0 (tính từ bảng cổng 0 của I2, chuỗi đã lưu R83 và R84, backadj trên 1100 câu).** Số lỗi = n nhân (1 − độ đúng) theo ba nhóm của I2.

| Mô hình trace | Lỗi khi cạnh đúng | Lỗi khi cạnh sai vô hại | Lỗi khi cạnh sai có hậu quả | Tổng lỗi | Phần do đọc cạnh có hậu quả | Độ đúng nếu sửa hết lỗi đọc có hậu quả |
|---|---|---|---|---|---|---|
| Qwen3-8B (472 chuỗi) | 26,0 | 3,0 | 63,0 | 92,0 (19,5%) | 68% | khoảng 93,9% |
| Llama-3.1-8B (431 chuỗi) | 6,1 | 0,0 | 49,0 | 55,1 (12,8%) | 89% | khoảng 98,6% |

Cột cuối là **cận trên**: nó giả định mọi câu có lỗi đọc có hậu quả trở thành đúng khi đọc đúng. Nhưng các lỗi này dồn ở confounding (n = 47, gộp hai họ), diamondcut (26) và IV (104), mà I2 đo được ở confounding và diamondcut chỉ 52,9% và 52,6% ngay cả khi cạnh đúng (còn lỗi áp quy tắc cuối). Ước lượng thực tế: thay độ đúng trên câu lỗi có hậu quả bằng độ đúng khi cạnh đúng của cùng đồ thị (confounding 12,8 lên 52,9; diamondcut 11,5 lên 52,6; IV 53,8 lên khoảng 90, giả định vì IV có quá ít chuỗi đọc đúng để đo). Gộp hai họ, phần tăng là khoảng 67 câu trên 903 chuỗi (+7,4 điểm) thay vì 112 câu (+12,4 điểm) ở cận trên, tức khoảng 60% cận trên. Áp tỷ lệ đó cho từng họ: **phần dư thực tế sau T0 khoảng 11 đến 12 điểm ở Qwen3-8B và khoảng 6 điểm ở Llama**; cận trên của phần dư là khoảng 6 và 1,5.

Cả hai con số đều dưới mức phát hiện tối thiểu khoảng 15 điểm trên 165 câu backadj (mục 4.3), và T1 chỉ lấy được một phần của phần dư đó. Trên 1580 câu (mức phát hiện khoảng 10) thì phần dư Qwen ở sát ngưỡng, nhưng chấm 1580 câu ở chế độ trace bằng sinh HF tốn khoảng 70 phút mỗi cánh. Nghĩa là T1 trên mô hình trace khó đo được trên CLadder sau T0; nó chỉ còn chỗ rõ nếu T0 không sửa được lỗi đọc. Pilot A ở mục 4.4 đo đúng điều này.

**Số 2: khoảng cách giữa chế độ có chuỗi và chế độ chỉ đáp án.** Qwen3-8B: `ans` backadj 57,0 so với trace 77,0 đến 84,8 (khoảng 23 điểm). Llama: `ans` 78,2 so với trace 86,7 đến 89,7 (khoảng 10 điểm). Đây là chỗ còn phần dư lớn và đo được, và cũng là chỗ Round 71 đã thấy thất bại cơ chế: probe trên trạng thái ẩn của mô hình gốc đọc được backadj 70 đến 74% khi câu chuyện mới nhưng chỉ 51 đến 61% khi đồ thị mới, tức biểu diễn riêng theo đồ thị. Một mục tiêu huấn luyện ép biến định danh thành biến chung cho mọi đồ thị nhắm thẳng vào thất bại đã đo này.

Hai số này là lý do tôi chọn lõi khác với khuyến nghị của I1 và I2 (mục 2).

## 1. Tính phù hợp với CLAUDE.md mục 2

| Yêu cầu | Đánh giá | Vi phạm hoặc rủi ro |
|---|---|---|
| 2.1 Chỉ mô hình trên 7B | Đạt: Qwen3-8B, Llama-3.1-8B | I1 mục 4.7 và 5.6 đề xuất smoke test "trên một mô hình nhỏ". Nếu đó là mô hình tiền huấn luyện 0,5B đến 7B thì vi phạm câu chữ của mục 2.1 ("không chạy"). Thay bằng cấu hình Llama khởi tạo ngẫu nhiên vài lớp, chỉ kiểm mã, không tải trọng số |
| 2.2 Causal LLM | Đạt: mô hình trả lời câu hỏi định danh, engine là giáo viên và bộ kiểm | Không |
| 2.3 Cải thiện đo được so với baseline mạnh cùng chi phí | **Rủi ro cao như đang viết.** Baseline mạnh cùng điều kiện suy luận không phải hệ engine (90,3, dùng công cụ, chế độ khác) mà là: CoT gốc cùng harness, tự nhất quán m=3 và PoT cùng hoặc hơn số token, và quan trọng nhất là đối chứng cùng dữ liệu cùng số bước (`ans` trên v3, SFT trên cặp phản thực không có mục tiêu can thiệp). H-A1 trong `proposal_r85_architecture.md` (độ đúng tổng ít nhất +8 so với gốc ở hai họ) là chỉ số sai: độ đúng tổng bị chi phối bởi các loại có sàn bề mặt 75,4% (ate 90,9, ett 95,4, collider_bias 100), và Qwen3-8B mất 8 đến 10 điểm tổng vì quên. Chỉ số chính phải là backadj và cặp đổi cạnh | Thay H-A1 đến H-A4 bằng bộ giả thuyết ở mục 4.5 |
| 2.4 Ưu tiên thí nghiệm cải thiện mô hình, không chạy thừa | Đạt về hướng; nhưng thang bốn tầng tuần tự (T0→T1→T2→T3) tốn 61 đến 68 giờ, gấp rưỡi quota dùng được | Cắt (mục 2) |
| 3c Không phải cải thiện quá dễ | T0 một mình là sửa độ phủ bộ sinh: đúng loại "quá dễ" mà 3c cấm làm đóng góp. Chỉ được là baseline và cổng | Viết rõ trong bài: T0 là baseline, không phải đóng góp |
| 3d Tính tổng quát | CaLM Lite (ứng viên bộ thứ hai của I3) là bộ tổng hợp, không phải dữ liệu thật; chỉ được gọi là "bộ văn bản thứ hai có khuôn câu khác". Thêm rủi ro ô nhiễm: CauGym huấn luyện trực tiếp trên CaLM, và CaLM công bố trước ngày cắt dữ liệu của hai mô hình | Không tuyên bố tổng quát sang dữ liệu thật; ba cổng dữ liệu thật đã đóng (trần 26 đến 29%) |
| 3e Không tuyên bố tính mới thuật toán | Tên "Verified Interchange Distillation" gần như trùng tên và ý với DIITO (Wu, Geiger và cộng sự, "Causal Distillation for Language Models", NAACL 2022, arXiv 2112.02505; kiến thức nền, chưa mở trang trong phiên này), vốn dùng chính mục tiêu interchange intervention để chưng cất. Đặt tên như một phương pháp mới là mời phản biện | Đổi tên thành mô tả thực nghiệm, không gắn nhãn phương pháp |
| 5 Ngân sách GPU | Đề xuất vượt quota (mục 4.2) | Cắt |

## 2. Có phải "đủ phức tạp và khôn ngoan" hay là gói kỹ thuật?

Như đang viết, đây là gói bốn kỹ thuật (dữ liệu, step-DPO, IIT, aLoRA), mỗi cái có tiền lệ, mỗi tầng một câu hỏi khác nhau, và không có một câu khẳng định nào mà bài sống hay chết theo nó. Một AC sẽ viết: "Đóng góp phân tán; mỗi thành phần là ứng dụng của kỹ thuật đã có vào CLadder; ablation chủ yếu trên một bộ tổng hợp khuôn mẫu". Thứ tự tuần tự còn tạo nhiễu xác định: T1 chạy trước T2 sẽ ăn phần dư mà T2 cần để chứng minh mình, nên mọi hiệu ứng của T2 đo trên phần dư đã thu nhỏ.

### Một luận điểm chính đề xuất

> Chưng cất bằng đáp án (cùng dữ liệu engine) cho mô hình 8B một bộ quy tắc riêng theo đồ thị, không phải biến định danh chung. Một mục tiêu interchange intervention với mô hình mức cao là thuật toán định danh back-door của engine ép biến "có đường back-door mở" và "tập hiệu chỉnh hợp lệ" thành biến can thiệp được, chung cho đồ thị chưa thấy, và nhờ đó mô hình trả lời trực tiếp (không viết chuỗi) đạt mức của mô hình viết chuỗi trên cặp đổi một cạnh.

Câu này có ba điểm kiểm được và có thể thất bại: (i) hành vi: `ans + IIT` hơn `ans + cặp phản thực (SFT thường)` trên độ đúng cặp đổi cạnh; (ii) cơ chế: IIA trên đồ thị chưa thấy cao và vượt đối chứng xoay ngẫu nhiên và IIT nhãn xáo; (iii) nội hóa: `ans + IIT` không kém trace-v3 quá 3 điểm trên backadj với dưới 5% số token. Nó cũng trả lời trực tiếp kết quả âm "Controlled Synthetic Worlds" (ICLR 2026, theo I3: mô hình hấp thụ cơ chế cục bộ mà không hình thành mô hình nhân quả nội bộ) và kết quả âm của chính repo (R71 probe, R83 trace_aux rỗng).

**Hai thành phần giữ lại.**
1. T2, IIT, nhưng chuyển sang chế độ chỉ đáp án, can thiệp ở token cuối của prompt (và tùy chọn ở token cuối câu nêu cạnh cho biến đọc cạnh). Lý do chuyển: trong chế độ trace, V1 được viết ra bằng chữ ở dòng danh sách cạnh và dòng đường back-door; I2 cho thấy đáp án đi theo đồ thị tự viết (29 đến 49% khi lỗi có hậu quả). Can thiệp một vị trí ẩn ở cuối dòng cạnh phải cạnh tranh với attention vào chính văn bản đó, nên IIA hoặc thất bại vì lý do cơ học hoặc chỉ giám sát token phân kỳ đầu tiên. Đây là lỗi thiết kế của I1 mục 4.2 điểm 5, không phải chi tiết cài đặt.
2. Bộ đo cặp đổi cạnh E4a dựng từ văn bản CLadder (I2 mục 4.2), cộng phân tích cơ chế M3, M4 của I3 (IIA, xoay ngẫu nhiên, ablate không gian con chống ảo giác Makelov). Đây không phải thành phần huấn luyện mà là thước đo, nhưng không có nó luận điểm không kiểm được.

T0 không tính là thành phần: nó là nền dữ liệu chung và là cổng.

**Bỏ gì và vì sao.**
1. T3 (aLoRA tự gọi): kỹ thuật thuần, độ mới thấp (aLoRA 2504.12397 và LoRAMoE 2312.09979 đã có đúng cơ chế), giải bài toán quên vốn là tính chất riêng của Qwen3-8B (Llama tăng +2,8 đến +3,8 tổng), và định tuyến post hoc đã cho biết độ lớn (+4,8 đến +6,1). Đưa sang phần hướng mở. Cách rẻ để giảm quên trong bài là trộn đủ loại truy vấn vào dữ liệu v3, không cần kiến trúc.
2. T1 (Exact-Step Preference): hạ xuống phương án dự phòng. Lý do định lượng ở mục 0: sau T0 phần dư trên mô hình trace thực tế khoảng 11 đến 12 điểm (Qwen) và khoảng 6 (Llama), cận trên của phần dư chỉ 6 và 1,5; T1 chỉ lấy được một phần của số đó, dưới mức phát hiện khoảng 15 điểm trên 165 câu. Lý do độ mới: giám sát quá trình bằng bộ kiểm hình thức đã có tiền lệ (Step-DPO 2406.18629; nhãn bước bằng bộ kiểm hình thức kiểu FoVer, Kamoi và cộng sự 2025, kiến thức nền, chưa kiểm). T1 chỉ mở lại nếu Pilot A cho thấy v3 không sửa được lỗi đọc (lỗi cạnh có hậu quả còn từ 10% chuỗi backadj trở lên).
3. GRPO, Coconut, looped: đã đúng khi loại ở I1 và I2.

**Thiếu gì để đủ A*.** Một đối chứng cùng ngân sách với dữ liệu của đối thủ trực tiếp (CauGym hoặc CauSim) trên cùng bộ đo; bộ văn bản thứ hai khớp loại (CaLM Lite BAS, số câu chưa đếm); ít nhất hai họ mô hình cho luận điểm chính; và đối chứng nội hóa kiểu iCoT (Deng và cộng sự 2405.14838, cắt dần bước trung gian) vì đó là baseline tự nhiên cho "trả lời trực tiếp mà vẫn suy luận". Nếu không có đối chứng iCoT, reviewer sẽ hỏi IIT có hơn cách nội hóa đơn giản nhất không. Ở quota tuần này iCoT chỉ làm được như một cánh một hạt giống, mô tả.

## 3. Phản biện độ mới

| Thành phần | Tiền lệ gần nhất | Mức tuyên bố chấp nhận được |
|---|---|---|
| T0 dữ liệu tổng hợp từ SCM ngẫu nhiên | CauGym 2602.06337 (SFT, DPO, GRPO trên tác vụ nhân quả tổng hợp, 14B đạt 93,5% CaLM), CauSim 2605.09079, Axiomatic training 2407.07612 (Llama-3-8B, theo H3, chưa kiểm) | Không mới. Chỉ có thể nói về thiết kế đánh giá: đồ thị không đẳng cấu có nhãn vai trò với đồ thị đánh giá, đối chứng `ans` |
| T1 step-DPO với bộ kiểm chính xác | Step-DPO 2406.18629, Math-Shepherd 2312.08935, Iterative RPO 2404.19733, nhãn bước bằng bộ kiểm hình thức (FoVer, chưa kiểm) | Ứng dụng. "Bộ kiểm định danh có cờ hậu quả" là chi tiết đúng và hay (I2 mục 1) nhưng không đủ làm luận điểm A* |
| T2 IIT | IIT gốc 2112.00826 (Geiger và cộng sự, ICML 2022 theo kiến thức nền; trang không ghi venue), IIT cho LM subword 2212.09897, DIITO 2112.02505 (IIT dùng để chưng cất, giáo viên là mạng nơ-ron), DAS 2303.02536, Boundless DAS 2305.08809 (7B, chỉ phân tích), CausalGym 2402.12560 và MIB 2504.13151 (DAS là phương pháp định vị tốt nhất) | IIT với mô hình mức cao là thuật toán ký hiệu chính là thiết lập gốc của Geiger; cái chưa thấy trong ba khảo sát là: mô hình mức cao là thuật toán định danh nhân quả, áp lên LLM 8B tiền huấn luyện bằng QLoRA, đo tổng quát sang đồ thị và khuôn câu chưa thấy, có đối chứng cùng dữ liệu không có mục tiêu can thiệp. Tuyên bố ở mức thực nghiệm: "khảo sát này không tìm thấy", không "chưa ai làm", không tính mới thuật toán |
| T3 aLoRA | aLoRA 2504.12397, LoRAMoE 2312.09979, HydraLoRA 2404.19245 | Kỹ thuật, không khoa học |
| "Algorithmic distillation" | "Algorithm Distillation" (Laskin và cộng sự 2022) là RL trong ngữ cảnh, nghĩa khác hẳn; neural algorithmic reasoning (CLRS, giám sát gợi ý bước) là tiền lệ cho giám sát trace | Không dùng cụm "algorithm distillation" trong tiêu đề để tránh nhầm |

Điểm mạnh thật của hồ sơ, đã có số: đồ thị chưa thấy theo đẳng cấu có nhãn vai trò, đối chứng `ans` cho kết quả hai họ trái nhau (Qwen 57,0, Llama 78,2), chẩn đoán lỗi đọc câu ghép có số đo bước, đo quên theo loại. Một bài phân tích trung thực dựa trên những điểm này đã ở mức Findings; luận điểm IIT là thứ có thể đưa lên A* nếu cơ chế đạt.

## 4. Thiết kế thí nghiệm

### 4.1 Hai cổng CPU bắt buộc trước GPU

**Cổng C1, không suy biến của IIT.** Nếu đầu ra mức cao chỉ phụ thuộc một biến (backadj: đáp án là hàm của V2), thì khi hoán đổi V2 từ nguồn sang nền, đích phản thực luôn bằng nhãn của câu nguồn. Khi đó IIT suy biến thành "vị trí p phải mang đáp án của nguồn", tức gần như SFT trên cặp, và đối chứng "cặp phản thực SFT" sẽ bằng nó theo cấu tạo. IIT chỉ có nội dung khi đích khác cả nhãn nền lẫn nhãn nguồn. Ở ate điều đó xảy ra tự nhiên: công thức chọn theo V1 của nguồn, số liệu lấy từ nền. Cổng: liệt kê mô hình mức cao trên bộ sinh v3, đo tỷ lệ cặp can thiệp có đích khác nhãn nguồn và khác nhãn nền, **tính riêng theo loại truy vấn**. Ngưỡng đăng ký: ít nhất 30% cặp huấn luyện **trong riêng backadj**, vì H1 đo trên backadj; ngưỡng gộp có thể đạt hoàn toàn nhờ cặp ate, khi đó H1 kiểm một thứ mà IIT không cung cấp ở backadj. Ở backadj, theo phân tích trên, tính không suy biến chỉ có thể đến từ biến đọc cạnh E (ví dụ "có cạnh V→Y") đặt ở token cuối câu nêu cạnh: đích là hàm của E nguồn cộng các cạnh còn lại của nền, nên khác cả hai nhãn ở một phần đáng kể cặp. Nếu backadj không qua cổng sau khi đã thêm E, H1 không được đăng ký làm giả thuyết chính; chuyển H4 (tổng hợp, có ate) lên làm chính và hạ mục tiêu.

**Cổng C2, bộ sinh v3 và E4a.** (a) v3 với các họ khuôn câu F1 đến F5, chia theo họ (leave-realizer-out); bộ phân loại bề mặt rời đồ thị dưới 55% trên ate và backadj. (b) E4a: từ câu backadj CLadder, sửa đúng câu nêu cạnh theo khuôn của chính CLadder, nhãn tính lại bằng engine, chỉ giữ cặp đổi nhãn; nhãn engine trên câu gốc khớp nhãn vàng 100% (đã có 1580/1580). (c) Bộ phân loại bề mặt trên cặp: tỷ lệ cặp nó đúng cả hai không vượt 5%. (d) **Niêm phong**: tập 1100 câu đã được nhìn từ R74 và đã dẫn tới nhiều quyết định thiết kế (chẩn đoán 17/12 cũng trên nó). Dựng E4a xác nhận trên khoảng 1415 câu backadj nằm ngoài tập 1100 và chỉ chạy một lần cho verdict; phần E4a từ 165 câu trong tập 1100 dùng làm tập phát triển. Sinh vài bản sửa cho mỗi câu để đạt 800 đến 1500 cặp.

Mã smoke test cho hook IIT, xoay trực giao fp32 trên NF4 và gradient checkpointing chạy trên cấu hình Llama khởi tạo ngẫu nhiên, không tải mô hình tiền huấn luyện nhỏ (mục 1).

### 4.2 Quota và khả thi trên 2×T4

Từ `docs/gpu_budget.md`, giờ đã ghi từ 12/12 (ngày đặt lại gần nhất được ghi, chưa kiểm chứng): nguyenpn khoảng 6,5 giờ (1,9 + 1,9 + 0,5 + 2,2), ngpnguyen khoảng 8,4 giờ (0,25 + 1,9 + 0,45 + 1,2 + khoảng 1,2 + 0,5 + 0,7 + 2,2). Nếu con số "khoảng 27 giờ mỗi tài khoản" là trước R84 thì còn khoảng 25; nếu chu kỳ bắt đầu 12/12 thì còn khoảng 23,5 và 21,6. Lấy con số thận trọng 45 giờ cả hai, trừ 20% dự phòng còn **khoảng 36 giờ dùng được**, và nếu quota đặt lại khoảng 19/12 thì phần này phải dùng trong khoảng hai ngày (bốn phiên song song, đủ thời gian tường). Phải kiểm lại ngày đặt lại trước khi lập lịch.

Đề xuất đầy đủ của synthesis: T1 16 đến 23 giờ, T2 23 giờ cộng 10 giờ Llama, T3 12 giờ, tức 61 đến 68 giờ: **không khả thi tuần này**, và vi phạm quy tắc 20% dự phòng.

Thiết kế cắt gọn, ước lượng theo số đo đã có (R83 Qwen `ans` 36 phút, trace 54 phút cho 250 bước; R84 Llama `ans` 40, trace 52 đến 68 phút; IIT nhân 2,2 đến 2,5 theo I1). Một lợi thế lớn của chế độ `ans`: đánh giá bằng một lượt forward đọc logit yes/no, không sinh chuỗi, nên chấm 1580 câu cộng 3000 câu cặp chỉ khoảng 15 đến 25 phút (ước lượng, chưa đo), thay vì 2,7 giây mỗi câu khi sinh HF. Điều này cho phép n lớn, tức công suất.

| Bước | Cánh tay (Qwen3-8B trừ khi ghi khác) | Giờ kernel ước lượng |
|---|---|---|
| Pilot A (cổng T0) | ans-v3 s0, trace-v3 s0 (một T4 mỗi cánh), chấm E4a phát triển, backadj 1100, chuỗi trace để đo lại tỷ lệ lỗi cạnh có hậu quả | khoảng 2 |
| Pilot B (cổng IIT), song song trên tài khoản kia | ans-v3 + IIT s0, ans-v3 + cặp phản thực SFT s0, cùng dữ liệu, cùng số bước, cùng hạt giống | khoảng 2 |
| Chính | ans+IIT và ans+cặp, hạt giống 1 đến 4 (ghép cặp: cùng khởi tạo LoRA và thứ tự dữ liệu) | khoảng 7 |
| Đối chứng | ans-v3 s1 đến s4; IIT nhãn xáo s0, s1; trace-v3 s1, s2 cho giả thuyết nội hóa | khoảng 7 |
| Cơ chế | IIA, xoay ngẫu nhiên, ablate không gian con trên mọi adapter (không huấn luyện) | khoảng 2 |
| Nhân bản | Llama-3.1-8B: ans+IIT và ans+cặp, 3 hạt giống | khoảng 5,5 |
| Tổng | | **khoảng 25,5 giờ**, còn khoảng 10 giờ cho CaLM Lite, cánh iCoT một hạt giống, hoặc chạy lại do hạ tầng |

**Cùng chi phí.** Một bước IIT tốn khoảng 2,2 đến 2,5 lần một bước SFT (I1), nên so ans+IIT với ans+cặp "cùng số bước" chưa phải cùng chi phí theo CLAUDE.md mục 2.3. Pilot B đo thời gian tường mỗi bước của hai cánh; đăng ký trước rằng ở các hạt giống xác nhận, ans+cặp nhận cùng thời gian GPU với IIT (thêm bước hoặc thêm epoch trên cùng bể cặp). Cánh `ans` rẻ, nên phần này thêm khoảng 1,5 đến 3 giờ, nâng tổng lên khoảng 27 đến 28,5 giờ, vẫn trong 36 giờ dùng được.

Rủi ro kỹ thuật chưa đo: IIT hai lượt trên NF4 với fp16 trên T4 (không bf16) có thể mất ổn định; bộ nhớ của lượt nguồn không gradient cộng lượt nền có gradient ở 8B trên 16 GB với chuỗi ngắn có lẽ vừa nhưng chưa đo. Pilot B đo cả hai.

### 4.3 Công suất với n thực tế

Tính tay, hai phía, α = 0,05, công suất 80% (hệ số 2,8 nhân sai số chuẩn).

1. backadj trong tập 1100 câu: n = 165, 23 câu chuyện, 10 đồ thị. Sai số chuẩn một cánh ở độ đúng 80%: 3,1 điểm. Hiệu ghép cặp với tỷ lệ bất đồng 0,2: sqrt(0,2/165) = 3,5 điểm; nhân hệ số thiết kế cụm khoảng 1,5 (23 câu chuyện): 4,3 điểm. Nhiễu hạt giống: ba hạt giống trace Qwen 77,0; 80,0; 84,8 cho độ lệch chuẩn 3,9; trung bình ba hạt giống có sai số 2,3; hiệu hai cánh thêm khoảng 3,2. Tổng khoảng 5,3 điểm, **mức phát hiện tối thiểu khoảng 15 điểm**. Kết luận: trên tập này chỉ hiệu cỡ khoảng cách ans so với trace ở Qwen (khoảng 23) là phát hiện được; mọi ngưỡng +5 hay +8 trên 165 câu là không kiểm được, chỉ để mô tả.
2. Toàn bộ 1580 câu backadj (47 câu chuyện, 158 câu mỗi đồ thị), chỉ khả thi về chi phí ở chế độ `ans` chấm bằng logit: hiệu ghép cặp sqrt(0,2/1580) = 1,1 điểm; hệ số thiết kế theo câu chuyện khoảng 2 đến 2,7 (34 câu mỗi câu chuyện, ICC giả định 0,03 đến 0,05) cho 1,6 đến 1,8; cộng nhiễu hạt giống 3,2 với ba hạt giống hoặc 2,5 với năm hạt giống. Mức phát hiện khoảng 10 điểm với ba hạt giống, **khoảng 8,5 với năm hạt giống**. Nhiễu hạt giống là thành phần chi phối, nên năm hạt giống cho cánh `ans` (rẻ, khoảng 40 phút) đáng hơn tăng số câu. Ghép cặp hạt giống giữa IIT và cặp phản thực (cùng khởi tạo, cùng thứ tự dữ liệu) làm giảm phần này thêm.
3. Cụm theo đồ thị chỉ có 10 đơn vị và độ đúng theo đồ thị dao động từ 0 đến 100%; nếu cụm theo đồ thị thì khoảng tin cậy rộng tới mức vô dụng. Đăng ký trước đơn vị cụm chính là câu chuyện (47 trên toàn bộ, 23 trên tập 1100), báo theo đồ thị như mô tả, không gộp.
4. E4a khoảng 800 cặp: hiệu độ đúng cặp với tỷ lệ bất đồng khoảng 0,3: sqrt(0,3/800) = 1,9 điểm, mức phát hiện 5,4 trước cụm, khoảng 7 đến 8 sau cụm (hệ số 1,5 đến 2), và **khoảng 9 đến 10 khi cộng nhiễu hạt giống** (khoảng 2,5 điểm với năm hạt giống ghép cặp). Ngưỡng +8 của H1 vì vậy sát mức phát hiện với 800 cặp; cần khoảng 1500 cặp trở lên (sinh nhiều bản sửa mỗi câu) để H1 có công suất khoảng 80%. Ngưỡng +5 không kiểm được ở quy mô này. Lưu ý: số kiểu sửa cạnh khác nhau trên mười đồ thị có hạn (ước khoảng 20 đến 40 cặp đồ thị và kiểu sửa); báo thêm phân tích độ nhạy cụm theo kiểu sửa.
5. Bộ OOD của bộ sinh (họ khuôn câu chưa thấy, đồ thị 6 đến 7 nút): n ≥ 600 trên ít nhất 100 đồ thị, cụm theo đồ thị có đủ đơn vị, mức phát hiện khoảng 6 điểm. Vòng tròn với bộ sinh nên chỉ là thứ cấp.

### 4.4 Thứ tự pilot tối thiểu và luật dừng

1. CPU: cổng C1 và C2 (mục 4.1), cộng kiểm lại ngày đặt lại quota. C1 hỏng sau khi đã thêm biến ate và biến đọc cạnh: đóng IIT, chuyển sang phương án dự phòng (T1 nếu Pilot A cho phép, nếu không thì bài phân tích).
2. Pilot A và Pilot B chạy song song trên hai tài khoản (B không cần kết quả của A, chỉ cần dữ liệu v3).
   - Luật đọc Pilot A: (a) nếu trace-v3 còn lỗi cạnh có hậu quả từ 10% chuỗi backadj trở lên, T1 mở lại làm dự phòng; (b) nếu ans-v3 đạt backadj từ 90% trên 1100 và độ đúng cặp E4a phát triển từ 80%, không còn gì để nội hóa: luận điểm IIT mất phần hành vi, chỉ còn phần cơ chế, hạ mục tiêu xuống bài phân tích; (c) ghi khoảng cách trace-v3 trừ ans-v3 làm phần dư cho giả thuyết nội hóa.
   - Luật đi tiếp Pilot B: loss IIT giảm; IIA trên đồ thị chưa thấy của tập phát triển tổng hợp từ 0,6 trở lên và hơn xoay ngẫu nhiên từ 0,2; độ đúng cặp E4a phát triển của ans+IIT không thấp hơn ans+cặp quá 5 điểm; ghi thời gian tường mỗi bước của hai cánh để đặt số bước cùng chi phí cho phần chính. Hỏng ở hai cấu hình (lớp giữa và lớp hai phần ba; hạng 16 và 32) thì đóng IIT, ghi worklog, rẽ nhánh. Không thử cấu hình thứ ba.
3. Chính và đối chứng chỉ chạy khi cả hai pilot qua. Llama chỉ chạy khi H1 ở Qwen3-8B đạt.

### 4.5 Giả thuyết và ngưỡng đề nghị đăng ký (thay H-A1 đến H-A4 của `proposal_r85_architecture.md`)

Đề nghị này nằm trong file đánh giá; phiên chính chép vào REVIEW.md khi đăng ký, không sửa file đề xuất cũ.

- **H1 (chính, hành vi).** Trên E4a niêm phong (cặp đổi cạnh từ khoảng 1415 câu backadj CLadder ngoài tập 1100), trung bình năm cặp hạt giống ghép, độ đúng cặp của ans+IIT trừ ans+cặp phản thực SFT (cùng bể cặp, **cùng thời gian GPU**, tức ans+cặp được thêm bước cho bằng chi phí IIT) ít nhất **+8**, trên ít nhất 1500 cặp, cận dưới khoảng tin cậy bootstrap theo cụm câu chuyện lớn hơn 0, ở Qwen3-8B. Sàn của chỉ số: 0 cho mô hình bỏ qua đồ thị, 25% cho đoán ngẫu nhiên.
- **H2 (cơ chế).** IIA của ans+IIT trên đồ thị và họ khuôn câu chưa thấy ít nhất 0,80, hơn IIT nhãn xáo và xoay ngẫu nhiên cùng chiều ít nhất 0,25; ablate không gian con làm backadj giảm ít nhất 15 điểm trong khi marginal và correlation giảm không quá 3 (chọn lọc). Cùng phép đo trên ans+cặp làm đối chứng: nếu ans+cặp cũng đạt IIA tương đương thì phần cơ chế không thuộc về mục tiêu IIT.
- **H3 (nội hóa, không kém).** Trên 1580 câu backadj, ans+IIT không thấp hơn trace-v3 quá 3 điểm (cận dưới của hiệu lớn hơn −3), với số token sinh dưới 5% của trace-v3. Mô tả nếu trace-v3 chỉ có ba hạt giống.
- **H4 (khuôn câu khác).** Trên bộ OOD của bộ sinh (n ≥ 600, ≥ 100 đồ thị), ans+IIT trừ ans+cặp ít nhất +5, cận dưới theo cụm đồ thị lớn hơn 0. Thứ cấp.
- **H5 (nhân bản).** Dấu và cận dưới dương của H1 lặp lại ở Llama-3.1-8B với ba hạt giống; ngưỡng +5 vì khoảng trống ở Llama nhỏ hơn (ans 78,2 so với trace khoảng 88).
- **H6 (quên, mô tả).** Độ đúng tổng 1100 câu và bộ không nhân quả 300 câu của ans+IIT so với mô hình gốc và ans-v3, báo theo loại; không là điều kiện đạt.
- **Quy tắc đọc viết trước.** H1 đạt, H2 đạt: luận điểm chính. H1 đạt, H2 hỏng: lợi ích hành vi từ mục tiêu can thiệp nhưng không có bằng chứng cơ chế, mức Findings. H1 hỏng, H2 đạt: mục tiêu tạo biến can thiệp được mà không đổi hành vi, kết quả phân tích. Cả hai hỏng: IIT là tăng cường dữ liệu, báo kết quả âm có công suất. Holm trên H1, H2, H4, H5.

## 5. Rủi ro chết người nhất và phép thử CPU rẻ nhất

**Rủi ro 1: không còn phần dư sau T0, hoặc phần dư nhỏ hơn mức phát hiện.** Với mô hình trace, phép tính ở mục 0 cho phần dư thực tế khoảng 11 đến 12 điểm (Qwen) và khoảng 6 (Llama), cận trên của phần dư 6 và 1,5, so với mức phát hiện 10 đến 15. Đây là lý do T1 bị hạ và luận điểm chuyển sang chế độ `ans`, nơi phần dư đo được là khoảng 23 điểm ở Qwen. Phép thử CPU rẻ nhất (khoảng một giờ, nên làm thành `tools/residual_ceiling.py` từ mã cổng 0 của I2): tính lại bảng mục 0 theo từng hạt giống và từng đồ thị, và tính cho chuỗi `ans` không có chuỗi thì không làm được, nên phần dư của `ans` chỉ đọc được từ Pilot A.

**Rủi ro 2: IIT suy biến hoặc rỗng.** Hai cơ chế: (a) suy biến cấu tạo khi đầu ra mức cao chỉ phụ thuộc một biến (đích phản thực bằng nhãn nguồn), khi đó IIT trùng với SFT trên cặp; (b) DAS tìm được "căn chỉnh" ngay cả khi không có cơ chế (Makelov 2311.17030), khiến IIA cao nhưng vô nghĩa. Phép thử CPU rẻ nhất cho (a) là cổng C1 (liệt kê mô hình mức cao, đếm tỷ lệ đích khác cả hai nhãn; vài phút). (b) không thử được trên CPU; đối chứng xoay ngẫu nhiên, IIT nhãn xáo và ablate chọn lọc trong H2 là phép thử trên GPU, chi phí đã tính.

## 6. Kết luận

**Sửa rồi đi tiếp.** Đề xuất phù hợp mục tiêu về đối tượng (mô hình 8B, causal LLM) nhưng như đang viết thì vượt quota gần gấp đôi, đo trên chỉ số sai (độ đúng tổng), gói bốn kỹ thuật không có luận điểm duy nhất, và lõi IIT đặt ở vị trí (cuối dòng cạnh trong chuỗi) mà chính dữ liệu của repo cho thấy bị văn bản lấn át. Sửa thành một luận điểm: IIT với mô hình mức cao là thuật toán định danh, ở chế độ chỉ đáp án, đo bằng cặp đổi cạnh niêm phong và cơ chế có đối chứng; T0 là baseline, T1 dự phòng, T3 bỏ.

Ba việc đầu tiên.
1. CPU: cổng C1 (không suy biến của IIT) và bảng trần phần dư theo hạt giống và đồ thị; kiểm ngày đặt lại quota của nguyenpn và ngpnguyen.
2. CPU: bộ sinh v3 theo họ khuôn câu và bộ E4a (phát triển trên 165 câu của tập 1100, niêm phong trên khoảng 1415 câu còn lại), qua cổng nhãn vàng và bộ phân loại bề mặt trên cặp; smoke test mã IIT trên mô hình khởi tạo ngẫu nhiên; đăng ký Round 85 (H1 đến H6, luật pilot) trong REVIEW.md.
3. GPU: Pilot A (ans-v3 và trace-v3, nguyenpn) và Pilot B (ans+IIT và ans+cặp, ngpnguyen) song song, mỗi cái tối đa 2 giờ; đọc theo luật mục 4.4 trước khi chi phần quota còn lại.
