# Bài 1: bản nháp cấu trúc (11/11/2026)

Tên làm việc: **Mỗi bước viết ra gộp được bao nhiêu bước tính? Ngưỡng ngân sách token của chuỗi suy luận phụ thuộc phép tính và mô hình, và các điểm quan trọng của bước không dự đoán được nó.**

Tình trạng: khung đã đủ để viết bản thảo thô; ba khoảng trống còn lại ghi ở mục 5. Số liệu lấy từ `REVIEW.md` (mỗi vòng đăng ký giả thuyết trước khi chạy).

## 1. Mở đầu
Chuỗi suy luận dài tốn token, nên nhiều công trình chấm điểm từng bước để cắt (PNS của Yu, step entropy, IGPO, LIFT). Giả định ngầm: điểm quan trọng của bước cho biết bước đó cần thiết ra sao. Ta kiểm tra giả định này bằng ground truth và các đối chứng, rồi đo trực tiếp giới hạn của việc bỏ bước trên tác vụ có chuỗi tối thiểu biết trước.

## 2. Các đóng góp (theo mức chắc chắn)
1. **Điểm quan trọng của bước không dự đoán giá trị huấn luyện của bước** (Round 14 đến 16). AUROC với bước thừa cài sẵn: LOO 0.66–0.81, PNS 0.54–0.68, entropy dưới 0.4. Xóa bước ít quan trọng nhất không tốt hơn xóa bước quan trọng nhất ở 1.5B và 3B (+9.3 điểm ở 7B). Độ giảm độ đúng sau SFT gần như tuyến tính theo tỷ lệ token (Δ ≈ 63·tỷ lệ − 64, r = 0.94, 42 cách cắt, phân tích sau).
2. **Giữ phép tính có ích nhưng không đủ** (Round 17, 19): chuỗi chỉ giữ phép tính nằm trên đường xóa bước 10–12 điểm nhưng vẫn kém chuỗi đầy đủ 4–17 điểm; giữ mọi số không giúp thêm.
3. **Ngưỡng ngân sách token là điểm gãy, có chuỗi tối thiểu biết trước** (Round 20 đến 24): trên tra con trỏ, mỗi bước viết ra gộp được khoảng 3 đến 4 phép tra; độ đúng ở bước nhảy 4 là 0.36, 0.70, 0.92 (1.5B, 3B, 7B, trung bình theo seed); kết quả của 3B rất phụ thuộc seed (0.57–0.91). Qwen3-1.7B gãy ở 4→5. Loss cuối dự đoán độ đúng (Spearman −0.96, 13 lần chạy).
4. **Sức chứa phụ thuộc phép tính** (Round 22–23): cộng dồn số nhỏ không có điểm gãy (≥ 12 phép cộng mỗi bước ở 79–85%). Cộng modulo 10 không hội tụ nên không dùng được.
5. **Bias của PNS chỉ ở mô hình nhỏ nhất** (Round 14, 14c): 0.28 ở 1.5B, ≈ 0 từ 3B trở lên.
6. **Chép kết quả sai giảm theo quy mô nhưng không biến mất** (Round 18): 99.5 → 92 → 85.5 → 66 → 76.7% (1.5B đến 32B; 14B và 32B ở 4-bit, nguồn lượng tử hóa khác nhau).

## 3. Phương pháp
Bước thừa cài sẵn và nhãn "mang phép tính" (đồ thị phụ thuộc số) làm ground truth; cắt cùng số bước theo thứ tự ít quan trọng nhất, nhiều nhất, ngẫu nhiên; SFT LoRA; tác vụ tổng hợp con trỏ và cộng dồn với bước nhảy m; đăng ký trước mọi giả thuyết; bootstrap theo câu hỏi.

## 4. Giới hạn đã biết
Một benchmark thật (GSM8K, bão hòa ở 7B); nhiễu SFT 3–4 điểm và nhiều seed chỉ ở một vài ô; 14B, 32B ở 4-bit; tác vụ tổng hợp; Qwen3 ở chế độ không thinking; nhiều kiểm định.

## 5. Khoảng trống phải lấp trước khi viết bản thảo
1. **Phép tính thứ ba** để khẳng định "phụ thuộc phép tính" (hiện có hai: tra bảng và cộng). Round 26 (theo dõi hoán vị) đã đăng ký và chờ hạn mức GPU.
2. **Mô hình ≥ 14B trên tra con trỏ**: đã có 14B ở bước nhảy 4 (0.97, hội tụ); bước nhảy 6 chưa hội tụ (0.41) nên vị trí gãy của 14B vẫn nằm giữa 4 và 6.
3. **Liên kết điểm gãy với đường token GSM8K**: đã có phân tích thăm dò dùng thống kê trước huấn luyện (bước nhảy hiệu dụng r = −0.86 so với tỷ lệ token r = +0.76, 59 cách cắt); cần đối chứng sạch hơn (chuỗi GSM8K có bước đồng nhất hơn).
4. Một mô hình frontier qua API cho phần chép kết quả sai (cần ngân sách).
5. ~~Đọc toàn văn~~ Đã đọc (xem `docs/related_work_positioning.md`): điểm gãy theo bước nhảy được BAPO dự đoán về lý thuyết; phải đổi cách phát biểu đóng góp thành phép thử thực nghiệm của dự đoán đó.

## 6. Hội nghị
ACL 2027 qua ARR (04/01/2027) nếu 1, 2 và 5 xong kịp; dự phòng ICML 2027 (khoảng 22/01/2027), COLM 2027 (khoảng 30/03/2027, tạm thời), TMLR.

## 7. Hình đã có (`tools/make_figs.py`, `docs/figs/`)
- `fig1_stride_pointer.png`: độ đúng theo bước nhảy trên tác vụ con trỏ cho sáu mô hình. Chú thích cần ghi: 14B chỉ có bước 4 và 6 (QLoRA 4-bit, một seed); dải bóng là khoảng min–max giữa các seed ở bước có nhiều seed và được nội suy giữa các điểm.
- `fig2_seeds_and_cumsum.png`: trái, độ đúng ở bước 4 theo từng seed (1.5B: 5 seed, 3B: 5, 7B: 3, 14B: 1); phải, cộng dồn không có điểm gãy (các lần chạy chưa hội tụ ở Qwen3-1.7B bước 4 và 6 và Qwen2.5-3B bước 4 vẫn nằm trong hình, cần đánh dấu).
- `fig3_copy_scale.png`: tỷ lệ chép kết quả sai theo quy mô, họ Qwen2.5 (14B và 32B ở 4-bit, nguồn lượng tử hóa khác nhau).

## 8. Cập nhật 14/11/2026: phép tính thứ ba chưa có
Round 26 (theo dõi hoán vị) không cho điểm thứ ba hợp lệ: huấn luyện chưa hội tụ ở bước nhảy ≥ 2 (loss 0.08–0.42) và tôi mắc một lỗi đánh giá (giới hạn 72 token cắt cụt chuỗi dài nhất, độ sâu 12 ở bước nhảy 1 bị chấm 0). Hướng quan sát được (chưa có giá trị kết luận): sức chứa mỗi bước viết ra theo thứ tự cộng ≥ 12 > tra bảng 3–4 > hoán vị 1–2. Round 28 (đã đăng ký, đang chạy) sửa giới hạn token và tăng ngân sách huấn luyện để kiểm tra hội tụ; nếu bước 3 không hội tụ ở ít nhất hai mô hình thì phép tính thứ ba bị bỏ khỏi bài.

## 9. Cảnh báo lớn (14/11/2026 chiều): điểm gãy có thể là hiệu ứng của ngân sách huấn luyện
Round 28 giải được tác vụ hoán vị ở 3 phép đổi chỗ mỗi bước viết ra với 3× dữ liệu và 1.5× epoch, trong khi Round 26 (ngân sách nhỏ) cho "sức chứa ≤ 2". Mọi kết quả điểm gãy của tra con trỏ (Round 20–25) dùng 2000–3000 mục và 2 epoch; loss cuối dự đoán độ đúng (Spearman −0.96) và độ đúng của 3B dao động 0.57–0.91 theo seed. Cho đến khi Round 29 (con trỏ với ngân sách lớn) trả lời, **không nên viết "mô hình X có sức chứa k" mà chỉ "mô hình X với ngân sách huấn luyện B có sức chứa k"**. Nếu điểm gãy của 1.5B biến mất ở ngân sách lớn thì đóng góp 3 và 4 của bài phải viết lại thành một phát hiện phương pháp: ước lượng sức chứa bằng SFT phụ thuộc ngân sách huấn luyện, và phải báo hội tụ.

## 10. RÚT LẠI (14/11/2026 tối): điểm gãy của Round 20–25 là hiệu ứng của ngân sách huấn luyện
Với 3× dữ liệu và 1.5× epoch (9000 mục, 3 epoch) trên cùng tác vụ con trỏ: Qwen3-1.7B bước 5 từ 0.46 lên 0.997, bước 6 từ 0.32 lên 0.945; Qwen2.5-3B bước 4 từ 0.57–0.91 lên 1.000, bước 6 đạt 0.938; hoán vị 3 phép mỗi bước được giải ở cả ba mô hình (Round 28). Vì vậy các đóng góp 3 và 4 ở mục 2 (điểm gãy ở 3–4 phép tra, xu hướng theo quy mô 0.36 → 0.70 → 0.92 → 0.97, họ mô hình quan trọng hơn kích thước, sức chứa phụ thuộc phép tính) **không còn đứng như đã viết**. Chúng chỉ mô tả (mô hình, ngân sách 3000 × 2).
Còn lại và có thể làm trục mới của bài: (a) ước lượng sức chứa bằng SFT phụ thuộc mạnh vào ngân sách huấn luyện và vào seed khi chưa hội tụ; loss cuối dự đoán độ đúng (Spearman −0.96) — phải báo hội tụ và đường cong ngân sách; (b) mô hình 1.7B–3B học được gộp ít nhất 5–6 phép tra hoặc 3 phép đổi chỗ mỗi bước viết ra; (c) các kết quả không dựa vào SFT: copy test, kiểm chứng các phép đo bước bằng ground truth, bias PNS. Round 30 tìm xem giới hạn thật nằm ở đâu khi ngân sách đủ lớn (bước 8 và 12). Các kết quả cắt chuỗi GSM8K (Round 14–19) dùng ngân sách nhỏ nên độ lớn của mức giảm có thể thu hẹp khi tăng ngân sách (chưa kiểm tra; Round 31 dự kiến).

## 11. Cập nhật 15/11/2026 (sáng): giới hạn có tồn tại nhưng vị trí phụ thuộc ngân sách
Ở 9000 × 3 mọi lần chạy hội tụ (loss < 0.05) đều có độ đúng ≥ 0.937, mọi lần chưa hội tụ chỉ 0.40–0.64 (phân bố hai đỉnh). Biên của các bước nhảy được giải: Qwen2.5-1.5B giữa 4 và 6, Qwen2.5-3B và Qwen3-1.7B giữa 6 và 8; chỉ-đáp-án (bước 12) không được giải ở 3B và Qwen3-1.7B. So với ngân sách nhỏ biên dịch lên khoảng 1–3 bước. Round 31 (27000 × 3) hỏi biên có tiếp tục dịch không. Round 32 hỏi mức giảm độ đúng của chuỗi GSM8K bị cắt có thu hẹp khi tăng 3× dữ liệu không. Cách viết đúng cho bài: "sức chứa của (mô hình, ngân sách, số seed)", luôn kèm trạng thái hội tụ.

## 12. Hình cuối của bài (15/11/2026): bài đo lường và phương pháp, không phải bài "hiện tượng mới"
Sau Round 31 và 32: (1) biên của bước nhảy được giải dịch lên theo mỗi lần tăng 3× ngân sách (Qwen3-1.7B bước 8: 0.31 → 0.64 → 0.99; Qwen2.5-1.5B bước 6: 0.495 → 0.987), nên "sức chứa" qua SFT không xác định được ở ngân sách tiếp cận được; (2) trái lại mức giảm độ đúng của chuỗi GSM8K bị cắt không thu hẹp khi tăng 3× dữ liệu (random40: −24.0 và −33.4 so với −22.6 và −39.4), nên kết quả cắt chuỗi đứng vững; (3) các kết quả không dựa vào SFT (copy test, kiểm chứng điểm bước, bias PNS) không bị ảnh hưởng. Bản tóm tắt nháp bằng tiếng Anh ở `docs/paper1_abstract_draft.md`. Thiếu: mô hình frontier cho copy test (cần ngân sách API), một seed thứ hai cho Round 32, và đọc kỹ lại phần liên quan của BAPO/Lee để trích dẫn. Đã đến lúc viết bản thảo.

## 13. Cập nhật 29/11/2026: trục mới của bài sau các round 33 đến 45
Các round 33 đến 45 đổi trọng tâm so với các mục 2 đến 12 (bài cắt chuỗi và sức chứa). Trục mới, chắc hơn và liên quan trực tiếp đến câu hỏi nhân quả của luận văn:

**Tên làm việc.** *Faithful execution without verification: language models carry interventions on their own reasoning state to the answer, and do not check them unless cued.*

**Phát biểu chính (mỗi ý có round và ngưỡng đăng ký trước).**
1. **Chép số sai là hành vi mặc định khi đọc đáp án ngay sau chuỗi, không phải bất lực** (Round 33, hai seed): một câu nhắc tính lại hạ tỷ lệ chép từ 80–100% xuống 8–36%; câu trung tính không đổi (−3 đến −7 điểm). Chưng cất tự động (Round 36, hai seed) đưa hành vi thành mặc định, chi phí tùy mô hình.
2. **Chuỗi viết ra là chất trung gian nhân quả** (Round 43, 44, 45): can thiệp do(trạng thái = v') với đáp án suy ra chính xác. Mô hình fine-tune lan truyền 91–100% trên ba tác vụ tổng hợp; mô hình gốc lan truyền 67–79% trên chuỗi GSM8K và sửa lại chỉ 6–11%; kết quả như nhau khi phương trình bên cạnh sai hay đúng (Round 45), và fine-tune trên chuỗi của chính mô hình không đổi (Round 44). Một câu nhắc đổi hành vi sang tính lại (repair 48–97%).
3. **Mô hình không tự kiểm tra lỗi của chính nó** (Round 37–40): cơ chế kích hoạt học được chọn lọc với lỗi chèn ở hai mô hình Qwen3 (99.5 so với 0%), không nhận ra lỗi tự nhiên (2–3%); tính lại chỉ sửa 7–14% chuỗi sai tự nhiên.
4. **Tri thức ngoài kiểu composition không sửa được lỗi** (Round 41b): lỗi chuyển sang đọc sai fact (63–86% lỗi), bảng luật sai 10% làm hại 5–12.5 điểm.
5. **Các phép đo bước trong literature không đáng tin khi đối chiếu ground truth** (Round 14–19, giữ từ bản cũ): LOO 0.66–0.81, entropy dưới 0.5; cắt chuỗi theo điểm mất độ đúng.

**Điểm mới so với literature.** (a) Đáp án suy ra chính xác từ do-intervention, tách lan truyền với sửa lại (Lanham, Project Ariadne, LIFT chỉ đo mức đáp án dịch chuyển); (b) hai phát biểu cùng một cơ chế: chép số sai và lan truyền can thiệp là thực thi trung thực, thiếu bước kiểm tra, và câu nhắc kích hoạt nó; (c) kiểm chứng ngược bằng ground truth các phép đo bước và tri thức ngoài.

**Giới hạn cần ghi.** Một seed ở Round 41b, 43, 44, 45; chỉ chuỗi có phương trình (khoảng một nửa); mô hình đến 4B cho Round 44 và 45 (7B ở Round 33); tác vụ tổng hợp ở Round 43; toán hạng bị đổi là toán hạng đầu; chưa có mô hình frontier.

**Đã xong từ 29/11 (Round 46):** seed thứ hai cho Round 44 trên bốn mô hình nhỏ (lệch 0.4 đến 2.5 điểm) và Qwen2.5-7B (lan truyền 78.6%, repair 9.5%; không chuyển sang tự tính lại).

Round 48: Qwen2.5-14B (4-bit) lan truyền 68.8%, repair 19.4% (dấu hiệu sửa lại nhiều hơn, chưa tách được khỏi lượng tử hóa). Round 49: seed thứ hai cho can thiệp nhất quán lặp lại (lệch 0.9 đến 1.8 điểm).

Round 47: hai họ mô hình khác (Phi-3.5-mini lan truyền 77.5%, repair 6.8%; SmolLM2-1.7B 61.8% và 4.5%, sát ngưỡng thông tin), nên kết quả không chỉ ở họ Qwen.

**Còn thiếu trước khi viết bản thảo.** (1) Seed thứ hai cho Round 45 và cho 7B và hai họ mới; (2) Round 44 ở 14B (4-bit); (3) một tác vụ ngôn ngữ tự nhiên thứ hai ngoài GSM8K có phương trình (ví dụ MATH rút gọn hoặc bài toán đổi đơn vị); (4) so sánh với phép đo graded kiểu LIFT (log-xác suất) trên cùng dữ liệu; phiên bản nhị phân kiểu adding mistakes đã có (phân tích sau, REVIEW.md): đánh giá cao việc lan truyền 12–22 điểm ở nhóm gốc và đến 36 điểm khi có câu nhắc; (5) frontier qua API (cần ngân sách).
