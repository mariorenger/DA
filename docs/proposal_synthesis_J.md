# Tổng hợp vòng khảo sát J (19/12/2026): sáu phương pháp từ ba góc mới

Nguồn: `docs/survey/phase2/J1_agentic_tabular.md`, `J2_text_prior_plus_data.md`, `J3_everyday_causal_knowledge.md`. Các agent đã mở trang arXiv cho nhiều bài (J1: 17 bài); mục ghi "chưa kiểm" phải mở lại nguồn trước khi trích. Các phép đo CPU trong file là mô phỏng nhỏ, 2 đến 4 hạt giống, chưa có khoảng tin cậy. Mã cổng của J2 đã chép vào `tools/gate_j2/`. Trạng thái: chưa đăng ký giả thuyết, chưa chạy GPU.

## 1. Sáu phương pháp

| Mã | Phương pháp | Dữ liệu | Cơ chế | Tiền lệ gần nhất | Chi phí GPU (ước lượng thô) | Điểm yếu chính |
|---|---|---|---|---|---|---|
| J1-A | ID-Query | Sachs, đồ thị CPDAG | Engine định danh chọn các câu hỏi hướng cạnh quyết định tập điều chỉnh, chỉ hỏi LLM những câu đó, dữ liệu có quyền phủ quyết, kèm chứng chỉ truy ngược lỗi. CPU: 1 đến 5 câu hỏi so với 55 đến 666 nếu hỏi cả đồ thị | Long et al. 2307.02390, Vashishtha et al. 2310.15117 | nhỏ | Dữ liệu thật chỉ có Sachs (đã bị nhớ); độ mới trung bình thấp |
| J1-B | NC-Triage | Lalonde, Hillstrom, lt_proximal | LLM đề xuất K thiết kế và biến kiểm soát âm; công cụ kiểm, hiệu chỉnh độ chệch bằng gieo rồi khôi phục; chấp nhận, chuyển IV hoặc proximal, hoặc từ chối; so ở cùng độ phủ | MENTOR (medRxiv 2026) | dưới 1,5 giờ | Chỉ khoảng 3 hệ độc lập; sàn có thể quá cao hoặc hệ từ chối gần hết |
| J2-A | SemDir | bnrep (217 mạng) và bnlearn | LoRA Qwen3-8B học tiên nghiệm ngữ nghĩa cho tồn tại và hướng cạnh từ nhiều mạng (tách theo họ mạng, tăng cường che tên); hiệu chỉnh trên cặp neo mà dữ liệu quyết định; cộng log-odds vào điểm BIC. Mô phỏng: tiên nghiệm hướng với độ tin cậy 0,8 giảm CPDAG-SHD 15 đến 31% ở n=1000 | Long et al. 2307.02390, MosaCD 2509.23570 | 6 đến 8 giờ, cổng 0 dưới 1 giờ | MiniLM cộng hồi quy logistic chỉ đúng 55,6% hướng cạnh ở họ mạng chưa thấy; nguy cơ ghi nhớ đồ thị công bố |
| J2-B | MEC-Post | như J2-A | Posterior chính xác trên các hướng hóa nhất quán Markov, hỏi LLM dạng danh sách gốc | Long, MosaCD, Kitson và Constantinou 2608.27472 (chưa kiểm) | thấp | Độ mới thấp; chỉ làm như một bậc của J2-A |
| J3-A | ASIR | WIQA (thủ tục tự nhiên, khoảng 114 câu hỏi tính đến 118 đoạn ở validation và test) | Đọc mỗi đoạn một lần thành đồ thị ảnh hưởng có dấu, phép nhân dấu tất định trả lời "giả sử A thì B thế nào"; đối chứng CoT thinking, tự nhất quán, RAG CauseNet, đồ thị trong prompt không qua engine; đáp ứng liều theo độ dài đường | Causal-Audit (Findings ACL 2026) | khoảng 14 giờ, pilot dưới 2 giờ | Cỡ mẫu nhỏ; nhãn WIQA có nhiễu; độ trùng từ phát hiện no_effect 73% nhưng phân biệt more và less chỉ 54 đến 55% |
| J3-B | NSR | tự sinh (dữ liệu của CausalNarrative không tải được) | Đọc truyện 900 từ thành mô hình Boolean, engine liệt kê chính xác kể cả đáp án Unknown; thang độ kể chuyện | CausalNarrative, arXiv 2612.07472 (97,38% khi luật nêu rõ so với 32,46% khi kể truyện; chưa kiểm) | trung bình | Dữ liệu tự sinh nên khó thuyết phục; mẫu câu do mình viết |

## 2. Điểm chung các góc cùng chỉ ra

1. Ba cổng dữ liệu thật trước thất bại vì thước đo chứ chưa phải vì 8B yếu (J1): vàng phụ thuộc mã tái lập riêng của từng bài, trần của bộ ước lượng chỉ 26 đến 29%, kiểm tra dữ liệu quá yếu, sàn quy tắc đã 61,1%; chưa cổng nào thật sự chạy mô hình ngôn ngữ. Không bài nào trong khảo sát chạy mô hình mở 8B đến 14B trên dữ liệu bảng thật; các tác tử đều dùng mô hình đóng.
2. Tri thức ngoài không đủ làm cơ chế chính (J3): CauseNet khớp nguyên cụm 1 đến 8% sự kiện của CausalFlip.
3. Tín hiệu chuyển giao dễ lấy không có (J2): bộ đặc trưng văn bản nhỏ chỉ đúng 55,6% hướng cạnh trên họ mạng chưa thấy; ràng buộc cứng với tiên nghiệm vô thông tin làm hỏng nặng.
4. Mọi phương pháp tốt nhất đều dùng lại thiết kế "LLM đọc cấu trúc, luật hoặc engine quyết định" đã có kết quả, và mỗi phương pháp thêm một thành phần mới: chọn câu hỏi (J1-A), kiểm bằng dữ liệu (J1-B, J2-A), văn bản tự nhiên có dấu (J3-A), truyện (J3-B).

## 3. Thứ tự đề nghị (cần agent đánh giá xác nhận)

Cổng rẻ trước: J2-A cổng 0 (độ chính xác hướng cạnh zero-shot của Qwen3-8B trên họ bnrep ít nổi tiếng so với mạng bnlearn nổi tiếng, dưới 1 giờ GPU) và pilot J3-A (dưới 2 giờ). J1-B có cổng CPU và GPU dưới 1,5 giờ nhưng cơ sở dữ liệu thật mỏng. J1-A chỉ khi có thêm một đồ thị ít rò rỉ ngoài Sachs. J2-B và J3-B không làm riêng.
