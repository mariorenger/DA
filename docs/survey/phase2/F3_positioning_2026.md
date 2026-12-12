# F3. Định vị hệ "engine thay RAG" trong nghiên cứu 2024 đến 2026 (ghi 12/12/2026)

Nguồn: khảo sát bằng WebSearch và WebFetch, phiên haiku. Mọi số liệu dưới đây là trích từ đoạn tìm kiếm hoặc trang abstract, chưa mở toàn văn PDF. Trước khi đưa vào REVIEW.md hoặc slide, phải mở nguồn gốc và kiểm lại (CLAUDE.md mục 3b). Ký hiệu "chưa xác minh" áp dụng cho mọi số không đọc được trong bảng hoặc phần thân bài.

Phạm vi tìm kiếm: ba nhóm truy vấn (neurosymbolic causal QA, causal RAG và GraphRAG so với công cụ, đánh giá faithfulness và verifiability), cộng hai truy vấn về CLadder và CRB. Không phải tìm kiếm có hệ thống; "không tìm thấy" nghĩa là chưa thấy trong vài truy vấn, không chứng minh là không có.

## 1. Neurosymbolic và tool-augmented causal QA so với RAG

### 1.1 Tiền lệ dịch sang biểu diễn hình thức rồi giải bằng solver
- Logic-LM (Pan et al.), Findings of EMNLP 2023, arXiv 2305.12295. LLM dịch bài toán sang biểu diễn logic, solver xác định giải. Báo cáo tăng khoảng 39.2% so với chuẩn không có CoT và 18.4% so với CoT (theo đoạn tóm tắt của tìm kiếm, chưa xác minh bảng).
- Faithful CoT (Lyu et al.), IJCNLP-AACL 2023, arXiv 2301.13379. Hai pha: dịch sang chuỗi suy luận biểu tượng, rồi giải bằng bộ giải xác định. Đây là tiền lệ gần nhất về cấu trúc "LLM dịch, engine tính" nhưng không phải A*.
- SatLM, NeurIPS 2023. LINC: venue không xác nhận được trong phiên này, cần kiểm lại ACL Anthology.
- CLadder và CausalCoT (Jin et al., arXiv 2312.04350, NeurIPS 2023 theo hiểu biết chung, chưa xác minh trong phiên này). Dạng dịch nhân quả bằng prompt, không có engine ngoài.
- DoVerifier (He, Huang, Sachan, Jin), arXiv 2601.21210, EACL 2026 long paper. Dùng do-calculus như bộ kiểm để chấm câu trả lời LLM, không trả lời câu hỏi. Đây là hướng gần nhất với "bộ kiểm xác định" của chúng ta nhưng ở phía đánh giá. Tác giả báo cáo phản hồi từ bộ kiểm giúp self-correct (chi tiết số chưa xác minh).
- LLM4Causal, arXiv 2312.17122. Mô hình được tinh chỉnh để ánh xạ yêu cầu sang công cụ thống kê nhân quả, không có định danh do-calculus. Liên quan nhưng khác bài toán.

Kết luận trong nhóm này: không tìm thấy bài 2024 đến 2026 nào ghép LLM dịch câu hỏi sang truy vấn cho engine định danh (ID, y-structure) và đo so với RAG cùng token. Đây khớp với mục 4.1 của novelty_and_sources.md, nhưng cần lặp lại truy vấn với các từ khóa "identification algorithm", "front-door", "backdoor adjustment program" trước khi viết vào luận văn.

### 1.2 Causal RAG và GraphRAG so với công cụ xác định
- CausalRAG (Wang et al.), Findings of ACL 2025, arXiv 2503.19878. Đưa đồ thị nhân quả vào truy hồi: trích bộ ba nhân quả từ văn bản, đánh chỉ mục, duyệt đồ thị từ nút seed. Abstract không đưa số liệu; số liệu và benchmark phải đọc trong toàn văn (chưa xác minh). Đây là cấu hình "RAG có cấu trúc" đối chiếu được với hệ của chúng ta, và không phải A*.
- CausalHippo, CEUR-WS 2025. Kết hợp truy hồi kiểu HippoRAG với tìm đường nhân quả; báo cáo tăng faithfulness trên Webis-CausalQA-22 và abstention trên Causal-Reasoning-QA (chưa xác minh số). Benchmark tổng hợp dùng GPT-4.5 để sinh dữ liệu.
- Survey 2026 (arXiv 2604.03174) ghi rằng các bài causal RAG dùng benchmark khác nhau nên không so sánh trực tiếp được.
- GraphRAG: một số tổng hợp ghi chi phí token rất cao ở chế độ global (chưa xác minh; nguồn thứ cấp, nên không trích số). Một số bài 2026 báo cáo truy vấn đồ thị bằng code thực thi giữ chi phí token không phụ thuộc kích thước đồ thị (chưa xác minh bài gốc).

Nhận định về thắng thua. Từ các bài đọc được, RAG có cấu trúc thắng khi câu trả lời phụ thuộc vào bằng chứng văn bản mà đặc tả hình thức không biểu diễn được (ví dụ nội dung tường thuật, giả định không có trong bảng). Tool xác định thắng khi câu hỏi có một truy vấn nhân quả được định nghĩa rõ và dữ liệu đủ cột, vì khi đó lỗi nằm ở bước dịch chứ không ở bước tính. Điều này khớp với kết quả nội bộ: B4 kém M1 khoảng 10 đến 11 điểm trên CLadder (Round 61 đến 64, đã có trong REVIEW.md). Chưa thấy bài nào đo đồng thời ba trục: độ chính xác, token và faithfulness của lời giải, trên cùng một bộ.

### 1.3 Benchmark dữ liệu thật
- CausalReasoningBenchmark (Sawarni, Tan, Syrgkanis), arXiv 2602.20571, bản gần nhất trong cùng nguồn. Trang abstract đưa 174 truy vấn và 139 bộ dữ liệu từ 73 bài báo và ba sách giáo trình (chưa xác minh, vì tìm kiếm trước đó ghi 173 và 138). Chiến lược đúng khoảng 81% (tìm kiếm ghi 84%); đặc tả nhận dạng đầy đủ đúng khoảng 38% (tìm kiếm ghi 30%). Hai con số khác nhau giữa hai lần đọc, cần mở PDF gốc để chốt. Benchmark chấm nhận dạng và ước lượng riêng. Trang abstract không báo số ước lượng, không nêu rõ các nhóm thiết kế nào được đưa vào.
- CauSciBench, ICML 2026 (PMLR 306), tiêu đề gốc "Assessing LLM Causal Reasoning for Scientific Research" ở NeurIPS 2025 workshop. Hơn 300 truy vấn từ bài báo thật, QRData-CI và tổng hợp. Báo cáo mô hình kém hơn trên dữ liệu thật; nút thắt là chọn phương pháp. Số liệu từng mô hình chưa đọc được.
- QRData: chỉ thấy ACL Findings, số liệu chưa xác minh.

## 2. Cách trình bày đóng góp và thiết kế ablation

Từ các bài đọc được, mẫu thường gặp là: (a) một đối chứng RAG hoặc text-chain cùng demonstration; (b) đối chứng cùng chi phí token, thường là self-consistency hoặc PoT; (c) ablation bỏ từng thành phần (truy hồi, demonstration, bộ giải). Các bài neurosymbolic tốt (Logic-LM, Faithful CoT) so với chuẩn không có solver và với CoT cùng mô hình, không so với RAG. Đây là chỗ hệ của chúng ta có lợi thế hiếm: đối chứng RAG đã đo (B4).

Thiếu so với một bài reviewer chấp nhận:
- Đối chứng RAG có cấu trúc (kiểu CausalRAG) cùng số token. Hiện mới có B4 là text chain; reviewer sẽ hỏi "RAG có đồ thị thì sao".
- Báo cáo số token thật (cả sinh mẫu lẫn demonstration), không chỉ số lượt gọi.
- Sàn của chỉ số (trivial answer) và khoảng tin cậy theo cụm, đã có trong kế hoạch Round 66.
- Ablation "giữ engine, bỏ demonstration" và "bỏ engine, giữ demonstration" để tách vai trò định dạng và tính toán.

## 3. Chỉ số faithfulness và verifiability cho câu trả lời sinh từ engine

Chưa thấy một chỉ số chuẩn nào. Các hướng gần nhất:
- NSF-CoT (ACL 2026 Findings, 2026.findings-acl.516): kiểm từng bước lập luận bằng Z3 cộng bộ phán đoán entailment bằng LLM; cho điểm theo bước. Tác giả tự nhận hạn chế: kiểm được "được hỗ trợ bởi ngữ cảnh" chứ không kiểm được "mô hình thực sự dùng" bước đó.
- TrustTable (bảng): chạy mã Pandas trên bảng để kiểm tính căn cứ và dùng bộ giải kiểm chuỗi lập luận. Gần với trục dữ liệu bảng của chúng ta.
- SymDiag (arXiv 2608.08786): báo F1 70.7 trên phát hiện lập luận không trung thành. ID và ngày của arXiv bất thường; cần xác nhận trước khi trích, nếu không trích.
- NeuroFaith: kiểm can thiệp cơ chế trên khái niệm trong giải thích tự nhiên. Chi phí cao, không phù hợp với giải thích do engine sinh.

Đề xuất định nghĩa cho hệ của chúng ta (để tự xây, không gọi là chuẩn):
1. Tính đúng của trace: mỗi phát biểu trong câu trả lời văn bản có tương ứng với một bước trong trace của engine không (kiểm bằng so khớp có cấu trúc, không dùng LLM).
2. Tính nhất quán: đáp án văn bản có khớp đáp án của engine và đáp án vàng không. Đây là kế hoạch (i) trong Direction decision 2.
3. Kiểm can thiệp trên giả định: đổi một giả định (ví dụ bỏ một biến kiểm soát) và kiểm câu trả lời văn bản có đổi theo không. Đây là phép kiểm faithfulness không cần nhãn người.
4. Độ tin cậy của phán đoán entailment: nếu dùng LLM làm bộ chấm, phải báo cáo độ đồng ý với người trên một tập con có nhãn người (đề xuất 100 mục).

## 4. Điểm yếu mà reviewer thường phê bình

- Khuôn mẫu CLadder. Caliper (arXiv 2606.04915, 2026, preprint, secondhand): khoảng cách hiệu năng biến mất trên tập pseudoword, 39 trên 40 ô mô hình-benchmark có khoảng cách dương (chưa xác minh). Bài khảo sát 2610.38100 (secondhand, chưa xác minh) nêu ngôn ngữ template ít đa dạng. Đây là lý do tốt để reviewer hỏi về tổng quát. Phương án giảm nhẹ: chạy trên bản đổi nhãn (relabel) của CLadder với bản dịch đã lưu hoặc tái sinh.
- Chú thích lời giải mẫu. Hệ cần khoảng hai lời giải mẫu có chú thích cho mỗi miền (Round 65). Reviewer sẽ coi đây là dữ liệu có giám sát nhẹ, nên không được gọi là "không cần dữ liệu".
- Lỗi dịch bị tính là lỗi engine. Round 66 đã tách B1 fallback và đếm token, nhưng cần báo số ca dịch hỏng riêng.
- Ceiling của engine. Trên CRB, cổng CPU cho 61.1% khi biết các cột còn lại, và chỉ 39.7% khi không có cột nào; trên CauSciBench, front-door gần như không giải được (1/15). Reviewer sẽ hỏi phần nào là lỗi mô hình, phần nào là giới hạn engine.
- Post hoc. engine5 được thêm sau khi xem kết quả. REVIEW.md đã ghi là khám phá; cần một tập item mới hoặc bộ thứ hai để xác nhận.
- Một mô hình. Chỉ Qwen3 8B và 14B. Chưa có họ mô hình thứ hai cho bước dịch.

## 5. Nhận định: giữ hay đổi hướng

Giữ hướng "engine thay RAG" làm khung, nhưng thu hẹp tuyên bố. Lý do: (a) chưa thấy bài nào đối chiếu trực tiếp tool xác định với RAG cùng token trên QA nhân quả, nên đây là chỗ có đóng góp thực nghiệm; (b) B4 đã có, M1 thắng khoảng 10 điểm trên CLadder; (c) các bài tiền lệ nằm ở tầng dịch-và-giải, nên đóng góp nằm ở đối chứng và đo lường, không ở thuật toán, đúng như novelty_and_sources.md.

Rủi ro chính là reviewer sẽ nói đối chứng RAG còn yếu vì không có RAG có cấu trúc, và kết quả trên CLadder có thể do khuôn mẫu. Hai điều này phải được xử lý trước khi viết luận văn. CRB và CauSciBench vẫn cần, nhưng bộ CRB đã đóng theo G2 (đóng nhánh), nên CauSciBench synthetic kèm QRData-CI là ưu tiên thực tế.

Thiếu để đủ độ tin cậy cho luận văn thạc sĩ:
- Đối chứng RAG có cấu trúc cùng token trên CLadder (chưa có).
- Kiểm faithfulness tự động (mục 3, điểm 1 và 3) và một tập con có nhãn người cho điểm 4.
- Bản đổi nhãn CLadder để đo phụ thuộc khuôn mẫu.
- Ít nhất một bộ thật hoạt động qua cổng (CauSciBench synthetic, Round 66 đang đăng ký).
- Một họ mô hình thứ hai cho bước dịch, hoặc nêu rõ là hạn chế.

## 6. Năm đề xuất cải tiến xếp theo giá trị và chi phí

1. Kiểm faithfulness bằng khớp trace và kiểm can thiệp trên giả định (CPU phía engine, giá trị cao, chi phí thấp). Dùng lại các bản dịch đã lưu, không cần GPU. Đo tỷ lệ phát biểu văn bản khớp bước trace và tỷ lệ đáp án đổi khi đổi giả định.
2. Đối chứng RAG có cấu trúc cùng token trên CLadder (giá trị cao, chi phí GPU trung bình). Cấu hình kiểu CausalRAG: duyệt đồ thị trên pool demonstration cùng kích thước. Đăng ký ngưỡng trước khi chạy, theo quy trình mục 3 của CLAUDE.md.
3. Bản đổi nhãn của CLadder (kiểm phụ thuộc khuôn mẫu, giá trị cao cho luận văn, chi phí trung bình). Tái sinh bản dịch trên nhãn đổi; nếu hiệu năng giữ được, tuyên bố về tổng quát mạnh hơn.
4. Nhãn người cho 100 phát biểu văn bản, đo độ đồng ý của bộ chấm (chi phí người, giá trị vừa). Cần thiết nếu dùng LLM làm bộ chấm trong báo cáo cuối.
5. Mở rộng sang họ mô hình thứ hai cho bước dịch, chỉ trên 14B cùng pipeline (chi phí GPU cao, giá trị vừa). Chỉ làm sau khi 1 đến 3 cho tín hiệu.

Ghi chú: CauSciBench synthetic kèm QRData-CI vẫn là bộ thật chính; mục 1 đến 3 không phụ thuộc bộ này nên có thể làm song song trên CPU.

## 7. Trạng thái nguồn

| Nguồn | Loại | Trạng thái |
|---|---|---|
| Logic-LM, arXiv 2305.12295 | EMNLP 2023 Findings | venue đã xác nhận; số chưa xác minh bảng |
| Faithful CoT, arXiv 2301.13379 | IJCNLP-AACL 2023 | venue đã xác nhận |
| CLadder, arXiv 2312.04350 | NeurIPS 2023 | venue theo hiểu biết chung |
| DoVerifier, arXiv 2601.21210 | EACL 2026 long | venue đã xác nhận; số chưa xác minh |
| CausalRAG, arXiv 2503.19878 | ACL Findings 2025 | venue đã xác nhận; số chưa đọc được |
| CausalReasoningBenchmark, arXiv 2602.20571 | arXiv 2026 | số đọc hai lần khác nhau, cần mở PDF |
| CauSciBench | ICML 2026 PMLR 306 | venue đã xác nhận; số chưa đọc |
| NSF-CoT | ACL 2026 Findings | chưa mở toàn văn |
| Caliper, arXiv 2606.04915 | preprint | secondhand, chưa xác minh |
| SymDiag, arXiv 2608.08786 | chưa rõ | ID bất thường, không trích |
| GraphRAG token numbers | nguồn thứ cấp | không trích |

Việc còn lại trước khi dùng: mở toàn văn CausalRAG, CRB v2 và CauSciBench để lấy số; lặp truy vấn về identification algorithm và về tool-vs-RAG cost; kiểm LINC và NSF-CoT.
