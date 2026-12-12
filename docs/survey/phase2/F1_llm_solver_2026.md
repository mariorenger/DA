# Survey F1: LLM dịch sang biểu diễn hình thức, solver tính, và SOTA CLadder (2024 đến 2026)

Ngày viết: 12/12/2026. Người viết: agent khảo sát (haiku, chỉ đọc và tóm tắt). Phạm vi: các công trình về bước dịch và kiểm chứng bản dịch, và số liệu CLadder mới nhất. Đã đọc trực tiếp nguồn: arXiv 2609.21492 (abstract), arXiv 2605.09168 (toàn văn qua fetch). Các nguồn còn lại chỉ thấy qua kết quả tìm kiếm (trích đoạn), ghi "chưa xác minh". Khảo sát E (`E_verify_translation.md`) đã bao quát Logic-LM, LINC, SatLM, SymbCoT, Don't Trust: Verify, LEVER, Huang et al., Olausson et al., DoVerifier, Amrollahi et al.; mục dưới đây chỉ bổ sung những gì E chưa có.

## 0. Kết luận ngắn

Tìm kiếm không cho thấy công trình 2025 đến 2026 ở ICML, NeurIPS, ICLR, ACL hay EMNLP nào đặt một engine nhân quả làm solver trong bước dịch cho CLadder, với số liệu kiểm chứng được. Số liệu SOTA mới nhất trên CLadder chưa tìm được (xem mục 3). Hai bài có liên quan trực tiếp nhất đều là arXiv hoặc chưa rõ venue: CIVeX (arXiv 2605.09168, một tác giả, chưa peer review) và LogicTrack (arXiv 2609.21492, chưa rõ venue). Không bài nào trong nhóm này đo cải thiện trên bộ nhân quả chuẩn ở quy mô 8B.

## 1. Công trình liên quan

**1.1 CIVeX: Causal Intervention Verification for Language Agents.** Fabio Rovai, arXiv 2605.09168 (05/2026). Đã đọc toàn văn qua fetch. Chưa có venue. Cơ chế: một bộ kiểm theo từng hành động, ánh xạ lời gọi công cụ thành truy vấn nhân quả E[Y | do(T=t)], kiểm tra identifiability trên đồ thị cam kết, trả về EXECUTE, REJECT, EXPERIMENT hoặc ABSTAIN. Số liệu (Causal-ToolBench, 1890 trường hợp, 7 seed, tổng hợp): dưới confounding đối kháng, CIVeX có 0% thực thi sai, độ chính xác 84.9%, utility +2.23; Claude Opus đạt +1.65 với 0.0% thực thi sai; Claude Sonnet 1.0% thực thi sai. Ablation: bỏ nhánh EXPERIMENT, lợi ích đối kháng rơi về +0.99, bằng mức sàn AlwaysAbstain. Cảnh báo của tác giả: benchmark tổng hợp, LLM chỉ có hai mô hình Claude và hai prompt, bảo đảm giả định đồ thị đúng.
Ý nghĩa cho hệ hiện tại: đây là kiểm chứng identifiability bằng engine, đúng tinh thần của hệ, nhưng bộ kiểm không sửa bản dịch mà chỉ cho phép, từ chối hoặc từ chối trả lời. Ablation nhánh EXPERIMENT cho thấy tín hiệu từ chối có giá trị khi có thông tin bổ sung. Trên CLadder, hệ đã có engine từ chối (15.6% câu), nên ý này chỉ áp dụng được ở mức chọn lọc (xem đề xuất 4).

**1.2 LogicTrack: Auditing Reasoning Trajectories with Formal Logic Solvers.** arXiv 2609.21492 (09/2026). Đã đọc abstract và trang arXiv bằng fetch. Venue chưa nêu. Cơ chế: mỗi bước suy luận của CoT được dịch sang logic, kiểm bằng theorem prover (Z3 là backend), một Solver-Based Backtracking Reward cho điểm từng bước và dẫn tìm kiếm cây lúc suy luận, sau đó sinh dữ liệu SFT từ các vết lùi để huấn luyện mô hình tự kiểm từng bước. Số liệu: không có con số cụ thể trong abstract; tuyên bố cải thiện ở 8 benchmark suy luận, 7 LLM không nêu tên. Ablation: chưa đọc được toàn văn. Trạng thái: chưa xác minh số liệu. Ý nghĩa: cơ chế "phần thưởng từ solver theo từng bước" tương ứng với hướng RLVR có solver, nhưng miền là logic, không phải nhân quả.

**1.3 Faithful Autoformalization via Roundtrip Verification and Repair** (Amrollahi et al., arXiv 2604.25031): đã có trong E, không lặp lại.

**1.4 DoVerifier** (He et al., EACL 2026, ACL Anthology 2026.eacl-long.56): đã có trong E. Tìm kiếm mới cho thấy một mục NeurIPS 2025 (virtual 124094) có cùng tên "Uncovering Hidden Correctness in LLM Causal Reasoning via Symbolic Verification". Chưa xác minh đây là cùng công trình hay một bản workshop, vì chỉ thấy tiêu đề trong kết quả tìm kiếm. Trước khi trích venue NeurIPS phải mở trang đó. Trong luận văn chỉ nên ghi EACL 2026 đến khi kiểm xong.

**1.5 CausalForge** (arXiv 2607.22511): khung agentic tự cải tiến cho nghiên cứu suy diễn nhân quả, formalize phát biểu và chứng minh trong Lean 4. Chưa đọc toàn văn; không liên quan trực tiếp đến bước dịch CLadder, ghi nhận để tham khảo.

**1.6 Causal-Copilot** (arXiv 2504.13263, 04/2025): agent LLM tự động hoá toàn bộ quy trình causal discovery và inference trên dữ liệu bảng và chuỗi thời gian, chọn thuật toán và siêu tham số. Đã thấy trang arXiv qua kết quả tìm kiếm, chưa mở toàn văn. Liên quan đến CRB ở chỗ: đây là một pipeline chọn phương pháp, không phải dịch câu hỏi sang đặc tả để engine tính. Số liệu cụ thể: chưa xác minh.

**1.7 Instantiation-based formalization** (tác giả chưa xác minh; IJCAI 2025, arXiv 2501.16961): xác minh ngữ nghĩa bằng cách sinh instantiation cụ thể của mỗi ràng buộc và kiểm chúng với solver; tuyên bố độ chính xác xác minh gần tuyệt đối. Venue IJCAI, không phải ba hội nghị ưu tiên. Logic, không nhân quả. Ghi nhận vì cơ chế "sinh instance để kiểm đặc tả" có thể chuyển sang kiểm đặc tả định danh trên dữ liệu CRB.

**1.8 Natural Language to FOL LLM-based autoformalization** (arXiv 2610.12030): khảo sát, nhắc lại kết luận của E: solver cho phản hồi chặt nhưng từng phần, LLM cho phản hồi ngữ nghĩa nhưng không có bảo đảm hình thức. Không có số liệu mới để dùng.

**Không tìm thấy trong các đợt tìm kiếm**: công trình ICML, NeurIPS, ICLR 2025 hoặc 2026 nào về causal parsing kèm solver với ablation. Lưu ý: "không tìm thấy" qua công cụ tìm kiếm không phải là "không tồn tại"; cần tìm lại theo tên hội nghị trước khi viết vào luận văn.

## 2. Các bài đã có ở khảo sát E (không đọc lại)

Logic-LM, LINC, SatLM, SymbCoT, LEVER, Self-Debugging, Huang et al., Olausson et al., Don't Trust: Verify, Li et al. (SymEq, SemCo), Poiroux et al., CHASE-SQL, SelfCheck, Quach et al. Xem bảng ở `E_verify_translation.md` mục 1 và mục 7.

## 3. Số liệu SOTA trên CLadder và bộ nhân quả khác

- CLadder gốc (Jin et al., NeurIPS 2023, arXiv 2312.04350): GPT-4 62.03%, thêm CausalCoT 70.40%. Đã xác minh trong E qua bảng của bài. Số này là mốc 2023, không phải SOTA hiện tại.
- Tìm kiếm 2025 đến 2026 không thấy số liệu CLadder mới của mô hình nào trong các trang đã mở. Một nguồn khảo sát 2025 (Causality for NLP, arXiv 2504.14530) chép lại bảng cũ.
- CausalEval (NAACL 2025): báo 92.0% và 92.2% trên CLadder bằng Function Call, đã ghi là chưa kiểm trong E. Không đổi trạng thái ở đây.
- CausalReasoningBenchmark (arXiv 2602.20571, bản v2 05/2026): 173 truy vấn, 132 hoặc 138 bộ dữ liệu (hai phiên bản khác nhau, phải kiểm bản mới nhất trước khi trích). Đánh giá tách riêng thiết kế nghiên cứu và độ chính xác số. Số baseline không lấy được từ kết quả tìm kiếm. Chưa xác minh con số 37.9% mà E trích từ D; cần kiểm lại trong mục kết quả của bài trước khi đưa vào luận văn.
- CauSciBench (NeurIPS 2025 Datasets and Benchmarks, trang neurips.cc/virtual/2025/loc/san-diego/131123, đã thấy trong kết quả tìm kiếm): chưa mở số liệu.
- Bộ tương quan khác (arXiv 2510.07231, 60.58% v2 hoặc 57.6% v1) và CausalPrism (ACL Findings EMNLP 2026, 0.613): không liên quan trực tiếp, đã thấy qua kết quả tìm kiếm, chưa mở.

Kết luận về SOTA: chưa có số liệu CLadder 2025 đến 2026 đã xác minh cho mô hình 8B hay 14B. Số của hệ hiện tại (Qwen3-8B 90.7%, 14B 89.8%) không so được với mốc công khai nào đã xác minh, nên luận văn chỉ nên so với baseline tự đo cùng điều kiện.

## 4. Năm đề xuất cải tiến, xếp theo giá trị/chi phí

Các đề xuất đều đi qua khung trong `docs/novelty_and_sources.md` và cổng CPU trước GPU. Hạng dựa trên khả năng đo trên log hiện có và headroom đã đo ở E mục 2.

1. **Chọn lọc từ chối kiểu CIVeX (nhánh ABSTAIN có điều kiện) trên log hiện có.** Dùng cùng ý tưởng phân loại bốn nhánh, nhưng chỉ áp dụng tầng từ chối cho câu engine đã trả lời mà đặc trưng identifiability (ví dụ ate trên IV không đủ điều kiện) báo động. Chạy trên CPU, không cần GPU. Đây là phiên bản rẻ của đề xuất 3 trong E. Ablation bắt buộc: bỏ nhánh EXPERIMENT để kiểm tra lại kết quả của CIVeX trên dữ liệu thật. Cổng: vượt quy tắc "engine từ chối thì dùng thinking" (91.35%) ít nhất +1.0 ở không quá 0.6 lần token.
2. **Kiểm đặc tả bằng instance sinh ra (kiểu IJCAI 2025) trên CRB.** Với mỗi strategy, sinh dữ liệu tổng hợp nhỏ thoả giả định của đặc tả (ví dụ IV với F lớn hoặc nhỏ) và kiểm xem engine có khôi phục đúng hiệu ứng không. Đây là một bộ kiểm không LLM, bổ sung cho đề xuất 1 của E. Cổng CPU: bộ kiểm bắt được ít nhất 60% đặc tả sai trong pilot.
3. **Vòng phần thưởng từ solver theo từng bước (kiểu LogicTrack) nhưng trên CRB, sau khi đã có ứng viên đặc tả lưu sẵn.** Dùng điểm vi phạm của bộ kiểm làm phần thưởng để chọn ứng viên tốt nhất; chỉ chuyển sang huấn luyện (RFT, expert iteration) nếu vòng chọn cho tín hiệu. Trạng thái: phụ thuộc LogicTrack có số liệu đã xác minh, hiện chưa có.
4. **Hiệu chỉnh xác suất cho bước dịch bằng log-xác suất của "yes" trên câu hỏi kiểm toán cặp biến (E đề xuất 2) so với hỏi lại một lần có nội dung đối chứng.** Ablation bắt buộc: hỏi lại không kèm nội dung, để tách hiệu ứng hỏi lại mà DoVerifier chưa tách. Chi phí thấp, tốn vài phút GPU.
5. **Mở rộng bộ nhân quả thật bằng CauSciBench phần tổng hợp hoặc Corr2Cause, chỉ sau khi có số baseline đã xác minh.** Đây là việc cần làm trước mọi đề xuất trên: mở CRB v2 và CauSciBench để lấy số baseline và cổng chú thích (hai lời giải mẫu mỗi miền theo Round 65). Không có số này thì mọi ngưỡng cải thiện không có cơ sở.

## 5. Việc tiếp theo đề xuất

- Mở trực tiếp arXiv 2602.20571 (CRB v2, mục kết quả) và xác minh con số 37.9% cùng baseline của bài.
- Mở trang NeurIPS 2025 virtual 124094 để kiểm xem đó có phải DoVerifier không, và ghi venue đúng.
- Tìm lại theo tên hội nghị cho các cụm "causal autoformalization", "causal parsing solver", "CLadder 2025" trước khi kết luận không có công trình nào.
- Ghi kết quả vào `docs/worklog.md` và đăng ký ngưỡng trong `REVIEW.md` trước khi chạy GPU.
