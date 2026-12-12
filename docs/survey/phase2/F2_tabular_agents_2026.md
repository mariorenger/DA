# Survey giai đoạn 2, chủ đề F2: agent LLM cho suy luận nhân quả trên dữ liệu bảng (2024 đến 2026)

Ngày khảo sát: 2026-12-12. Phạm vi: bổ sung cho E_real_tabular.md và D_case_study.md, không lặp lại các bài đã có ở đó. Mọi số lấy từ tóm tắt tìm kiếm hoặc trang hội nghị trừ khi ghi khác; chưa đọc toàn văn bài nào trong phiên này. Trích dẫn từ tìm kiếm (haiku) phải kiểm lại nguồn trước khi đưa vào REVIEW.md hoặc slide.

## 0. Kết luận ngắn

Không có bài A* nào (2024 đến 2026) cho thấy LLM dưới 14B chọn đúng định danh và ước lượng trên dữ liệu bảng thật. Các hệ đã biết (CAIS, Causal-Copilot, CausalAgent) đều dùng backbone lớn (GPT-4o, o3, GPT-5, DeepSeek-R1) và báo số trên dữ liệu mô phỏng hoặc trên CauSciBench mà không công bố đủ bảng cho mô hình nhỏ. So sánh trung thực với các hệ này hiện chỉ có ở mức trần o3 trên CauSciBench thật (method F1 64.6). Về engine, cách kiểm chứng đúng cho front-door và IV là kiểm thử trên dữ liệu mô phỏng có hiệu ứng biết trước, cộng hai kiểm tra yếu instrument (effective F và tF). Về verifier, các kiểm tra placebo, balance và first-stage F đã có trong tài liệu và có thể dùng làm bộ lọc có phản hồi, nhưng không đủ để chứng minh đặc tả đúng.

## 1. Các bài đã tìm

| Bài | Venue, năm | Nguồn | Ý chính | Số liệu |
|---|---|---|---|---|
| CAIS, Causal AI Scientist | ICML 2026 (trang virtual) | https://icml.cc/virtual/2026/74805 | Agent end-to-end trên bảng: LLM đọc metadata, đi cây quyết định theo nguyên tắc causal inference để chọn phương pháp, có vòng phản hồi kiểm chẩn đoán thực nghiệm sau khi chọn và sửa lựa chọn trước khi ước lượng | Abstract nói đạt trung bình tốt nhất trên nhiều họ mô hình gồm GPT-4o và GPT-4o mini; không có số cụ thể trên trang. Chưa xác minh bảng số |
| CauSciBench | ICML 2026, PMLR v306; bản NeurIPS 2025 workshop | https://proceedings.mlr.press/v306/acharya26a.html | Benchmark 300+ câu hỏi từ công bố, QRData-CI, mô phỏng; 7 mô hình; chỉ số: F1 chiến lược, hiệu ứng trong 5%, chọn treatment/outcome/control | Xem mục 2 |
| DiscoveryBench | ICLR 2025 | https://arxiv.org/abs/2407.01725 | 264 nhiệm vụ thật từ công bố và 903 tổng hợp; chấm bằng LLM-as-judge theo context, variable, relationship | Hệ tốt nhất khoảng 25% (chưa xác minh bảng). Một bài 2026 báo 33.7 trên ASTABench (chưa xác minh) |
| Causal-Copilot | arXiv 2504.13263 (2025); có thể có bản AAAI, chưa xác minh | https://arxiv.org/abs/2504.13263 | Agent tự động chọn thuật toán discovery và inference trên bảng và chuỗi thời gian; có DML, DR, IV, matching | Số đã có ở E_real_tabular.md (bảng 2). Không tìm được số chọn thuật toán trong phiên này |
| CausalAgent | arXiv 2602.11527 (2026) | https://arxiv.org/abs/2602.11527 | Multi-agent hội thoại, RAG, MCP, LangGraph; làm sạch, học cấu trúc, hiệu chỉnh bias, báo cáo | Không thấy placebo, balance hay refutation trong đoạn đọc được. Cần đọc toàn văn |
| Causal Agent (LLM gọi công cụ nhân quả) | arXiv 2408.06849 (2024) | https://arxiv.org/abs/2408.06849 | LLM gọi hàm nhân quả trên 4 mức: biến, cạnh, đồ thị, hiệu ứng; benchmark CausalTQA khoảng 1.4K mục | Trên CausalTQA độ chính xác trên 80% (tự báo cáo). Báo cải thiện 6% so với SOTA trên QRData (tự báo cáo) |
| IV Co-Scientist | Proceedings of CLeaR 2026, PMLR v323 | https://proceedings.mlr.press/v323/sheth26a.html | Nhiều agent đề xuất, phê bình, tinh chỉnh instrument ứng viên; chỉ số nhất quán nội bộ của ước lượng khi không có nhãn instrument thật | Chưa xác minh số. Không phải A* |
| Confounder discovery bằng agent | arXiv 2508.07221 (2025) | https://arxiv.org/pdf/2508.07221 | Agent tìm confounder và phân nhóm trên dữ liệu y tế thật; báo khoảng tin cậy hẹp hơn | Chưa xác minh số. Không phải A* |
| CauExecutor | SAE 2026 | https://saemobilus.sae.org/papers/cauexecutor-a-causal-executor-causal-effect-estimation-2026-99-0721 | LLM chọn tập điều chỉnh, công cụ thống kê ước lượng; loại mediator khỏi tập điều chỉnh | Chưa xác minh số |
| CausalDS | arXiv 2607.08093 (2026) | https://huggingface.co/papers/2607.08093 | 953 cảnh từ SCM có câu chuyện; agent phải quyết định identifiable và abstain; có front-door trong phạm vi | Đã có ở E_real_tabular.md |
| Bộ kiểm chọn covariate cho DR-DML | arXiv 2609.17238 (2026) | https://arxiv.org/pdf/2609.17238 | Dùng hợp của covariate do mô hình propensity và outcome chọn để ước lượng lại cả hai | Mô phỏng; chưa xác minh số |
| Cảnh báo về chọn confounder tự động | arXiv 2108.11294 (Hünermund, Louw, Caspi) | https://arxiv.org/pdf/2108.11294 | DML rất nhạy với bad controls; chọn biến tự động có thể gây bias | Định tính |

Ghi chú về venue: chỉ CAIS (ICML 2026) và CauSciBench (ICML 2026) là hội nghị chính trong danh sách, và cả hai đều đã được xác nhận qua trang hội nghị. IV Co-Scientist thuộc CLeaR, không phải A*.

## 2. Điểm nền trên CauSciBench thật (so sánh trung thực)

Số lấy từ slide ICML 2026 và tóm tắt tìm kiếm, chưa đối chiếu bảng trong PDF (chưa xác minh):

- Split thật, mô hình OpenAI: method F1 là 17.9 (GPT-4o-mini), 46.5 (GPT-4o), 54.0 (GPT-5-mini), 64.6 (o3).
- Chọn treatment khoảng 78 đến 83%, outcome khoảng 93 đến 95%, control khoảng 49 đến 55%.
- Tác giả nói mô hình kém hơn rõ rệt trên dữ liệu thật và điểm nghẽn là chọn phương pháp. Điều này khớp với bằng chứng CRB trong D_case_study.md.
- Không tìm được số của mô hình mở, số hiệu ứng trong 5%, và số của CAIS. GitHub của CauSciBench không công bố bảng số, split sizes hay bảng leaderboard.

Hệ quả: chưa có điểm nền công khai nào để so với Qwen3-8B hay 14B trên CauSciBench thật. Mốc tham chiếu hợp lý là o3 (F1 64.6) và số của CRB trong D_case_study.md. Phải ghi rõ giao thức khác nhau (có hay không chạy code, số mẫu, cách chấm).

## 3. Sửa engine: front-door và IV

Nguồn: Pearl (2009) và Lee, McCrary, Moreira, Porter (NBER w29124, bản nháp 2022); Olea và Pflueger (2013) cho effective F. Phần front-door lấy từ tóm tắt Chen và Bellemare-Bloem, không đọc toàn văn.

Front-door (dạng tổng quát, Pearl 2009):
P(y | do(x)) = Σ_m P(m | x) Σ_x' P(y | x', m) P(x').

Dạng tuyến tính, thường dùng trong engine:
- Hồi quy M theo X, lấy hệ số a.
- Hồi quy Y theo M và X (X phải nằm trong hồi quy này), lấy hệ số b của M.
- Hiệu ứng = a × b.

Đây là chỗ dễ sai nhất. Trường hợp 1/15 của front-door khớp với lỗi thường gặp là hồi quy Y chỉ theo M, hoặc thiếu X, hoặc dùng sai thứ tự. Chưa xác minh được lỗi cụ thể trong engine nếu chưa đọc code; cách kiểm tra là so với hiệu ứng biết trước trên dữ liệu mô phỏng tuyến tính và phi tuyến. Standard error của tích hệ số nên lấy bằng delta method hoặc bootstrap toàn bộ pipeline (kiến thức chung, chưa xác minh trong nguồn tìm được).

IV và 2SLS:
- Trường hợp Z nhị phân: Wald = Cov(Z, Y) / Cov(Z, X). Kiểm bằng 2SLS cho cùng kết quả.
- Kiểm yếu instrument: dùng effective F (Olea và Pflueger 2013) thay vì F thường, vì F thường không đúng khi có heteroskedasticity. Ngưỡng 10 là quy tắc ngón tay cái; bảng Stock-Yogo chính xác hơn.
- Khi F nhỏ: dùng tF procedure của Lee et al. Với 95%, hệ số điều chỉnh có sẵn khi F lớn hơn 3.84. Trong mẫu 61 bài AER, điều chỉnh làm sai số chuẩn tăng khoảng 25% trung bình. Với F thấp, dùng khoảng Anderson-Rubin.
- Chỉ chạy kiểm định Sargan hay Hansen J khi có nhiều instrument hơn số biến nội sinh.

## 4. Verifier cho đặc tả do LLM sinh

Các kiểm tra đã có trong tài liệu và có thể chạy trên CPU sau khi LLM sinh đặc tả:

| Kiểm tra | Dùng cho | Ghi chú |
|---|---|---|
| Effective F của first stage | IV | Dưới 10 thì cảnh báo; dưới 3.84 thì không dùng sai số chuẩn thường |
| Balance (chênh lệch chuẩn hóa) | Matching, weighting | Ngưỡng 0.1 là quy ước phổ biến (kiến thức chung) |
| Placebo outcome (biến trước xử lý) | DiD, matching, OLS | Có hiệu ứng khác 0 thì nghi ngờ bias |
| Placebo treatment | Mọi phương pháp | Kiểm tra mức nền |
| Xu hướng song song trước xử lý | DiD | Hệ số tương tác trước xử lý phải không có ý nghĩa |
| Mật độ tại cutoff (kiểu McCrary) | RDD | Kiến thức chung, chưa xác minh trong phiên này |

Quy trình đề xuất, lấy cảm hứng từ vòng phản hồi của CAIS: LLM sinh K đặc tả một lần trên GPU và lưu nguyên văn. Engine chạy trên CPU, kiểm tra từng ứng viên, trả lý do thất bại về cho bộ chọn. Phải có ablation không verifier và ablation placebo. Cảnh báo: placebo có công suất thấp, và kiểm tra thống kê không chứng minh được đặc tả đúng (Hünermund et al.). Vì vậy verifier là bộ lọc, không phải nhãn đúng.

## 5. Năm đề xuất xếp theo giá trị và chi phí

1. Sửa engine front-door và IV bằng kiểm thử mô phỏng có hiệu ứng biết trước, thêm effective F và tF cho IV. Chi phí: CPU, khoảng vài giờ. Giá trị: trực tiếp gỡ điểm nghẽn 1/15 và 23/37 đã đo, và là điều kiện để mọi so sánh sau này đáng tin.
2. Verifier có phản hồi (CAIS-style) trên ứng viên đã lưu: sinh K đặc tả một lần, chấm bằng kiểm tra CPU, chọn theo verifier, ablation không verifier và ablation placebo. Chi phí: một lượt GPU, phần còn lại CPU. Giá trị: đúng với mục 3e về chạy một lần, lưu, dùng lại, và kiểm được đóng góp của verifier thay vì chỉ báo cáo điểm.
3. Ràng buộc tập control: LLM chỉ chọn trong tập biến có chú thích hoặc DAG do người cung cấp, và đối chiếu với hợp covariate kiểu Kwon và Steiner. Chi phí: thấp. Giá trị: giảm rủi ro bad controls, phần yếu nhất theo CauSciBench (control 49 đến 55%).
4. Chạy CauSciBench split thật với Qwen3-8B và 14B, so với mốc o3 (F1 64.6) và CRB, ghi rõ giao thức. Chi phí: GPU trung bình, cần kiểm tra giấy phép và quota trước. Giá trị: có bộ thật thứ hai theo mục 3d, và có điểm nền trung thực cho mô hình 8B đến 14B, thứ hiện chưa có công khai.
5. Đề xuất IV bằng LLM kiểm bằng effective F và tính nhất quán giữa các instrument ứng viên (kiểu IV Co-Scientist). Chi phí: trung bình đến cao. Giá trị: thấp hơn đề xuất 1 đến 3 vì IV chỉ 23/37 và phần còn lại nằm ở chọn instrument chứ không ở công thức; nên làm sau khi có số sau sửa engine.

## 6. Khoảng trống và rủi ro

- Không có bài A* nào có điểm nền cho mô hình 8B đến 14B trên CRB hay CauSciBench thật (đã nêu ở E_real_tabular.md, xác nhận lại ở đây).
- CAIS chỉ có abstract; số trong bảng chưa đọc, nên không được so sánh trực tiếp.
- Số của DiscoveryBench và Causal Agent là tự báo cáo, chưa được độc lập kiểm chứng.
- Số trên CauSciBench lấy từ slide, cần đối chiếu bảng PDF trước khi dùng trong slide.
- Các tuyên bố về tF, Olea-Pflueger và Pearl là từ tài liệu gốc hoặc tóm tắt; chưa đọc toàn văn trong phiên này.

## 7. Nguồn

- CAIS: https://icml.cc/virtual/2026/74805
- CauSciBench: https://proceedings.mlr.press/v306/acharya26a.html ; https://github.com/causalNLP/CauSciBench ; slide https://icml.cc/media/icml-2026/Slides/60944.pdf
- DiscoveryBench: https://arxiv.org/abs/2407.01725
- Causal-Copilot: https://arxiv.org/abs/2504.13263
- CausalAgent: https://arxiv.org/abs/2602.11527
- Causal Agent (CausalTQA): https://arxiv.org/abs/2408.06849
- IV Co-Scientist: https://proceedings.mlr.press/v323/sheth26a.html
- Confounder agent: https://arxiv.org/pdf/2508.07221
- CauExecutor: https://saemobilus.sae.org/papers/cauexecutor-a-causal-executor-causal-effect-estimation-2026-99-0721
- CausalDS: https://huggingface.co/papers/2607.08093
- Bộ kiểm covariate DR-DML: https://arxiv.org/pdf/2609.17238
- Hünermund et al. (bad controls): https://arxiv.org/pdf/2108.11294
- Lee, McCrary, Moreira, Porter (tF): NBER w29124, https://www.nber.org/system/files/working_papers/w29124/w29124.pdf
- Olea và Pflueger (2013): tham chiếu qua Lee et al., chưa mở bản gốc
- Pearl (2009), Causality: tham chiếu kiến thức chung, chưa mở lại trong phiên này
