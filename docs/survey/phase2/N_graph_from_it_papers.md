# N. Dựng đồ thị từ văn bản và bài báo IT

Ngày 29/12/2026. Phiên chính tự tìm, không dùng agent. Mục đích: trả lời gợi ý của giáo sư về dữ liệu bài báo IT và bước còn thiếu của luận văn, là dựng đồ thị khi đề không nêu sẵn. Tiêu chí: chỉ nhận việc nào làm dày khung ba giai đoạn hiện có.

## Kết luận
1. Chưa tìm thấy bộ dữ liệu công khai nào gồm văn bản IT kèm đồ thị nhân quả nhiều tầng do người chú thích. Đây là kết quả của các truy vấn ghi ở cuối file, không phải khẳng định rằng không tồn tại.
2. ReCITE không phải kho bài báo IT.
3. Có một nguồn khớp với đề tài: các bài báo về kỹ thuật phần mềm tự vẽ đồ thị nhân quả của nghiên cứu mình, kèm treatment, outcome và lập luận chọn biến hiệu chỉnh. Nguồn này chỉ dùng được làm bộ kiểm tra nhỏ, và phải qua cổng đếm trên CPU trước.

## Các ứng viên đã xem

| Nguồn | Có gì | Giấy phép | Vì sao nhận hoặc loại |
|---|---|---|---|
| CiRA, Fischbach và cộng sự, [arXiv 2202.00932](https://arxiv.org/abs/2202.00932), dữ liệu [Zenodo 5550387](https://zenodo.org/records/5550387) | 1.946 câu yêu cầu phần mềm, bốn người gán nhãn đến ba nguyên nhân và ba kết quả, 390 câu gán hai lần | CC BY 4.0 | Loại. Bài báo ghi rõ "limited to single sentence causality" và chuỗi sự kiện nối nhau chưa xử lý được. Mỗi câu cho một đồ thị một tầng, không có confounder nên không có tập hiệu chỉnh để chọn |
| CloudIR-Bench, [arXiv 2610.29185](https://arxiv.org/abs/2610.29185) | báo cáo sự cố của năm hệ thống đám mây, nhãn nguyên nhân gốc và cách khắc phục | chưa kiểm | Loại. Nhãn là câu chữ, không có đồ thị |
| ReCITE, [arXiv 2505.18931](https://arxiv.org/abs/2505.18931), ACL 2026 | 292 bài báo MDPI và PLOS kèm sơ đồ vòng nhân quả | bài gốc CC BY 4.0 | Giữ nguyên quyết định loại ngày 22/12: văn bản khoảng 40 nghìn ký tự, 90,4% đồ thị có vòng. Nhãn lĩnh vực không có khoa học máy tính. Lọc tiêu đề theo từ khóa rồi đọc tay còn 10 bài có chủ đề công nghệ, ví dụ AI trong đại học, IoT, blockchain trong sản xuất; không bài nào về phát triển phần mềm |
| Bài báo kỹ thuật phần mềm có vẽ DAG | xem mục dưới | theo từng bài | Xét tiếp qua cổng đếm |

## Nguồn khớp với đề tài
Tổng quan của Siebert, [arXiv 2211.11482](https://arxiv.org/abs/2211.11482), tìm được 25 bài kỹ thuật phần mềm làm đủ ba bước mô hình hóa, định danh và ước lượng, trong đó 18 bài về định vị lỗi. Chính bài này đề nghị thu thập đồ thị nhân quả từ tài liệu để đánh giá phương pháp. Các bài khác thấy trong lần tìm này, phần có đồ thị tự vẽ sẽ được kiểm ở cổng đếm: Furia và Torkar [2501.17026](https://arxiv.org/abs/2501.17026), Furia, Torkar và Feldt [2301.07524](https://arxiv.org/abs/2301.07524), Schulte và cộng sự [2602.03585](https://arxiv.org/abs/2602.03585), bài về continuous integration [2309.10205](https://arxiv.org/abs/2309.10205), bài về technical debt [2209.01549](https://arxiv.org/abs/2209.01549), Linespots [2007.09394](https://arxiv.org/abs/2007.09394), Ericsson [2209.08955](https://arxiv.org/abs/2209.08955), luận văn thạc sĩ ở [Chalmers](https://odr.chalmers.se/bitstreams/28a787aa-e0d2-4aa6-af26-258c9b6ff132/download).

## Cách ghép vào ba giai đoạn
- **Giai đoạn 2:** cùng các mô hình 8B đọc đoạn mô tả biến của bài báo và dựng đồ thị. Đo tỷ lệ mũi tên đúng, và đo tập hiệu chỉnh rút từ đồ thị đó có hợp lệ trên đồ thị của tác giả không.
- **Giai đoạn 3:** đưa đồ thị của tác giả với tên biến thật vào định dạng `local` đang dùng, số liệu do chương trình sinh. Phải ghi rõ là đồ thị đã công bố, số liệu tổng hợp.
- Không cần huấn luyện thêm. Đây là bộ kiểm tra cho hai điểm yếu báo cáo đang nêu: đồ thị luôn cho sẵn và dữ liệu tổng hợp.
- Không dùng số liệu công bố hay điều kiện hai đáp án trái dấu, vì cổng 3b đã hỏng ở đó. Ý dùng đồ thị đã công bố có từ 24/12 trong `docs/HUONG_DOT_PHA.md`; phần mới là lấy từ bài báo IT và bỏ hai điều kiện trên.

Rủi ro: số bài độc lập có thể ít. Nếu không đủ thì chỉ dùng một ví dụ minh họa, không có tỷ lệ phần trăm.

## Truy vấn đã dùng
1. dataset software engineering text annotated causal graph requirements causality extraction CiRA cause effect graph dataset
2. incident reports postmortem cloud causal graph extraction LLM annotated dataset root cause text benchmark 2025 2026
3. software engineering research papers causal DAG confounders dataset extracted from papers
4. benchmark LLM extract causal DAG from scientific papers computer science arXiv human annotated causal graph 2026
5. Causality in Requirements Artifacts CiRA annotated corpus Zenodo dataset license
6. causal knowledge graph software incident reports human annotated cause effect relations bug reports causality extraction dataset
7. Bốn truy vấn về DAG, adjustment set và confounder trong nghiên cứu kỹ thuật phần mềm

Phần đã đọc: bản PDF của 2202.00932, 2211.11482, 2501.17026, 2610.29185 ở các đoạn liên quan và bản ghi Zenodo; dữ liệu ReCITE mở trực tiếp. Các bài còn lại mới biết qua kết quả tìm kiếm.

## Kết quả cổng đếm, 29/12/2026
Không đạt: 5 nhóm nghiên cứu có đồ thị dùng được, cần 15. Năm bài chưa mở được PDF có đạt hết thì cũng chỉ 10. Đồ thị đã đọc ở `data/se_dags.json`, phép kiểm ở `tools/gate3d.py`, lý do loại từng bài ở REVIEW.md mục Gate 3d. Chỉ còn khả năng dùng một ví dụ minh họa, tốt nhất là đồ thị phân công xử lý lỗi ở Ericsson (Borg và cộng sự, arXiv 2209.08955).
