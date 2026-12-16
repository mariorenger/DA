# H2: Sửa kiến trúc hoặc thêm tham số để LLM dùng cấu trúc, bộ nhớ và tri thức ngoài

Ngày khảo sát: 16/12/2026. Mỗi bài được kiểm trên trang arXiv abstract. Cụm "theo tìm kiếm" nghĩa là nơi công bố chỉ thấy qua tìm kiếm. Abstract hầu như không có số tham số hay chi phí huấn luyện, nên các số đó chưa xác minh trong toàn văn.

## 1. Bảng tổng hợp

| Kỹ thuật | Bài, nơi công bố, năm, arXiv | Phần thêm và nơi huấn luyện | Bằng chứng về cấu trúc hoặc nhân quả | Trạng thái kiểm |
|---|---|---|---|---|
| Gated cross-attention | Alayrac et al., NeurIPS 2022, 2204.14198 | Lớp cross-attention có cổng tanh chèn giữa lớp LM đông lạnh, chỉ huấn luyện cross-attention và cổng | Không về cấu trúc. Tiền lệ nối nguồn ngoài vào LLM | Đã mở. Số 80B và 9B chưa xác minh |
| Memory layers | Berges et al., arXiv 2412.09764, ICML 2025 theo tìm kiếm | Thay FFN bằng tra cứu khóa-giá trị học được, top-k. Thêm tham số không thêm FLOPs. Huấn luyện từ đầu trên tiền huấn luyện | Vượt dense có ngân sách tính toán gấp đôi. Lợi ích rõ nhất ở tác vụ sự kiện. Quy mô 128B tham số bộ nhớ, 1 nghìn tỷ token, base 8B | Đã mở. Không đo suy luận nhân quả |
| RETRO | Borgeaud et al., arXiv 2112.04426, ICML 2022 theo tìm kiếm | Bộ mã hóa láng giềng đông lạnh và chunked cross-attention, huấn luyện từ đầu. Kho tri thức 2 nghìn tỷ token | Abstract: 25 lần ít tham số hơn GPT-3 và Jurassic-1 trên Pile. Ghi chú arXiv: đã sửa số sai ở Bảng 14, nên dùng bản mới | Đã mở. Con số 7.5B theo tìm kiếm, chưa xác minh |
| GraphGPT | Tang et al., SIGIR 2024, arXiv 2310.13023 | Bộ mã hóa đồ thị và bộ chiếu graph-text. Huấn luyện instruction tuning hai giai đoạn | Tác vụ đồ thị có và không có nhãn, zero-shot. Abstract không có số | Đã mở |
| LLaGA | Chen et al., ICML 2024 theo tìm kiếm, arXiv 2402.08170 | Sắp xếp nút thành chuỗi có cấu trúc, bộ chiếu vào không gian embedding của LLM. Một mô hình cho 4 tập dữ liệu, 3 tác vụ | Dùng chuỗi nút thay vì mô tả ngôn ngữ về cấu trúc. Abstract không có số | Đã mở |
| G-Retriever | He et al., NeurIPS 2024 theo tìm kiếm, arXiv 2402.07630 | Truy xuất con đồ thị bằng Prize-Collecting Steiner Tree, tinh chỉnh bằng soft prompt | Giảm ảo giác, xử lý đồ thị lớn hơn ngữ cảnh. Abstract không có số | Đã mở |
| LoReFT | Wu et al., NeurIPS 2024 theo tìm kiếm, arXiv 2404.03592 | Can thiệp tuyến tính hạng thấp lên biểu diễn ẩn của mô hình đông lạnh | Abstract bản v3 ghi hiệu quả tham số gấp 15 đến 65 lần LoRA. Bản v2 ghi 10 đến 50 lần, nên hai bản khác nhau | Đã mở |
| MoLE | Wu, Huang, Wei, ICLR 2024 theo tìm kiếm, arXiv 2404.13628 | Nhiều LoRA chuyên gia với cổng học theo lớp, trộn trọng số | Abstract không có số, chỉ nói vượt trộn trọng số trực tiếp | Đã mở |
| Text-to-LoRA | Charakorn et al., ICML 2025, arXiv 2506.06105 | Hypernetwork sinh LoRA từ mô tả tác vụ trong một lượt truyền xuôi. Huấn luyện trên 9 LoRA pretrained theo abstract | Sinh adapter cho tác vụ chưa thấy theo mô tả ngôn ngữ. Chưa có đo nhân quả | Đã mở. Con số 479 tác vụ và Mistral-7B theo tìm kiếm, chưa xác minh |
| Multi-token prediction | Gloeckle et al., arXiv 2404.19737 | Thêm n đầu dự đoán song song trên trunk, không tăng thời gian huấn luyện. Mô hình 13B | HumanEval tăng 12 phần trăm, MBPP tăng 17 phần trăm, suy luận nhanh gấp 3 lần khi 4 token | Đã mở. Nơi công bố ICML chưa xác minh |
| Representation Engineering | Zou et al., arXiv 2310.01405, không có nơi công bố | Không thêm tham số. Đọc và can thiệp hướng biểu diễn mức quần thể | Định tính | Đã mở |
| Activation Addition | Turner et al., arXiv 2308.10248 | Vector bổ sung từ cặp prompt, không huấn luyện | Abstract không có số | Đã mở |

## 2. Nhận xét

Có hai nhóm thêm tham số. Nhóm thứ nhất đưa tín hiệu cấu trúc vào không gian embedding của LLM, gồm GraphGPT, LLaGA và G-Retriever, với bộ mã hóa và bộ chiếu huấn luyện ở giai đoạn instruction tuning. Nhóm thứ hai thay đổi tính toán bên trong, gồm memory layers, MoLE và LoReFT, thường bắt đầu từ mô hình đông lạnh.

Bằng chứng về suy luận có cấu trúc còn yếu. Các bài đồ thị đo trên tác vụ đồ thị văn bản, không đo suy luận nhân quả, và không bài nào trong các abstract đã mở kiểm trên cấu trúc chưa thấy. Đây là khoảng trống của H2.

Không abstract nào công bố GPU-giờ. Chi phí phải ước lượng từ số tham số trainable.

Text-to-LoRA đáng chú ý về ngân sách, nhưng bằng chứng hiện chỉ cho tác vụ mô tả bằng ngôn ngữ.

## 3. Ba thiết kế thêm tham số cho 8B đến 14B trên 2 T4 16 GB, QLoRA 4 bit

Số tham số là ước lượng thiết kế, chưa đo.

**A. Bộ mã hóa cấu trúc sinh soft prefix.** GNN nhỏ hai lớp trên đồ thị nhân quả của câu hỏi, khoảng 1 đến 3 triệu tham số, cộng bộ chiếu tuyến tính sinh k token tiền tố. LoRA hạng 16 trên q và v. Mất mát là cross-entropy cộng λ nhỏ cho loss cạnh có hướng giữa các biến. Dữ liệu là vài nghìn mẫu có nhãn đồ thị từ CLadder. Rủi ro: bộ mã hóa học đường tắt theo tên biến, nên phải kiểm trên cấu trúc chưa thấy.

**B. Đầu phụ dự đoán cấu trúc trên lớp giữa.** Một đầu tuyến tính trên trạng thái ẩn của lớp giữa dự đoán loại cấu trúc chain, fork, collider và quan hệ biến. LoRA hạng 16 cho toàn mô hình. Hàm mất mát là L = L_LM + λ L_probe, với λ đăng ký trước trong {0.1, 0.3}. Dữ liệu là các đoạn đã có nhãn cấu trúc. Rủi ro: probe đạt độ chính xác cao nhờ bề mặt văn bản, nên cần đối chứng bằng đầu ngẫu nhiên và đầu ở lớp không giữa. Độ chính xác của probe chưa đủ làm bằng chứng.

**C. MoLE theo loại câu hỏi.** Bốn LoRA hạng 8 đến 16 cho nhóm DiD, IV, hiệu chỉnh và khác. Cổng softmax lấy từ biểu diễn token đầu. Mất mát là cross-entropy cộng hạng tử cân bằng tải chống sụp đổ cổng. Dữ liệu là tập con CRB có nhãn tác vụ, vài trăm mẫu cho mỗi chuyên gia. Rủi ro: mỗi chuyên gia ít dữ liệu, và cổng có thể học đoán nhãn thay vì học cấu trúc.
