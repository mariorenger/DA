**Tiêu đề:** Báo cáo tiến độ luận văn về causal LLM, Nguyễn Nam Hán

Kính gửi Giáo sư,

Em xin báo cáo tiến độ theo các định hướng Giáo sư đã giao. Em đã thử ba hướng là xây đồ thị nhân quả, dùng LLM làm thành phần phụ, và huấn luyện LLM tự suy luận trên đồ thị. Cả ba đều cho kết quả khả quan khi đề bài nêu rõ quan hệ nhân quả. Phần thử trên bài báo IT em chưa làm. Báo cáo chi tiết và slide em gửi kèm.

**1. Các bài báo Giáo sư gửi và câu hỏi nghiên cứu**

Em đã đọc [tên các bài Giáo sư gửi]. Từ đó em chia việc trả lời một câu hỏi nhân quả thành bốn bước: dựng đồ thị, chọn công thức, tính toán, trả lời. Em đo xem LLM sai ở bước nào rồi tìm cách bổ trợ đúng bước đó.

**2. Dữ liệu**

*Đồ thị nhân quả và cạnh.* Đồ thị nhân quả là một sơ đồ mô tả yếu tố nào gây ra yếu tố nào. Mỗi nút là một yếu tố, còn gọi là biến. Mỗi cạnh là một mũi tên nối hai nút, trong đó A → B nghĩa là A tác động trực tiếp lên B. Ví dụ:

- động lực học → đi học thêm
- động lực học → tự học nhiều
- tự học nhiều → đỗ kỳ thi
- đi học thêm → đỗ kỳ thi

Chiều của mũi tên quyết định cách tính. Trong ví dụ này, động lực học vừa khiến học sinh đi học thêm, vừa khiến họ tự học nhiều và dễ đỗ hơn. So trực tiếp tỷ lệ đỗ của hai nhóm có và không học thêm vì vậy sẽ sai, và phải so riêng trong từng nhóm có mức tự học như nhau.

*Cặp câu song sinh.* Đây là hai câu hỏi giống nhau về mọi số liệu, chỉ khác chiều một mũi tên, và có đáp án ngược nhau. Ví dụ minh họa với câu hỏi "Đi học thêm có làm tăng khả năng đỗ không?":

| | Câu A | Câu B |
|---|---|---|
| Mũi tên khác nhau | động lực học → đi học thêm | đi học thêm → động lực học |
| Tỷ lệ đỗ khi có và không học thêm | 44% và 40% | 44% và 40% |
| Cách tính đúng | so riêng theo mức tự học | so trực tiếp hai nhóm |
| Tác động thật | giảm 5 điểm phần trăm | tăng 4 điểm phần trăm |
| Đáp án đúng | Không | Có |

Mô hình chỉ nhìn số liệu sẽ trả lời hai câu như nhau, nên sai ít nhất một câu. Em chỉ tính điểm khi mô hình đúng cả hai câu, nhờ vậy điểm số cho biết mô hình có thật sự dùng đồ thị hay không. Đoán ngẫu nhiên đúng khoảng 25% số cặp.

*Cách em xây bộ câu song sinh.* Em chưa tìm thấy bộ công khai nào kiểm tra riêng điều này nên tự xây 200 cặp bằng chương trình, theo năm bước:

1. **Tạo nút:** lấy 7 đến 9 biến và xếp theo một thứ tự ngẫu nhiên. Tên biến là từ bịa để mô hình không đoán được bằng kiến thức có sẵn.
2. **Tạo cạnh:** chọn ngẫu nhiên các mũi tên, luôn đi từ biến đứng trước tới biến đứng sau để đồ thị không có vòng lặp.
3. **Tạo số liệu:** gán xác suất ngẫu nhiên cho từng biến dựa trên các biến tác động lên nó, rồi tính các tỷ lệ đưa vào đề.
4. **Tạo câu thứ hai:** đảo chiều một mũi tên được chọn sao cho mọi số liệu vẫn giữ nguyên về mặt toán học nhưng đáp án thay đổi.
5. **Viết đề và đáp án:** mỗi mũi tên thành một câu dạng "A has a direct effect on B". Đáp án do công thức nhân quả tính ra, không gán nhãn thủ công.

*Các bộ dữ liệu công khai.* Số trích dẫn tra trên OpenAlex ngày 29/12/2026.

| Bộ dữ liệu | Nơi công bố | Trích dẫn | Phần em dùng | Đồ thị trong dữ liệu |
|---|---|---|---|---|
| CLADDER | NeurIPS 2023 | khoảng 400 | 660 trong hơn 10 nghìn câu | nêu sẵn trong đề bằng lời |
| CauSciBench | ICML 2026 | 4 | 111 bài trên bảng số liệu tổng hợp | không có, chỉ có bảng và mô tả |
| CausalReasoningBenchmark | arXiv 2026 | 12 | 124 câu từ các nghiên cứu thật | không có, chỉ có bảng và mô tả |
| ReCITE | ACL 2026 | 19 | 292 bài báo thật, mới đo sơ bộ | do tác giả bài báo vẽ |

CLADDER là bộ được dùng rộng rãi nhất, và nhiều nghiên cứu gần đây về suy luận nhân quả của LLM cũng đánh giá trên bộ này. CauSciBench và ReCITE đã qua bình duyệt ở hội nghị lớn nhưng còn mới. CausalReasoningBenchmark hiện là bản arXiv, em dùng thêm vì câu hỏi lấy từ các bài báo có bình duyệt và sách giáo khoa.

*Mô hình.* Hai mô hình chính là Qwen3-8B và Llama-3.1-8B. Em dùng thêm Qwen3-14B và Qwen3-32B để xem tăng cỡ mô hình có khắc phục được lỗi không.

**3. Khảo sát ban đầu: LLM sai ở bước chọn công thức**

*Phương pháp.* Em can thiệp vào từng bước, giữ nguyên các bước còn lại, rồi xem đáp án có thay đổi không.

*Kết quả.* Bốn mô hình từ 8B đến 32B chỉ đúng 4 đến 10 trên 100 cặp. Đáp án của chúng trùng với tương quan thô ở 71 đến 80% số câu. Khi được cho sẵn công thức đúng, Qwen3-32B tăng từ 50,7% lên 94,8% ở nhóm câu hỏi về tác động trung bình. Các mô hình lớn vì vậy tính được, nhưng không tự chọn được công thức từ đồ thị.

**4. Hướng 1: Xây đồ thị nhân quả từ văn bản**

*Phương pháp.* LLM đọc đề và ghi ra danh sách biến, các mũi tên nhân quả và số liệu theo một mẫu cố định. Em thử hai cách:

- **Dùng ví dụ mẫu:** mô hình không được huấn luyện, chỉ xem bốn ví dụ.
- **Huấn luyện bộ đọc đồ thị:** fine-tune bằng QLoRA trên 1200 câu tổng hợp, trong đó cùng một quan hệ được diễn đạt theo nhiều kiểu câu.

*Kết quả.*

- **Dùng ví dụ mẫu:** trên đồ thị 7 đến 9 biến, mô hình 8B chỉ dựng đúng hoàn toàn đồ thị ở khoảng 31 đến 33% số câu. Đây là nguồn lỗi lớn nhất của cả hệ thống.
- **Bộ đọc đã huấn luyện:** trên một bộ 120 cặp riêng, với những câu nêu kết quả trước nguyên nhân, Llama-3.1-8B tăng từ khoảng 72% lên 96% số cặp đúng. Qwen3-8B tăng từ 89% lên 92 đến 98%.
- **Văn bản do LLM khác viết lại tự do:** bộ đọc đúng 95 đến 97% số cặp khi Qwen3-14B viết lại, nhưng chỉ 73 đến 77% khi Llama-3.1-8B viết lại, một phần vì bản viết lại đã làm thay đổi quan hệ gốc.

**5. Hướng 2: LLM làm thành phần phụ, chương trình suy luận**

*Phương pháp với câu hỏi văn bản.* LLM dựng đồ thị như ở Hướng 1. Sau đó một chương trình tìm tập biến cần hiệu chỉnh theo backdoor criterion, chọn công thức và tính đáp án.

*Kết quả.* Trên CLADDER, Qwen3-8B tăng từ 73,6% lên 88,6% và Llama-3.1-8B tăng từ 62,4% lên 78,9% so với chain-of-thought. Trên cặp song sinh, hai mô hình đúng 50 và 19 cặp. Khi thay bằng đồ thị do mô hình đã fine-tune dựng, chương trình đúng 95 đến 98 cặp ở cả hai mô hình.

*Phương pháp với bảng số liệu.* LLM mô tả phương pháp phân tích và vai trò của từng cột. Chương trình đối chiếu mô tả đó với số liệu, sửa nếu thấy mâu thuẫn, rồi mới tính.

*Kết quả.* Trên CauSciBench, tỷ lệ đúng tăng từ 45,0% lên 70,3% ở Qwen3-8B và từ 13,5% lên 38,7% ở Llama-3.1-8B, so với để LLM tự viết chương trình. Trên các nghiên cứu thật, Qwen3-8B tăng 12,1 điểm so với bỏ phiếu đa số, còn Llama-3.1-8B chưa có kết quả rõ ràng.

**6. Hướng 3: LLM tự suy luận trên đồ thị**

*Phương pháp.* Em fine-tune mô hình trên 2100 câu có lời giải do thuật toán viết. Trong lời giải, mô hình ghi lại đồ thị, duyệt từng bước để kiểm tra backdoor criterion, chọn công thức rồi tính. Khi trả lời, mô hình làm toàn bộ trong một lần, không cần chương trình. Đối chứng học gấp ba số câu nhưng không có phần duyệt đồ thị.

*Kết quả.* Mô hình chỉ học lời giải trên đồ thị 3 đến 6 biến nhưng đúng trung bình khoảng 75 trên 100 cặp với đồ thị 7 đến 9 biến. Đối chứng đúng nhiều nhất 28 cặp.

**7. So sánh các cách làm**

| Cách làm | Số cặp đúng, Qwen3-8B | Số cặp đúng, Llama-3.1-8B |
|---|---|---|
| Chain-of-thought | 7 | 10 |
| LLM tự viết chương trình, có ví dụ mẫu | 12 | 14 |
| LLM dựng đồ thị bằng ví dụ mẫu, chương trình suy luận | 50 | 19 |
| LLM tự suy luận sau huấn luyện, ba lần chạy | 67 đến 81 | 55 đến 87 |
| LLM đã huấn luyện dựng đồ thị, chương trình suy luận | 95 đến 98 | 95 đến 98 |

Kết hợp LLM dựng đồ thị với chương trình suy luận cho độ chính xác cao nhất. LLM tự suy luận không cần chương trình và đã vượt xa mô hình chưa huấn luyện, nhưng vẫn kém cách kết hợp này.

**8. Thử trên dữ liệu bài báo IT**

Phần này em chưa thực hiện, vì em ưu tiên dữ liệu có đáp án kiểm chứng được trước. Em mới đo sơ bộ trên 292 bài báo của bộ ReCITE nêu ở mục 2, chủ yếu thuộc kinh tế, chính sách và kỹ thuật. Theo kết quả mà nhóm làm bộ dữ liệu công bố, Llama-3.1-8B chỉ tìm lại được khoảng 16% số quan hệ nhân quả, Qwen2.5-32B khoảng 23%. Em dự định áp dụng bộ đọc đồ thị ở Hướng 1 cho bài báo IT.

**9. Hạn chế và việc tiếp theo**

Kết quả chủ yếu dựa trên dữ liệu tổng hợp và đề bài đã nêu sẵn quan hệ nhân quả. Em cũng phát hiện một lỗi nhỏ trong dữ liệu huấn luyện của Hướng 3 nên đang huấn luyện lại. Hai dòng cuối của bảng vì vậy là số tạm thời, em dự kiến có số chính thức khoảng ngày 4/1. Sau đó em sẽ thử dựng đồ thị từ bài báo IT.

Em xin ý kiến Giáo sư hai điểm:

1. Với dữ liệu bài báo IT, Giáo sư có gợi ý bộ dữ liệu hoặc chủ đề cụ thể nào không ạ?
2. Em nên ưu tiên hướng xây đồ thị từ văn bản, hay hướng để LLM tự suy luận ạ?

Em cảm ơn Giáo sư và mong nhận được góp ý.

Kính thư,
Nguyễn Nam Hán
