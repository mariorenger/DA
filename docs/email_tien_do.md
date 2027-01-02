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

*Độ đo.* Mỗi con số trong email thuộc một trong sáu độ đo sau, độ đo nào cũng càng cao càng tốt.

| Độ đo | Cách tính | Dùng cho |
|---|---|---|
| Số cặp đúng | số cặp mà mô hình trả lời đúng cả hai câu, trên tổng số cặp | cặp câu song sinh |
| Accuracy | số câu trả lời đúng có hoặc không, trên tổng số câu | CLADDER và khảo sát ở mục 3 |
| Tỷ lệ dựng đúng đồ thị | số câu mà mọi mũi tên đều đúng, không thừa và không thiếu, trên tổng số câu | bước xây đồ thị |
| Tỷ lệ ước lượng đúng | số bài có kết quả lệch không quá 5% so với đáp án, trên tổng số bài | CauSciBench |
| Tỷ lệ chọn đúng thiết kế | số câu chọn đúng cả phương pháp phân tích và vai trò của các cột, trên tổng số câu | CausalReasoningBenchmark |
| Tỷ lệ tìm lại mũi tên | số mũi tên tìm lại được, trên số mũi tên tác giả đã vẽ, lấy trung bình theo bài | ReCITE |

Nếu đoán ngẫu nhiên, mô hình đạt khoảng 25% ở số cặp đúng và 50% ở accuracy. Khi so sánh hai cách làm, em dùng điểm phần trăm, tức hiệu của hai tỷ lệ. Ví dụ, tăng từ 70% lên 80% là tăng 10 điểm.

*Mô hình.* Hai mô hình chính là Qwen3-8B và Llama-3.1-8B. Em dùng thêm Qwen3-14B và Qwen3-32B để xem tăng cỡ mô hình có khắc phục được lỗi không.

**3. Khảo sát ban đầu: LLM sai ở bước chọn công thức**

*Phương pháp.* Em can thiệp vào từng bước, giữ nguyên các bước còn lại, rồi xem đáp án có thay đổi không.

*Kết quả.* Bốn mô hình từ 8B đến 32B chỉ đúng 4 đến 10 trên 100 cặp. Ở 71 đến 80% số câu, đáp án của chúng trùng với kết quả so trực tiếp hai nhóm, tức chỉ dựa vào tương quan. Khi được cho sẵn công thức đúng, accuracy của Qwen3-32B tăng từ 50,7% lên 94,8% ở nhóm câu hỏi về tác động trung bình, trong khi đoán ngẫu nhiên đạt 50%. Các mô hình lớn vì vậy tính được, nhưng không tự chọn được công thức từ đồ thị.

**4. Hướng 1: Xây đồ thị nhân quả từ văn bản**

*Phương pháp.* LLM đọc đề và ghi ra danh sách biến, các mũi tên nhân quả và số liệu theo một mẫu cố định. Em thử hai cách:

- **Dùng ví dụ mẫu:** mô hình không được huấn luyện, chỉ xem bốn ví dụ.
- **Huấn luyện bộ đọc đồ thị:** fine-tune bằng QLoRA trên 1200 câu tổng hợp, trong đó cùng một quan hệ được diễn đạt theo nhiều kiểu câu.

*Kết quả.*

- **Dùng ví dụ mẫu:** trên đồ thị 7 đến 9 biến, mô hình 8B chỉ dựng đúng hoàn toàn đồ thị ở khoảng 31 đến 33% số câu. Đây là nguồn lỗi lớn nhất của cả hệ thống.
- **Bộ đọc đã huấn luyện:** trên một bộ 120 cặp song sinh riêng, em để chương trình trả lời dựa trên đồ thị mà bộ đọc dựng rồi đếm số cặp đúng. Với những câu nêu kết quả trước nguyên nhân, tỷ lệ cặp đúng của Llama-3.1-8B tăng từ khoảng 72% lên 96%, của Qwen3-8B tăng từ 89% lên 92 đến 98%.
- **Văn bản do LLM khác viết lại tự do:** bộ đọc đúng 95 đến 97% số cặp khi Qwen3-14B viết lại, nhưng chỉ 73 đến 77% khi Llama-3.1-8B viết lại, một phần vì bản viết lại đã làm thay đổi quan hệ gốc.

**5. Hướng 2: LLM làm thành phần phụ, chương trình suy luận**

*Phương pháp với câu hỏi văn bản.* LLM dựng đồ thị như ở Hướng 1. Sau đó một chương trình tìm tập biến cần hiệu chỉnh theo backdoor criterion, chọn công thức và tính đáp án.

*Kết quả.* Trên CLADDER, accuracy của Qwen3-8B tăng từ 73,6% lên 88,6% và của Llama-3.1-8B tăng từ 62,4% lên 78,9% so với chain-of-thought. Trên cặp song sinh, hai mô hình lần lượt đúng 50 và 19 trên 100 cặp. Khi thay bằng đồ thị do mô hình đã fine-tune dựng, chương trình đúng 95 đến 99 cặp ở cả hai mô hình.

*Phương pháp với bảng số liệu.* LLM mô tả phương pháp phân tích và vai trò của từng cột. Chương trình đối chiếu mô tả đó với số liệu, sửa nếu thấy mâu thuẫn, rồi mới tính.

*Kết quả.* Trên CauSciBench, tỷ lệ ước lượng đúng tăng từ 45,0% lên 70,3% ở Qwen3-8B và từ 13,5% lên 38,7% ở Llama-3.1-8B, so với để LLM tự viết chương trình. Trên CausalReasoningBenchmark, tức các nghiên cứu thật, tỷ lệ chọn đúng thiết kế của Qwen3-8B tăng từ 29,0% lên 41,1% so với cách sinh nhiều lần rồi lấy đáp án xuất hiện nhiều nhất. Llama-3.1-8B chỉ tăng từ 13,7% lên 16,9%, chưa đủ để kết luận.

**6. Hướng 3: LLM tự suy luận trên đồ thị**

*Phương pháp.* Em fine-tune mô hình trên 2100 câu có lời giải do thuật toán viết. Trong lời giải, mô hình ghi lại đồ thị, duyệt từng bước để kiểm tra backdoor criterion, chọn công thức rồi tính. Khi trả lời, mô hình làm toàn bộ trong một lần, không cần chương trình. Đối chứng học gấp ba số câu nhưng không có phần duyệt đồ thị.

*Kết quả.* Mô hình chỉ học lời giải trên đồ thị 3 đến 6 biến nhưng làm được trên đồ thị 7 đến 9 biến. Em chấm trên 200 cặp mới, sinh riêng để kiểm tra lại, gồm 100 cặp chính và 100 cặp khó. Ở cặp khó, một mẹo chọn biến đơn giản luôn cho đáp án sai. Mỗi số dưới đây là trung bình của ba lần huấn luyện, với đối chứng là hai lần.

| Số cặp đúng trên 100 cặp | Cặp chính, Qwen3-8B | Cặp khó, Qwen3-8B | Cặp chính, Llama-3.1-8B | Cặp khó, Llama-3.1-8B |
|---|---|---|---|---|
| Học lời giải có duyệt đồ thị | 79,7 | 77,3 | 83,7 | 81,0 |
| Đối chứng, không có phần duyệt | 19,0 | 12,0 | 28,5 | 34,0 |

Cả hai mô hình đều đọc đề và tính gần như đúng hết. Khác biệt nằm ở bước chọn công thức: đối chứng chọn đúng ở khoảng một nửa số câu, còn mô hình học duyệt đồ thị chọn đúng ở khoảng 91%.

Trên 660 câu CLADDER, Qwen3-8B đúng 89,4% và Llama-3.1-8B đúng 90,7%, so với 87,2% và 82,5% của đối chứng. Mức tăng của Llama-3.1-8B là rõ ràng, còn mức tăng của Qwen3-8B chưa đủ để kết luận. Ở nhóm 107 câu hỏi về việc chọn biến, cả hai mô hình tăng mạnh, từ 57,5% lên 96,9% và từ 43,9% lên 98,4%. Ở các loại câu khác, hai cách ngang nhau với Llama-3.1-8B, còn với Qwen3-8B phương pháp kém đối chứng vì đôi khi đọc sai phương trình trong đề.

**7. So sánh các cách làm**

Bảng dưới ghi số cặp đúng cả hai câu trên cùng 100 cặp song sinh, là bộ em dùng để so mọi cách làm. Vì vậy số của Hướng 3 ở đây hơi khác bảng ở mục 6, vốn đo trên các cặp mới. Đoán ngẫu nhiên đúng khoảng 25 cặp.

| Cách làm | Số cặp đúng, Qwen3-8B | Số cặp đúng, Llama-3.1-8B |
|---|---|---|
| Chain-of-thought | 7 | 10 |
| LLM tự viết chương trình, có ví dụ mẫu | 12 | 14 |
| LLM dựng đồ thị bằng ví dụ mẫu, chương trình suy luận | 50 | 19 |
| LLM tự suy luận sau huấn luyện, ba lần chạy | 81 đến 86 | 80 đến 87 |
| LLM đã huấn luyện dựng đồ thị, chương trình suy luận | 95 đến 98 | 98 đến 99 |

Kết hợp LLM dựng đồ thị với chương trình suy luận cho số cặp đúng cao nhất. LLM tự suy luận không cần chương trình và đã vượt xa mô hình chưa huấn luyện, nhưng vẫn kém cách kết hợp này.

**8. Thử trên dữ liệu bài báo IT**

Em đã khảo sát nguồn dữ liệu nhưng chưa chạy mô hình cho phần này. Em chưa tìm thấy bộ dữ liệu công khai nào gồm văn bản IT kèm đồ thị nhân quả nhiều biến do người chú thích. Em cũng tìm các bài báo về kỹ thuật phần mềm tự vẽ đồ thị nhân quả của nghiên cứu. Chỉ có 5 nhóm tác giả có đồ thị đủ điều kiện để kiểm tra bước chọn biến hiệu chỉnh, ít hơn mức 15 nhóm em đặt ra trước khi đếm, nên chưa đủ để đánh giá.

Em có đo sơ bộ trên 292 bài báo của bộ ReCITE nêu ở mục 2, chủ yếu thuộc kinh tế, chính sách và kỹ thuật. Theo kết quả mà nhóm làm bộ dữ liệu công bố, Llama-3.1-8B chỉ tìm lại được khoảng 16% số mũi tên mà tác giả đã vẽ, Qwen2.5-32B khoảng 23%.

**9. Hạn chế và việc tiếp theo**

Kết quả chủ yếu dựa trên dữ liệu tổng hợp và đề bài đã nêu sẵn quan hệ nhân quả. Em từng phát hiện một lỗi nhỏ trong dữ liệu huấn luyện của Hướng 3. Em đã sửa, huấn luyện lại toàn bộ rồi chấm trên các cặp mới, và kết luận không đổi. Việc dựng đồ thị từ bài báo IT còn chờ nguồn dữ liệu phù hợp.

Mô hình ở Hướng 3 được huấn luyện riêng cho câu hỏi nhân quả. Em đã kiểm tra việc fine-tune có làm giảm năng lực khác hay không bằng cách so điểm MATH-500 trước và sau khi huấn luyện, theo cách làm của J. Chen và cộng sự (2026). Trên 500 câu, Qwen3-8B giảm từ 82,0% xuống 63,4% và Llama-3.1-8B giảm từ 48,0% xuống 22,2%. Vì vậy mô hình sau fine-tune chỉ nên dùng cho câu hỏi nhân quả, còn câu hỏi khác thì dùng mô hình gốc bằng cách tắt phần tham số học thêm. Em đang thử huấn luyện trộn thêm hội thoại thông thường để giảm mức sụt này.

Em xin ý kiến Giáo sư hai điểm:

1. Với dữ liệu bài báo IT, Giáo sư có gợi ý bộ dữ liệu hoặc chủ đề cụ thể nào không ạ?
2. Em nên ưu tiên hướng xây đồ thị từ văn bản, hay hướng để LLM tự suy luận ạ?

Em cảm ơn Giáo sư và mong nhận được góp ý.

Kính thư,
Nguyễn Nam Hán
