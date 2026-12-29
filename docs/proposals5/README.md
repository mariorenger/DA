# Năm hướng giúp LLM tự suy luận nhân quả: tổng hợp và xếp hạng (24/12/2026)

Năm agent khảo sát độc lập, mỗi agent tự báo tìm từ hơn 45 đến khoảng 70 bài và đọc phương pháp hoặc kết quả của 13 đến 20 bài. Phiên chính đã chạy lại năm selftest, tất cả đều qua; đối chiếu tiêu đề 15 mã arXiv được nêu là tiền lệ hoặc phản chứng, tất cả đều khớp; và mở lại 4 bài để kiểm khẳng định dùng khi xếp hạng (2610.31572, 2610.27439, 2607.25828, 2607.10386). Các bài khác chưa được kiểm lại, phải kiểm trước khi đưa vào slide hay luận văn.
**Chưa hướng nào chạy trên mô hình thật.** Selftest dùng mô hình tí hon khởi tạo ngẫu nhiên, chỉ chứng minh code đúng cơ chế.

| Hạng | Hướng | Ý một câu | Tham số thêm | Vẫn là LLM tự suy luận? | Khi nào chạy |
|---|---|---|---|---|---|
| 1 | P2, can thiệp weight | Tìm 32 attention head truyền thông tin cạnh, chỉ sửa weight ở đó, dạy theo đồ thị mô hình vừa viết | 2,16 triệu | Có | Round 110 còn khoảng trống ở việc theo trạng thái |
| 2 | P4, DAG vào attention | Cộng bias học được, có hướng, vào attention tới đúng cạnh chứa biến đang xét | 6.912 | Có, module chỉ chỉ chỗ nhìn | Ít nhất 40% lỗi đầu tiên là tra hàng xóm |
| 3 | P3, module phụ | Khe nhớ cho từng biến, truyền tin lặp, LLM đọc lại qua cross-attention | 1,48 triệu | Không chắc: khi có cạnh đúng, module tự giải một mình | Lời giải từng dòng hỏng trên đồ thị lớn |
| 4 | P5, DAG thành số cộng vào weight | Mỗi cạnh là một số hạng hạng thấp cộng vào MLP; bỏ cạnh là trừ số hạng | 15,7 triệu | Có | Lỗi chủ yếu ở tra cạnh, và P4 không chạy được |
| 5 | P1, thông tin phụ trước infer | Encoder nhỏ nén đồ thị thành soft token đặt trước đề | 17.952 cho encoder, chưa kể projector | Phần lớn là không | Không ưu tiên |

Thứ hạng là đánh giá của phiên chính, không phải kết quả đo.

## Lý do xếp hạng
- **P2 đứng đầu** vì sửa đúng LLM, không thêm bộ giải bên ngoài, dùng lại adapter của Round 110 (kernel có lưu thư mục `adapter`), và có đối chứng quyết định là head ngẫu nhiên cùng lớp. Cảnh báo: sửa cục bộ từng thua LoRA ở một số mô hình (2512.16914). Hàm `run()` chưa chạy lần nào.
- **P4** rẻ nhất về tham số và gần ý đưa DAG vào mô hình nhất. Cắt cạnh trong bias không phải phép do() thật, vì chữ vẫn còn trong ngữ cảnh. Tiền lệ gần: 2605.10247, 2606.15633, và 2610.27439 cũng dùng mã đồ thị để điều chỉnh attention logit.
- **P3** có số CPU đẹp nhất: core học trên đồ thị 4 đến 6 biến đạt 99,0 đến 100% cặp trên đồ thị 7 đến 10 biến, với cạnh vàng. Chính vì thế nó gần với một engine học được nằm trong mô hình. Đạt được sau một lần sửa dữ liệu; cấu hình đăng ký đầu hỏng.
- **P5** có kết quả âm ngay trên bài toán nhỏ: một mã chung cho cả đồ thị cũng khái quát được (1,000 so với 0,990 của cộng theo cạnh). Lập luận "cộng theo cạnh nên tổ hợp được" chỉ đúng cho weight, không đúng cho cả mạng.
- **P1** cuối vì encoder học nhãn back-door tự giải xong bài không cần LLM, và 2610.31572 cho thấy graph token của G-Retriever không hơn một prompt hằng không nhìn đồ thị.

## Ba điểm chung
1. Cả năm hướng lấy đồ thị từ dòng cạnh mô hình tự viết. Không hướng nào giải trường hợp đề không nêu đồ thị, là chỗ cần cho dùng thực tế. Đây là lỗ hổng lớn nhất còn lại.
2. Bốn trong năm hướng chỉ đáng chạy khi Round 110 còn khoảng trống. Kết quả Round 110 cho biết dòng sai đầu tiên nằm ở đâu, và đó là tiêu chí chọn hướng.
3. Tính mới của cả năm tự chấm 2 trên 5. Chưa hướng nào tự nó đủ gọi là đột phá.

## Luật chọn sau Round 110, ghi trước khi có kết quả
- Dòng sai đầu tiên ở bảng Parents, Children, Descendants hoặc hàng xóm từ 40% trở lên: P4.
- Dòng sai ở hàng đợi, collider, hoặc mô hình không theo trạng thái đã đổi: P2, với `full_swap` làm đối chứng cùng chi phí.
- Local đạt trên đồ thị nhỏ nhưng hỏng trên đồ thị lớn vì chuỗi dài: P3, và phải báo module một mình đạt bao nhiêu.
- Local đạt cả hai tập: không thêm module nào; chuyển sang Llama, nhiều loại câu, và đề không nêu đồ thị.
- Cả hai dạng không quá 81: đóng theo luật đã đăng ký.

**Bổ sung sau khi có kết quả Round 110:** luật trên thiếu nhánh cho lỗi ở dòng tên biến và dòng cạnh, và đó lại là phần lớn lỗi (56/59 trên E4a, 87/113 trên đồ thị lớn). Cả năm hướng coi dòng cạnh là đúng nên chưa hướng nào được chạy; xem Round 111 trong `REVIEW.md`.

Mỗi hướng phải đăng ký ngưỡng riêng trong `REVIEW.md` trước khi chạy GPU.

## File
| Hướng | Khảo sát và phương pháp | Code |
|---|---|---|
| P1 | `P1_pre_inference_memory.md` | `proposals5/p1_prefix_memory.py` |
| P2 | `P2_weight_intervention.md` | `proposals5/p2_weight_intervention.py` |
| P3 | `P3_extra_module.md` | `proposals5/p3_extra_module.py` |
| P4 | `P4_dag_attention.md` | `proposals5/p4_dag_attention.py` |
| P5 | `P5_dag_to_weights.md` | `proposals5/p5_dag_to_weights.py` |

Kiểm code: `python3 proposals5/<file>.py --selftest`, mỗi file dưới một phút trên CPU.

## Kết luận về năm hướng, 29/12/2026
Không hướng nào được chạy trên mô hình 8B, và quyết định là không chạy. Đếm lại dòng sai đầu tiên trên đầu ra sạch của `local` thì nhánh P4 đạt ngưỡng theo câu chữ (68/153, 44%). Tuy vậy, chạy đúng phép tìm trên chính bảng cạnh mô hình viết ra cho công thức đúng ở 53/70 và 49/60 câu chọn sai công thức, nên bảng cạnh không phải nguyên nhân chính. Lỗi nằm ở các nhánh hiếm của phép tìm trong dữ liệu huấn luyện. Chi tiết và Round 127: `REVIEW.md`. Ngoài ra cả năm hướng cần kiến trúc riêng, không nối với ba giai đoạn của báo cáo; người dùng nêu tiêu chí này ngày 29/12.
