# Bảng tổng hợp

Sinh tự động bởi `tools/master_table.py`, không sửa tay. Tập chính và tập khó tính theo cặp, hai cột còn lại tính theo câu. Trong ngoặc là khoảng tin cậy 95%.

## Qwen3-8B

| Phương pháp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 73,6 [70,7; 76,9] |
| Tự viết chương trình, chưa huấn luyện | chưa có | chưa có | chưa có | 67,4 [62,9; 73,5] |
| Tự viết chương trình, có bốn ví dụ | chưa có | chưa có | chưa có | 73,9 [70,8; 77,3] |
| Đọc đề kèm chương trình | chưa có | chưa có | chưa có | 88,6 [85,5; 91,8] |
| Huấn luyện chỉ đáp án | 1,0 [0,0; 3,0] | 1,0 [0,0; 3,0] | 98,7 [96,0; 100,0] | 73,3 [69,5; 77,2] |
| Huấn luyện nêu thẳng công thức | 24,0 [16,0; 33,0] | 22,0 [14,0; 31,0] | 97,3 [93,3; 100,0] | 84,8 [78,6; 89,3] |
| Huấn luyện viết tìm kiếm | 67,0 [58,0; 76,0] | 64,0 [55,0; 73,0] | 94,7 [89,3; 98,7] | 88,9 [85,3; 92,1] |

| Hiệu ghép cặp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Đọc đề kèm chương trình trừ suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 15,0 [10,7; 19,1] |
| Đọc đề kèm chương trình trừ tự viết chương trình, chưa huấn luyện | chưa có | chưa có | chưa có | 21,2 [14,5; 26,5] |
| Đọc đề kèm chương trình trừ tự viết chương trình, có bốn ví dụ | chưa có | chưa có | chưa có | 14,7 [9,6; 19,6] |
| Huấn luyện viết tìm kiếm trừ suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 15,3 [11,8; 18,7] |
| Huấn luyện viết tìm kiếm trừ huấn luyện chỉ đáp án | 66,0 [57,0; 75,0] | 63,0 [54,0; 72,0] | −4,0 [−10,7; 1,3] | 15,6 [11,2; 20,2] |
| Huấn luyện viết tìm kiếm trừ huấn luyện nêu thẳng công thức | 43,0 [31,0; 54,0] | 42,0 [30,0; 54,0] | −2,7 [−9,3; 4,0] | 4,1 [−0,7; 11,0] |
| Huấn luyện viết tìm kiếm trừ đọc đề kèm chương trình | chưa có | chưa có | chưa có | 0,3 [−4,7; 5,1] |

## Llama-3.1-8B

| Phương pháp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 62,4 [58,9; 66,5] |
| Tự viết chương trình, chưa huấn luyện | chưa có | chưa có | chưa có | 55,0 [51,3; 60,8] |
| Tự viết chương trình, có bốn ví dụ | chưa có | chưa có | chưa có | 59,5 [55,2; 63,1] |
| Đọc đề kèm chương trình | chưa có | chưa có | chưa có | 78,9 [75,7; 82,8] |
| Huấn luyện chỉ đáp án | 2,0 [0,0; 5,0] | 4,0 [1,0; 8,0] | 98,7 [96,0; 100,0] | 70,6 [65,1; 75,2] |
| Huấn luyện nêu thẳng công thức | 28,0 [20,0; 37,0] | 24,0 [16,0; 33,0] | 97,3 [93,3; 100,0] | chưa có |
| Huấn luyện viết tìm kiếm | 87,0 [80,0; 93,0] | 90,0 [84,0; 95,0] | 97,3 [93,3; 100,0] | 90,3 [87,7; 92,5] |

| Hiệu ghép cặp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Đọc đề kèm chương trình trừ suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 16,5 [10,9; 21,9] |
| Đọc đề kèm chương trình trừ tự viết chương trình, chưa huấn luyện | chưa có | chưa có | chưa có | 23,9 [18,1; 28,5] |
| Đọc đề kèm chương trình trừ tự viết chương trình, có bốn ví dụ | chưa có | chưa có | chưa có | 19,4 [14,8; 25,1] |
| Huấn luyện viết tìm kiếm trừ suy luận từng bước, chưa huấn luyện | chưa có | chưa có | chưa có | 27,9 [23,2; 32,1] |
| Huấn luyện viết tìm kiếm trừ huấn luyện chỉ đáp án | 85,0 [78,0; 92,0] | 86,0 [79,0; 92,0] | −1,3 [−5,3; 2,7] | 19,7 [15,2; 24,9] |
| Huấn luyện viết tìm kiếm trừ huấn luyện nêu thẳng công thức | 59,0 [48,0; 69,0] | 66,0 [56,0; 75,0] | 0,0 [−5,3; 5,3] | chưa có |
| Huấn luyện viết tìm kiếm trừ đọc đề kèm chương trình | chưa có | chưa có | chưa có | 11,4 [7,3; 14,8] |

Ô chưa có: 25 trên 56. q3/cot/main, q3/cot/hard, q3/cot/agree, q3/pot/main, q3/pot/hard, q3/pot/agree, q3/pot_demo/main, q3/pot_demo/hard, q3/pot_demo/agree, q3/tool/main, q3/tool/hard, q3/tool/agree, llama/cot/main, llama/cot/hard, llama/cot/agree, llama/pot/main, llama/pot/hard, llama/pot/agree, llama/pot_demo/main, llama/pot_demo/hard, llama/pot_demo/agree, llama/tool/main, llama/tool/hard, llama/tool/agree, llama/direct3/cl660
