# Bảng tổng hợp

Sinh tự động bởi `tools/master_table.py`, không sửa tay. Tập chính và tập khó tính theo cặp, hai cột còn lại tính theo câu. Trong ngoặc là khoảng tin cậy 95%.

## Qwen3-8B

| Phương pháp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Suy luận từng bước, chưa huấn luyện | 7,0 [2,0; 12,0] | 5,0 [1,0; 10,0] | 81,3 [72,0; 89,3] | 73,6 [70,7; 76,9] |
| Tự viết chương trình, chưa huấn luyện | 10,0 [5,0; 16,0] | 2,0 [0,0; 5,0] | 73,3 [62,7; 82,7] | 67,4 [62,9; 73,5] |
| Tự viết chương trình, có bốn ví dụ | 12,0 [6,0; 19,0] | 11,0 [5,0; 18,0] | 60,0 [49,3; 70,7] | 73,9 [70,8; 77,3] |
| Đọc đề kèm chương trình | 50,0 [40,0; 60,0] | 53,0 [44,0; 62,0] | 60,0 [49,3; 70,7] | 88,6 [85,5; 91,8] |
| Huấn luyện chỉ đáp án | 1,0 [0,0; 3,0] | 1,0 [0,0; 3,0] | 98,7 [96,0; 100,0] | 73,3 [69,5; 77,2] |
| Huấn luyện nêu thẳng công thức, lần 1 | 24,0 [16,0; 33,0] | 22,0 [14,0; 31,0] | 97,3 [93,3; 100,0] | 84,8 [78,6; 89,3] |
| Huấn luyện nêu thẳng công thức, lần 2 | 14,0 [7,0; 21,0] | 17,0 [10,0; 25,0] | 86,7 [78,7; 94,7] | không đo |
| Huấn luyện viết tìm kiếm, lần 1 | 67,0 [58,0; 76,0] | 64,0 [55,0; 73,0] | 94,7 [89,3; 98,7] | 88,9 [85,3; 92,1] |
| Huấn luyện viết tìm kiếm, lần 2 | 78,0 [70,0; 86,0] | 71,0 [62,0; 80,0] | 97,3 [93,3; 100,0] | không đo |
| Huấn luyện viết tìm kiếm, lần 3 | 81,0 [73,0; 88,0] | 73,0 [64,0; 81,0] | 96,0 [90,7; 100,0] | không đo |

| Hiệu ghép cặp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Đọc đề kèm chương trình trừ suy luận từng bước, chưa huấn luyện | 43,0 [31,0; 54,0] | 48,0 [38,0; 58,0] | −21,3 [−36,0; −6,7] | 15,0 [10,7; 19,1] |
| Đọc đề kèm chương trình trừ tự viết chương trình, chưa huấn luyện | 40,0 [28,0; 52,0] | 51,0 [41,0; 61,0] | −13,3 [−28,0; 2,7] | 21,2 [14,5; 26,5] |
| Đọc đề kèm chương trình trừ tự viết chương trình, có bốn ví dụ | 38,0 [26,0; 50,0] | 42,0 [32,0; 52,0] | 0,0 [−13,3; 13,3] | 14,7 [9,6; 19,6] |
| Huấn luyện viết tìm kiếm, lần 1 trừ suy luận từng bước, chưa huấn luyện | 60,0 [50,0; 70,0] | 59,0 [49,0; 69,0] | 13,3 [2,7; 22,7] | 15,3 [11,8; 18,7] |
| Huấn luyện viết tìm kiếm, lần 1 trừ huấn luyện chỉ đáp án | 66,0 [57,0; 75,0] | 63,0 [54,0; 72,0] | −4,0 [−10,7; 1,3] | 15,6 [11,2; 20,2] |
| Huấn luyện viết tìm kiếm, lần 1 trừ huấn luyện nêu thẳng công thức, lần 1 | 43,0 [31,0; 54,0] | 42,0 [30,0; 54,0] | −2,7 [−9,3; 4,0] | 4,1 [−0,7; 11,0] |
| Huấn luyện viết tìm kiếm, lần 2 trừ huấn luyện nêu thẳng công thức, lần 1 | 54,0 [42,0; 65,0] | 49,0 [38,0; 60,0] | 0,0 [−5,3; 5,3] | chưa có |
| Huấn luyện viết tìm kiếm, lần 3 trừ huấn luyện nêu thẳng công thức, lần 1 | 57,0 [46,0; 68,0] | 51,0 [39,0; 62,0] | −1,3 [−6,7; 4,0] | chưa có |
| Huấn luyện viết tìm kiếm, lần 1 trừ đọc đề kèm chương trình | 17,0 [4,0; 30,0] | 11,0 [−2,0; 24,0] | 34,7 [22,7; 46,7] | 0,3 [−4,7; 5,1] |
| Huấn luyện viết tìm kiếm, lần 2 trừ đọc đề kèm chương trình | 28,0 [16,0; 40,0] | 18,0 [6,0; 30,0] | 37,3 [25,3; 49,3] | chưa có |
| Huấn luyện viết tìm kiếm, lần 3 trừ đọc đề kèm chương trình | 31,0 [21,0; 41,0] | 20,0 [9,0; 31,0] | 36,0 [24,0; 48,0] | chưa có |

## Llama-3.1-8B

| Phương pháp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Suy luận từng bước, chưa huấn luyện | 10,0 [5,0; 16,0] | 13,0 [7,0; 20,0] | 65,3 [54,7; 76,0] | 62,4 [58,9; 66,5] |
| Tự viết chương trình, chưa huấn luyện | 12,0 [6,0; 19,0] | 10,0 [5,0; 16,0] | 48,0 [37,3; 58,7] | 55,0 [51,3; 60,8] |
| Tự viết chương trình, có bốn ví dụ | 14,0 [8,0; 21,0] | 15,0 [8,0; 22,0] | 46,7 [36,0; 57,3] | 59,5 [55,2; 63,1] |
| Đọc đề kèm chương trình | 19,0 [12,0; 27,0] | 29,0 [20,0; 38,0] | 42,7 [32,0; 53,3] | 78,9 [75,7; 82,8] |
| Huấn luyện chỉ đáp án | 2,0 [0,0; 5,0] | 4,0 [1,0; 8,0] | 98,7 [96,0; 100,0] | 70,6 [65,1; 75,2] |
| Huấn luyện nêu thẳng công thức, lần 1 | 28,0 [20,0; 37,0] | 24,0 [16,0; 33,0] | 97,3 [93,3; 100,0] | 81,2 [76,5; 85,0] |
| Huấn luyện nêu thẳng công thức, lần 2 | 10,0 [5,0; 16,0] | 11,0 [5,0; 17,0] | 82,7 [73,3; 90,7] | không đo |
| Huấn luyện viết tìm kiếm, lần 1 | 87,0 [80,0; 93,0] | 90,0 [84,0; 95,0] | 97,3 [93,3; 100,0] | 90,3 [87,7; 92,5] |
| Huấn luyện viết tìm kiếm, lần 2 | 84,0 [77,0; 91,0] | 83,0 [75,0; 90,0] | 94,7 [89,3; 98,7] | không đo |
| Huấn luyện viết tìm kiếm, lần 3 | 55,0 [45,0; 64,0] | 49,0 [40,0; 59,0] | 89,3 [82,7; 96,0] | không đo |

| Hiệu ghép cặp | Tập chính | Tập khó | Đồng thuận | CLADDER 660 |
|---|---|---|---|---|
| Đọc đề kèm chương trình trừ suy luận từng bước, chưa huấn luyện | 9,0 [0,0; 18,0] | 16,0 [5,0; 27,0] | −22,7 [−34,7; −10,7] | 16,5 [10,9; 21,9] |
| Đọc đề kèm chương trình trừ tự viết chương trình, chưa huấn luyện | 7,0 [−2,0; 16,0] | 19,0 [8,0; 30,0] | −5,3 [−21,3; 10,7] | 23,9 [18,1; 28,5] |
| Đọc đề kèm chương trình trừ tự viết chương trình, có bốn ví dụ | 5,0 [−6,0; 16,0] | 14,0 [3,0; 25,0] | −4,0 [−18,7; 12,0] | 19,4 [14,8; 25,1] |
| Huấn luyện viết tìm kiếm, lần 1 trừ suy luận từng bước, chưa huấn luyện | 77,0 [68,0; 85,0] | 77,0 [69,0; 85,0] | 32,0 [21,3; 42,7] | 27,9 [23,2; 32,1] |
| Huấn luyện viết tìm kiếm, lần 1 trừ huấn luyện chỉ đáp án | 85,0 [78,0; 92,0] | 86,0 [79,0; 92,0] | −1,3 [−5,3; 2,7] | 19,7 [15,2; 24,9] |
| Huấn luyện viết tìm kiếm, lần 1 trừ huấn luyện nêu thẳng công thức, lần 1 | 59,0 [48,0; 69,0] | 66,0 [56,0; 75,0] | 0,0 [−5,3; 5,3] | 9,1 [5,6; 13,4] |
| Huấn luyện viết tìm kiếm, lần 2 trừ huấn luyện nêu thẳng công thức, lần 1 | 56,0 [46,0; 66,0] | 59,0 [48,0; 69,0] | −2,7 [−9,3; 4,0] | chưa có |
| Huấn luyện viết tìm kiếm, lần 3 trừ huấn luyện nêu thẳng công thức, lần 1 | 27,0 [14,0; 40,0] | 25,0 [12,0; 38,0] | −8,0 [−16,0; 0,0] | chưa có |
| Huấn luyện viết tìm kiếm, lần 1 trừ đọc đề kèm chương trình | 68,0 [58,0; 78,0] | 61,0 [49,0; 72,0] | 54,7 [42,7; 65,3] | 11,4 [7,3; 14,8] |
| Huấn luyện viết tìm kiếm, lần 2 trừ đọc đề kèm chương trình | 65,0 [55,0; 75,0] | 54,0 [41,0; 66,0] | 52,0 [40,0; 62,7] | chưa có |
| Huấn luyện viết tìm kiếm, lần 3 trừ đọc đề kèm chương trình | 36,0 [25,0; 47,0] | 20,0 [7,0; 33,0] | 46,7 [33,3; 58,7] | chưa có |

Ô chưa có: 6 trên 74. q3/direct3_s1/cl660, q3/local_s1/cl660, q3/local_s2/cl660, llama/direct3_s1/cl660, llama/local_s1/cl660, llama/local_s2/cl660
