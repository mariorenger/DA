# Bảng so sánh tổng hợp trên 1100 câu chưa từng được đánh giá (CLadder, 23 câu chuyện)

Sinh tự động bởi `tools/make_comparison.py` từ các file kết quả đã lưu (không nhập tay). Độ đúng là %, token là số token sinh trung bình mỗi câu; khoảng tin cậy 95% bootstrap theo cụm câu chuyện. Cùng một tập 1100 câu cho cả năm mô hình.

Hệ sản phẩm = phán quyết engine (engine5) làm kết luận cố định, câu nào engine từ chối thì dùng suy luận ngắn. Token của hệ = bản dịch cộng suy luận dự phòng (chưa gồm lời giải thích của mô hình, thêm khoảng 70 đến 120 token).

## 1. Độ đúng và token của từng hệ

| Hệ | Qwen3-8B | Llama-3.1-8B | Granite-3.1-8B | Mistral-Nemo 12B (AWQ) | Phi-4 14B (AWQ) |
|---|---|---|---|---|---|
| Suy luận ngắn (token) | 73.7 (709) | 64.3 (488) | 66.1 (253) | 63.1 (320) | 73.0 (388) |
| Lời giải mẫu văn bản (RAG văn bản, token) | 72.1 (570) | 57.9 (221) | 61.3 (168) | 66.3 (193) | 69.5 (349) |
| Tự nhất quán m=3 (token) | 74.3 (2134) | 66.6 (1499) | 63.8 (824) | 64.0 (935) | 74.9 (1218) |
| Program-of-thought, không ví dụ | 74.2 | 62.1 | 63.5 | 69.3 | 72.9 |
| Program-of-thought, kèm ví dụ (token của arm tốt hơn) | 77.5 (250) | 65.7 (232) | 68.4 (215) | 69.5 (186) | 67.2 (315) |
| Engine, phán quyết khóa (hệ sản phẩm; token gồm dịch) | 90.3 (896) | 80.4 (674) | 79.5 (439) | 82.1 (511) | 72.5 (779) |
| Mô hình viết, báo cáo cơ bản (Round 76; token gồm dịch và viết) | 85.7 (962) | 77.5 (747) | 76.9 (511) | 73.4 (557) | n/a |
| Mô hình viết, báo cáo tự đủ ý (Round 77; token gồm dịch và viết) | 90.6 (967) | 79.2 (745) | 75.5 (522) | 80.9 (569) | n/a |
| Engine trả lời (% số câu) | 90.7 | 84.4 | 69.2 | 78.6 | 43.2 |

## 2. Hệ sản phẩm trừ từng baseline (điểm phần trăm)

| So với | Qwen3-8B | Llama-3.1-8B | Granite-3.1-8B | Mistral-Nemo 12B (AWQ) | Phi-4 14B (AWQ) |
|---|---|---|---|---|---|
| Baseline tốt nhất của (suy luận ngắn, lời giải mẫu văn bản) | +16.5 [+13.0, +20.1] | +16.1 [+11.3, +21.2] | +13.4 [+9.1, +17.0] | +15.8 [+10.6, +21.6] | -0.5 [-3.2, +1.7] |
| Tự nhất quán m=3 (token nhiều hơn) | +16.0 [+11.6, +19.1] | +13.7 [+9.3, +17.2] | +15.6 [+11.6, +19.6] | +18.1 [+11.7, +23.6] | -2.5 [-5.8, +0.2] |
| Program-of-thought tốt nhất | +12.7 [+8.3, +16.8] | +14.6 [+10.4, +19.9] | +11.1 [+7.1, +15.3] | +12.6 [+8.5, +16.9] | -0.5 [-4.5, +2.4] |

## 3. Tách theo loại câu so với program-of-thought

Loại cần định danh: ate, ett, nde, nie, backadj, det-counterfactual (723 câu). Loại chỉ cần số học: marginal, correlation, exp_away, collider_bias (377 câu).

| Nhóm | Qwen3-8B | Llama-3.1-8B | Granite-3.1-8B | Mistral-Nemo 12B (AWQ) | Phi-4 14B (AWQ) |
|---|---|---|---|---|---|
| Cần định danh: hệ sản phẩm trừ PoT | +19.4 [+14.9, +24.2] | +18.4 [+14.4, +24.8] | +15.9 [+9.2, +22.5] | +17.4 [+12.3, +23.4] | +2.1 [-2.2, +5.0] |
| Chỉ cần số học: hệ sản phẩm trừ PoT | +0.0 [-6.7, +5.2] | +7.4 [+1.7, +14.0] | +1.9 [-3.0, +7.4] | +3.4 [-4.4, +10.6] | -5.3 [-11.6, +0.0] |

## 4. Độ đúng theo loại câu (hệ sản phẩm, program-of-thought tốt nhất, tự nhất quán, lời giải mẫu văn bản, suy luận ngắn)

### Qwen3-8B

| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |
|---|---|---|---|---|---|---|
| exp_away | 25 | 100.0 | 100.0 | 96.0 | 84.0 | 96.0 |
| collider_bias | 19 | 100.0 | 89.5 | 52.6 | 52.6 | 52.6 |
| correlation | 150 | 96.7 | 93.3 | 96.7 | 97.3 | 92.0 |
| backadj | 165 | 93.3 | 49.7 | 44.8 | 33.3 | 48.5 |
| marginal | 183 | 92.9 | 96.7 | 92.3 | 96.7 | 91.3 |
| ett | 109 | 90.8 | 64.2 | 51.4 | 46.8 | 48.6 |
| nde | 38 | 89.5 | 78.9 | 65.8 | 68.4 | 65.8 |
| nie | 79 | 87.3 | 73.4 | 72.2 | 58.2 | 75.9 |
| ate | 133 | 85.7 | 88.0 | 92.5 | 91.7 | 85.7 |
| det-counterfactual | 199 | 82.4 | 68.8 | 67.3 | 69.8 | 70.4 |

### Llama-3.1-8B

| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |
|---|---|---|---|---|---|---|
| exp_away | 25 | 100.0 | 80.0 | 92.0 | 88.0 | 84.0 |
| collider_bias | 19 | 94.7 | 31.6 | 52.6 | 63.2 | 47.4 |
| correlation | 150 | 90.7 | 72.0 | 70.0 | 55.3 | 68.0 |
| nde | 38 | 86.8 | 44.7 | 63.2 | 50.0 | 57.9 |
| marginal | 183 | 86.3 | 95.6 | 85.8 | 63.9 | 80.9 |
| backadj | 165 | 78.2 | 55.2 | 48.5 | 40.6 | 46.7 |
| ate | 133 | 75.9 | 73.7 | 84.2 | 77.4 | 78.2 |
| det-counterfactual | 199 | 75.9 | 60.3 | 56.3 | 64.3 | 60.8 |
| nie | 79 | 74.7 | 62.0 | 64.6 | 46.8 | 59.5 |
| ett | 109 | 67.9 | 35.8 | 54.1 | 45.0 | 51.4 |

### Granite-3.1-8B

| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |
|---|---|---|---|---|---|---|
| exp_away | 25 | 100.0 | 76.0 | 96.0 | 92.0 | 80.0 |
| collider_bias | 19 | 100.0 | 68.4 | 47.4 | 94.7 | 57.9 |
| marginal | 183 | 85.8 | 86.9 | 72.1 | 53.0 | 68.3 |
| correlation | 150 | 82.7 | 84.7 | 66.0 | 55.3 | 72.0 |
| backadj | 165 | 79.4 | 58.8 | 40.0 | 58.2 | 60.0 |
| ate | 133 | 77.4 | 69.2 | 78.9 | 75.2 | 75.9 |
| ett | 109 | 77.1 | 64.2 | 59.6 | 65.1 | 57.8 |
| det-counterfactual | 199 | 73.9 | 55.8 | 62.3 | 60.3 | 59.3 |
| nde | 38 | 73.7 | 52.6 | 68.4 | 57.9 | 73.7 |
| nie | 79 | 70.9 | 55.7 | 65.8 | 55.7 | 68.4 |

### Mistral-Nemo 12B (AWQ)

| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |
|---|---|---|---|---|---|---|
| exp_away | 25 | 96.0 | 64.0 | 100.0 | 92.0 | 92.0 |
| collider_bias | 19 | 94.7 | 36.8 | 52.6 | 63.2 | 57.9 |
| correlation | 150 | 89.3 | 89.3 | 69.3 | 68.0 | 66.0 |
| marginal | 183 | 86.3 | 89.6 | 77.6 | 64.5 | 72.7 |
| ate | 133 | 82.0 | 71.4 | 80.5 | 79.7 | 78.2 |
| nde | 38 | 81.6 | 68.4 | 71.1 | 42.1 | 65.8 |
| det-counterfactual | 199 | 80.9 | 62.8 | 65.8 | 74.9 | 62.8 |
| ett | 109 | 78.0 | 57.8 | 43.1 | 64.2 | 46.8 |
| nie | 79 | 75.9 | 62.0 | 59.5 | 63.3 | 62.0 |
| backadj | 165 | 74.5 | 51.5 | 38.8 | 50.3 | 44.8 |

### Phi-4 14B (AWQ)

| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |
|---|---|---|---|---|---|---|
| exp_away | 25 | 100.0 | 84.0 | 100.0 | 72.0 | 100.0 |
| collider_bias | 19 | 100.0 | 57.9 | 94.7 | 73.7 | 84.2 |
| marginal | 183 | 90.7 | 97.8 | 96.7 | 77.6 | 93.4 |
| ate | 133 | 83.5 | 85.7 | 86.5 | 81.2 | 86.5 |
| correlation | 150 | 78.7 | 91.3 | 86.0 | 89.3 | 80.0 |
| nde | 38 | 65.8 | 78.9 | 81.6 | 60.5 | 73.7 |
| det-counterfactual | 199 | 63.3 | 56.8 | 63.8 | 60.8 | 66.3 |
| nie | 79 | 62.0 | 67.1 | 67.1 | 65.8 | 64.6 |
| backadj | 165 | 58.2 | 47.9 | 48.5 | 51.5 | 48.5 |
| ett | 109 | 56.9 | 59.6 | 63.3 | 61.5 | 59.6 |

