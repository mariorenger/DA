# Chọn đặc tả nhân quả bằng chính dữ liệu, trên nghiên cứu thật (CausalReasoningBenchmark)

Nhánh `claude/crb-spec-selection`, tách ngày 22/12/2026 từ `claude/funny-cori-rt5wrv`. Ba file để theo dõi:

| File | Nội dung |
|---|---|
| `docs/crb/README.md` | Câu hỏi, trạng thái, tiêu chí đột phá, cách chạy lại |
| `docs/crb/IDEAS.md` | Sổ ý tưởng: nguồn, ngày, cổng kiểm, kết cục, kể cả ý tưởng đã bỏ |
| `docs/crb/RESULTS.md` | Mọi số liệu, kể cả kết quả âm và mức sàn |

Bản đăng ký giả thuyết và verdict đầy đủ nằm ở `REVIEW.md`, Round 107 và 108. Mỗi lần đăng ký được commit trước khi chạy, nên `git log` là bằng chứng về thứ tự.

## Câu hỏi
Mô hình 8B viết nhiều đặc tả định danh cho cùng một câu hỏi: chiến lược, đại lượng, biến xử lý, biến kiểm soát, biến công cụ, ngưỡng. Đặc tả đúng thường đã có trong số đó nhưng bầu đa số không chọn được. Có thể dùng chính bảng dữ liệu để loại các đặc tả mâu thuẫn với dữ liệu, không cần nhãn vàng, hay không?

## Phương pháp
1. Mô hình viết K = 8 đặc tả từ câu hỏi, mô tả nghiên cứu và hồ sơ các cột.
2. Mỗi đặc tả được kiểm trên bảng: cột tồn tại, đủ trường, và điều kiện riêng của chiến lược. Với DiD, biến xử lý không được bị hiệu ứng đơn vị và thời gian hấp thụ hết. Với RDD, biến xử lý phải nhảy tại ngưỡng. Với biến công cụ, F giai đoạn một từ 10.
3. Chọn trong chiến lược được bầu nhiều nhất, sau khi bỏ các đặc tả vi phạm nhiều hơn mức tốt nhất.
4. Bộ ước lượng cố định tính hiệu ứng từ đặc tả được chọn.

Mã: `hgcd/specselect.py`, không có tham số nào được dò.

## Trạng thái
| Bước | Trạng thái |
|---|---|
| Round 107, 47 câu phát triển, CPU | Xong. Ba giả thuyết đều đạt |
| Round 108, 124 câu niêm phong, một lần chấm | Xong. **H-108a không đạt**: Qwen3-8B +12,1 [+0,9; +25,4], Llama-3.1-8B +3,2 [-2,4; +9,8] |
| Kết luận | **Mức 0, không có đột phá, đóng hướng** |

## Thế nào là đột phá (viết ngày 22/12/2026, trước khi có kết quả Round 108)
| Mức | Điều kiện | Được nói gì |
|---|---|---|
| 0 | H-108a không đạt | Kết quả phát triển không được xác nhận. Đóng hướng |
| 1 | H-108a đạt ở cả hai mô hình | Có mức tăng được xác nhận trên nghiên cứu thật |
| 2 | Mức 1, và hơn bản chỉ kiểm tên cột và trường bắt buộc (H-108b), và hơn giả dược (H-108c) | Kiểm định trên dữ liệu có đóng góp riêng, không chỉ là lọc lỗi cú pháp |
| 3 | Mức 2, và không thua một lượt thinking cùng chi phí, và lặp lại trên mô hình 14B, và trên một bộ dữ liệu thật thứ hai | Đủ cơ sở để viết bài và gọi là đột phá |

**Kết quả ngày 22/12/2026: mức 0.** Mức tăng chỉ có ở một trong hai mô hình, và 12 trong 15 câu thắng của Qwen3-8B thuộc cùng bộ IHDP với cùng một kiểu sửa. Bỏ IHDP, mức tăng còn +2,9 [0,0; +6,7]. Chi tiết ở `docs/crb/RESULTS.md` mục 4.

## Chạy lại
Dữ liệu CRB là bản chụp của bộ HF `syrgkanislab/CausalReasoningBenchmark`, 530 MB, để ngoài repo. Gọi thư mục đó là `CRB`.

```bash
python3 -m pytest -q tests/test_specselect.py
```

```bash
export R107_CACHE=/tmp/r107; python3 tools/case_study/r107_select.py CRB prepare 0 1 && python3 tools/case_study/r107_select.py CRB score && python3 tools/case_study/r107_ablate.py CRB
```

```bash
export R107_CACHE=/tmp/r107; R=results/crb_candidates/r108_qwen3_8b.json.gz; python3 tools/case_study/r108_score.py CRB $R test_sealed prepare 0 1 && python3 tools/case_study/r108_score.py CRB $R test_sealed score
```

## Quan hệ với nhánh `antigravity/research`
Cách chia tập và ứng viên của Round 107 lấy từ nhánh đó, commit a505dfd. Bộ chọn, prompt Round 108 và cách chấm là của nhánh này. Sau Round 108, 124 câu niêm phong không còn là tập chưa dùng đối với cả hai nhánh.
