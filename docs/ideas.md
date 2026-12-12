# Ý tưởng của người dùng chưa khảo sát xong (ghi để không mất)

Mỗi mục ghi ngày, nguyên văn ý, trạng thái và việc cần làm. Khi một ý được khảo sát, đăng ký giả thuyết trong REVIEW.md rồi ghi đường dẫn vào đây.

## 1. Dùng chính mô hình làm nguồn tri thức (12/12/2026)
Ý gốc của người dùng: không dùng kho văn bản ngoài mà truy vấn ngay trong tham số của mô hình, tức là tri thức nằm trong mô hình.
Hệ hiện tại: kho 5491 lời giải mẫu qua TF-IDF, chỉ dạy định dạng đặc tả, không chứa tri thức nhân quả (lời giải mẫu gần nhất cùng loại ở 95,5% câu, cùng đồ thị khoảng 20%).
Ba cách hiểu cần khảo sát:
- (a) Mô hình tự sinh lời giải mẫu từ bộ nhớ của nó thay cho truy hồi ngoài (tự sinh ví dụ trong ngữ cảnh, generate-then-read).
- (b) Mô hình dùng tri thức nhân quả có sẵn để đề xuất đồ thị, biến nhiễu, đặc tả ở dữ liệu không cho đồ thị, rồi engine và bộ kiểm dữ liệu kiểm chứng.
- (c) Đọc tri thức nhân quả trực tiếp từ biểu diễn ẩn của mô hình (probing), nghĩa là truy vấn số trong tham số hoặc kích hoạt, không qua văn bản sinh ra.
Số đo nền: 0 mẫu cho độ đúng 78,3% và đọc đúng loại câu hỏi 44,3%; 1 mẫu 80,0% và 92,0%; 2 mẫu 84,3% và 96,9%.
Trạng thái: khảo sát G1, G2, G3 trong docs/survey/phase2/ (xem worklog 12/12).

Cập nhật 12/12/2026: sau G1 đến G3 và EVAL_2 (opus), thứ tự là (a) tự sinh lời giải mẫu có engine lọc (đăng ký ở REVIEW.md Round 70, chờ R68 và R69), rồi (b) chỉ mở rộng nếu R68 dương, (c) chỉ là chẩn đoán khoảng 1 giờ GPU. Lưu ý: Causal Tongue-Tie probe hướng của một cạnh trực tiếp, không probe đáp án CLadder, nên con số 0,97 không so được với engine. Phát hiện phụ: CLadder có lối tắt khuôn mẫu (bộ tăng cường độ dốc trên các con số trong đề và loại câu hỏi đạt 72,3% khi chia theo câu chuyện, theo EVAL_2, cần chạy lại bằng script commit được).
