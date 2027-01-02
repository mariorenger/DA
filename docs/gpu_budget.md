# Ngân sách GPU Kaggle và sổ ghi chạy

## Quy tắc (người dùng yêu cầu ngày 05/12/2026)
**Hiệu lực từ 25/12/2026, 05:37 UTC (người dùng yêu cầu):** không đẩy thêm kernel nào lên nguyenpn và ngpnguyen. Kernel llm-causal-r115c đang chạy trên nguyenpn được chạy nốt và tải kết quả về. Từ đó chỉ dùng mario123475 và m81extend, tổng 60 giờ mỗi tuần. Quy định này thay cho phần nói về bốn tài khoản bên dưới và ở CLAUDE.md mục 5.

1. Mỗi tài khoản có 30 giờ GPU mỗi tuần và 2 phiên song song. Bốn tài khoản cho tổng 120 giờ mỗi tuần; m81extend và mario123475 dùng trước (60 giờ), nguyenpn và ngpnguyen sau. Ngày làm mới quota phải kiểm tra lại bằng lỗi khi push; khi viết file này giả định tuần chạy từ thứ Bảy 05/12 đến thứ Sáu 11/12.
2. Trước mỗi lần push: ước lượng số giờ kernel, ghi một dòng vào bảng dưới; sau khi kernel xong, ghi số giờ thật.
3. Hạn mức mỗi ngày bằng phần quota còn lại chia cho số ngày còn lại của tuần, giữ lại 20% dự phòng cho chạy lại khi lỗi. Không đốt quota vào thí nghiệm chỉ để xác nhận hiện tượng đã có.
4. Mọi lần chạy lớn có pilot tối đa 2 giờ trước; pilot quyết định ngân sách token sinh và có chạy đầy đủ hay không.
5. Không để quota tuần trống: từ thứ Năm, nếu một tài khoản còn trên 10 giờ, xếp thí nghiệm có ích kế tiếp theo thứ tự ưu tiên (mục cuối).
6. Khảo sát tài liệu: phiên chính tự tìm có mục tiêu; chỉ sinh agent khảo sát mới khi mở một hướng mới, để tiết kiệm token hội thoại.

## Sổ ghi (giờ kernel; mỗi kernel 2×T4 tính là một phiên)
| Ngày | Tài khoản | Kernel | Ước lượng | Thật | Ghi chú |
|---|---|---|---|---|---|
| 05/12 | m81extend | hgcd-r58-rft | ≤ 8.5 | | Round 58, train 3 h rồi eval |
| 05/12 | m81extend | hgcd-r58-dpo | ≤ 8.5 | | Round 58 |
| 05/12 | mario123475 | hgcd-r61-pilot | 2 đến 4 | 1.75 | Round 61 pilot, 150 item, vLLM chạy được; xong 18:47 UTC |
| 05/12 | mario123475 | hgcd-r61-s0 | 5 đến 8 | | báo cáo shard 0 (440 câu), Qwen3-8B, mọi arm; 18:5x UTC |
| 05/12 | mario123475 | hgcd-r61-s1 | 5 đến 8 | | báo cáo shard 1 |
| 05/12 | nguyenpn | hgcd-r61-s2 | 5 đến 8 | | báo cáo shard 2; dùng nguyenpn vì m81extend kín hai phiên (R58); QUEUED hơn 3 giờ không chạy |
| 05/12 | m81extend | hgcd-r58-rft, hgcd-r58-dpo | ≤ 8.5 | 3.1 mỗi kernel | Round 58 xong |
| 05/12 | m81extend | hgcd-r58-dpo-s1, hgcd-r58-dpo-s2 | 3 mỗi kernel | khoảng 3.1 mỗi kernel; xong 01:50 UTC 06/12 | H-B6 lặp lại với seed huấn luyện 1 và 2; 21:5x UTC |
| 05/12 | ngpnguyen | hgcd-r61-s2, hgcd-r61-s0 | 5 đến 8 | | bản dự phòng của shard 2 và 0 vì kernel trên mario123475 và nguyenpn nằm hàng đợi hơn 3 giờ (nghi hết quota tuần); chạy ngay |

Ghi chú: kernel nằm QUEUED rất lâu trên một tài khoản là dấu hiệu hết quota tuần của tài khoản đó; chuyển sang tài khoản khác. Kết quả trùng giữa bản chính và bản dự phòng được gộp theo id trong tools/analyze_r61.py.

## Kế hoạch tuần 05/12 đến 11/12
| Tài khoản | Đã giao | Dự kiến thêm | Còn lại |
|---|---|---|---|
| m81extend | ≤ 17 | Round 61 báo cáo, 1 shard, khoảng 6 đến 10 | khoảng 5 dự phòng |
| mario123475 | ≤ 4 | Round 61 báo cáo, 2 shard, khoảng 12 đến 20 | khoảng 6 dự phòng |
| nguyenpn | 0 | Round 61 H-P1e (Qwen3-14B) nếu H-P1a đạt, khoảng 15 | 15 |
| ngpnguyen | 0 | dự phòng; R60b chỉ khi còn quota cuối tuần | 30 |

Thứ tự ưu tiên khi còn quota: Round 61 (8B báo cáo) > Round 61 H-P1e (14B) > case study ứng dụng của engine > R60b.
| 06/12 | m81extend | hgcd-r62-s0, hgcd-r62-s1 | 5 đến 7 mỗi kernel | | Round 62, đánh giá chéo nửa B (1620 câu, 17 câu chuyện), 3 shard; 05:5x UTC |
| 06/12 | ngpnguyen | hgcd-r62-s2 | 5 đến 7 | | Round 62 shard 2 |
| 06/12 | (đã xong) | hgcd-r61-s1 (mario123475), hgcd-r61-s2 (ngpnguyen 5.0 giờ, nguyenpn bản trùng) | | | Round 61; shard 0 còn chạy |
| 06/12 | nguyenpn | hgcd-r63-both (trans trên GPU 0, e2e trên GPU 1) | 5 đến 7 | 3.65; xong 01:3x UTC 07/12 | bản đầu hgcd-r63-trans lỗi sau 3 phút (device_map auto), đã xóa kernel e2e chờ; | Round 63, bộ dịch huấn luyện bằng QLoRA so với SFT đầu cuối, đồ thị IV bị giữ lại; 07:2x UTC |
| 06/12 | ngpnguyen | hgcd-r61-s0 | | 12.0 (bị hủy ở giới hạn) | shard 0 mất arm ood, K=4, B2; giữ B1, B3, B4, M1 cho 440 câu |
| 06/12 | mario123475, ngpnguyen | hgcd-r61-s0a, hgcd-r61-s0b | 2 mỗi kernel | | chạy lại arm thiếu của shard 0 (B1, M1-OOD, B2) chia hai nửa; 09:5x UTC |
| 06/12 | mario123475 | hgcd-r61-s0c | 2 | | bản có giới hạn thời gian engine, nửa 0 của shard 0 (arm B1, M1-OOD, B2); 13:0x UTC |
| 06/12 | ngpnguyen | hgcd-r61-s0d, hgcd-r62-s2 | 2 và 5 đến 7 | | s0d nửa 3 của shard 0; r62-s2 chạy; đã xóa và đẩy lại các kernel chờ cũ |
| 06/12 | m81extend | hgcd-r62-s0, hgcd-r62-s1 | 5 đến 7 mỗi kernel | | đẩy lại với giới hạn engine, QUEUED |
| 06/12 | nguyenpn | hgcd-r63-both | 5 đến 7 | | đẩy lại với giới hạn engine, QUEUED |
| 07/12 | nguyenpn | hgcd-r62-s2b, hgcd-r62-s2c | 2 và 4 | | chạy lại arm thiếu của R62 shard 2 (gợi ý loại truy vấn, đồ thị chưa thấy; thinking theo đợt, có watchdog); ngpnguyen hết hạn mức tuần nên không đẩy được |

Hạn mức tuần (30 giờ mỗi tài khoản, ước lượng từ 05/12 00:00 UTC, giờ kernel đã chạy hoặc đang chạy): ngpnguyen đã hết (push báo Maximum weekly GPU quota reached lúc 02:0x UTC 07/12; kernel hgcd-r61-s0d còn đang chạy); mario123475 khoảng 30 hoặc hơn (pilot 1.75, r61-s0 12 bị hủy, r61-s1 khoảng 5, r61-s0a 12 bị hủy, r61-s0c đang chạy), nên coi như gần hết; m81extend khoảng 20 và còn hai kernel R62 đang chạy (có thể đẩy tới 26 đến 30); nguyenpn khoảng 9 (còn khoảng 21). Bài học: hai kernel bị hủy ở 12 giờ tốn 24 giờ hạn mức mà không cho kết quả; từ nay mọi kernel có watchdog và lưu theo đợt.
| 07/12 | mario123475, ngpnguyen, m81extend | hgcd-r61-s0c, s0d, hgcd-r62-s0, s1 | | 12.0 mỗi kernel (bị hủy) | bản chạy trên backend transformers vì vLLM không khởi tạo được; giữ output một phần (R61 shard 0: ood xong; R62: B1, M1, B4, B3 xong cho 1620 câu) |
| 07/12 | nguyenpn | hgcd-r62v-s2 (đang chạy), hgcd-r61-s0b2 | 4 và 3 | | thinking R61 shard 0 trên vLLM (ưu tiên, chặn verdict chính); đã xóa r62v-s0 đang chờ; m81extend và ngpnguyen hết hạn mức, mario123475 coi như hết; nguyenpn còn khoảng 13 giờ |
| 08/12 | nguyenpn | hgcd-r62v-b2-s0 xong; đẩy hgcd-r62v-b2-s1 | 3.5 | s0: khoảng 3.5 | thinking shard 0 và 1 của tập đánh giá chéo R62; quota nguyenpn còn ước khoảng 5 đến 9 giờ sau s0 và s1, kiểm tra khi push lỗi |
| 08/12 | nguyenpn | hgcd-r64-14b | 4 | | H-P1e Qwen3-14B NF4, shard 0 báo cáo; chạy song song với r62v-b2-s1; quota tuần nguyenpn không rõ, có thể bị hủy |
| 08/12 | nguyenpn | hgcd-r62v-b2-s1 xong | 3.5 | khoảng 3.5 | R62 xong; quota nguyenpn còn không rõ, hgcd-r64-14b còn đang chạy |
| 09/12 | nguyenpn | hgcd-r64-14b xong (bản 3) | 4 | khoảng 3.5, cộng 0.4 hai lần lỗi | H-P1e đạt |
| 09/12 | nguyenpn | hgcd-r65-d | 1.5 | 0.8 | R65 số lời giải mẫu 0, 1, 2 trên dev shard 2 |


## Đầu ra đã lưu (dùng lại trước khi xin quota)
| Thư mục | Nội dung | Dùng lại cho |
|---|---|---|
| results/cladder4/dev_q3-8b_all | merged_items.csv, đủ arm B1, B2, B3, B4, M1 trên 1620 câu kiểm chứng chéo | mọi phân tích CPU về chọn bản dịch hoặc quay về thinking |
| results/cladder4/final_q3-8b | 1319 câu tập báo cáo | tương tự |
| results/cladder4/final_q3-14b | 440 câu, Qwen3-14B AWQ | tương tự |
| results/cladder4/dev_q3-8b_s2_demos | arm 0, 1, 2 lời giải mẫu, 540 câu | đường cong theo số chú thích |
Quy ước: mọi thí nghiệm sinh ứng viên lưu K ứng viên kèm prompt và tên mô hình, nén `.gz`, ghi một dòng vào bảng này.
| 13/12 | nguyenpn | hgcd-r66-pilot | 1.0 | 0.5 (xong 18:18 UTC) | Round 66 pilot (Qwen3-8B, 32 dev, arms pot/pot_demo/spec); chỉ còn token nguyenpn và ngpnguyen; quota tuần mới (reset 12/12) chưa kiểm chứng |
| results/causci/dev_q3-8b | items.csv.gz (đặc tả JSON do Qwen3-8B sinh, 32 mục dev), stats.json, run.log | phân tích CPU bộ kiểm đặc tả, chọn phương pháp; chưa có mã PoT thô |
| results/causci/report_q3-8b | items.csv.gz (đặc tả và mã PoT thô, 111 mục báo cáo, Qwen3-8B), stats.json, run.log | phân tích CPU bộ kiểm thiết kế và các biến thể (ví dụ quy tắc R1 và R2) trên đặc tả đã lưu |
| results/causci/report_q3-14b | items.csv.gz (đặc tả và mã PoT thô, 111 mục báo cáo, Qwen3-14B AWQ), stats.json, run.log | như dòng trên, để kiểm lại H-V3 |
| results/cladder4/confirm_q3-8b | items.csv (3302 câu half-A chưa dùng, arm B1, B4, M1 với bản dịch đầu tiên và question_property) và items_s0 đến s3.csv | phân tích CPU engine4, engine5, theo loại câu hỏi, theo tầng nonsense; mọi biến thể quy ước mới |
| 13/12 | m81extend | hgcd-causal-a (R68_report) | 0.6 | | Qwen3-8B, 111 mục báo cáo CauSciBench tổng hợp, arm pot và spec, bộ kiểm thiết kế spec_v tính trên CPU; slug cố định theo SLOT=a; tải output trước khi đẩy version mới |
| 13/12 | mario123475 | hgcd-causal-a (R69_confirm) | 3.0 | 1.1 | LỖI: WATCHDOG 3600 s ở arm đầu vì một lần generate 3302 câu, không arm nào xong; chạy lại theo 4 shard (R69_s0 đến s3). | Qwen3-8B, 3302 mục half-A chưa dùng (nonsense, easy, hard, commonsense), arm plain_nothink, demo_text, ret1; engine4 và engine5 trên cùng bản dịch (CPU) |
| 12/12 | mario123475 | hgcd-causal-a (R69_s0) | 1.0 | 1.9 (bản trùng, bỏ) | R69 lần hai, shard 0 của 4 (826 mục), 3 arm; thiết kế và giả thuyết không đổi |
| 12/12 | mario123475 | hgcd-causal-b (R69_s1) | 1.0 | 1.9 (bản trùng, bỏ) | R69 shard 1 của 4 |
| 12/12 | m81extend | hgcd-causal-b (R69_s2) | 1.0 | 1.9 | R69 shard 2 của 4 |
| 12/12 | nguyenpn | hgcd-causal-a (R69_s3) | 1.0 | 1.9 | R69 shard 3 của 4; dùng nguyenpn vì mario123475 và m81extend kín phiên |
| 12/12 | ngpnguyen | hgcd-causal-a (R68_report, bản sao) | 0.6 | 0.25 | bản sao của R68 vì kernel trên m81extend QUEUED hơn 2 giờ; dùng bản xong trước |
| 12/12 | ngpnguyen | hgcd-causal-b (R69_s0, bản sao) | 1.0 | 1.9 | bản sao của shard 0 vì mario123475 QUEUED khoảng 1 giờ |
| 12/12 | ngpnguyen | hgcd-causal-a (R68_14b) | 0.7 | 0.45 | H-V3: Qwen3-14B AWQ, 111 mục báo cáo CauSciBench tổng hợp, arm pot và spec |
| 12/12 | nguyenpn | hgcd-causal-b (R69_s1, bản sao) | 1.0 | 1.9 | bản sao của shard 1 vì mario123475 QUEUED hơn 2 giờ |
| 13/12 | ngpnguyen | hgcd-causal-a (R70_pilot) | 0.7 | 1.2 | Round 70 pilot G-A2: 150 mục pilot, Qwen3-8B, tự sinh 4 lời giải mẫu mỗi mục và 5 arm dịch, kèm B1 và M1 |
| 13/12 | (hủy) | R70_dev0 đến dev2 | 7.0 | 0 | không chạy vì G-A2 không đạt | dev 1620 mục chia 3 shard, mỗi shard khoảng 2 đến 2,5 giờ; chỉ đẩy nếu G-A2 đạt (cần ghi lại ước lượng này, đã nâng từ 3 giờ) |
| results/selfgen/pilot_q3-8b | items.csv.gz, gen.jsonl.gz (600 lời giải mẫu tự sinh nguyên văn), stats.json, run.log | phân tích CPU bộ lọc khác, loại câu hỏi theo từng kiểu, không cần sinh lại |
| 13/12 | ngpnguyen | hgcd-causal-a (R71_probe) | 1.2 | | Round 71: một lượt forward Qwen3-8B trên 4621 mục nửa A và 1620 mục dev, lấy hidden state 7 lớp và logit yes/no; probe và đối chứng chạy trên CPU; đầu ra thô khoảng 0,5 GB không commit |
| 13/12 | ngpnguyen | hgcd-causal-a (R72_8b) | 0.4 | 0.5 | Round 72: PoT tự nhất quán m=3 trên 111 mục báo cáo, Qwen3-8B |
| 13/12 | ngpnguyen | hgcd-causal-b (R72_14b) | 0.5 | 0.7 | Round 72: như trên, Qwen3-14B AWQ |
| results/causci/sc_q3-8b, sc_q3-14b | items.csv.gz (3 chương trình PoT nguyên văn không lưu, chỉ giá trị trung vị và token) | so sánh baseline tự nhất quán với spec_v |
| 13/12 | mario123475 | hgcd-causal-a (R73_llama0) | 2.0 | 0 (QUEUED, bản trùng; chạy ở m81extend b) | Round 73: Llama-3.1-8B, dev 1620 mục, shard 0 của 2, arm Suy luận ngắn, Lời giải mẫu văn bản, Engine |
| 13/12 | mario123475 | hgcd-causal-b (R73_llama1) | 2.0 | 0 (QUEUED, bản trùng; chạy ở m81extend b, 1,4 giờ) | shard 1 của 2 |
| 13/12 | m81extend | hgcd-causal-a (R73_granite0) | 2.0 | 0 (QUEUED, bản trùng; chạy ở slot b) | Round 73: Granite-3.1-8B, shard 0 của 2 |
| 13/12 | m81extend | hgcd-causal-b (R73_granite1, granite0 bản slot b) | 2.0 mỗi kernel | 1,3 mỗi kernel | shard 1 của 2 |
| results/cladder4/granite_dev | items_s0.csv, items_s1.csv (Granite-3.1-8B, dev 1620 mục, B1, B4, M1 và info) | phân tích CPU bất kỳ cho họ mô hình thứ hai |
| results/cladder4/llama_dev | items_s0.csv, items_s1.csv (Llama-3.1-8B, dev 1620 mục) | phân tích CPU bất kỳ cho họ Llama |
| 14/12 | mario123475 | hgcd-causal-a (R74_llama) | 2.5 | 2,0 | Round 74: Llama-3.1-8B, 1100 mục ngẫu nhiên của tập confirm, arm Suy luận ngắn, Lời giải mẫu văn bản, Engine; engine4 và engine5 trên cùng bản dịch (CPU) |
| 14/12 | m81extend | hgcd-causal-a (R74_granite) | 2.5 | 1,5 | Granite-3.1-8B, cùng 1100 mục |
| results/cladder4/confirm_granite | items.csv (1100 mục confirm, Granite-3.1-8B, kèm question_property) | phân tích CPU engine4, engine5 |
| results/cladder4/confirm_llama | items.csv (1100 mục confirm, Llama-3.1-8B, kèm question_property) | phân tích CPU engine4, engine5 |
| 14/12 | mario123475 | hgcd-causal-c (R75_phi4) | 2.5 | | Round 75: Phi-4 14B AWQ, 1100 mục confirm |
| 14/12 | m81extend | hgcd-causal-c (R75_nemo) | 2.5 | | Mistral-Nemo 12B AWQ, cùng 1100 mục |
| 14/12 | mario123475 | hgcd-causal-c (R75_phi4) | 2,5 | 2,2 (chạm watchdog ở arm Engine, chỉ có B1 và B4) | Phi-4 14B AWQ, arm Engine thiếu |
| 14/12 | m81extend | hgcd-causal-c (R75_nemo) | 2,5 | 1,5 | Mistral-Nemo 12B AWQ, xong, H-P1 đạt |
| 14/12 | mario123475 | hgcd-causal-d (R75_phi4s0) | 1,5 | | Phi-4 chạy lại arm plain_nothink và ret1, shard 0 của 2 |
| 14/12 | m81extend | hgcd-causal-d (R75_phi4s1) | 1,5 | | shard 1 của 2 |
| results/cladder4/confirm_nemo, confirm_phi4 | items.csv (1100 mục; Phi-4 chỉ có B1, B4) | phân tích CPU engine4 và engine5 của Nemo; B1 và B4 của Phi-4 |
| 14/12 | mario123475 | hgcd-causal-f (R76_a) | 1,5 | | Round 76: LLM viết câu trả lời cuối từ báo cáo engine, Qwen3-8B và Llama-3.1-8B, 1100 mục, 3 arm đọc |
| 14/12 | m81extend | hgcd-causal-f (R76_b) | 1,5 | | Granite-3.1-8B và Mistral-Nemo 12B AWQ, cùng 1100 mục |
| 15/12 | mario123475 | hgcd-causal-h (R76_a) | 1,5 | 1,0 | Round 76: Qwen3-8B và Llama, 3 arm đọc, 1100 mục; xong |
| 15/12 | m81extend | hgcd-causal-h (R76_b) | 1,5 | 1,0 | Granite và Nemo; xong |
| 15/12 | mario123475 | hgcd-causal-i (R77_a) | 1,0 | | Round 77: báo cáo engine có lý do, arm read_v2, Qwen3-8B và Llama |
| 15/12 | m81extend | hgcd-causal-i (R77_b) | 1,0 | | Granite và Nemo |
| results/reader | items_{q3-8b,llama,granite,nemo}.csv.gz, analysis_*.txt | câu trả lời LLM viết (ba arm) cho phân tích CPU khác |
| 15/12 | mario123475 | hgcd-causal-j (R75_phi4s0) | 1,5 | 1,2 | Phi-4 chạy lại arm Engine, shard 0; xong |
| 15/12 | m81extend | hgcd-causal-j (R75_phi4s1) | 1,5 | 1,2 | shard 1; xong |
| 15/12 | mario123475 | hgcd-causal-k (R78_a) | 1,0 | | Round 78: bằng chứng một phần cho câu engine từ chối, Qwen3-8B, Llama, Phi-4 |
| 15/12 | m81extend | hgcd-causal-k (R78_b) | 0,7 | | Granite và Nemo |
| 15/12 | mario123475 | hgcd-causal-l (R78_a rerun) | 0,5 | 0,5 | bằng chứng một phần, 1500 token; xong, H-F1 không đạt |
| 15/12 | m81extend | hgcd-causal-l (R78_b rerun) | 0,5 | 0,4 | xong |
| 15/12 | mario123475 | hgcd-causal-m (R79_a) | 1,0 | | Round 79: tự nhất quán m=3 cho Qwen3-8B, Llama, Phi-4, 1100 mục |
| 15/12 | m81extend | hgcd-causal-m (R79_b) | 0,8 | | Granite và Nemo |
| 15/12 | mario123475 | hgcd-causal-m (R79_a) | 1,0 | 1,1 + 0,1 + 0,1 | Qwen3-8B chạm watchdog; Llama và Phi-4 vLLM không khởi tạo; không có đầu ra |
| 15/12 | m81extend | hgcd-causal-m (R79_b) | 0,8 | 1,3 | Granite và Nemo xong, H-C1 đạt |
| 15/12 | mario123475 | hgcd-causal-n (R79_c) | 1,5 | | R79 chạy lại theo khúc 200 câu: Qwen3-8B và Llama |
| 15/12 | m81extend | hgcd-causal-n (R79_d) | 0,8 | | Phi-4 |
| 15/12 | mario123475 | hgcd-causal-n (R79_c) | 1,5 | 3,2 | tự nhất quán Qwen3-8B và Llama theo khúc; xong |
| 15/12 | m81extend | hgcd-causal-n (R79_d) | 0,8 | 1,3 | Phi-4; xong |
| 15/12 | mario123475 | hgcd-causal-o (R80_a) | 1,0 | | Round 80: program-of-thought trên CLadder, Qwen3-8B, Llama, Phi-4 |
| 15/12 | m81extend | hgcd-causal-o (R80_b) | 0,8 | | Granite và Nemo |
| 16/12 | mario123475 | hgcd-causal-p (R81_a) | 1,0 | | Round 81: RAG kèm tự nhất quán m=3, Qwen3-8B, Llama, Phi-4 |
| 16/12 | m81extend | hgcd-causal-p (R81_b) | 0,8 | | Granite và Nemo |
| 16/12 | mario123475 | hgcd-causal-q (R82_p1) | 2,5 | | Round 82 pilot: Qwen3-8B QLoRA, arm trace trên GPU0 và arm ans trên GPU1, 2000 mục tổng hợp |
| 16/12 | m81extend | hgcd-causal-q (R82_p2) | 2,5 | | trace_aux trên GPU0 và trace hạt giống 1 trên GPU1 |
| 16/12 | m81extend | hgcd-causal-p (R81_b) | 0,8 | 2,0 | RAG tự nhất quán Granite và Nemo; xong |
| 16/12 | mario123475 | hgcd-causal-q (R82_p1) | 2,5 | 2,0 | pilot Round 82: trace và ans; xong |
| 16/12 | m81extend | hgcd-causal-q (R82_p2) | 2,5 | 2,0 | trace_aux và trace hạt giống 1; xong |
| 16/12 | m81extend | hgcd-causal-r (R83_a) | 2,2 | | Round 83: trace hạt giống 0 và 1 trên bộ sinh v2, 1100 câu CLadder |
| 16/12 | m81extend | hgcd-causal-s (R83_b) | 2,2 | | trace hạt giống 2 và ans hạt giống 0 |
| 16/12 | mario123475 | hgcd-causal-r (R83_c) | 2,2 | | ans hạt giống 1 và trace_aux |
| 16/12 | m81extend | hgcd-causal-r (R83_a) | 2,2 | 2,4 | Round 83: trace hạt giống 1 xong, hạt giống 0 lỗi TUF |
| 16/12 | m81extend | hgcd-causal-s (R83_b) | 2,2 | 2,0 | trace hạt giống 2 và ans hạt giống 0 xong |
| 16/12 | m81extend | hgcd-causal-t (R83_d) | 2,4 | 2,4 | trace hạt giống 0 và trace_aux (thêm tham số), bù hạt giống lỗi TUF |
| 17/12 | nguyenpn | hgcd-causal-u (R84_a) | 2,4 | 2,2 | Round 84: Llama trace hạt giống 0 và ans hạt giống 0; m81extend bị từ chối vì hết quota tuần 30 giờ |
| 17/12 | ngpnguyen | hgcd-causal-v (R84_b) | 2,4 | 2,2 | Llama trace hạt giống 1 và 2 |
| 17/12 | nguyenpn | hgcd-causal-w (R85_a) | 3,0 | | Round 85 pilot B: IIT và SFT cùng dữ liệu trên Qwen3-8B, cộng mốc base |
| 17/12 | ngpnguyen | hgcd-causal-x (R85_b) | 3,0 | | Round 85 pilot A và C: trace-v3, bộ đọc cấu trúc ft và prompted |
| 18/12 | nguyenpn | hgcd-causal-y (R86_a) | 3,0 | 3,0 | Round 86: sft_pairs (2 hạt giống), sft đối chứng, iit khởi động ấm |
| 18/12 | ngpnguyen | hgcd-causal-z (R87_a) | 2,6 | | Round 87: Llama sft_pairs và sft đối chứng, Qwen sft_pairs K=3 |
| 18/12 | ngpnguyen | hgcd-causal-z (R87_a) | 2,6 | 3,2 | Round 87 xong |
| 18/12 | nguyenpn | hgcd-causal-a2 (R88_a) | 2,3 | | Round 88: CoT thường trên cặp E4a (Qwen, Llama), bộ đọc prompted, K=3 hạt giống 1 |
| 18/12 | nguyenpn | hgcd-causal-a2 (R88_a) | 2,3 | 2,3 | Round 88 xong |
| 18/12 | ngpnguyen | hgcd-causal-b2 (R89_a) | 1,4 | 1,1 | Round 89: CoT Qwen và Llama trên 200 cặp với ngân sách token dài |
| 18/12 | nguyenpn | hgcd-causal-c2 (R90_a) | 1,0 | 0,6 | Round 90: bộ đọc prompted trên cặp diễn đạt lại, Qwen và Llama |
| 18/12 | ngpnguyen | hgcd-causal-d2 (R91_a) | 2,0 | | Round 91: CaLM BAS-C, reader và CoT, Qwen3-8B và Llama |
| 18/12 | ngpnguyen | hgcd-causal-d2 (R91_a) | 2,0 | 2,2 | Round 91; Llama lỗi mã |
| 18/12 | ngpnguyen | hgcd-causal-e2 (R92_a) | 1,6 | 2,4 | Round 92: reader Qwen 1000 token, reader và CoT Llama |
| 18/12 | nguyenpn | hgcd-causal-f2 (R93_a) | 2,0 | | Round 93: CaLM FAS và IV, reader và CoT, Qwen và Llama |
| 18/12 | nguyenpn | hgcd-causal-f2 (R93_a) | 2,0 | 1,3 | Round 93; Qwen sập do cache dùng chung |
| 18/12 | ngpnguyen | hgcd-causal-g2 (R94_a) | 1,5 | 1,3 | Round 94: Qwen3-8B FAS và IV chạy lại |
| 18/12 | nguyenpn | hgcd-causal-h2 (R95_a) | 1,4 | 1,0 | Round 95: Llama reader ba ví dụ mẫu, FAS, IV và back-door |
| 19/12 | nguyenpn | hgcd-causal-i2 (R96_a) | 2,0 | | Round 96: CaLM CEI-B, reader và CoT, Qwen và Llama; m81extend và mario123475 vẫn hết quota |
| 19/12 | ngpnguyen | hgcd-causal-j2 (R97_a) | 2,5 | | Round 97: CaLM ATE-P và NDE-P, reader, CoT, PoT, Qwen và Llama |
| 19/12 | nguyenpn | hgcd-causal-k2 (R96_a rerun) | 2,0 | 2,2 | R96 chạy lại sau khi sửa lỗi khởi động (kernel i2 sập, không tốn kết quả) |
| 19/12 | ngpnguyen | hgcd-causal-l2 (R97_a rerun) | 2,5 | 3,0 | R97 chạy lại sau khi sửa lỗi khởi động (kernel j2 sập) |
| 19/12 | nguyenpn | hgcd-causal-m2 (R98_a) | 2,0 | 2,0 | Round 98: mở niêm phong cặp 1000 đến 1414; reader và SFT hạt giống 2 |
| 19/12 | nguyenpn | hgcd-causal-n2 (R99_a) | 2,5 | | Round 99: baseline thinking Qwen3-8B trên CEI-B, BAS-C, E4a |
| 19/12 | ngpnguyen | hgcd-causal-r2 (R100_a) | 1,0 | 1,2 | Round 100: ví dụ mẫu chéo họ, bộ đọc, Qwen và Llama |
| 19/12 | ngpnguyen | hgcd-causal-s2 (R101_a) | 2,0 | | Round 101: Qwen3-14B reader và CoT trên CEI-B và BAS-C |
| 19/12 | nguyenpn | hgcd-causal-n2 (R99_a) | 2,5 | 5,0 | Round 99 xong |
| 19/12 | ngpnguyen | hgcd-causal-s2 (R101_a) | 2,0 | 2,0 | Round 101 phần back-door xong, phần CEI-B hết bộ nhớ |
| 19/12 | ngpnguyen | hgcd-causal-t2 (R101_b) | 2,5 | 2,0 | Qwen3-14B CEI-B và thinking 8000 token trên tập con nhỏ |
| 19/12 | nguyenpn | hgcd-causal-u2 (R101_c) | 2,0 | 2,3 | Qwen3-8B thinking 8000 token trên 48 câu |
| 21/12 | m81extend | hgcd-causal-w2 (R102_a) | 5,0 | | Round 102: LLM viết lại tự do 120 cặp E4a, thẩm phán họ khác, bộ đọc Llama và Qwen3-8B (hai GPU, 2,5 giờ mỗi GPU) |
| 21/12 | mario123475 | hgcd-causal-x2 (R103_a) | 4,0 | | Round 103: Qwen3-32B CEI-B 60 câu, bộ đọc và CoT (hai GPU) |
| 21/12 | mario123475 | hgcd-causal-y2 (R103_b) | 4,0 | | Round 103: Qwen3-32B BAS-C 60 câu, bộ đọc và CoT (hai GPU) |
| 21/12 | m81extend | hgcd-causal-w2 (R102_a) | 5,0 | 2,1 | Round 102 xong (kernel chạy khoảng 1 giờ mỗi GPU) |
| 21/12 | m81extend | hgcd-causal-z2 (R104_a) | 2,0 | | Round 104: bộ đọc trên cú pháp đúng theo cấu tạo, ví dụ mẫu gốc và đa cú pháp (Qwen3-8B và Llama) |
| 21/12 | m81extend | hgcd-causal-z2 (R104_a) | 2,0 | 2,7 | Round 104 xong (hai GPU, khoảng 80 phút mỗi GPU) |
| 21/12 | m81extend | hgcd-causal-a3 (R105_a) | 3,0 | | Round 105: Qwen3-8B QLoRA aug và noaug (hai GPU) |
| 21/12 | m81extend | hgcd-causal-b3 (R105_b) | 3,0 | | Round 105: Llama QLoRA aug và noaug (hai GPU) |
| 21/12 | mario123475 | hgcd-causal-x2 (R103_a) | 4,0 | 3,5 | Round 103 xong (hai GPU) |
| 21/12 | mario123475 | hgcd-causal-y2 (R103_b) | 4,0 | 3,0 | Round 103 xong (hai GPU) |
| 21/12 | m81extend | hgcd-causal-a3 (R105_a) | 3,0 | 1,1 | Round 105 xong (hai GPU, khoảng 66 phút mỗi GPU) |
| 21/12 | m81extend | hgcd-causal-b3 (R105_b) | 3,0 | 1,0 | Round 105 xong (hai GPU) |
| 21/12 | m81extend | hgcd-causal-c3 (R106_a) | 1,7 | | Round 106: bộ đọc huấn luyện hỗn hợp có cú pháp hướng kết quả trước, hai epoch (hai GPU) |
| 21/12 | m81extend | hgcd-causal-c3 (R106_a) | 1,7 | 1,6 | Round 106 xong (hai GPU, khoảng 90 phút mỗi GPU) |
| 22/12 | m81extend | hgcd-causal-d3 (R108_q3) | 1,5 | | Round 108: Qwen3-8B, 171 câu CRB, 8 mẫu, tham lam và thinking (vLLM, hai GPU) |
| 22/12 | mario123475 | hgcd-causal-d3 (R108_llama) | 1,0 | | Round 108: Llama-3.1-8B, 171 câu CRB, 8 mẫu và tham lam (vLLM, hai GPU) |
| 22/12 | m81extend, mario123475 | hgcd-causal-d3 (R108) | | 0,1 | Đã xóa sau vài phút theo yêu cầu chuyển tài khoản, không tải đầu ra |
| 22/12 | nguyenpn | crb-spec-qwen3-8b (R108_q3) | 1,5 | | Round 108, thay cho kernel trên m81extend |
| 22/12 | ngpnguyen | crb-spec-llama31-8b (R108_llama) | 1,0 | | Round 108, thay cho kernel trên mario123475 |
| 22/12 | nguyenpn | crb-spec-qwen3-8b (R108_q3) | 1,5 | 2,2 | Round 108 xong, ứng viên lưu ở `results/crb_candidates/r108_qwen3_8b.json.gz` |
| 22/12 | ngpnguyen | crb-spec-llama31-8b (R108_llama) | 1,0 | 1,3 | Round 108 xong, ứng viên lưu ở `results/crb_candidates/r108_llama31_8b.json.gz` |
| 24/12 | nguyenpn | llm-causal-r110a (R110_a) | 2,0 | 1,5 | Round 110: Qwen3-8B học suy luận từng dòng, local và line cùng dữ liệu cặp (hai GPU) |
| 24/12 | nguyenpn | llm-causal-r111a (R111_a) | 2,1 | 2,2 | Round 111: dạy đọc đồ thị 7 đến 10 biến, không dạy suy luận ở cỡ đó; local và line (hai GPU) |
| 24/12 | nguyenpn | llm-causal-r111b (R111_b) | 0,8 | 1,1 | Round 111: hai adapter Round 110 trả lời cùng 150 cặp lớn mới (hai GPU) |
| 24/12 | nguyenpn | llm-causal-r112a (R112_a) | 2,3 | 2,2 | Round 112: đọc đồ thị từng câu, baseline chỉ đáp án trên cùng câu hỏi, adapter local của Round 111 trên 150 cặp mới (hai GPU) |
| 24/12 | nguyenpn | llm-causal-r112b (R112_b) | 2,3 | 2,1 | Chạy bù Round 112: adapter local Round 111 trên cùng câu hỏi, baseline chỉ đáp án được huấn luyện mạnh hơn, hai seed (hai GPU) |
| 24/12 | ngpnguyen | llm-causal-r113a (R113_a) | 2,4 | 2,5 | Round 113: định dạng đọc từng câu trên Llama-3.1-8B và Qwen3-8B seed 1 (hai GPU) |
| 24/12 | nguyenpn | llm-causal-r114a (R114_a) | 2,5 | 2,0 | Round 114: baseline chỉ đáp án của Qwen3-8B, 6000 câu, 750 bước, hai seed (hai GPU) |
| 24/12 | ngpnguyen | llm-causal-r114b (R114_b) | 2,5 | 2,7 | Round 114: baseline chỉ đáp án của Llama-3.1-8B; Qwen3-8B chưa huấn luyện, thinking 6000 token, 50 cặp lớn |
| 24/12 | nguyenpn | llm-causal-r115a (R115_a) | 3,5 | 3,1 | Round 115: cặp cùng số khác một mũi tên, local (viết tìm kiếm) và direct (nêu thẳng công thức), Qwen3-8B (hai GPU) |
| 24/12 | ngpnguyen | llm-causal-r115b (R115_b) | 2,8 | 3,0 | Round 115: baseline chỉ đáp án 6000 câu; Qwen3-8B chưa huấn luyện, thinking 6000 token, 50 cặp |
| 25/12 | nguyenpn | llm-causal-r115c (R115_c) | 5,0 | 6,1 | Round 115 chạy bù: train lại local đủ 263 bước (lần đầu bị cắt giờ và tràn bộ nhớ), đánh giá lại adapter direct với quy tắc nối tiếp (hai GPU) |
| 25/12 | mario123475 | llm-causal-r115d (R115_d) | 5,5 | 5,1 | Round 115 lặp lại: Llama-3.1-8B, local và direct (hai GPU); quota tuần hết hạn 00:00 UTC 26/12 |
| 25/12 | m81extend | llm-causal-r115e (R115_e) | 5,5 | 6,0 | Round 115 lặp lại: Qwen3-8B seed 1, local và direct (hai GPU) |
| 25/12 | mario123475 | llm-causal-r115f (R115_f) | 3,0 | 2,5 | Round 115 lặp lại: chỉ đáp án, Llama-3.1-8B và Qwen3-8B seed 1 (hai GPU) |
| 25/12 | m81extend | llm-causal-r116a (R116_q3) | 3,6 | 3,1 | Round 116 niêm phong, chỉ đánh giá: Qwen3-8B seed 0 local và direct, thêm 660 câu CLADDER cho local |
| 25/12 | mario123475 | llm-causal-r116b (R116_llama) | 3,0 | 2,75 | Round 116 niêm phong, chỉ đánh giá: Llama-3.1-8B local và direct, thêm 660 câu CLADDER cho local |
| 26/12 | m81extend | llm-causal-r117a (R117_q3) | 9,6 | 9,2 | Round 117: Qwen3-8B direct với gấp ba số câu, local cân bằng collider_bias, đánh giá trên tập niêm phong mới (local, direct, direct3) |
| 26/12 | mario123475 | llm-causal-r117b (R117_llama) | 8,8 | 8,0 | Round 117: như trên với Llama-3.1-8B |
| 28/12 | mario123475 | llm-causal-r118a (R118_a) | 3,0 | 9,5 | Round 118, chỉ suy luận: Qwen3-8B và Llama-3.1-8B chưa huấn luyện trên câu hỏi của Round 117, năm cách hỏi, thêm thinking cho Qwen3-8B (vLLM, hai GPU) |
| 28/12 | mario123475 | llm-causal-r119a (R119_a) | 2,0 | 0,3 | Round 119, chỉ suy luận: huấn luyện chỉ đáp án trên cặp Round 117, `direct3` của Llama trên 660 câu CLADDER |
| 28/12 | m81extend | llm-causal-r119b (R119_b) | 1,2 | 0,6 | Round 119: `direct3` của Qwen3-8B trên 660 câu CLADDER. Lỡ đẩy hai lần do lệnh đầu bị chuyển sang chạy nền, có thể tốn gấp đôi |
| 28/12 | nguyenpn | llm-causal-r119c (R119_c) | 1,0 | 6,9 | Round 119: Llama trên CauSciBench 111 câu, cùng ba cách làm với Qwen3-8B (vLLM, hai GPU) |
| 28/12 | nguyenpn | llm-causal-r120a (R120_a) | 1,5 | 4,3 | Round 120, chỉ suy luận: thay công thức và tự viết chương trình, Qwen3-8B và Llama-3.1-8B (vLLM, hai GPU) |
| 28/12 | ngpnguyen | llm-causal-r120b (R120_b) | 2,5 | 4,1 | Round 120: Qwen3-14B-AWQ, sáu cách hỏi (vLLM, hai GPU) |
| 28/12 | ngpnguyen | llm-causal-r120c (R120_c) | 4,0 | 2,5 | Round 120: Qwen3-32B-AWQ, tập chính, bốn cách hỏi (vLLM, hai GPU) |
| 28/12 | ngpnguyen | llm-causal-r120d (R120_d) | 0,5 | 0,6 | Round 120: ghi sẵn kết quả, Qwen3-8B và Llama-3.1-8B (vLLM, hai GPU) |
| 28/12 | m81extend | llm-causal-r121a (R121_q3) | 0,8 | 1,2 | Round 121, chỉ suy luận: thay công thức trong lời giải của Qwen3-8B đã huấn luyện, `local` và `direct3` (hai GPU) |
| 28/12 | mario123475 | llm-causal-r121b (R121_llama) | 0,8 | 1,2 | Round 121: như trên với Llama-3.1-8B |
| 28/12 | mario123475 | llm-causal-r119d (R119_d) | 1,2 | 0,5 | Chạy lại `direct3` của Llama trên 660 câu CLADDER, bản đầu hỏng vì lỗi mạng khi nạp mô hình. Xong 28/12 |
| 28/12 | m81extend | llm-causal-r123q (R123_q3) | 9,5 | 8,6 | Round 123: Qwen3-8B, `local` seed 1 (chấm) và seed 2 (huấn luyện, chấm), `direct3` seed 1 (huấn luyện, chấm), hai GPU |
| 28/12 | nguyenpn | llm-causal-r123l (R123_llama) | 9,9 | 9,4 | Round 123: Llama-3.1-8B, `local` seed 1 và 2, `direct3` seed 1, hai GPU. Đẩy 28/12 10:20 UTC |
| 28/12 | mario123475 | llm-causal-r122p (R122_pilot) | 2,0 | 2,1 | Round 122 pilot: Llama-3.1-8B học tiếp câu cần hai biến, `local` và `direct3`, 30 cặp phát triển (hai GPU). Đẩy 28/12 09:46 UTC |
| 28/12 | ngpnguyen | llm-causal-r118b (R118_b) | 2,5 | 2,8 | Ba cách hỏi `cot`, `read`, `icl_direct` của Qwen3-8B tách khỏi R118_a, để có sớm và phòng khi R118_a chạm 12 giờ |
| 28/12 | m81extend | llm-causal-r118c (R118_c) | 2,5 | 1,8 | Như R118_b, cho Llama-3.1-8B |
| 28/12 | ngpnguyen | llm-causal-r118d (R118_d) | 2,0 | 1,4 | Llama-3.1-8B: `cot`, `hint`, `pot` trên ba bộ câu hỏi, sau khi sửa bộ đọc đáp án |
| 28/12 | ngpnguyen | llm-causal-r122q (R122_pilot2) | 2,2 | 2,0 | Round 122 pilot 2: như pilot 1, tập huấn luyện được chọn để phủ đủ 11 loại bước tìm kiếm, 40 cặp phát triển mới (hai GPU) |
| 28/12 | ngpnguyen | llm-causal-r124 (R124_paths) | 4,8 | 7,8 | Round 124: huấn luyện dạng liệt kê đường (`paths`) cho Qwen3-8B và Llama-3.1-8B, chấm 200 cặp Round 117 đã mở và 60 cặp nhỏ (hai GPU). Tài khoản này đã dùng nhiều nhất 22,5 giờ trong tuần, ước lượng thực tế 15 giờ |
| 29/12 | nguyenpn | llm-causal-r126a-q3 (R126A_q3) | 3,0 | 3,0 | Round 126 giai đoạn A: Qwen3-8B, `local` seed 0 và 1 huấn luyện lại sau khi sửa lỗi cắt ký tự, 30 cặp phát triển (hai GPU). Tài khoản này đã dùng 20,6 giờ trong tuần |
| 29/12 | mario123475 | llm-causal-r125p (R125P) | 1,7 | 2,0 | Round 125 bước 0, chỉ suy luận: hai mô hình 8B chưa huấn luyện tự giải 200 câu huấn luyện, 8 lời giải mỗi câu (vLLM, hai GPU). Tài khoản này đã dùng 21,6 giờ trong tuần |
| 29/12 | ngpnguyen | llm-causal-r126a-llama (R126A_llama) | 3,5 | 2,8 | Round 126 giai đoạn A: Llama-3.1-8B, `local` seed 0 và 1, 30 cặp phát triển (hai GPU). Số giờ đã dùng theo `kaggle quota` là 20,43, cộng 3,5 vẫn trong 24. Từ nay kiểm quota thật bằng `kaggle quota` trước mỗi lần đẩy |
| 29/12 | m81extend | math500-r126-q3 | 2,0 | 1,5 | MATH-500 trước và sau fine-tune, Qwen3-8B, adapter `local` seed 0 của Round 126, chỉ suy luận, hai điều kiện trên hai GPU. Tài khoản này đã dùng 21,86 giờ theo `kaggle quota` |
| 02/01 | m81extend | llm-causal-r126c-q3 (R126C_q3) | 8,5 | 7,7 | Round 126 giai đoạn C: Qwen3-8B, `direct3` seed 0 và 1 huấn luyện lại và chấm trên cặp niêm phong mới (hai GPU). Quota tuần mới, trước khi đẩy đã dùng 0 giờ |
| 02/01 | mario123475 | llm-causal-r126c-llama (R126C_llama) | 8,5 | 7,0 | Round 126 giai đoạn C: như trên với Llama-3.1-8B. Quota tuần mới, trước khi đẩy đã dùng 0 giờ |
| 02/01 | nguyenpn | llm-causal-r126b-q3 (R126B_q3) | 9,5 | 9,9 | Round 126 giai đoạn B: Qwen3-8B, chấm `local` seed 0 và 1 của giai đoạn A, huấn luyện và chấm seed 2 (hai GPU). Quota tuần mới, trước khi đẩy đã dùng 0 giờ |
| 02/01 | ngpnguyen | llm-causal-r126b-llama (R126B_llama) | 9,5 | 9,0 | Round 126 giai đoạn B: như trên với Llama-3.1-8B. Quota tuần mới, trước khi đẩy đã dùng 0 giờ |
| 02/01 | m81extend | math500-r126-q3-2 | 2,0 | 1,5 | MATH-500, phần còn lại của Qwen3-8B: 180 câu trước và 244 câu sau fine-tune, adapter `local` seed 0 của Round 126 (hai GPU). Cộng R126C là 10,5 giờ trong tuần |
| 02/01 | ngpnguyen | math500-r126-llama | 3,6 | 3,2 | MATH-500, Llama-3.1-8B, 500 câu trước và sau fine-tune, adapter `local` seed 0 của Round 126 (hai GPU). Cộng R126B là 13,1 giờ trong tuần |
| 02/01 | nguyenpn | llm-causal-r128a-q3 (R128A_q3) | 4,2 | 4,0 | Round 128, chỉ suy luận: `local` seed 0 và 1 đã sửa của Qwen3-8B trên cặp khó và câu đồng thuận của Round 117, 660 câu CLADDER, seed 0 thêm phép thay công thức (hai GPU). Cộng R126B là 13,7 giờ trong tuần, còn R128B 2,0 |
| 02/01 | ngpnguyen | llm-causal-r128a-llama (R128A_llama) | 4,2 | 3,7 | Round 128, chỉ suy luận: như R128A_q3 với Llama-3.1-8B (hai GPU). `kaggle quota` trước khi đẩy: đã dùng 6,81 giờ, R126B còn khoảng 6 giờ, cộng 4,2 và R128B 2,0 là khoảng 19 giờ |
| 02/01 | m81extend | llm-causal-r129g-q3 (R129G_q3) | 1,9 | 2,1 | Round 129, bước sinh dữ liệu: Qwen3-8B tự viết 2100 hội thoại thường, không có toán (vLLM, hai GPU). Cộng R126C 8,5, MATH-500 1,5 và R128C 2,6 là 14,5 giờ trong tuần |
| 02/01 | mario123475 | llm-causal-r129g-llama (R129G_llama) | 1,3 | 1,4 | Round 129, bước sinh dữ liệu: như trên với Llama-3.1-8B. Cộng R126C 8,5 và R128C 2,9 là 12,7 giờ trong tuần |
| 02/01 | mario123475 | llm-causal-r129g2-llama (R129G2_llama) | 1,3 | 1,3 | Round 129, lần sinh hội thoại thứ hai và cuối của Llama: lần đầu chỉ giữ được 610 trên 1600 vì mô hình viết chủ yếu là toán. Cộng R126C 8,5, R129G 1,4 và R128C 2,9 là 14,1 giờ trong tuần |
| 02/01 | mario123475 | llm-causal-r128c-llama (R128C_llama) | 2,9 | 1,7 | Round 128, chỉ suy luận: Llama-3.1-8B, `direct3` đã sửa trên cặp khó, câu đồng thuận, CLADDER và khi công thức viết sẵn; thêm hai đối chứng chỉ đáp án trên bộ xác nhận. Đã tính trong tổng 14,1 giờ ở dòng trên |
| 02/01 | mario123475 | llm-causal-r129g3-llama (R129G3_llama) | 0,7 | 0,7 | Round 129: giữ câu hỏi của lần thứ hai, cắt ở dòng đầu, sinh lại câu trả lời, vì nhiều lượt người dùng chứa lời đáp của trợ lý. Cộng R126C 7,0, R129G 1,4, R129G2 1,3, R128C 2,9 là 13,3 giờ; thêm R129A khoảng 7,5 là 20,8 giờ trong tuần |
| 02/01 | mario123475 | llm-causal-r129a-llama (R129A_llama) | 7,5 |  | Round 129 giai đoạn 1: Llama-3.1-8B, 2100 câu nhân quả trộn 2100 hội thoại, huấn luyện seed 0 và 1 (2,63 triệu token mỗi lần, khoảng 3,2 giờ, hai GPU song song), rồi chấm seed 0 trên MATH-500 và bộ xác nhận. `kaggle quota` trước khi đẩy: đã dùng 12,11 giờ; cộng 7,5 là 19,6, còn đủ cho R129B_llama 3,3 giờ trong giới hạn 24 |
| 02/01 | ngpnguyen | llm-causal-math500-llama-3 | 0,6 | 0,5 | MATH-500, 116 câu còn lại của Llama-3.1-8B sau fine-tune, adapter `local` seed 0 của Round 126 (hai GPU). `kaggle quota` trước khi đẩy: đã dùng 14,90 giờ; R126B còn khoảng 1,7, R128B 2,0, cộng 0,6 là khoảng 19,2 giờ trong tuần |
| 02/01 | m81extend | llm-causal-r128c-q3 (R128C_q3) | 2,6 | 2,2 | Round 128, chỉ suy luận: Qwen3-8B, `direct3` đã sửa trên cặp khó, câu đồng thuận, CLADDER và khi công thức viết sẵn. `kaggle quota` trước khi đẩy: đã dùng 11,31 giờ; cộng 2,6, R129G2 1,3 và R129A khoảng 7 là khoảng 22,2 giờ trong tuần |
| 02/01 | ngpnguyen | llm-causal-r128b-llama (R128B_llama) | 2,0 | 1,9 | Round 128, chỉ suy luận: Llama-3.1-8B, `local` seed 2 đã sửa trên cặp khó, câu đồng thuận, CLADDER. `kaggle quota` trước khi đẩy: đã dùng 15,86 giờ; cộng 2,0 và MATH-500 0,6 là 18,5 giờ trong tuần |
| 02/01 | nguyenpn | llm-causal-r128b-q3 (R128B_q3) | 2,0 | 2,1 | Round 128, chỉ suy luận: Qwen3-8B, `local` seed 2 đã sửa trên cặp khó, câu đồng thuận, CLADDER. `kaggle quota` trước khi đẩy: đã dùng 13,92 giờ; cộng 2,0 là 15,9 giờ trong tuần |
| 02/01 | m81extend | llm-causal-r129g2-q3 (R129G2_q3) | 1,3 | 2,3 | Round 129, lần sinh hội thoại thứ hai và cuối của Qwen3-8B: lần đầu mô hình không kết thúc câu hỏi nên chỉ giữ được 14. Cộng R126C 8,5, MATH-500 1,5, R129G 2,1 và R128C 2,6 là 16,0 giờ; thêm R129A khoảng 7 là 23,0, sát giới hạn 24 |
| 02/01 | m81extend | llm-causal-r129a-q3 (R129A_q3) | 8,0 |  | Round 129 giai đoạn 1: Qwen3-8B, 2100 câu nhân quả trộn 1803 hội thoại, huấn luyện seed 0 và 1 (2,54 triệu token mỗi lần, khoảng 3,1 giờ, hai GPU song song), rồi chấm seed 0 trên MATH-500 và bộ xác nhận. `kaggle quota` trước khi đẩy: đã dùng 14,91 giờ, R128C_q3 còn khoảng 0,6; cộng 8,0 là 23,5 giờ trong tuần |
| 02/01 | nguyenpn | llm-causal-r127a-q3 (R127A_q3) | 6,5 |  | Round 127 giai đoạn 1: Qwen3-8B, huấn luyện trên bộ câu hỏi nhiều nhánh hiếm (`branch`) và đối chứng cùng chi phí (`length`), seed 0, chấm 200 cặp của bộ xác nhận (hai GPU song song). `kaggle quota` trước khi đẩy: đã dùng 13,92 giờ; cộng R128B 2,0 và 6,5 là khoảng 22,4 giờ trong tuần |

Quota TPU là loại riêng, 20 giờ mỗi tài khoản mỗi tuần, không tính vào 24 giờ GPU.
| Ngày | Tài khoản | Kernel | Ước lượng (giờ TPU) | Thực tế | Mục đích |
|---|---|---|---|---|---|
| 29/12 | m81extend | tpu-probe-8b | 1,0 | 0,0 | Thử TPU v5e-8 với vLLM: Qwen3-8B và Llama-3.1-8B có chạy được không, tốc độ sinh trên 64 câu MATH-500. Không dùng điểm số |. Kết quả: Kaggle không cấp TPU, kernel chạy trên máy CPU, nên chưa biết gì về vLLM trên TPU
| 29/12 | m81extend (3), mario123475 (1), nguyenpn (1) | tpu-look-* | 0,1 | 0,0 | Kernel một ô hỏi `jax.devices()` với năm cách khai báo. Bốn kernel ở m81 và mario đều chỉ có CPU, kernel ở nguyenpn còn chờ hàng |
