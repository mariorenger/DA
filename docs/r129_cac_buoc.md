# Các bước của Round 129 sau khi có hội thoại

Lần sinh đầu của cả hai mô hình hỏng cổng (kết quả ở `selftalk_t129_{m}_first`). Từ 07:13 UTC 02/01 nguồn là lần thứ hai và cuối: `m81extend/llm-causal-r129g2-q3` và `mario123475/llm-causal-r129g3-llama` (câu hỏi của r129g2 cắt ở dòng đầu, câu trả lời sinh lại). R129A_llama chỉ khai báo r129g3 trong `kernel_sources`, không khai báo r129g2. Đọc tay 60 mẫu phải đếm thêm số lượt người dùng chứa lời đáp. Với Llama, bộ phân loại dùng tệp `_first` và tệp của r129g3, không dùng `_second`. Mọi chỗ dưới đây ghi `r129g-` đọc là `r129g2-`. Công cụ `tools/r129_switch.py` nhận cả hai tệp, nối bằng dấu phẩy.

Đăng ký ở `REVIEW.md`, Round 129. Làm đúng thứ tự, `m` là `q3` hoặc `llama`.

1. Tải đầu ra của `m81extend/llm-causal-r129g-q3` và `mario123475/llm-causal-r129g-llama`. Chép `selftalk_t129_{m}/talk.jsonl.gz`, `summary.json`, `args.json` vào `results/r129/selftalk_t129_{m}/`, commit.
2. Chạy cổng, khoảng 50 giây mỗi mô hình: `HF_HUB_OFFLINE=1 python3 tools/r129_gate.py {m} results/r129/selftalk_t129_{m}/talk.jsonl.gz --read`.
3. Đọc tay 60 hội thoại in ra. Nhiều nhất 3 hội thoại có toán, mã nguồn hoặc suy luận nhân quả. Ghi số đếm vào `docs/worklog.md` **trước khi đẩy**. Cờ `ok` trong `results/synth/r129_gate.json` không bao gồm bước đọc tay, nên bộ dựng notebook không chặn được nếu quên.
4. Ước lượng giờ huấn luyện từ dòng "all tokens": 117 phút cho 1,6 triệu token. Giới hạn trong notebook là 5,5 giờ.
5. Dựng notebook: `HGCD_MIN=alltrace,distill,cladder,cladder4,lm,reader,r76_inputs,engine5,twopair,selftalk,math500 python3 tools/build_notebook.py R129A_{m} R129B_{m}`.
6. Ghi sổ `docs/gpu_budget.md`, rồi đẩy R129A_q3 lên m81extend với `kernel_sources` là `m81extend/llm-causal-r129g-q3`, R129A_llama lên mario123475 với `kernel_sources` là `mario123475/llm-causal-r129g-llama`. Mỗi tài khoản tối đa hai phiên cùng lúc.
7. Trước khi R129A_llama xong phải có `results/math500/math500_llama_after_2a.json.gz` và `_2b.json.gz` (116 câu còn lại). Notebook đã dựng ở thư mục `push_math500-llama-3`, đẩy lên ngpnguyen khi có chỗ trống, khoảng nửa giờ.
8. Khi R129A xong: chép kết quả không kèm adapter vào `results/r129`, chạy `python3 tools/analyze_r129.py` và `python3 tools/r129_switch.py {m} <talk> <math500.jsonl> <causal_queries.json>`, ghi verdict giai đoạn 1.
9. R129B chỉ chạy khi giai đoạn 1 đạt. Nó vượt giới hạn 24 giờ tuần này trên cả hai tài khoản, nên để sau 09/01 hoặc chuyển adapter sang tài khoản còn giờ.

## Chấm seed 1 của Qwen3-8B sớm hơn (ghi 02/01/2027 12:35 UTC)
R129B_q3 cần khoảng 3,3 giờ. m81extend sẽ hết phần dùng được trong tuần sau R129A, còn ngpnguyen sẽ ở khoảng 18,3 giờ sau R128B_llama, nên chạy R129B_q3 trên ngpnguyen ngay khi R129A_q3 xong và verdict giai đoạn 1 cho phép đi tiếp (khoảng 21,6 giờ). Kernel không đọc được đầu ra riêng tư của tài khoản khác, nên phải tải adapter seed 1 của R129A_q3 về scratchpad, đưa lên thành dataset riêng tư của ngpnguyen như đã làm ở Round 122, rồi sửa `--adapter_glob` và `dataset_sources`. Không commit adapter.
