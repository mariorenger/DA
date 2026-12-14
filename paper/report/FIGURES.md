# Cách vẽ hình của báo cáo

Tài liệu này ghi quy tắc, cấu trúc mã và lệnh để vẽ lại hoặc sửa hình sau này. Mã Python là bản gốc của mọi hình. Các file SVG trong `figs/svg/` chỉ để chỉnh tay tạm thời bằng Inkscape hoặc draw.io, và sẽ bị ghi đè mỗi lần chạy lại mã.

## Quy tắc chung (chuẩn bài báo)

1. Phông giống văn bản: Latin Modern Roman cho chữ, Latin Modern Mono cho mã, công thức bằng mathtext kiểu Computer Modern. Phông được đăng ký ở `tools/figstyle.py` và đã kiểm có đủ chữ cái tiếng Việt. Ký tự không có trong Latin Modern Roman (τ, θ, ⊥, ⊙, ≤, ⇒, chỉ số dưới) được đổi sang mathtext tự động bởi `fix_text` trong `tools/diag.py`. Kiểm bằng `pdffonts main.pdf`: không được có DejaVu.
2. Vẽ đúng kích thước in. Chiều rộng văn bản của báo cáo là 16,9 cm (`margin=2.05cm` trong `main.tex`). Hình toàn trang rộng 16,9 cm, hình nửa trang rộng 8,2 cm, chèn bằng `\includegraphics[width=\linewidth]` hoặc `width=0.485\linewidth` mà không co giãn. Hình sơ đồ có lề trong 0,25 cm mỗi bên, nên vùng vẽ là 16,4 cm.
3. Cỡ chữ 8 pt cho nội dung chính, 7 pt tối thiểu cho nhãn, không bao giờ dưới 7 pt. `Canvas` tự nâng chữ nhỏ hơn 7 pt lên 7 pt.
4. Một màu cố định cho mỗi hệ thống, định nghĩa ở `figstyle.SYSTEM_COLOR`. Xanh đậm (`NAVY`) luôn là hệ đề xuất. Nền khối: xanh dương nhạt là mô hình ngôn ngữ, xanh lá nhạt là thành phần xác định, cam nhạt là nhánh dự phòng, xám nhạt là dữ liệu.
5. Không đặt đoạn văn, bảng hay phương trình dài trong hình. Giải thích nằm ở chú thích và văn bản, bảng thông số nằm ở LaTeX. Mã định danh viết bằng toán, ví dụ $W_{\text{cổng}}$ và $d_{\mathrm{ff}}$.
6. Tên hệ thống trong chú giải đúng bằng tên đã định nghĩa ở Mục 6.2 của báo cáo. Không dùng tên nội bộ như `M1` hay `spec_v` trong hình.
7. Độ phong phú đến từ nội dung thật, không từ việc thêm khung. Hình 1 dùng câu 3529 của CLadder với đề bài, đặc tả JSON, đồ thị và phép tính thật.
8. Dữ liệu trong hình lấy từ file kết quả đã lưu, không gõ tay, trừ vài số ghi nguồn ngay trong mã (đã đối chiếu với `REVIEW.md`).

## Cấu trúc mã

| File | Vai trò |
|---|---|
| `tools/figstyle.py` | phông, bảng màu, cỡ chữ, kích thước chuẩn, `SYSTEM_COLOR` |
| `tools/diag.py` | lớp `Canvas` vẽ sơ đồ bằng toạ độ cm: `box`, `node`, `edge`, `arrow`, `text`, `rect`; kiểm tự động khi lưu |
| `tools/report_diagrams.py` | các sơ đồ: mỗi hình là một hàm gắn `@fig` trả về `Canvas` |
| `tools/report_figs.py` | các hình dữ liệu (biểu đồ cột, rừng, đường) vẽ từ file kết quả |
| `tools/check_numbers.py` | đối chiếu số trong Bảng kết quả chính với file kết quả |
| `paper/report/figs/*.pdf` | hình vector đưa vào LaTeX |
| `paper/report/figs/svg/*.svg` | bản SVG của các sơ đồ để chỉnh tay |

## Bộ kiểm tự động của sơ đồ (`Canvas.check`)

Khi lưu, mỗi sơ đồ bị kiểm năm lỗi và in cảnh báo: chữ tràn khỏi khung, hai khối chữ chồng nhau, mũi tên cắt chữ (lề an toàn 0,08 cm), mũi tên đi xuyên một khung không phải điểm đầu hoặc cuối của nó, và hai mũi tên cắt nhau. Mục tiêu là 0 cảnh báo. Ngoài ra luôn xem bằng mắt ảnh PNG trong `/tmp/diagpng/` ở độ phân giải cao, vì bộ kiểm không bắt được chữ sát mép hay mũi tên quá gần nhau.

## Hình và nguồn

| Hình | Hàm hoặc đoạn mã | Dữ liệu |
|---|---|---|
| Hình 1, tổng thể và ví dụ | `fig_overview` | câu 3529 của CLadder |
| Chuỗi suy luận, mô hình nhân quả | `fig_scm` | không có |
| Hai kiểu che | `fig_mask` | không có |
| Cấu trúc mô hình ngôn ngữ | `fig_llm` | thông số theo `config.json` của Qwen3 trên Hugging Face |
| Khối chú ý truy vấn nhóm | `fig_attn` | cùng nguồn |
| Lời nhắc và đầu ra | `fig_prompt` | không có |
| Cấu trúc engine | `fig_engine` | không có |
| Các họ đồ thị | `fig_graphs` | không có |
| Phân rã độ đúng | `fig_decomp` | `Prob(A)` 0,846, độ đúng 0,929 và 0,729 |
| Luồng dữ liệu bảng | `fig_tab` | không có |
| Độ đúng theo token | `report_figs.py`, khối đầu | `results/cladder4/final_q3-8b`, `final_q3-14b` |
| Theo loại truy vấn, theo câu chuyện | `report_figs.py` | `results/cladder4/final_q3-8b` |
| Đường cong lời giải mẫu | `report_figs.py` | `results/cladder4/dev_q3-8b_s2_demos` |
| Dữ liệu bảng theo phương pháp | `report_figs.py` | `results/causci/report_q3-8b` |
| Probe theo lớp | `report_figs.py` | `results/probe/q3-8b/analysis.txt` |

## Lệnh

```bash
cd /home/user/DA/paper/report
make figs     # vẽ lại mọi hình, báo cảnh báo của bộ kiểm
make pdf      # biên dịch main.pdf, chạy hai lần kèm bibtex
make check    # đối chiếu số của bảng chính
```

Xem một sơ đồ: ảnh PNG nằm ở `/tmp/diagpng/<tên>.png`. Để render một trang PDF ở độ phân giải cao: `pdftoppm -r 110 -png -f 4 -l 4 main.pdf /tmp/p`.

## Thêm một hình mới

1. Sơ đồ: viết hàm `@fig def fig_xxx(): c = Canvas(16.4, H, "fig_xxx"); ...; return c` trong `tools/report_diagrams.py`, dùng toạ độ cm, rồi chạy `python3 tools/report_diagrams.py fig_xxx`. Sửa cho tới khi 0 cảnh báo và xem bằng mắt.
2. Biểu đồ dữ liệu: thêm khối vào `tools/report_figs.py`, dùng `figstyle.W_FULL` hoặc `W_HALF`, màu từ `SYSTEM_COLOR`.
3. Chèn: `\includegraphics[width=\linewidth]{figs/<tên>.pdf}` cho hình toàn trang, `width=0.485\linewidth` cho hình nửa trang.


## Cập nhật 14/12/2026: chữ trong hình do chính LaTeX sắp chữ
Lý do: bản trước vẽ chữ bằng matplotlib với phông OpenType nhúng Type 3, và chữ cỡ 7 đến 8 pt dùng cỡ quang học 10 nên khác với văn bản khi đặt cạnh nhau.
- Mọi PDF hình đều ghi bằng `figstyle.save_pdf` (backend pgf, `pdflatex`, gói `lmodern` với `T5`), nên phông là LM Roman Type 1 đúng cỡ quang học của văn bản. `pdffonts main.pdf` không còn dòng Type 3.
- Bước kiểm bố cục (chữ tràn khung, chồng chữ, mũi tên cắt chữ) vẫn chạy bằng Agg, nhưng với họ phông `LM Roman 7/8/9/10` chọn theo cỡ chữ (`figstyle.serif_at`) và nới chiều rộng chữ 3% vì LaTeX sắp chữ rộng hơn số đo Agg. Nên kiểm lại bằng cách mở PDF sau khi dựng, không chỉ tin vào kiểm tự động.
- Công thức trong chữ được ép về `\textstyle` (matplotlib mặc định `\displaystyle` làm dấu tổng và phân số quá lớn). Chữ đơn cách (JSON) chuyển sang `\ttfamily` và thoát ngoặc nhọn.
- Ký tự Unicode ngoài văn bản thường (√, →, ≤, τ, ½, ...) phải có trong `PGF_PREAMBLE` của `tools/figstyle.py`; thiếu thì pdflatex báo lỗi `Unicode character ... not set up`.
- Số hình: đã bỏ mặt nạ che, lời nhắc, khối chú ý riêng và hình LLM cũ vì nội dung nằm trong chữ hoặc trong hình kiến trúc mới. `fig_arch` thay thế chúng: ngăn xếp giải mã, một khối giải mã với thẻ khác biệt cho Qwen3, Llama, Granite, Phi-4, Mistral-Nemo (số liệu từ `config.json` công bố), và cách chia đôi trọng số trên hai T4.
