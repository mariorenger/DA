# Chuẩn nghiên cứu và báo cáo

Đây là file chuẩn duy nhất cho nội dung báo cáo và slide. Chốt ngày 28/12/2026. Trước khi viết hay sửa báo cáo, đọc file này; viết xong chạy `python3 tools/check_report.py <file.tex>` và chỉ gửi khi không còn lỗi. Cách đánh giá chi tiết: `docs/quy_trinh_danh_gia.md`. Muốn đổi mục nào thì sửa ở đây trước và ghi vào mục 8.

## 1. Câu hỏi và luận điểm

Câu hỏi: khi trả lời câu hỏi nhân quả, mô hình ngôn ngữ có suy luận từ đồ thị nhân quả hay chỉ đọc lại những gì có sẵn, và làm thế nào để nó suy luận được từ đồ thị.

Khung chung của ba giai đoạn là một chuỗi:

    đồ thị trong đề -> công thức viết ra -> kết quả tính -> đáp án

## 2. Ba giai đoạn

| | Giai đoạn 1: chẩn đoán | Giai đoạn 2: công cụ | Giai đoạn 3: mô hình tự suy luận |
|---|---|---|---|
| Việc cần làm | Cho thấy mô hình chưa huấn luyện không dùng đồ thị, đáp án chỉ đi theo phần đã viết | Giao bước chọn công thức cho chương trình | Dạy mô hình viết ra phép tìm kiếm trên đồ thị rồi tự chọn công thức |
| Ai chọn công thức | Mô hình, không kiểm tra | Chương trình | Mô hình, có viết từng bước |
| Phép thử | T1, T2, T3, T4 | T1, T5, T6 | T1, T2, T4, T6 |
| Đối chứng | Công thức đúng, kết quả đúng | Mô hình tự viết chương trình | Chỉ đáp án; nêu thẳng công thức với gấp ba dữ liệu |
| Vai trò | Nêu vấn đề | Đường cơ sở mạnh và ứng dụng | Đóng góp chính |
| Câu nối sang giai đoạn sau | Mắt xích hỏng nằm ở bước chọn công thức, nên thay hoặc dạy đúng bước đó | Chương trình làm được, nhưng suy luận nằm ngoài mô hình | Kết luận và hướng tiếp |

Kết luận của giai đoạn 1 cần hai bằng chứng, thiếu một thì không đủ. Chỉ thấy đáp án đi theo chuỗi thì có hai cách hiểu: mô hình tính trung thực theo điều đã viết, hoặc chỉ chép. Vì vậy phải có thêm T1, đáp án không đổi khi đồ thị đổi, và T3, đáp án đi theo kết quả ghi sẵn dù công thức và số liệu nói ngược lại.

## 3. Bộ phép thử chuẩn

Mọi phép thử T1 đến T5 dùng cùng 200 cặp câu song sinh (tập chính và tập khó, mỗi tập 100 cặp).

| Mã | Can thiệp | Độ đo | Đoán ngẫu nhiên | Luôn trả lời theo con số | Mã trong code |
|---|---|---|---|---|---|
| T1 đảo mũi tên | Đảo một mũi tên trong đề, giữ mọi con số | Tỷ lệ cặp đúng cả hai câu | 25 | 0 | `cot` và mọi hàng ma trận |
| T2 thay công thức | Bắt đầu bài làm bằng công thức của câu song sinh | Tỷ lệ câu mà đáp án đổi đúng theo công thức | 25 | 0 | `own`, `swap` |
| T3 ghi sẵn kết quả sai | Công thức đúng, kết quả ghi sẵn là của câu song sinh | Tỷ lệ câu mà đáp án đổi đúng theo kết quả ghi sẵn | 25 | 0 | `end_own`, `end_swap` |
| T4 tách ba bước | Không can thiệp, đọc bài làm | Tỷ lệ đúng của đọc đề, chọn công thức, tính toán | không có | không có | `tools/r118_steps.py` |
| T5 tự viết chương trình | Mô hình viết mã Python | Như T1 | 25 | 0 | `pot`, `pot_demo` |
| T6 câu chữ khác | CLADDER 660 câu, mười loại | Tỷ lệ câu đúng | 50 | không có | cột `cl660` |

Bằng chứng bổ trợ của giai đoạn 1: bộ E4a, bộ CaLM ở 8B, 14B, 32B, và kết quả cũ trên toán GSM8K rằng mô hình đi theo kết quả sai ghi ở cuối chuỗi (66,0% ở Qwen2.5-14B, 76,7% ở Qwen2.5-32B). Ứng dụng của giai đoạn 2: CauSciBench, CausalReasoningBenchmark.

## 4. Dàn ý bắt buộc

Trong file `.tex`, đầu mỗi mục đặt dòng chú thích `%% MUC <mã>`. Công cụ kiểm tra đọc bảng dưới đây để biết mục nào còn thiếu và có đúng thứ tự hay không. Cột cuối cho biết mục đó có bắt buộc trong slide hay không.

| Mã | Mục | Nội dung phải có | Slide |
|---|---|---|---|
| 0.1 | Tóm tắt | Vấn đề, ba giai đoạn, hai con số chính kèm khoảng tin cậy, giới hạn lớn nhất | không |
| 1.1 | Đặt vấn đề | Bối cảnh LLM và suy luận nhân quả, con số của công trình trước, điều accuracy theo từng câu chưa cho biết, hình cặp song sinh với biến ký hiệu | có |
| 1.2 | Câu hỏi nghiên cứu và hướng tiếp cận | Hai câu hỏi, nguyên nhân giả định, hình chuỗi đồ thị, công thức, kết quả, đáp án | có |
| 1.3 | Đóng góp | Ba đóng góp, phần nào có sẵn, phần nào mới | có |
| 2.1 | Phát biểu bài toán và backdoor criterion | Đầu vào, đầu ra, ATE, ATT, hiệu thô, công thức hiệu chỉnh, định nghĩa | có |
| 2.2 | Công trình liên quan | Đánh giá suy luận nhân quả của LLM, faithfulness của chain-of-thought, process supervision và execution trace, fine-tune, công cụ | có |
| 3.1 | Cặp câu song sinh | Cách dựng, mệnh đề cùng phân phối, ví dụ chạy suốt | có |
| 3.2 | Bộ dữ liệu và mô hình | Bảng bộ dữ liệu, bảng mô hình | có |
| 3.3 | Phép thử và thống kê | Bảng T1 đến T6, mức đoán ngẫu nhiên, bootstrap, đăng ký trước | có |
| 4.1 | Giai đoạn 1: thiết kế can thiệp | T1, T2, T3 trên ví dụ chạy suốt | có |
| 4.2 | Giai đoạn 1: kết quả | Bảng T1, T2, T3 ở 8B, 14B, 32B kèm khoảng tin cậy | có |
| 4.3 | Giai đoạn 1: bước hỏng | Bảng T4, bằng chứng bổ trợ, câu nối sang giai đoạn 2 | có |
| 5.1 | Giai đoạn 2: phương pháp | Kiến trúc, thuật toán của chương trình, ví dụ chạy suốt | có |
| 5.2 | Giai đoạn 2: kết quả | So với T5 trên bốn cột | có |
| 5.3 | Giai đoạn 2: ứng dụng trên bảng số liệu | Kiểm phiếu, CauSciBench, giới hạn trên nghiên cứu thật, câu nối sang giai đoạn 3 | có |
| 6.1 | Giai đoạn 3: phương pháp | Thuật toán tìm kiếm, mệnh đề đúng đắn, bài làm mẫu | có |
| 6.2 | Giai đoạn 3: huấn luyện và đối chứng | Dữ liệu, hàm mất mát, hai đối chứng | có |
| 6.3 | Giai đoạn 3: kết quả | T1 với hai đối chứng, T4 | có |
| 7.1 | Tổng hợp ba giai đoạn | Một bảng ma trận duy nhất, sinh tự động | có |
| 7.2 | Giới hạn | Dữ liệu tổng hợp, một lần huấn luyện trên tập niêm phong, mẹo đơn giản, điểm không đồng nhất | có |
| 7.3 | Hướng tiếp theo | Hiệu chỉnh hai biến, dữ liệu thật | có |
| 7.4 | Kết luận | Điều đã biết thêm, bước hỏng và hai cách sửa, hệ quả; không lặp lại bảng số | có |
| 8.1 | Tài liệu tham khảo | APA 7, lấy từ `docs/bao_cao_huong/tai_lieu.tex` đã đối chiếu | không |
| 8.2 | Khai báo | Nơi lưu mã nguồn và dữ liệu; mức độ dùng công cụ AI theo quy định của trường | không |
| 9.1 | Phụ lục | Chứng minh, công thức, cấu hình, kết quả âm | không |

## 5. Quy tắc viết

Quy tắc có dấu (máy) do `tools/check_report.py` kiểm tra, quy tắc còn lại tự soát.

1. (máy) Đủ mục và đúng thứ tự của bảng ở mục 4.
2. (máy) Tiêu đề và chú thích bảng, hình là câu khẳng định, không phải câu hỏi.
3. (máy) Không có gạch ngang dài trong văn xuôi, trừ tài liệu tham khảo.
4. (máy) Bảng ma trận lấy bằng `\input` từ `tab_master.tex`, không gõ tay.
5. (máy) Số liệu có phần thập phân phải có trong `results/master.csv` hoặc `docs/bao_cao_huong/so_lieu.csv` kèm nguồn.
6. (máy) Bảng không chứa mô hình dưới 7B.
7. (máy) Không dùng các cụm: LLM không nhân quả, LLM không có khả năng nhân quả, đột phá, vượt trội, chứng minh được rằng mô hình.
8. (máy) Mỗi bảng, hình có chú thích.
9. (máy) Trích dẫn trong bài và danh mục khớp hai chiều. Tài liệu mới phải đối chiếu tên bài, tác giả, năm với nguồn gốc trước khi thêm.
10. Tên phương pháp giống nhau ở mọi chương, theo `docs/quy_trinh_danh_gia.md` mục 4.
11. Mỗi chương 4 đến 6 mở đầu bằng vấn đề còn lại của chương trước, dùng cùng ví dụ, kết thúc bằng câu nối.
12. Kết quả âm và ngưỡng không đạt phải nêu, không gộp để che.
13. Người đọc là giáo sư AI. Dùng thuật ngữ chuẩn của lĩnh vực, định nghĩa một lần ở mục 2 bằng ký hiệu, không giải thích bằng ví dụ đời thường. Khái niệm mà người làm AI quen gọi bằng tiếng Anh thì giữ tiếng Anh: backdoor criterion, backdoor path, d-separation, collider, counterfactual, execution trace, fine-tune, accuracy, baseline, held-out, few-shot, process supervision, symbolic solver, instrumental variable, difference-in-differences, regression discontinuity. Từ tiếng Việt đã thông dụng thì giữ: đồ thị, xác suất, tập hiệu chỉnh, biến cha, hậu duệ, khoảng tin cậy, đối chứng, đặc tả.

14. Mức mạnh của một kết luận giữ nguyên ở tóm tắt, chương kết quả và phần tổng hợp. Số và khoảng tin cậy của cùng một đại lượng giống hệt nhau ở mọi chỗ.
15. Mỗi đoạn phải trả lời được: bỏ đoạn này thì lập luận có hỏng không. Không hỏng thì bỏ.

16. (máy) Hình chỉ lấy từ `slides/figs/fig_c_*.tex`, vẽ bằng LaTeX theo mục 5b.

### 5b. Hình vẽ

Kiểu chung nằm ở `slides/figs/kieu_hinh.tex`, hình số liệu sinh bằng `python3 tools/make_figs.py`, không gõ tay số.

- Màu theo vai trò, giống nhau ở mọi hình: xanh dương là mô hình ngôn ngữ, xanh lá là chương trình, xám là dữ kiện cho sẵn, cam là chỗ bị can thiệp hoặc chỗ sai. Nền nhạt là phần có sẵn, nền đậm hoặc viền đậm là phần mới của luận văn. Trong hình số liệu, xanh dương là phương pháp, cam là đối chứng.
- Mỗi hình nói đúng một điều, và tên hình là chính điều đó, viết ngắn dưới mười lăm chữ. Phần ghi chú giải thích từng phần (a), (b), nghĩa của màu và cách đọc.
- Sơ đồ phương pháp phải có nội dung thật của ví dụ chạy suốt, không chỉ là ô chữ nối mũi tên. Tên ô trùng với tên mục và ký hiệu trong bài.
- Vẽ đúng khổ 16,6 cm, một kiểu chữ không chân cỡ 7 đến 8 pt, không phóng to thu nhỏ trong báo cáo. Trong slide hình rộng tối thiểu 0,74 lần bề ngang.
- Không đổ bóng, không chuyển màu, không viền cho mọi ô, không đường nối bắt chéo. Số ghi thẳng cạnh điểm, có khoảng tin cậy.
- Dựng xong phải xem ảnh ở cỡ in trước khi gửi.

### 5c. Văn phong

Lấy từ thống kê các bài được giải ở CVPR, ICCV và NeurIPS, chỉ giữ phần hợp với luận văn kỹ thuật tiếng Việt.

- Câu đầu của mỗi đoạn nêu ý của đoạn. Một ý chỉ nói một lần.
- Câu thường dài 20 đến 30 chữ và mang quan hệ nguyên nhân, tương phản hoặc điều kiện ngay trong câu. Câu ngắn dành cho chỗ then chốt, không đặt ba câu ngắn liền nhau.
- Phần mở đầu đi từ bối cảnh nghiên cứu của LLM và bài toán, ghi nhận công trình trước đã làm được gì, rồi mới nêu chỗ còn thiếu và lý do.
- Mục phương pháp đi theo thứ tự: vấn đề cần giải, cơ chế và công thức, rồi vì sao cơ chế đó giải được.
- Kết quả viết thành khẳng định trước, số liệu đi kèm sau. Không mở câu bằng "Bảng k trình bày".
- Không theo: ẩn giới hạn khỏi phần mở đầu và tóm tắt, giọng quảng bá, tên hình đặt dưới hình. Luận văn phải nêu giới hạn và theo APA 7.

### 5d. Đặt vấn đề, trình bày phương pháp, rút kết luận

- **Đặt vấn đề** theo năm bước: bài toán và lý do chọn nó, công trình trước đã làm được gì kèm một con số, chỗ điểm số đó chưa cho biết, nguyên nhân nằm trong cách làm hiện có, nhận xét dẫn tới phương pháp. Mâu thuẫn phải có số liệu: đúng 97,3% câu thường nhưng chỉ đúng 24 trên 100 cặp.
- **Vị trí so với công trình gần nhất** nêu ở mục 2.2 bằng một khác biệt kiểm tra được, không nói chung chung rằng bài trước còn hạn chế.
- **Phương pháp** mở bằng đầu vào và đầu ra, nêu cách làm tự nhiên và vì sao chưa đủ, rồi tới cơ chế, công thức và tính chất mà cơ chế bảo đảm. Không đưa kết quả vào mục phương pháp.
- **Kết quả** theo thứ tự: khẳng định, số liệu kèm khoảng tin cậy, lý do gắn với cơ chế. Mỗi khẳng định có một phép so sánh riêng, và các cách giải thích khác được loại trừ bằng một bảng.
- **Mức chắc chắn của câu kết luận** theo bằng chứng: có chứng minh thì viết là bảo đảm; có đối chứng và lặp lại ở hai mô hình thì viết là giúp, làm tăng; chỉ thấy ở một mô hình thì viết là ở mô hình đó; chưa kiểm tra trực tiếp thì viết là gợi ý. Khoảng tin cậy chứa 0 thì viết là chưa đủ để kết luận.
- **Kết luận** nêu điều đã biết thêm, chỗ hỏng, cách sửa và hệ quả, không chép lại bảng số. Giới hạn đứng ngay trước kết luận, mỗi giới hạn kèm nguyên nhân hoặc hệ quả cụ thể.

## 6. Cách phát biểu được phép

| Được viết khi số liệu đạt | Không được viết |
|---|---|
| Trên bộ câu hỏi này, đáp án của mô hình chưa huấn luyện không đổi theo chiều mũi tên | Mô hình ngôn ngữ không thể suy luận nhân quả |
| Đáp án đi theo công thức hoặc kết quả đã viết sẵn | Mô hình không có khả năng phát hiện lỗi |
| Việc viết ra phép tìm kiếm giúp mô hình chọn đúng công thức trên đồ thị lớn hơn lúc huấn luyện | Mô hình suy luận giỏi hơn chương trình |
| Kết quả đúng trên dữ liệu tổng hợp | Phương pháp tổng quát cho mọi miền |

Nếu một ngưỡng đã đăng ký ở `REVIEW.md` không đạt thì câu tương ứng ở cột trái phải bỏ hoặc thu hẹp, dàn ý giữ nguyên.

## 7. Bảng lập luận

Mỗi luận điểm phải có bằng chứng, phản biện mạnh nhất và câu trả lời. Chương kết quả của mỗi giai đoạn phải nêu phản biện này trong bài, không để riêng ở phần hỏi đáp.

| Luận điểm | Bằng chứng cần có | Phản biện mạnh nhất | Cách trả lời |
|---|---|---|---|
| GĐ1. Đáp án của mô hình chưa huấn luyện không theo đồ thị | T1 thấp, kèm tập đồng thuận cao | Mô hình yếu nói chung: đề dài, tên biến lạ, tính sai, chứ không riêng đồ thị | Báo cáo tập đồng thuận (cùng độ dài, cùng phép tính), và hàng đọc đề kèm chương trình: cùng mô hình đọc đúng đồ thị |
| GĐ1. Đáp án đi theo phần đã viết | T2, T3 với `own` và `end_own` làm đối chứng | Đi theo phần chính nó đã viết là hợp lý, không phải lỗi; hoặc nó không biết tính nên đành theo | Báo cáo T3 riêng trên những câu mà mô hình tự tính đúng khi có công thức; chỉ kết luận rằng nó không kiểm tra lại |
| GĐ1. Bước hỏng là chọn công thức | T4 trên mô hình chưa huấn luyện | T4 đo ở định dạng có ví dụ mẫu, không phải ở lời giải tự do | Ghi rõ phạm vi định dạng, không suy ra cho lời giải tự do |
| GĐ2. Giao bước chọn công thức cho chương trình thì giải được | Hơn T5 trên cùng câu | Chương trình được viết sẵn cho đúng loại bài này | Gọi là đường cơ sở, không gọi là mô hình suy luận nhân quả |
| GĐ3. Viết ra phép tìm kiếm giúp mô hình dùng đồ thị | Hơn hai đối chứng cùng được huấn luyện trên T1 | Học khuôn mẫu của bộ sinh; đối chứng học lời giải ngắn hơn | Đồ thị kiểm tra lớn hơn lúc huấn luyện, tập khó loại mẹo đơn giản, đối chứng được gấp ba dữ liệu; nêu rõ vẫn là dữ liệu tổng hợp |
| GĐ3. So với mô hình chưa huấn luyện | Hàng `ans` và `direct3` | So mô hình đã huấn luyện với chưa huấn luyện là không công bằng | Kết luận chính luôn dựa trên hai đối chứng đã huấn luyện |

Tiền lệ bắt buộc nêu ở mục 2.2: Lanham et al. (2023) đã can thiệp lên chuỗi suy luận bằng cách thêm lỗi, nên T2 và T3 là áp dụng cách làm đó vào câu hỏi nhân quả, không phải ý tưởng mới. Zečević et al. (2023) đã nêu luận điểm rằng mô hình ngôn ngữ chỉ lặp lại tri thức nhân quả. Lu et al. (2026) và J. Chen et al. (2026) đã huấn luyện mô hình trên câu hỏi nhân quả. Phần mới của luận văn là cặp câu song sinh, lời giải có viết phép tìm kiếm và đối chứng tách riêng phần tìm kiếm đó.

## 8. Thay đổi sau khi chốt

- 28/12/2026: thêm mục 8.2, quy tắc 9, 14, 15 và bảng lập luận, sau khi đọc bộ skill Academic Research Skills (Wu, 2026, giấy phép CC BY-NC 4.0). Chỉ lấy cách làm, không chép nội dung.
- 28/12/2026: thêm quy tắc 16, mục 5b và 5c, sau khi đọc Best-Paper-Writing-Skill (CC BY 4.0). Bản báo cáo đang viết là `docs/bao_cao_huong/bao_cao.tex`; mục chờ số liệu đánh dấu `%% MUC <mã> CHO` và công cụ kiểm tính là còn thiếu.
- 28/12/2026: thêm mục 5d và mã 7.4 Kết luận. Slide mới là `slides/slides_bao_cao.tex`, cùng dàn ý với báo cáo; `slides/slides_hai_huong.tex` và `bao_cao_hai_huong.tex` là bản cũ, chỉ giữ để tra cứu.
- 28/12/2026: soát lại toàn bộ báo cáo và slide theo hai skill. Thêm công cụ `tools/style_report.py`, đếm đoạn quá dài, câu quá dài, ba câu ngắn liền nhau và đoạn mở bằng số bảng; chạy cùng `tools/check_report.py` trước khi gửi. Sau mỗi lần dựng PDF phải xem ảnh từng trang mới thêm, vì trang tài liệu tham khảo của slide từng bị trắng mà không có lỗi biên dịch.
- 29/12/2026: người dùng gửi báo cáo cho giáo sư AI, nên bỏ ví dụ sỏi thận và mọi cách nói đời thường, viết lại 1.1, 1.2, 2.1, 2.2 và quy tắc 13. Các thuật ngữ từng bị dịch gượng được trả về tiếng Anh. Quy tắc này thay cho yêu cầu cũ là viết cho người không làm AI.
