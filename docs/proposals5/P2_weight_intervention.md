# P2. Can thiệp vào weight: Read-head delta (RHD)

Ngày: 24/12/2026. Code: `proposals5/p2_weight_intervention.py`. Chưa chạy GPU nào; mọi số về hiệu quả của phương pháp đều chưa có.

## 1. Câu hỏi và kết luận khảo sát

Câu hỏi: mô hình chép đúng dòng cạnh rồi không đọc lại; thành phần nào nên truyền thông tin cạnh, và có nên chỉ sửa đúng chỗ đó không.

Bốn điều rút ra từ tài liệu:
1. Chọn một số ít head hoặc thành phần rồi chỉ huấn luyện ở đó là việc đã có tiền lệ (LoFiT, CCA, Counting Circuits), và không thắng LoRA một cách ổn định. Trong CCA, LoRA hơn CCA trên Gemma-2-2B (0,579 so với 0,525), thua trên Gemma-2-9B (0,850 so với 0,881).
2. Định vị được không có nghĩa là sửa ở đó tốt nhất (Hase và cộng sự, ROME trên GPT-J).
3. Ép attention nhìn đúng chỗ là hướng yếu: trên VLM, định vị tăng tới 12 lần mà hành vi không tăng (2612.03353); trên bài N-back, head đã nhìn đúng đích ở phần lớn câu sai, lỗi nằm ở bước đọc ra (2610.21176). Vì vậy tôi không dùng loss giám sát attention làm lõi.
4. Steering và task vector không đủ tin cậy để làm lõi: AxBench (Gemma-2, điểm steering trung bình) prompt 0,894, LoReFT 0,741, LoRA 0,615, DiffMean 0,239.

Đã loại: ROME, MEMIT (sửa sự kiện đơn lẻ, không phải một phép đọc theo ngữ cảnh); task arithmetic hay trừ adapter "học thuộc khuôn" (chưa thấy bài nào chứng minh tách được phần khuôn khỏi phần suy luận; phải huấn luyện thêm một adapter mà không có tiêu chí biết nó chứa gì); ReFT và steering (lý do 4); chiếu gradient kiểu OPLoRA (chữa quên, không chữa lỗi đọc).

### Bảng bài

Trạng thái: `đã mở` là đã tải toàn văn và đọc đoạn phương pháp cùng kết quả chính; `mở một phần` là đã tải, chỉ đọc tóm tắt và vài đoạn; `tìm kiếm` là chỉ thấy tiêu đề hoặc tóm lược qua công cụ tìm. Venue chỉ ghi khi trang đầu của PDF nêu.

| arXiv | Cơ chế, mô hình | Số chính | Dùng được / cảnh báo | Trạng thái |
|---|---|---|---|---|
| 2512.16914 | CCA: tìm token rẽ sai, chọn head và neuron, chỉ cập nhật chúng; Gemma-2, OLMo-2 (2B đến 13B) | tới +11,4 điểm GSM-Symbolic khi sửa 1,59% thành phần; bản có và không có mask gần nhau | Tiền lệ gần nhất về "định vị rồi sửa đúng chỗ" ở LLM. Cảnh báo: LoRA thắng ở một số mô hình | đã mở |
| 2603.18523 | Khám phá mạch rồi giám sát attention ở các lớp chứa head mạch, LoRA trên projection; VLM 7B, 8B | đếm OOD Qwen2.5-VL 73,48 → 84,83; MMMU 54,89 → 56,33 | Ca dương của "mạch + huấn luyện đúng chỗ", không phải văn bản | đã mở |
| 2406.01563 | LoFiT: chọn 3 đến 10% head, học vector cộng; Gemma-7B, Llama-2 | tác giả báo ngang LoRA trên 7 tác vụ với ít tham số hơn 20 đến 200 lần; chọn head sai tác vụ thì kém | Cần đối chứng head ngẫu nhiên hoặc head của việc khác | đã mở |
| 2402.14811 (ICLR 2024) | Fine-tune tăng cường mạch sẵn có (entity tracking); LLaMA-7B, Goat-7B | cùng một mạch trước và sau; head lấy giá trị tốt lên | Ủng hộ việc chỉ sửa head đọc | đã mở |
| 2301.04213 | So định vị (causal tracing) với sửa (ROME); GPT-J | với phép sửa chính (Error Injection) tracing chỉ giải thích thêm khoảng 0,1% phương sai thành công; các biến thể khác tối đa 3,2% | Bằng chứng chống | đã mở |
| 2612.03353 | Loss KL trên attention; LLaVA-1.5-7B | định vị tới 12 lần, không tăng ổn định ở benchmark, đối chứng đích sai cũng không đổi | Bằng chứng chống loss attention | đã mở |
| 2610.21176 | Đo head N-back ở 15 LLM tới 14B | head nhìn đúng đích ở phần lớn câu sai; làm sắc attention gần như vô ích | Có thể lỗi không nằm ở q/k | đã mở |
| 2610.39649 | Chỉ huấn luyện q/k của lớp chứa head định vị; Qwen3.5-4B | +1,4 đến +1,8 điểm; tắt 4 head đầu mất hơn 13,2 điểm so với tắt ngẫu nhiên | Giám sát attention giúp ít nhưng có | đã mở |
| 2601.09805 | Tăng trọng số attention lúc suy luận cho suy luận logic; Qwen3, OLMo-2, Phi-4 | OLMo-2 32B +2,5 (ProofWriter), +3,0 (LogicalDeduction) | Cần biết span luật lúc infer; RHD không cần | đã mở |
| 2607.18820 | CASE: SFT với CoT phản thực, che attention từ đề tới đáp án; Llama, Qwen | chỉ số trung thực tăng tương đối 37%, độ đúng 74,88 so với 74,80 | Tiền lệ của loss đổi trạng thái | đã mở |
| 2501.17148 | AxBench; Gemma-2 2B, 9B | xem mục 1 | Bằng chứng chống steering | đã mở |
| 2404.15574 | Retrieval head, dưới 5% head; nhiều họ | tắt 20 head lấy: 63,6; tắt 20 ngẫu nhiên: 94,7; CoT phụ thuộc chúng | Đúng loại head cần tìm | đã mở |
| 2605.27824 | Causal mediation trên cặp premise sạch và hỏng, tách head đọc và head quyết định; Llama-3.1-8B, Qwen3, phi-4 | patch khoảng 3% head quyết định khôi phục gần hết chênh lệch logit; head đọc đóng góp ít hơn nhiều, tác giả cho là phân tán và có head dự phòng; tắt head suy luận hại hơn tắt ngẫu nhiên khớp lớp | Cách dựng cặp giống RHD. Cảnh báo trực tiếp: đường đọc có dự phòng, chọn ít head đọc có thể không đủ | đã mở |
| 1804.08199 (EMNLP 2018) | LISA: giám sát một head nhìn cha cú pháp | có parse tốt: hơn +2,5 F1 | Giám sát head bằng đồ thị là ý cũ | đã mở |
| 2505.14685 (ICLR 2026) | Lookback: con trỏ và payload | mô tả cơ chế | Đọc lại trạng thái đi qua QK rồi OV | mở một phần |
| 2311.02262 (ICLR 2024) | PASTA: tăng attention ở ít head lúc suy luận; LLaMA-7B | trung bình +22% | Cần biết token cần nhấn | mở một phần |
| 2212.04089 (ICLR 2023) | Task arithmetic | phủ định vector làm giảm tác vụ đích | Nền của ý trừ adapter | mở một phần |
| 2407.12404 | Độ tin cậy steering vector | có bộ dữ liệu gần 50% đầu vào bị lái ngược | Chống steering | mở một phần |
| 2504.04635 | Steering, function và task vector | giòn theo mô hình và tác vụ | Chống | mở một phần |
| 2311.17030 | Ảo giác diễn giải của patching trên subspace | | Lý do patch theo head nguyên, không học subspace | mở một phần |
| 2307.12976 | Ripple effect của knowledge editing | | Chống editing | mở một phần |
| 2202.05262, 2210.07229 | ROME, MEMIT | | Không hợp: sửa sự kiện | mở một phần |
| 2404.03592 | ReFT | | Thay thế PEFT, không chọn chỗ | mở một phần |
| 2407.07071 | Lookback Lens: tỉ lệ attention vào ngữ cảnh | | Công cụ chẩn đoán | mở một phần |
| 2406.02128 | Iteration head ở transformer nhỏ | | CoT có head chuyên | mở một phần |
| 2410.05459 | CoT làm attention thưa | | Ủng hộ định vị ít head | mở một phần |
| 2608.22332 | Patching tuần tự tìm head hỗ trợ CoT | | Đề xuất LoRA theo head là việc tương lai | mở một phần |
| 2606.15633 | GaLA: thiên lệch attention về nút kề trong đồ thị | | Cần đồ thị lúc infer | mở một phần |
| 2502.06106 | Circuit-tuning | | Tiền lệ cập nhật đồ thị con | mở một phần |
| 2510.13003 | OPLoRA | | Chữa quên | mở một phần |
| 2612.19518 | Pointer head có giám sát, khái quát độ dài | | Kiến trúc riêng, học từ đầu | mở một phần |
| 2505.17073, 2610.32866, 2509.13334, 2603.26410, 2605.10503, 2611.38311, 2509.01363, 2504.10957, 2505.24262, 2604.17078, 2511.16767, 2505.02130, 2604.11087, 2610.34994, 2411.02688 | LoRA theo mạch, trung thực CoT, task vector, attention trên đồ thị | | | tìm kiếm |

Tổng 47 bài tìm thấy; 14 đã mở, 18 mở một phần, 15 chỉ thấy qua tìm kiếm. Các tìm kiếm của lượt này chưa thấy bài nào định vị head bằng cách đổi trạng thái do chính mô hình viết trong một lời giải nhân quả; phạm vi tìm hẹp, không đủ để tuyên bố là mới.

## 2. Phương pháp

### 2.1 Luồng dữ liệu

```
tầng 1   adapter `local` của Round 110 (đông cứng)
định vị  đề (đồ thị E) + "Let ..." + dòng cạnh E   + phần lời giải chung  -> margin m
         đề (đồ thị E) + "Let ..." + dòng cạnh E'  + phần lời giải chung  -> patch từng head
         điểm(l,h) = (z_sạch - z_đổi) . dm/dz   tại đầu vào o_proj, CHỈ ở vị trí cuối (nơi đoán token)
         lấy trung bình đều giữa các loại dòng; chọn k = 32 head; xác nhận bằng exact patching
tầng 2   thêm delta hạng thấp, khởi tạo 0, chỉ ở k head đó
lúc trả lời  đề bài -> mô hình tự viết "Let", dòng cạnh, lời giải, "Answer". Không engine, không đồ thị đưa vào.
```

Đồ thị lúc infer: mô hình tự đọc từ đề và viết ở dòng 2. Giới hạn: đề của mọi phép đo đều nêu quan hệ nhân quả bằng câu; đề không nêu đồ thị chưa được xử lý.

### 2.2 Công thức

m = log p(y_E) - log p(y_E'), với y_E, y_E' là token đầu tiên mà `derive(E)` và `derive(E')` khác nhau sau trạng thái đã viết. Patch chỉ ở vị trí cuối nên hai chuỗi không cần cùng độ dài: dòng method, search và phép thêm, bỏ cạnh đều dùng được. Cái giá: chỉ tìm được head đọc trực tiếp tại token đang đoán, không tìm được head chuyển tiếp thông tin ở các vị trí trước. Điểm được tính riêng cho từng loại dòng (table, method, search, cần ít nhất 8 cặp mỗi loại), lấy trung bình đều, và `heads.json` ghi top theo từng loại.

Định vị chỉ dùng các cặp mà mô hình tầng 1 đang theo đúng cả hai chiều (m > 0 với E, m < 0 với E'), vì head truyền tin chỉ lộ ra khi việc truyền đang chạy; tầng 2 khuếch đại nó cho các câu còn lại. Đây là một giả định, không phải điều đã biết.

Với head h được chọn ở lớp l (x là hidden state, z_h là đầu ra head trước o_proj):

- q_h' = q_h + B^q_{lh} A^q_{lh} x
- đầu ra o_proj' = o_proj(z) + B^o_{lh} A^o_{lh} z_h

B khởi tạo 0. k_proj, v_proj không đổi vì Qwen3-8B và Llama-3.1-8B dùng GQA 32 head trên 8 head khóa, sửa sẽ lan sang head khác. Module: `model.model.layers.{l}.self_attn.q_proj` và `.o_proj`, giống nhau ở hai họ; Qwen3 có thêm `q_norm` sau q_proj nên delta đi qua norm đó. Delta là đường phụ cạnh weight NF4, không ghi vào weight.

L = CE(lời giải của E) + λ CE(lời giải của E'), λ = 1. Ở số hạng thứ hai đề vẫn nêu E, dòng cạnh viết E', loss chỉ tính sau trạng thái đã đổi. Như vậy mô hình học theo trạng thái đã viết, còn việc chép cạnh không bị dạy sai. Trạng thái đổi có hai độ sâu: chỉ dòng cạnh (khác đầu tiên ở bảng Parents) hoặc cả bảng Parents, Children, Descendants (khác ở dòng method hoặc search).

Dữ liệu: `localtrace.train_items` (generator v3 của `synth.py`, 4 đến 6 biến, không trùng đồ thị CLADDER), seed 700 định vị, 800 đo, 900 huấn luyện; cạnh đổi: đảo, bỏ hoặc thêm khi định vị và huấn luyện; chỉ đảo khi đo tỉ lệ theo trạng thái.

### 2.3 Khác IIT của Round 85 và 86 ở đâu

IIT ép một biến trừu tượng (V_set, V_gen) vào một subspace học được tại một token cuối đề, đích là một token yes/no, và mô hình chỉ trả đáp án; loss kẹt ở mức đoán. Ở đây không học subspace hay phép quay, không ghép hidden state của câu khác; can thiệp là văn bản thật trong lời giải, đích là nhiều token mà engine tính chính xác, và patching chỉ dùng để chọn head trước khi huấn luyện, không nằm trong loss. Nguy cơ ảo giác subspace (2311.17030) giảm vì patch nguyên head, nhưng không mất hẳn.

Loss đổi trạng thái tự nó không mới: đó là ý B của khảo sát M và đã được Round 110 để sẵn làm bước sau. Phần RHD thêm chỉ là câu hỏi sửa weight ở đâu.

### 2.4 Quan hệ với Round 110

| Kết quả Round 110 | Việc của RHD |
|---|---|
| local đạt trên 90% E4a và giữ được trên đồ thị lớn | Không chạy trên back-door Qwen. Chỉ còn đáng làm cho Llama hoặc loại câu khác, sau khi cổng G1 thấy còn khoảng trống |
| local trên 81 và dưới 90, hoặc yếu trên đồ thị lớn | Chạy pilot. Arm `full_swap` gần với đối lập mức bước đã đăng ký (khác: ở đây dùng CE trên lời giải của E', không phạt chuỗi bị loại); RHD bổ sung arm "chỉ ở head đọc" |
| cả hai dạng không quá 81 | Đóng theo luật đã đăng ký, không dùng RHD để cứu |

Lợi thế có thể có so với Round 110: ít tham số hơn khoảng 20 lần khi học thêm khả năng theo trạng thái, nên có thể ít quên hơn. Chưa đo; code hiện không chấm CLADDER toàn bộ.

### 2.5 Chi phí

Tham số thêm với k = 32, r = 8: mỗi head 2 × 8 × (4096 + 128) = 67 584, tổng khoảng 2,16 triệu ở cả hai mô hình. LoRA r16 trên bảy loại projection của Qwen3-8B khoảng 43,6 triệu.

Bộ nhớ (ước lượng, chưa đo): NF4 8B khoảng 5 đến 6 GB, huấn luyện có gradient checkpointing như Round 110; định vị dùng tiền tố ngắn, không checkpoint, vài GB.

Giờ T4 (ước lượng, chưa đo; `sel_plain` nhận gấp đôi số câu vì mỗi câu chỉ tốn một lần forward): tầng 1 dùng lại adapter Round 110 qua `kernel_sources`, cần kiểm output kernel có thư mục `adapter`; nếu không có thì thêm khoảng 1 giờ. Mỗi arm: định vị 10 phút, tầng 2 tối đa 0,7 giờ, sinh 520 câu khoảng 30 phút, tổng khoảng 1,3 giờ. Kernel 1: `sel_swap` và `rand_swap` trên hai GPU. Kernel 2, chỉ khi qua H-2: `sel_plain` và `full_swap`.

### 2.6 Đối chứng và ablation (cùng dữ liệu, cùng số bước)

| Arm | Kiểm điều gì |
|---|---|
| tầng 1 (Round 110) | nền |
| `sel_swap` | phương pháp |
| `rand_swap`: head ngẫu nhiên, cùng số mỗi lớp | việc định vị có ý nghĩa không; arm quyết định |
| `sel_plain`: không có loss đổi trạng thái, số câu gấp đôi để cùng số lần forward | loss đổi có cần không |
| `full_swap`: LoRA tầng 1 học tiếp cùng loss | giới hạn chỗ sửa có mất gì không |

Loss KL attention chỉ là ablation để ngỏ, chưa viết trong code.

### 2.7 Cổng và ngưỡng đăng ký trước

**G0, CPU, đã chạy trên output trace-v3 đã lưu (Round 85).** Câu hỏi: lỗi là không đọc cạnh hay không liệt kê được đường. Kết quả: trên CLADDER 157 lời giải có 14 dòng đường sai, 13 là bỏ sót và danh sách còn lại trùng danh sách đúng của một đồ thị khác một cạnh; trên synth_val 39 dòng sai, 23 trùng đồ thị khác một cạnh, 16 không. Cổng này **không phân biệt được**: bỏ sót đường gần như tự động trùng với đồ thị bỏ một cạnh. Nó không ủng hộ cũng không bác giả thuyết đọc cạnh. Script ở thư mục nháp, không lưu vào repo.

**G1, chỉ forward, đầu kernel.** `follow_stats` của tầng 1 trên 200 cặp, tách theo loại dòng. Nếu tỉ lệ theo đúng cả hai chiều đã từ 90% ở mọi loại dòng: không huấn luyện, hướng bị bác cho bài này (`run()` tự dừng; `--force` để bỏ qua). Lỗi ở dòng Parents là lỗi đọc cạnh; Parents đúng mà dòng search sai là lỗi chạy hàng đợi.

**G2, định vị.** Cần ít nhất 20 cặp mô hình theo đúng; độ trùng top 32 giữa hai nửa dữ liệu ít nhất 0,5; exact patching dương ở ít nhất hai phần ba head được chọn. Không đạt thì dừng. Code ghi các số này vào `heads.json` và tự dừng khi không đạt.

Giả thuyết:
- H-1: `sel_swap` tăng tỉ lệ theo trạng thái ít nhất 10 điểm ở loại dòng mà tầng 1 dưới 90%.
- H-2: `sel_swap` trừ `rand_swap` trên cặp E4a ít nhất +5, cận dưới bootstrap theo story lớn hơn 0, cùng dấu trên đồ thị lớn. Không đạt: bác tuyên bố định vị.
- H-3: `sel_swap` trừ tầng 1 ít nhất +5 trên E4a hoặc +10 trên đồ thị lớn.
- H-4: `sel_swap` hơn `sel_plain`.
- H-5 (mô tả): `sel_swap` kém `full_swap` không quá 2 điểm.

Một seed và 200 cặp chỉ quyết định có chi tiếp hay không. Sai số chuẩn của một tỉ lệ cặp quanh 0,8 với 200 cặp khoảng 2,8 điểm nếu độc lập, lớn hơn khi có cụm story, nên chênh 5 điểm có công suất thấp.

## 3. Ba lý do lớn nhất khiến nó thất bại

1. Lỗi không nằm ở việc đọc dòng cạnh. Liệt kê đường hỏng 4 → 100% theo số đường cũng khớp với lỗi chạy thuật toán; định dạng local có thể đã xóa hết phần lỗi đọc; hoặc head đã nhìn đúng và lỗi ở bước đọc ra hay MLP (2610.21176) mà delta q, o không chạm tới đủ.
2. Định vị không chỉ ra chỗ sửa (2301.04213; CCA thua LoRA ở một số mô hình; head dự phòng). Khi đó `rand_swap` ngang `sel_swap`.
3. Đường đọc phân tán hoặc đi vòng. 2605.27824 thấy head đọc có dự phòng nên chọn ít head không đủ; patch ở vị trí cuối còn bỏ sót head chuyển tiếp ở vị trí trước (ví dụ head ghép tên biến ở đầu dòng rồi head khác mới lấy). Loại dòng nào mô hình không theo đúng được cặp nào thì cũng không định vị được cho loại đó.

## 4. Tính mới

Thấp đến vừa. Đã có: chọn head hoặc mạch rồi chỉ sửa đó (CCA, LoFiT, Counting Circuits), giám sát head theo đồ thị (LISA), SFT với trạng thái phản thực (CASE). Chỗ có thể nói: định vị và huấn luyện đầu đọc bằng cách đổi trạng thái trung gian do mô hình tự viết, với phần tiếp theo đúng do engine tính, trong suy luận nhân quả, kèm đối chứng head ngẫu nhiên. Không tuyên bố thuật toán mới.

## 5. Tự chấm

| Tiêu chí | Điểm | Lý do |
|---|---|---|
| Khả thi | 4 | Chỉ thêm khoảng 2 triệu tham số trên adapter đã có, không RL, nhưng chưa chạy trên mô hình thật |
| Tính mới | 2 | Mỗi thành phần đều có tiền lệ gần |
| Tổng quát | 3 | Áp được cho mọi lời giải từng dòng có trạng thái đổi được và cả hai họ, nhưng head phải định vị lại cho mỗi mô hình và mỗi loại câu chưa thử |
| Thực tế | 2 | Đề phải nêu đồ thị, mà khi đó engine rẻ hơn |

## 6. Selftest (đầu ra thật, CPU, mô hình ngẫu nhiên 3 lớp, hidden 64)

`OMP_NUM_THREADS=1 python proposals5/p2_weight_intervention.py --selftest`

```
== qwen3
 [ok] zero-initialised delta: logits identical to the base model
 [ok] trained-size delta changes logits (max 0.655); disabled: identical again
 [ok] q_proj: only the rows of the selected head move; o_proj: no effect when that head is silent
 [ok] KV-cached decoding with the hooks equals the full forward
 [ok] gradient reaches all 1280 new parameters and no frozen one
 [ok] localisation ranks the planted head (1, 1) first; attribution vs exact patching r=1.000
 [ok] state swap flips the output, held-out both-directions rate: selected 0.05 -> 1.00; random same-layer head 0.05 -> 0.00 (toy, not evidence for the method)
== llama
 [ok] zero-initialised delta: logits identical to the base model
 [ok] trained-size delta changes logits (max 0.713); disabled: identical again
 [ok] q_proj: only the rows of the selected head move; o_proj: no effect when that head is silent
 [ok] KV-cached decoding with the hooks equals the full forward
 [ok] gradient reaches all 1280 new parameters and no frozen one
 [ok] localisation ranks the planted head (1, 1) first; attribution vs exact patching r=1.000
 [ok] state swap flips the output, held-out both-directions rate: selected 0.05 -> 1.00; random same-layer head 0.05 -> 0.00 (toy, not evidence for the method)
== derivation data (hgcd.localtrace, character tokenizer)
 [ok] 60 reversed-edge pairs: equal length, continuation equals derive(E'); first differing line {'table': 60}; answer unchanged in 46
 [ok] state = edges + tables (cut=3): first differing line {'method': 13, 'search': 31}; equal length 5/44, all usable with last-position patching
 [ok] kind='any' yields all three edge changes {'remove': 33, 'add': 66, 'reverse': 25}; patching runs on a pair of unequal length 248 vs 254
 [ok] stage-2 loss on a real derivation: 9.683 (ln 128 = 4.852)
SELFTEST PASSED in 36.8 s
```

Đọc đúng mức: phép thử "head cài sẵn" và "đổi trạng thái thì đầu ra đổi" chỉ chứng minh code patching và delta hoạt động. Head chính trong toy được tôi cố ý làm thành đường truyền duy nhất, nên head ngẫu nhiên không học được là do cách dựng, không phải bằng chứng cho phương pháp. Phải dùng tốc độ học 0,1 trong toy; tốc độ 0,03 đủ cho Qwen3 toy nhưng không đủ cho Llama toy. Loss 9,68 lớn hơn ln 128 vì mô hình chưa huấn luyện.

Kiểm thêm ngoài selftest: trên mô hình tí hon bọc peft, hook tìm đúng module, delta khởi tạo 0 cho logit trùng, `train_stage2` chạy được với gradient checkpointing.

## 7. Chưa kiểm được

- `run()` chưa chạy lần nào, kể cả trên mô hình tí hon (selftest chỉ kiểm các hàm mà nó gọi): tải NF4, nạp adapter bằng PeftModel, định vị bằng autograd fp16 qua lớp 4 bit (có thể underflow), sinh và chấm.
- Kernel Round 110 có giữ adapter hay không.
- Tốc độ học 3e-4, k = 32, r = 8, số giờ và bộ nhớ T4.
- Số cặp theo đúng mỗi loại dòng trên mô hình thật; GradScaler và hệ số nhân gradient 1024 chưa thử trên GPU.
- Chưa có bootstrap theo story và chấm CLADDER toàn bộ trong code.
