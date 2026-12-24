# P3: thêm một phần phụ có học vào mô hình (24/12/2026)

Code: `proposals5/p3_extra_module.py`. Chưa chạy GPU, chưa tải mô hình thật, chưa commit.

## 0. Trả lời ngắn
Đề xuất **bộ nhớ khe theo biến có truyền tin lặp** (variable-slot memory). Một module nhỏ đọc hidden state tại các token mà mô hình vừa tự viết (tên biến, dòng cạnh, dòng tập hiệu chỉnh), dựng một khe cho mỗi biến và một ma trận kề mềm, chạy T vòng truyền tin dùng chung trọng số, rồi để các token viết sau đọc lại qua gated cross-attention khởi tạo bằng 0.

Ba điều phải nói trước.
1. Thiết kế gated cross-attention cộng neural algorithmic reasoner **đã có** ở TransNAR (2406.09308). Khác biệt có thể có: đồ thị lấy từ chính các dòng mô hình viết, không cần đưa biểu diễn đồ thị vào; áp cho định danh nhân quả.
2. Cổng CPU **hỏng ở cấu hình đăng ký đầu tiên**, qua sau một lần sửa dữ liệu train (mục 5). Cổng dùng ma trận kề vàng nên chỉ là cận trên.
3. Core học đủ tốt để một mình nó trả lời đúng. Vậy đây là một **bộ suy luận học được nằm trong mô hình**, không phải bằng chứng LLM tự suy luận. Nếu người dùng coi đó vẫn là "engine", hướng này không đạt yêu cầu.

## 1. Đồ thị lấy từ đâu lúc infer
Mô hình tự đọc đề và viết ba dòng: `Let X = ...`, dòng cạnh, `Adjust: 1=V2; 2=none`. Module chỉ đọc hidden state của ba dòng này. Đường dùng tới đề không nêu đồ thị rõ ràng phụ thuộc hoàn toàn vào việc viết đúng dòng cạnh, và phần này module không giúp. Round 109 cho thấy đọc văn bản tự do chưa giải được. Đây là giới hạn.

## 2. Khảo sát
Tìm được khoảng 70 bài qua 14 lượt tìm kiếm. Tải toàn văn 26 bài. Mức A là đã đọc đoạn phương pháp hoặc bảng kết quả chính (đọc theo đoạn, không đọc trọn bài). Mức B là đã tải nhưng chỉ đọc tóm tắt và vài đoạn. Venue chỉ ghi khi kết quả tìm kiếm nêu; chưa kiểm trên trang gốc. Một mã tải nhầm (2311.05845 là Tamil-LLaMA) không được tính.

### 2.1 Mức A (14 bài)
| arXiv, venue | Cơ chế, mô hình | Số liệu chính đã thấy | Dùng được / cảnh báo |
|---|---|---|---|
| 2406.09308 TransNAR (workshop CVPR 2024) | Chinchilla 70M, 6 lớp; NAR Triplet-GMPNN huấn luyện trước rồi đóng băng; gated cross-attention kiểu Flamingo; CLRS-Text | Hơn Transformer cả trong và ngoài phân phối, một số họ thuật toán hơn trên 20 điểm ở cỡ lớn hơn | Tiền lệ gần nhất. **Cần đồ thị đầu vào**, chính bài nêu là giới hạn. Họ tìm kiếm chỉ số không cải thiện |
| 2204.14198 Flamingo | Chèn lớp cross-attention có cổng tanh khởi tạo 0 vào LM đóng băng | Bảng ablation: dạng gated xattn-dense hơn vanilla xattn và grafting | Lấy cổng 0 để lúc đầu trùng mô hình gốc |
| 2402.05862 GraphToken | GNN mã hóa đồ thị thành token, LLM đóng băng, GraphQA | Tăng tới 73 điểm so với prompting; không encoder nào thắng mọi task | Encoder có học giúp được khi LLM đóng băng. So với LoRA thì không rõ |
| 2402.07630 G-Retriever | GNN soft prompt cộng đồ thị dạng chữ, Llama2-7B | Ablation WebQSP: bỏ graph encoder Hit@1 còn 54,62 (giảm 22,5%), bỏ chữ còn 56,96 | Bị bài dưới phản bác |
| 2610.31572 Token collapse (2026) | Can thiệp lên graph token của G-Retriever | Token gần như không đổi theo đầu vào; một prompt hằng không nhìn đồ thị đạt 85,56 / 81,40 / 71,25 so với 85,56 / 81,35 / 70,33 của token thật | **Bằng chứng chống mạnh nhất.** Bắt buộc có đối chứng đổi nội dung bộ nhớ |
| 2310.05845 GraphLLM | Graph transformer làm prefix cho LLaMA2-7B và 13B | Đếm cấu trúc con 0,999 so với LoRA 0,50 đến 0,54 | Module học thuật toán đồ thị hơn LoRA trên cỡ nhỏ; nhận đồ thị sẵn |
| 2511.16767 (LoG 2025) | So template chữ và GNN adapter trên đồ thị có văn bản | Trên Shool, MLP 90,17 so với GCN 67,87; trên Cora hai bên ngang nhau (87,09 và 87,64) | Message passing có thể làm hại do over-smoothing |
| 2605.10247 GTLM (2026) | Bias attention theo đồ thị, thêm 0,015% tham số, cộng LoRA | Bảng GraphQA hơn GraphToken ở nhiều task; độ chính xác giữ nguyên tới 64k token | Thuộc hướng của agent khác (bias attention) |
| 2610.27439 GREG (2026) | GNN cộng graph transformer làm positional encoding, post-fusion vào hidden state, train chung với LoRA | Train tối đa 440 nút, thử tới 2000 nút; bài nói giữ được hơn bản chữ, đồng thời ghi mọi mô hình đều giảm dần ở các task phụ thuộc độ dài; bền hơn với đổi tên nút | GNN trong LLM cho khái quát cỡ. Đồ thị cho sẵn |
| 2602.00015 G-MemLLM (2026) | LLM đóng băng cộng memory slot cập nhật kiểu GRU, tới Llama-3.1-8B | ZsRE 55,63 lên 63,03; HotpotQA tăng vài điểm | Khe nhớ gắn được vào 8B; khe không gắn với thực thể nào |
| 2502.06049 LM2 (2025) | Memory module cross-attention có cổng, mô hình 1,7B | Hơn RMT trên BABILong; MMLU 28,0 lên 29,4 | Memory không nhất thiết làm hại năng lực chung |
| 2508.17971 LLM-NAR (2025) | NAR huấn luyện trước cộng cross-attention với LLM cho multi-agent path finding | Bảng số bước trung bình: LLM-NAR thấp hơn (tốt hơn) các LLM thuần; bảng tỷ lệ thành công tôi chưa đọc được hàng của phương pháp | Ghép NAR với LLM đã có ở ứng dụng khác |
| 2511.10234 Lost in Serialization | Fine-tune LLM suy luận đồ thị, đổi nhãn nút, cạnh, cú pháp | Post-training giảm nhạy với nhãn nhưng có thể tăng nhạy với định dạng; task mới không khái quát ổn | Lý do muốn một core bất biến hoán vị |
| 2605.03514 GTokenLLM (2026) | Đổi chỉ dẫn để thử 6 mô hình graph-token | Nhiều mô hình không hiểu đầy đủ graph token và dựa nhiều vào chữ | Phải đo xem LM có dùng bộ nhớ không |

### 2.2 Mức B (12 bài)
2402.08170 LLaGA (graph token và projector, Vicuna-7B); 2310.04560 Talk like a Graph (cách viết đồ thị thành chữ đổi độ chính xác 4,8 đến 61,8%); 2205.15659 CLRS (hint theo từng bước, max aggregation); 2209.11142 Generalist NAL (một processor chung, cổng cập nhật, triplet); 2501.00663 Titans; 2207.06881 Recurrent Memory Transformer; 2505.10571 Latent State Persistence (LLM khó giữ trạng thái không viết ra); 2410.22597 MAGMA (bước trung gian giúp fine-tune); 2602.14814 State-tracking from code (linear RNN theo được trạng thái, Transformer không khái quát); 2412.06769 Coconut; 2406.04229 CLRS-Text; 2503.02854 (How) Do LMs Track State.

### 2.3 Chỉ thấy qua tìm kiếm
2402.10359, 2604.12503, 2508.10115, 2305.10037, 2509.24260, 2606.00559, 2409.17906, 2307.00337, 2410.15939, 2508.12495, 2603.10377, 2509.18868, 2511.10457, 2604.02029, 2606.08644, 2604.21139, 2306.09459, 2603.03355, 2605.27686, 2602.24281, 2508.10824, 2606.09484, 2603.14937, 2601.17593, 2510.08613, 2608.00542, 2606.03712, 2604.00342, 2510.22031, 2407.07612, 2302.10258, 2605.05438, 2602.21442, 2506.15758, 2505.21749, 2605.07755, 2509.22284, 2601.04996, 2404.03441, 2509.24210, 2410.23884, 2303.05279, và "My Graph Doesn't Help!" (trang NeurIPS 2026, không thấy mã arXiv; theo tóm tắt tìm kiếm, thêm cấu trúc nhân quả làm giảm độ đúng ở phần khó của CausalProbe).

### 2.4 Kết luận khảo sát
- Graph encoder **không tự động hơn đồ thị dạng chữ**. Khi đồ thị đã có trong đề, token đồ thị dễ bị bỏ qua (2610.31572, 2605.03514, 2511.16767). Giá trị của module chỉ có thể nằm ở **tính toán lặp** mà chữ không ép được, không phải ở "mã hóa đồ thị".
- Bằng chứng ủng hộ tính toán lặp: TransNAR, GraphLLM, GREG khái quát theo cỡ tốt hơn bản chữ. Cả ba đều được cho đồ thị sẵn.
- Trong phạm vi tìm này chưa thấy bài nào dựng đầu vào cho reasoner từ các dòng mô hình tự viết rồi ghi ngược vào cùng lượt sinh. Phạm vi hẹp, chưa đủ để tuyên bố là mới.

## 3. Phương pháp

### 3.1 Luồng dữ liệu
```
đề bài -> LM viết:  Let X=..; V1=..; Y=..        \
                    V1->X,V1->Y,X->Y              } hidden state lớp L_r
                    Adjust: 1=V1; 2=none         /
                          |
      READ   c_v = trung bình P(h) tại các lần nhắc biến v
             A[u,v] = sigmoid( max_{m là lần nhắc v ở dòng cạnh} f(T h_m, S c_u) )
             vai trò X, Y từ c_v;  Z_k = attention từ cuối mệnh đề k lên các khe
      CORE   T = 2n+2 vòng, một lần cho mỗi method k
             f_v = max_u A[u,v] * M_f(s_u, s_v);   b_u = max_v A[u,v] * M_b(s_v, s_u)
             s_v <- LayerNorm(GRU([f_v, b_v, h0_v], s_v))
      BỘ NHỚ 2n vector  m_{k,v} = W[s_v^T(k), c_v, onehot(k)]
      WRITE  ở lớp L_w, chỉ cho vị trí từ token ranh giới trở đi:
             h <- h + tanh(g) * CrossAttn(LN(h), m),   g = 0 lúc khởi tạo
                          |
      LM viết tiếp: các dòng suy luận (định dạng `line` của Round 110) và đáp án
```
Core không nhận nội dung khe (đầu vào nội dung là 0), chỉ nhận vai trò và A. Nhờ đó core đúng là core đã qua cổng CPU và không phụ thuộc tên biến.

### 3.2 Chỗ gắn
`model.model` (pre-hook lấy `input_ids`), đọc ở `model.model.layers[L_r]`, ghi ở `model.model.layers[L_w]`. Tên giống nhau ở `Qwen3ForCausalLM` và `LlamaForCausalLM`. Mặc định L_r = một nửa số lớp, L_w = 5/8 và 3/4. Chạy được với cache, left padding, `generate`, gradient checkpointing.

### 3.3 Loss
L = L_LM + λ [ BCE(A, A*) + BCE(vai trò) + 0,5 CE(Z) + BCE(hint từng vòng) + BCE(valid) ], λ = 0,5.

Hint là trạng thái đạt tới theo từng vòng (đi lên, đi xuống, tổ tiên của Z, hậu duệ của X), do hàm `teacher` sinh. `teacher` khớp `backdoor_valid` trên 1500 trường hợp ngẫu nhiên.

### 3.4 Ranh giới với engine luật
- Mã suy luận không có luật d-separation. Chỉ có: truyền tin theo hai chiều cạnh và max. Đây là inductive bias, và phải gọi đúng tên như vậy.
- Luật đi vào trọng số qua hint lúc huấn luyện. Nói đúng: engine dạy một mạng nhỏ, mạng đó chạy lúc infer.
- Ablation để chứng minh phần học và phần cạnh có tác dụng: `frozencore` (core ngẫu nhiên đóng băng), `t0` (không lặp), `noedge` (A = 0, cùng tham số), `shuffled` (hoán vị mới cho mỗi mẫu), `nomodule` (cổng 0, không loss phụ), `nowrite` (có loss phụ nhưng LM không đọc bộ nhớ, tách tác dụng của giám sát lên LoRA).
- Đo dùng hay không dùng: giữ nguyên chữ, nội dung khe và vai trò của câu gốc, chỉ thay ma trận kề đưa vào core bằng cạnh của câu đổi cạnh (ánh xạ theo tên biến), xem đáp án có đi theo không (`swap_follows_partner`, kèm số câu `swap_n`). Ánh xạ đã kiểm trên 300 câu E4a. Đây là phép đo, không phải huấn luyện IIT.
- Đo module một mình: đáp án từ head `valid` được ghi cạnh đáp án của LM (`module_alone_acc`, `lm_equals_module`).

### 3.5 Vì sao lần này khác trace_aux và probe
- `trace_aux` (Round 83) là một đầu tuyến tính chỉ đọc ở một token của đề; kết quả của nó không quay lại forward pass. Ở đây trạng thái được giám sát chính là thứ LM đọc.
- Probe (Round 71: 63,4 so với bộ phân loại bề mặt 75,4; kiểm tra theo đồ thị mới rơi về mức đoán) đòi hidden state **đã chứa phán quyết toàn cục**. Ở đây chỉ đòi hidden state chứa **sự kiện cục bộ** "token này đứng sau u->", còn tính toán do core làm. Đây vẫn là giả thuyết; `edge_read_exact` là cổng GPU đầu tiên.
- Khác IIT: không ép can thiệp lên không gian con của LM.

### 3.6 So với Round 110
Round 110 bắt LM viết toàn bộ tính toán ra chữ (dạng local dài gấp khoảng hai lần). P3 đặt tính toán lặp trong trọng số, chuỗi viết ra ngắn như dạng line cộng một dòng `Adjust`. Chỗ có thể hơn: đồ thị lớn. Nếu local đã đạt trên 90 ở E4a và giữ được trên đồ thị lớn thì P3 không đáng làm.

### 3.7 Dữ liệu, tham số, tài nguyên
- Dữ liệu LM: `localtrace.train_items(1600, 100, pairs=True, "line")` (sinh từ `synth.py`), thêm dòng `Adjust` bằng `trace_with_adjust`.
- Core: train trước trên CPU với đồ thị 4 đến 6 biến không đồng cấu CLADDER, khoảng 3000 bước, rồi nạp vào pilot với lr 2e-5.
- Tham số thêm cho hidden 4096, d = 48, hai lớp ghi: **1 476 250**, trong đó core 51 797. Cộng LoRA r16 như Round 110.
- Bộ nhớ: khoảng 6 MB trọng số fp32 và trạng thái AdamW tương ứng; không đáng kể so với 8B 4 bit.
- Giờ T4 (ước lượng, chưa đo): mỗi arm trên một T4, train khoảng 1 giờ theo mức của Round 85, eval hai lượt sinh (thật và đổi cạnh) khoảng 1 giờ với bs 16. Sát trần 2 giờ; nếu quá thì bỏ lượt đổi cạnh trên tập `big`. Phụ phí hook trong vòng sinh chưa đo.
- Chia giai đoạn. Giai đoạn 1: một kernel khoảng 2 giờ, `full` và `nomodule`, mỗi arm một T4 (đặt `CUDA_VISIBLE_DEVICES`), quyết định G1 và H-P3a. Giai đoạn 2, chỉ khi giai đoạn 1 qua: `noedge`, `shuffled`, `t0`, `nowrite`, hai kernel. `frozencore` là tùy chọn. Tổng tối đa khoảng 6 giờ kernel.
- Công thức train của `pilot` theo `distill.train` (dropout 0,05, warmup và cosine). Vẫn khác Round 110 ở loss phụ, lr riêng cho module và dòng `Adjust`, nên H-P3c là so giữa hai phương pháp, không phải cùng công thức.

## 4. Selftest (chạy thật, Qwen3Config và LlamaConfig 3 lớp, hidden 64)
```
[A] teacher final labels = backdoor_valid on 1500 random graph/set cases (4 to 10 variables)
[A2] with rounds=0 the verdict labels given to the loss are still backdoor_valid: [0.0, 0.0]
[A3] swapped edges give the partner's gold label on 300 E4a questions; 0 skipped (different variable sets)
[B1] a change at node 0 reaches node k of a chain exactly from round k on
[B2] relabelling the variables permutes the node states and leaves the verdict unchanged
[Qwen3 1] gates at 0: logits identical to the base model (memory computed, 6 slots x methods)
[Qwen3 2] gates open: unchanged before the boundary token, changed from it on; editing a later token leaves earlier logits
[Qwen3 3] flipping one edge (same tokens): memory diff 0.028, logit diff 0.0054; with T=0 the flip has no effect
[Qwen3 4] token-by-token cached decoding equals the full forward for a left-padded batch (max logit gap 3.0e-07)
[Qwen3 4b] model.generate with the hooks equals the full forward (max logit gap 3.0e-07)
[Qwen3 5] at gate 0 only the gates get an LM gradient; with open gates the LM loss reaches reader, core and writer; frozen LM gets none
[Qwen3 6] with the hint/edge loss, gradients under gradient checkpointing equal those without it (max gap 0.0e+00)
[Qwen3 7] hooks removed: the base model is bit-identical
[Llama 1] gates at 0: logits identical to the base model (memory computed, 6 slots x methods)
[Llama 2] gates open: unchanged before the boundary token, changed from it on; editing a later token leaves earlier logits
[Llama 3] flipping one edge (same tokens): memory diff 0.028, logit diff 0.0051; with T=0 the flip has no effect
[Llama 4] token-by-token cached decoding equals the full forward for a left-padded batch (max logit gap 4.2e-07)
[Llama 4b] model.generate with the hooks equals the full forward (max logit gap 4.2e-07)
[Llama 5] at gate 0 only the gates get an LM gradient; with open gates the LM loss reaches reader, core and writer; frozen LM gets none
[Llama 6] with the hint/edge loss, gradients under gradient checkpointing equal those without it (max gap 0.0e+00)
[Llama 7] hooks removed: the base model is bit-identical
added parameters for hidden 4096, d 48, two write layers: 1476250 of which core: 51797
SELFTEST PASSED in 1.3 s
```

## 5. Cổng CPU của core (ma trận kề vàng, không có LLM)
Ngưỡng ghi trong file trước lần chạy đầu: pair accuracy E4a ≥ 0,95 và đồ thị 7 đến 10 biến ≥ 0,90.

| Lần | Dữ liệu train core | Bước | Tập đánh giá | E4a pair | Lớn pair | Kết quả |
|---|---|---|---|---|---|---|
| 1 | `synth.random_graph` (Y không gây X); lỗi của tôi: chưa loại đồ thị CLADDER | 581 | E4a 0-149, big 4242 | 0,9267 | 0,7267 | hỏng |
| 2 | như trên, đã loại đồ thị CLADDER | 2566 | như trên | 0,9267 | 0,7867 | hỏng |
| 3, seed 0 | thêm đồ thị Y gây X (sửa 1) | 3033 | xác nhận: E4a 150-499, big 777 | 1,000 | 1,000 | qua |
| 3, seed 1 | như trên | 3079 | như trên | 1,000 | 0,990 | qua |
| 3, seed 2 | như trên | 2888 | như trên | 1,000 | 0,995 | qua |

(Trong đầu ra JSON của lệnh, khóa `e4a_dev` ở lần 3 chứa số của E4a 150-499.)

**Chẩn đoán lần 2.** Toàn bộ lỗi (15/15 trên E4a, 47/47 trên đồ thị lớn) nằm ở đồ thị có đường Y tới X. Bộ sinh train loại hẳn loại này, còn phép đổi cạnh tạo ra nó. Trên các đồ thị còn lại, cỡ 3 đến 10, core đúng 100% từng method. Vậy không phải lỗi khái quát theo cỡ.

**Sửa một lần (khai báo).** Cho phép đồ thị có Y gây X trong tập train của core. Ngưỡng giữ nguyên. Đánh giá trên tập mới: E4a 150-499 và `big_pairs` seed 777. Không đụng cặp 1000-1414 hay `big_sealed_r110`.

**Độ sạch của E4a.** Tập train của core chỉ loại đồ thị đồng cấu CLADDER. Đồ thị E4a đã đổi cạnh có từ 4 biến trở lên có thể trùng với đồ thị trong tập train, nên 1,000 trên E4a không phải thuần độ đúng trên đồ thị mới. Bằng chứng khái quát sạch là tập 7 đến 10 biến (0,990 đến 1,000).

Điều kết quả này **không** nói: không nói gì về đọc cạnh từ hidden state thật. Đường `--no_yx` tái hiện lần 2.

## 6. Đối chứng, ngưỡng đăng ký, luật đọc
Mọi arm cùng 1600 câu, cùng số bước, cùng dòng `Adjust`, Qwen3-8B 4 bit, E4a 0-149, 60 cặp lớn seed 9001.

- G1 (cổng đọc): `edge_read_exact` ≥ 0,90 trên E4a và ≥ 0,80 trên tập lớn. Hỏng thì đóng.
- H-P3a: pair(full) trừ pair(nomodule) ≥ +10 trên E4a, cận dưới bootstrap theo cụm truyện > 0.
- H-P3b: pair(full) trừ max(noedge, shuffled, t0) ≥ +10.
- H-P3c: so với local của Round 110: không kém quá 5 trên E4a và hơn ít nhất 10 trên tập lớn.
- H-P3d: `swap_follows_partner` ≥ 0,70. Dưới mức này thì LM không dùng bộ nhớ, dù độ đúng tăng.
- Bác bỏ: pair(full) ≤ 81 trên E4a.
- Cách báo cáo: nếu `lm_equals_module` ≥ 0,98 và module một mình không kém full thì ghi là "neural engine trong mô hình, LM chỉ đọc và thuật lại", không ghi là LLM tự suy luận.

Chạy (chưa chạy): `--pilot --model Qwen/Qwen3-8B --load_in_4bit --arm full --core gate.pt --outdir out`. File `gate.pt` tạo bằng các lệnh `--gate --ckpt` (không commit).

Llama-3.1-8B và tập niêm phong chỉ chạy khi G1 và H-P3a đến d đều qua.

## 7. Ba lý do lớn nhất có thể thất bại
1. **LM chỉ chuyển lời module.** Khi đó thắng về số liệu nhưng thua mục tiêu "LLM tự suy luận", và bài so công bằng trở thành bộ đọc cộng engine (98 đến 99), khó vượt.
2. **LM bỏ qua bộ nhớ.** Đồ thị đã nằm trong ngữ cảnh, LoRA tìm được đường tắt bằng chữ, cổng ở gần 0. Token collapse (2610.31572) cho thấy điều này xảy ra thật.
3. **Đọc cạnh không chuyển sang cách viết thật.** Hidden state tại token tên biến có thể không đủ tách "u->" khi tên bị tách nhiều token, khi fp16, hoặc khi mô hình viết khác khuôn; dòng sai khuôn thì không có bộ nhớ nào.

## 8. Tính mới, tổng quát, giới hạn
- Từng phần đều có tiền lệ: kiến trúc ghép (TransNAR, LLM-NAR), GNN trong LLM cho khái quát cỡ (GREG), memory slot (G-MemLLM, LM2), hint theo bước (CLRS). Không tuyên bố thuật toán mới. Nhiều nhất là "áp dụng, với đầu vào lấy từ chữ mô hình tự viết".
- Hint hiện chỉ cho back-door. Loại câu khác cần hint riêng (kiểu đa task của Generalist NAL) hoặc không có giám sát.
- Khái quát cỡ mới được chứng minh cho core với đồ thị vàng.

## 9. Tự chấm
- Khả thi 3/5: cơ chế chạy đúng trên mô hình cỡ nhỏ và core qua cổng sau một lần sửa, nhưng phần đọc và dùng trên mô hình thật chưa thử.
- Tính mới 2/5: gần TransNAR.
- Tổng quát 3/5: core bất biến hoán vị và giữ được cỡ, nhưng chỉ một loại câu và phụ thuộc định dạng ba dòng.
- Thực tế 2/5: khi đồ thị nêu sẵn thì engine rẻ hơn, khi không nêu thì module không giúp phần khó.

## 10. Chưa kiểm được
Tokenizer thật (ánh xạ ký hiệu sang token theo ký tự, token byte với chữ không phải ASCII); đọc cạnh từ hidden state thật; bitsandbytes 4 bit và fp16 autocast; hai GPU với `device_map`; PEFT bọc ngoài (hàm `pilot` chưa chạy lần nào); thời gian và bộ nhớ thật; beam search không hỗ trợ.
