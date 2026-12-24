# P5. DAG là số, cộng vào weight của mô hình (24/12/2026)

## 0. Kết luận trước
Cơ chế chọn là **fast weight cộng theo từng cạnh** (per-edge fast weights): mỗi cạnh mô hình đã viết thêm một số hạng hạng thấp vào khối MLP của vài lớp, khóa là trạng thái ẩn của tên biến trong văn bản. Code chạy được và qua selftest trên Qwen3 và Llama cỡ nhỏ. Chưa chạy trên mô hình thật.

Ba điều phải biết trước khi xin GPU:
1. **Giả thuyết "cộng theo cạnh thì tổ hợp được, một mã chung thì không" không được thí nghiệm nhỏ ủng hộ.** Trên 1000 đồ thị 5 đỉnh chưa gặp, hypernetwork một mã cho cả đồ thị cũng đạt 1,000 (per-edge 0,990). Per-edge chỉ hơn khi số đồ thị huấn luyện rất ít (30 đồ thị: 0,412 so với 0,214). Huấn luyện của ta có hàng trăm đến hàng nghìn đồ thị.
2. **Lỗi đã đo không phải lỗi tra cạnh.** 13/13 câu sai của Round 85 là bỏ sót đường cửa sau, sau một dòng cạnh đúng. Một lớp weight cộng chỉ làm được tra một bước; hợp nhiều đường phải đến từ độ sâu hoặc từ chuỗi suy luận. P5 vì vậy là phần bổ sung cho Round 110, không thay nó.
3. **Nếu không che văn bản cạnh khi train, mô hình không có lý do dùng module**, vì cạnh đã nằm sẵn trong đề. Che là một phần bắt buộc của phương pháp. Phải che cả hai dòng `Parents` và `Children` của chuỗi, vì chúng chép lại toàn bộ danh sách kề.

Khuyến nghị: chỉ chạy P5 nếu cổng ở mục 7 qua. Ưu tiên thấp hơn Round 110.

## 1. Khảo sát

Đã chạy 25 truy vấn tìm kiếm. Tổng cộng 50 bài: 13 đã mở, 13 mở một phần, 3 tải nhưng chưa đọc, 21 chỉ thấy qua tìm kiếm. "Đã mở" nghĩa là đã tải PDF và đọc các đoạn phương pháp cùng bảng kết quả chính, không đọc hết bài. "Mở một phần" nghĩa là chỉ đọc tóm tắt hoặc vài đoạn. Venue ghi theo trang hoặc theo đầu bài PDF.

### 1.1 Đã mở (13 bài)

| Bài | Cơ chế, mô hình | Số chính | Dùng được | Cảnh báo |
|---|---|---|---|---|
| GaRA, ICML 2026 (PMLR 306, `sun26f`; chưa thấy mã arXiv) | GNN trên đồ thị, max-pool thành một vector, sinh ma trận trái của LoRA, chỉ ở lớp 21 | chuyển bộ dữ liệu zero-shot: Cora 0,251 so với UniGTE 0,216; BookHistory 0,722 so với 0,681 | **tiền lệ gần nhất**: weight sinh từ đồ thị trong LLM | chứng minh chuẩn của weight sinh ra dễ phình to (Định lý 4.1), phải ghìm chuẩn; một mã cho cả đồ thị, tác vụ đồ thị có nhãn, không phải suy luận từng bước |
| Text-to-LoRA, arXiv 2506.06105, ICML 2025 | hypernetwork từ mô tả tác vụ sinh LoRA; Mistral-7B | khôi phục 9 tác vụ: 73,4 so với LoRA riêng 73,3, gốc 55,8 | hypernetwork học bằng loss tác vụ | bản train bằng khôi phục LoRA không khái quát sang tác vụ mới; bản r = 16 lớn nhất có 110M tham số (theo bảng của Zhyper) |
| Doc-to-LoRA, arXiv 2602.15902, ICML 2026 | hypernetwork từ văn bản sinh LoRA | 2WikiMultihopQA chuẩn hóa: 0,857 (batched) so với distill oracle 0,901 | weight theo từng ví dụ, batch được | cần một lần meta-train đắt; sinh trực tiếp khóa thì hỏng nhanh khi ngữ cảnh dài (phụ lục) |
| SHINE, arXiv 2602.06358 | dùng chính LLM làm hypernetwork trong ngữ cảnh | MS MARCO MQA F1: 55,6 so với đọc ngữ cảnh 69,4, SFT 33,0 | ghép bộ nhớ từ mọi lớp | **đọc trong ngữ cảnh vẫn hơn weight sinh ra** |
| Schug và cộng sự, arXiv 2312.15001, ICLR 2024 | teacher-student với hypernetwork tuyến tính | Định lý 1: khái quát tổ hợp khi phân bố huấn luyện có compositional và connected support, chiều student khớp teacher | điều kiện lý thuyết cho tổ hợp | định lý cho hàm **tuyến tính theo mã tác vụ** của cả mạng teacher, không áp cho hàm d-separation |
| TPR, arXiv 1811.12143, NeurIPS 2018 | tensor bậc ba cộng dồn các bộ (thực thể, quan hệ, thực thể), đọc bằng unbinding nhiều bước | bAbI lỗi trung bình 1,34 so với SDNC 6,4 | **tiền lệ gốc của weight cộng theo cạnh**, nhiều bước đọc làm duyệt đồ thị | mạng nhỏ train từ đầu, không phải LLM |
| GraphToken, arXiv 2402.05862 | GNN thành token mềm | đếm đỉnh 0,996, bậc đỉnh 0,962 so với CoT 0,292 | đưa đồ thị dạng số giúp tra cứu cục bộ rất mạnh | reachability 0,932 so với zero-shot 0,849: việc nhiều bước lợi ít hơn |
| CaTs, arXiv 2410.14485, ICLR 2026 | mặt nạ attention theo DAG | Twins eATE: CaT 0,0110, mạng feed-forward cùng mặt nạ 0,0098 | DAG là số trong transformer | dữ liệu bảng, không phải LLM; attention không hơn đối chứng đơn giản |
| iLoRA, arXiv 2605.30179 | suy đồ thị tiềm ẩn, sinh ma trận A của LoRA theo từng mẫu | F1: LoRA thường 0,607, không Laplace 0,634, đầy đủ 0,656 | weight theo đồ thị theo mẫu | mức tăng nhỏ |
| GraphLoRA, arXiv 2606.07526 | message passing đặt giữa A và B của LoRA | theo bài: thêm 1,7% tham số, khoảng 1% độ trễ | gắn đồ thị vào đúng nút thắt LoRA | bài toán gợi ý |
| GRIP, arXiv 2511.07457 (đầu bài ghi KDD 2026) | fine-tune LoRA cho mỗi đồ thị để "nhớ" cạnh | CoDEx 94,4 so với ngữ cảnh 73,3 | weight chứa được cạnh | Scene Graph: 53,3 so với ngữ cảnh 67,5; phải train lại cho mỗi đồ thị |
| RLVR causal, arXiv 2512.20760, ICLR 2026 | SFT và RL trên suy luận xác suất, đồ thị ngẫu nhiên | interventional, 32B: SFT 68,6, RL 95,8 | SFT kém hẳn ở đồ thị con lớn | RL trực tuyến, ngoài phần cứng |
| MQuAKE, arXiv 2305.14795 | đánh giá sửa tri thức trong weight | GPT-J sau ROME: multi-hop 7,4 so với 40,5 trước khi sửa; MEMIT 7,0 | **bằng chứng chống mạnh** | weight cộng nhớ được một bước, không tự nối chuỗi |

### 1.2 Mở một phần (13 bài)
| Bài | Điều rút ra |
|---|---|
| Zhyper 2510.19733 | hypernetwork phân rã 4,2M tham số ngang T2L 110M (ARC-C 74,7 so với 74,5) |
| Fast weight programmers 2102.11174, ICML 2021 | linear attention là fast weight cộng tích ngoài; dung lượng bộ nhớ bị chặn bởi chiều khóa |
| Two-hop 2411.16353 | hai sự kiện học riêng khó ghép khi không có CoT; bản v4 nói bức tranh nhiều sắc thái hơn |
| LoraHub 2307.13269, COLM 2024 | trộn LoRA: tìm một module 31,7, trung bình 34,7, tốt nhất 41,2 |
| Hyperformer 2106.04489 | hypernetwork sinh adapter và layer norm kiểu FiLM theo tác vụ |
| Binding ID 2310.17191, ICLR 2024 | mô hình gắn thực thể với thuộc tính bằng vector ID trong activation |
| CDCR-SFT 2508.12495 | SFT dựng DAG rồi suy luận: CLADDER 95,33, không che đồ thị, không weight |
| Hypernetwork knowledge injection 2607.19604 | hypernetwork nén kho sự kiện vào LoRA cố định, tăng theo luật lũy thừa theo cỡ |
| CAT 2509.01535 | giám sát attention theo quan hệ nhân quả: OOD 25,4 lên 55,9 trên tác vụ STG |
| Cấu trúc đồ thị cho LLM 2511.16767 | phần lớn cách mã hóa cấu trúc lợi rất ít hoặc âm |
| MoLE 2404.13628, ICLR 2024 | trộn tuyến tính nhiều LoRA làm mất năng lực, cần cổng học |
| GHN 2110.13100 | graph hypernetwork đoán tham số cho kiến trúc chưa gặp, đạt một phần |
| DAG-aware transformer 2410.10044 | mặt nạ attention theo DAG cho ước lượng hiệu ứng |

Đã tải nhưng chưa đọc: NOTEARS 1803.01422, FiLM 1709.07871, Neural Causal Model 2107.00793.

### 1.3 Chỉ thấy qua tìm kiếm
HyperLoRA (Findings EMNLP 2024), LoRAGen, Cond-FiP 2410.06128, CausalPFN 2506.07918, ACTIVA 2503.01290, Causal foundation models với đồ thị một phần 2602.14972, GaLoRA 2603.10298, CO-EVOLVE 2603.19596, MoRA 2510.12245, Code2LoRA 2606.06492, MQuAKE-Remastered, RippleCOT 2410.03122, Kaiser và Sipos 2104.05441, Reisach 2102.13647, Ng 2024 (CLeaR), HyperAdaLoRA 2510.02630, Scaling compositional generalization 2507.07207, RAMoLE 2406.16989, Feng và cộng sự 2412.04614, khái quát suy luận nhân quả 2410.11385, SKGi (CEUR, bộ nhớ LoRA theo thực thể).

### 1.4 Tiền lệ gần nhất và phạm vi tính mới
GaRA (đồ thị sinh LoRA trong LLM), TPR (cộng bộ quan hệ thành tensor rồi đọc nhiều bước), fast weight và linear attention (cộng tích ngoài khóa và giá trị). Về toán, cơ chế của P5 **tương đương một bước message passing hoặc một đầu linear attention chỉ trên các cặp là cạnh**. Phần có thể coi là khác: khóa lấy từ tên biến trong văn bản do mô hình tự viết, đồ thị cũng do mô hình viết, và che văn bản cạnh khi train. Trong các truy vấn đã chạy chưa thấy bài nào ghép ba điểm đó cho suy luận nhân quả. Phạm vi tìm hẹp, không tuyên bố tính mới về thuật toán.

## 2. Các biến thể đã xét

| Biến thể | Quyết định | Lý do |
|---|---|---|
| Trộn vài LoRA cơ sở theo hệ số từ vec(A), phổ hoặc expm(A) | chỉ làm ablation (`--arm global`) | một mã cho cả đồ thị, cần thứ tự slot, cỡ cố định, dễ học thuộc loại đồ thị |
| FiLM theo DAG | bỏ | một scale và shift cho mọi vị trí không tra được cạnh của một biến cụ thể |
| W + U diag(f(DAG)) V | là trường hợp của hàng đầu | cùng giới hạn |
| Ma trận đạt tới, tập tổ tiên, mũ ma trận | cấm trong phương pháp chính | đó là làm hộ một phần engine; chỉ được báo như cận trên |
| Học cấu trúc khả vi (NOTEARS) từ văn bản | bỏ | đồ thị đã được nêu trong đề, mô hình chép đúng; NOTEARS cần dữ liệu quan sát và nhạy với thang đo |
| **Weight cộng theo cạnh, khóa từ văn bản** | **chọn** | bất biến hoán vị theo cấu tạo, cỡ đồ thị tùy ý, sửa một cạnh là thêm bớt một số hạng |

## 3. Phương pháp

### 3.1 Công thức
Với lớp `l`, `x` là đầu vào của `model.layers[l].mlp`, `h_i` là trung bình `x` trên các token của đoạn "V_i = tên" trong dòng `Let`:

```
dW_l(G) = g_l * sum_{(i->j) thuộc G} [ U_c v(h_j) k(h_i)^T Q  +  U_p v(h_i) k(h_j)^T Q ]
mlp_l(x) <- mlp_l(x) + dW_l(G) x            chỉ ở các vị trí từ hết dòng cạnh trở đi
```

`k = K h`, `v = V h`, đã chuẩn hóa về độ dài 1. Số hạng đầu: truy vấn khớp cha thì trả về con. Số hạng sau: khớp con thì trả về cha. `U_c`, `U_p` khởi tạo bằng 0 nên bước đầu trùng mô hình gốc. Không bao giờ dựng ma trận d x d khi chạy; chỉ tính `bmm` hạng thấp nên weight 4 bit không bị đụng tới.

### 3.2 Luồng dữ liệu
```
đề bài --> [mô hình] --> "Let X = ...; V1 = ...; Y = ...."  "X->V1,V1->Y,..."
                               |                                  |
                        h_i (khóa, gắn tên)              parse_header: A (danh sách cạnh thô)
                               +---------------> dW(G) <----------+
                                                   |
                           [mô hình + dW] --> Parents, Children, ... --> Answer
```
**Đồ thị lúc infer** do mô hình tự viết ở hai dòng đầu, được một bộ parse cú pháp chuyển thành danh sách cạnh (bộ parse không suy luận gì). Với đề không nêu đồ thị rõ, chất lượng phụ thuộc bước đọc này; Round 109 đo bộ đọc ở 82 đến 94% trên văn bản còn trung thành. Đó là giới hạn. Nếu header không parse được thì chạy không có dW và ghi nhận.

### 3.3 Gắn tên với biến và bất biến hoán vị
Không có chỉ số V1 học sẵn: khóa là `K h_i` với `h_i` lấy từ chính đoạn văn bản của biến. Hoán vị thứ tự slot cùng với A cho đầu ra y hệt (selftest). Chưa biết `h` của "V1" và "V2" trong mô hình thật tách nhau bao nhiêu; ma trận `K` phải học khử tương quan.

### 3.4 do(X)
Trong weight, `do(V)` là bỏ mọi số hạng của cạnh **vào** V (selftest khẳng định). Hai điều không được lẫn: tìm đường cửa sau cần bỏ cạnh **ra khỏi** X, là phép khác; và bỏ số hạng trong weight không xóa cạnh khỏi văn bản đề, nên muốn can thiệp thật phải che văn bản như khi train hoặc sửa cả hai.

### 3.5 Batch nhiều đồ thị
`src`, `dst`, `mask` cỡ B x E_max, đệm bằng mask. Mỗi mẫu có U và V riêng qua `bmm`. Selftest: batch hai đồ thị khác nhau có left padding trùng chạy từng cái; giải mã hai pha theo batch trùng giải mã đơn.

### 3.6 Huấn luyện
- Hàm mất mát: chỉ cross-entropy của LM trên chuỗi suy luận. Không có đích trên trạng thái ẩn, không forward can thiệp. Khác IIT (Rounds 85, 86 sụp) và đầu phụ BCE ở điểm này; sụp vẫn có thể xảy ra vì một trong tám lần SFT thường cũng đã sụp (Round 87).
- Dữ liệu: `hgcd/localtrace.train_items(2000, 100, pairs=True, "local")`, đúng dữ liệu Round 110, từ `hgcd/synth.py` (4 đến 6 biến, không có đồ thị CLADDER).
- **Blind augmentation**, xác suất 0,5: mặt nạ attention 4D chặn mọi vị trí sau câu chuyện không nhìn các câu nêu cạnh, và mọi vị trí sau dòng cạnh, dòng `Parents`, dòng `Children` không nhìn các dòng đó. Khi đó văn bản cạnh thô và hai bảng bị ẩn khỏi các dòng sau. Các dòng muộn hơn (`Descendants`, `search`) vẫn mang trạng thái suy từ đồ thị, nên không thể nói dW là đường duy nhất cho mọi dòng. Ở mẫu bị che, loss bắt đầu sau header. Lúc infer không che.
- LoRA r 16 như Round 110, lr 1e-4; tham số mới lr 1e-3; accum 8.

### 3.7 Chỗ gắn và chi phí
- Forward hook trên `model.layers.{l}.mlp` của `Qwen3ForCausalLM` và `LlamaForCausalLM` (cũng tìm được khi bọc PEFT), ba lớp ở độ sâu 0,5, 0,65, 0,8 (Qwen3-8B 36 lớp: 18, 23, 29; Llama-3.1-8B 32 lớp: 16, 21, 26).
- Tham số thêm, hidden 4096, rank 256, ba lớp: 15.728.643, so với khoảng 42 đến 44 triệu của LoRA r 16 trên bảy module (tính tay từ cỡ lớp).
- Bộ nhớ: khoảng 63 MB cho tham số fp32 và khoảng 126 MB cho hai trạng thái AdamW (ước tính), cộng activation hạng thấp không đáng kể.
- **Vì sao rank 256**: tra cứu cộng tuyến tính có dung lượng giới hạn. Đo không train, khóa ngẫu nhiên, đọc đúng toàn bộ đồ thị 10 đỉnh 12 cạnh: 0,511 ở r = 64, 0,925 ở r = 128, 0,998 ở r = 256 (mục 6.2).
- Giờ T4: Round 110 ước 2,0 giờ cho hai arm. P5 thêm vài phép bmm; mặt nạ 4D có thể làm SDPA chậm hơn, chưa đo. Pilot: ba arm C0, C1, C2, mỗi arm một GPU, train 1,3 giờ và đánh giá 0,5 giờ, tổng khoảng 5,4 giờ GPU; vượt trần pilot 2 giờ của một kernel nên tách thành hai kernel.
- `train_hours` và `eval_hours` chặn thời gian; train chạy batch 1, chưa gom batch.

## 4. Lý thuyết: cộng theo cạnh có cho tính tổ hợp không

- **Đúng cho weight.** `dW(G + e) = dW(G) + số hạng của e`, với `h` cố định. Đồ thị chưa gặp, cỡ bất kỳ, có dW được định nghĩa đúng. Selftest: sai phân bậc hai của dW khoảng 1,5e-08.
- **Đúng cho một phép tra một bước**, nếu khóa gần trực giao: đầu ra là tổng giá trị của các hàng xóm, cộng nhiễu chéo tăng theo số cạnh và giảm theo rank.
- **Sai cho cả mạng.** Logit không cộng tính theo cạnh (selftest: sai phân bậc hai 0,67 đến 0,75).
- **Sai cho hàm đích nếu chỉ một bước.** Với hai đường cửa sau `(a và b) hoặc (c và d)`: hai điểm dương 1100 và 0011 có cùng trung điểm với hai điểm âm 1010 và 0101, nên không bộ phân ngưỡng tuyến tính nào trên chỉ báo cạnh tách được. Hợp của nhiều đường phải đến từ phi tuyến nhiều lớp hoặc nhiều dòng suy luận.
- Một đường đang mở không bị đóng khi thêm cạnh ở nơi khác, nhưng một cạnh mới có thể mở đường qua collider (cạnh làm một biến hiệu chỉnh thành hậu duệ của collider). Hiệu ứng này phi địa phương, không đọc được từ riêng số hạng của cạnh đó.

## 5. Đối chứng, ablation, ngưỡng đăng ký trước

Đối chứng cùng dữ liệu, cùng số bước:
| Arm | Mục đích |
|---|---|
| C0 `--arm none --blind 0 --lora_r 22` trong chính script này | mốc cùng vòng lặp train và xấp xỉ cùng số tham số (LoRA khoảng 2,6M mỗi đơn vị rank, P5 thêm 15,7M vào r 16) |
| C1 `edge` + che 0,5 | phương pháp |
| C2 `global` + che 0,5, `--rank 640` để khớp khoảng 5M tham số mỗi lớp | cộng theo cạnh so với một mã |
| C3 `edge` không che | che có cần không |
| Sau pilot: `child`, `parent`, `shuffled`, ba lớp so với một lớp, rank 64 so với 256, khóa ngẫu nhiên học được thay cho khóa từ văn bản | tách thành phần |

`shuffled` cùng với che làm đích không đoán được, nên chỉ đọc nó như kiểm tra module có được dùng (phải tụt), không phải đối chứng công bằng.

Arm local của Round 110 dùng vòng lặp train khác (`hgcd/distill`) nên chỉ để tham khảo, không làm đối chứng. Pilot chạy C0, C1 trước (hai GPU), C2 ở kernel sau. Ngưỡng:
- **H-P5-1 (weight mang đồ thị).** Chẩn đoán chỉ-weight trên 200 câu không train (che văn bản, teacher forcing): dòng `Parents` và `Children` đúng hoàn toàn ít nhất 70% ở C1, và hơn cả hai sàn (tắt module; cạnh vẽ ngẫu nhiên) ít nhất 30 điểm. Dưới 40%: đóng. Sàn cần thiết vì biến được đánh số theo thứ tự câu chuyện, có thể lộ một phần cấu trúc.
- **H-P5-2.** E4a pair: C1 trừ C0 ít nhất +5 điểm, cận dưới bootstrap theo story lớn hơn 0.
- **H-P5-3 (khái quát cỡ).** Đồ thị 7 đến 10 biến: C1 trừ C0 ít nhất +10, cận dưới lớn hơn 0.
- **H-P5-4 (cộng theo cạnh có ích).** C1 trừ C2 ít nhất +5 trên đồ thị lớn. Không đạt thì không được nói gì về tính tổ hợp.
- **H-P5-5 (đầu ra theo state).** Đổi cạnh chỉ trong weight (`edit=`), văn bản giữ nguyên, không che: tỉ lệ dòng `Parents` theo weight được báo, không đặt ngưỡng. Gần 0 nghĩa là lúc infer mô hình đọc văn bản và module thừa.
- Đọc: H-P5-2 và H-P5-3 đều hỏng thì đóng hướng, không tăng rank để cứu.

Lưu ý: `main_train` hiện chạy chẩn đoán H-P5-1 và E4a. Phần đồ thị lớn (`localtrace.big_pairs`) và H-P5-5 chưa nối vào CLI; hàm `generate_batch(..., edit=)` và `big_pairs` đã sẵn. `header_new` là 320 token; phải báo `header_ok` theo số biến (đã ghi `n_vars`), vì header cụt thì mẫu chạy không có dW đúng ở chỗ H-P5-3 đo.

## 6. Kết quả đã chạy trên CPU

### 6.1 Selftest (`--selftest`, đầu ra thật)
```
[ok] header/span parsing on 60 derivations: edges equal the spec, spans start with 'V = ', dW starts after the edge line
[ok] qwen3: no leak on a real derivation: editing the story, edge line, Parents or Children changes nothing after that span under the blind mask
[ok] llama: no leak on a real derivation: editing the story, edge line, Parents or Children changes nothing after that span under the blind mask
[ok] qwen3: zero-initialised module is bit-identical to the base model
[ok] qwen3: removing one edge changes logits only at positions >= 20 of that sample (max change 0.500; other sample 0.0e+00)
[ok] qwen3: invariant to edge order and to permuting variable slots together with A
[ok] qwen3: do(V) equals dropping every edge into V
[ok] qwen3: hook output = dW x with dW materialised; dW exactly additive in edges (2nd difference of dW 1.5e-08)
[ok] qwen3: the LOGITS are not additive in edges (2nd difference 7.48e-01): weight additivity does not give function additivity
[ok] qwen3: mixed-graph batch (with left padding) equals one-at-a-time runs
[transformers] `past_key_values`/`cache_params` are deprecated. Use `cache` instead.
[ok] qwen3: cached chunked forward and model.generate agree with the uncached forward
[ok] qwen3: blind mask removes the edge text for later positions (logits unchanged when it is edited), while dW still carries the graph
[ok] qwen3: gradient at step 0 reaches ['Uc', 'Up'], at step 1 ['K', 'Q', 'Uc', 'Up', 'V', 'gain']; no gradient on frozen weights
[ok] qwen3: gradients are the same with and without gradient checkpointing
[ok] qwen3: ablation arms child/parent/shuffled/global run and start at the base model
[ok] qwen3: batched two-phase decoding (left padding) equals single decoding; editing the graph in the weights alone changes the output
[ok] llama: zero-initialised module is bit-identical to the base model
[ok] llama: removing one edge changes logits only at positions >= 20 of that sample (max change 0.508; other sample 0.0e+00)
[ok] llama: invariant to edge order and to permuting variable slots together with A
[ok] llama: do(V) equals dropping every edge into V
[ok] llama: hook output = dW x with dW materialised; dW exactly additive in edges (2nd difference of dW 1.5e-08)
[ok] llama: the LOGITS are not additive in edges (2nd difference 6.69e-01): weight additivity does not give function additivity
[ok] llama: mixed-graph batch (with left padding) equals one-at-a-time runs
[ok] llama: cached chunked forward and model.generate agree with the uncached forward
[ok] llama: blind mask removes the edge text for later positions (logits unchanged when it is edited), while dW still carries the graph
[ok] llama: gradient at step 0 reaches ['Uc', 'Up'], at step 1 ['K', 'Q', 'Uc', 'Up', 'V', 'gain']; no gradient on frozen weights
[ok] llama: gradients are the same with and without gradient checkpointing
[ok] llama: ablation arms child/parent/shuffled/global run and start at the base model
[ok] llama: batched two-phase decoding (left padding) equals single decoding; editing the graph in the weights alone changes the output
[info] trainable parameters added for Qwen3-8B / Llama-3.1-8B (hidden 4096), 3 layers, rank 256: 15,728,643
selftest passed in 6.8s
```
Ngoài ra `--model` đã chạy hết một vòng (train, lưu, chẩn đoán, giải mã E4a hai pha) trên Qwen3 ngẫu nhiên tí hon với tokenizer ký tự tự dựng; kết quả đúng bằng 0 và không header nào parse được, như phải thế. Đó chỉ là kiểm đường ống. Bản sao của selftest với attention `sdpa` thay cho `eager` cũng qua.

### 6.2 Thí nghiệm nhỏ (`--toy`, đầu ra thật)
Mô hình rút gọn trên trạng thái đỉnh, không phải LLM. Ở "fixed slot keys" mỗi slot có một vector cố định; ở "random keys" khóa đổi theo từng mẫu, là trường hợp phải gắn tên. `global` chỉ chạy được với slot cố định, tức là được ưu ái.
```
task 0, capacity of the additive lookup by key rank r (no training)
  r=  32  n=5,|E|=5: 0.667  n=7,|E|=8: 0.349  n=10,|E|=12: 0.068
  r=  64  n=5,|E|=5: 0.922  n=7,|E|=8: 0.782  n=10,|E|=12: 0.511
  r= 128  n=5,|E|=5: 0.995  n=7,|E|=8: 0.973  n=10,|E|=12: 0.925
  r= 256  n=5,|E|=5: 1.000  n=7,|E|=8: 1.000  n=10,|E|=12: 0.998
train: 3000 graphs on 5 nodes; test5: 1000 unseen 5-node graphs; test7: 1000 7-node graphs; 600 steps
task A, one-hop lookup, metric = fraction of graphs whose whole adjacency is read back exactly
  per-edge, random keys                  train 0.565  unseen5 0.543  size7 0.128  (4s)
  per-edge, fixed slot keys              train 0.976  unseen5 0.990  size7 0.000  (6s)
  global hypernet(A), fixed slot keys    train 1.000  unseen5 1.000  size7 0.000  (8s)
  per-edge, shuffled A (placebo)         train 0.000  unseen5 0.000  size7 0.000  (9s)
task B, open back-door path (needs multi-hop + conjunction), balanced accuracy (0.5 = chance)
  per-edge 1 layer                       train 0.736  unseen5 0.716  size7 0.701  (12s)
  per-edge 4 layers, fixed slot keys     train 0.993  unseen5 0.983  size7 0.872  (22s)
  per-edge 4 layers                      train 0.752  unseen5 0.755  size7 0.701  (32s)
  global hypernet(A) 1 layer, fixed      train 1.000  unseen5 0.991  size7 0.825  (35s)
  global hypernet(A) 4 layers, fixed     train 0.984  unseen5 0.975  size7 0.831  (45s)
  per-edge 4 layers, shuffled A          train 0.501  unseen5 0.500  size7 0.500  (54s)
```
Ít đồ thị huấn luyện (`--toy_sparse 30`, rồi `300`):
```
sparse training support: 30 five-node graphs, fixed slot keys, 600 steps (unseen5 = 1000 other graphs)
  children  edge    train 1.000  unseen5 0.412  (3s)
  children  global  train 1.000  unseen5 0.214  (5s)
  backdoor  edge    train 1.000  unseen5 0.714  (18s)
  backdoor  global  train 1.000  unseen5 0.698  (32s)
sparse training support: 300 five-node graphs, fixed slot keys, 600 steps (unseen5 = 1000 other graphs)
  children  edge    train 0.983  unseen5 0.970  (4s)
  children  global  train 1.000  unseen5 0.993  (5s)
  backdoor  edge    train 1.000  unseen5 0.941  (15s)
  backdoor  global  train 1.000  unseen5 0.926  (25s)
```
Đọc:
- Placebo xáo cạnh ở mức đoán: đầu ra thật sự dựa vào A.
- Trên đồ thị 5 đỉnh chưa gặp, một mã chung khái quát ngang per-edge. **Lập luận tổ hợp không đứng vững khi dữ liệu huấn luyện đủ dày.**
- Cỡ 7: với khóa slot cố định, tra cứu hỏng ở cả hai vì slot 5 và 6 chưa từng gặp. Per-edge với khóa ngẫu nhiên chuyển được một phần (0,128), bị chặn bởi d = 32.
- Khóa ngẫu nhiên khó hơn nhiều (back-door 0,755 so với 0,983 khi khóa cố định): **gắn tên là chỗ khó nhất**.
- Một lớp không đủ cho back-door (0,716), đúng như mục 4.
- Một seed, không quét siêu tham số. Lần chạy đầu của task A cho 0 vì bộ đọc thiếu ngưỡng; đã thêm một bias rồi chạy lại.

## 7. Cổng CPU trước GPU
1. Khi có kết quả Round 110: lấy các chuỗi local sai, đếm `first_error`. Chỉ chạy P5 nếu ít nhất một nửa dòng sai đầu tiên là dòng cần tra cạnh (`table`, `descendants`, bước `Next` của `search`) và E4a pair của local dưới 90% hoặc đồ thị lớn tụt ít nhất 10 điểm. **Round 110 đạt ngưỡng ở cả hai tập thì P5 thừa cho back-door.**
2. Với tokenizer thật: `encode` tìm đủ span và dòng cạnh trên 100% mẫu train.
3. Tỉ lệ header parse được trên đầu ra đã lưu của Round 110 ít nhất 95%.
4. Toy đã chạy (mục 6.2): chỉ cho phép tuyên bố "tra một bước theo A", không cho phép tuyên bố tổ hợp.

## 8. Ba lý do lớn nhất khiến P5 thất bại
1. **Module bị bỏ qua hoặc không cần**: attention đã tra được cạnh trong văn bản; lỗi thật nằm ở hợp nhiều đường. Che văn bản ép được dùng khi train nhưng lúc infer mô hình có thể quay lại đọc văn bản.
2. **Khóa từ văn bản không tách được**: trạng thái của "V1", "V2" và "Method 1" giống nhau, nhiễu chéo lớn, đặc biệt ở đồ thị 10 biến (toy: khóa ngẫu nhiên kém hẳn).
3. **Đúng như sửa tri thức trong weight**: cộng weight nhớ được một bước nhưng không nối chuỗi (MQuAKE, two-hop); nhiễu với suy luận sẵn có có thể làm giảm CLADDER toàn bộ.

## 9. Tự chấm (1 đến 5)
- Khả thi: **3**. Code và selftest đủ, chi phí thấp; chưa chạy mô hình thật, train batch 1.
- Tính mới: **2**. GaRA, TPR, fast weight và linear attention đều rất gần; khác chủ yếu ở cách ghép.
- Tổng quát: **2**. Áp được cho mọi câu hỏi có đồ thị và mọi cỡ về mặt công thức, nhưng chưa có bằng chứng và toy không ủng hộ lợi thế tổ hợp.
- Thực tế: **2**. Vẫn phụ thuộc bước đọc đồ thị từ đề; khi đồ thị đã nêu sẵn thì engine rẻ hơn.

## 10. Chưa kiểm được
Mọi thứ trên Qwen3-8B và Llama-3.1-8B thật (4 bit, hook trên lớp PEFT, fp16 so với bfloat16, bộ nhớ, tốc độ); span trên tokenizer thật; `h` của các biến có tách nhau không; che văn bản có làm hỏng học hay không; điểm CLADDER toàn bộ; mã arXiv của GaRA.

## 11. Code
`proposals5/p5_dag_to_weights.py`: `EdgeFastWeights` (hook, `set_graph`, `do`, `delta_w`, sáu arm), `blind_mask`, `parse_header`, `encode`, `collate`, `generate_batch`, `line_exact`, `main_train`, `selftest`, `toy`.
