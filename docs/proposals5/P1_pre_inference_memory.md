# P1. Đưa thông tin phụ vào trước khi infer: bộ nhớ nhân quả biên dịch từ đồ thị (24/12/2026)

## 0. Kết luận trước

1. Cơ chế chọn: **compiled causal memory**. Mô hình tự viết biến và cạnh, một encoder quan hệ nhỏ (17.952 tham số, học trước trên CPU rồi đóng băng) biên dịch đồ thị thành một soft token cho mỗi cặp biến có thứ tự, các token này đặt trước đề rồi mô hình mới trả lời.
2. Cổng CPU cho một kết quả phải đọc kỹ. Encoder học nhãn back-door thì **một mình nó đã giải xong bài**: cặp E4a 0 đến 149 đúng 100%, cặp lớn đúng 98 đến 100%, không cần LLM. Đưa bộ nhớ đó vào LLM thì LLM chỉ là người viết lại. Vì vậy không dùng nó làm phương pháp, chỉ làm trần tham khảo.
3. Phương án giữ lại: encoder chỉ học **quan hệ tổ tiên** (closure). Bộ đọc đứng một mình trên bộ nhớ này đạt 0,86 cặp E4a, 0,735 cặp lớn (200 cặp), 0,767 trên 60 cặp dev của Round 110. Đây là **cận dưới, chưa hội tụ**: hai số cặp lớn còn tăng khi học thêm (0,675 ở 2.639 bước, 0,735 ở 5.661 bước). Trạng thái cặp nhận trực tiếp ma trận kề, nên bộ nhớ closure cũng có thể chứa đủ thông tin để suy ra đáp án; chưa loại được khả năng đó. Biến thể này được chọn **sau khi thấy** kết quả cổng đầu, nên là post hoc.
4. Đánh giá thẳng: khả thi cao, tính mới thấp, giá trị cho mục tiêu "LLM causal" còn chưa chắc. Tài liệu có nhiều bằng chứng rằng graph token bị bỏ qua hoặc không khái quát theo cỡ đồ thị.

### Mô hình đã chép đúng cạnh mà vẫn sai, vậy nạp lại đồ thị thì thêm gì

RAG, few-shot, cache-augmented, gist hay KV của danh sách cạnh đều chỉ đưa lại thông tin mô hình đã có, nên trong đề xuất này chúng là đối chứng. Bộ nhớ biên dịch khác ở một điểm: nó chứa **kết quả của phép lan truyền trên đồ thị** (ai là tổ tiên của ai), tính bằng max-aggregation trên trạng thái cặp, là loại phép tính mà mô hình đang đọc thuộc (13/13 câu sai là bỏ sót đường). Ngược lại, chuỗi `local` của Round 110 đã bắt mô hình viết chính các quan hệ đó ra text. Bộ nhớ chỉ có ích nếu các dòng ấy vẫn sai. Đây là điều kiện tiên quyết, không phải giả định đúng sẵn.

## 1. Khảo sát

Trạng thái: **đã mở** là đã tải toàn văn và đọc đoạn phương pháp hoặc bảng kết quả chính; **mở một phần** là chỉ đọc tóm tắt và vài đoạn qua tìm chuỗi; **tìm** là chỉ thấy trong kết quả tìm kiếm, không dùng số liệu.

### 1.1 Tiền lệ gần nhất

| Bài | Trạng thái | Cơ chế, mô hình | Số liệu chính | Dùng được và cảnh báo |
|---|---|---|---|---|
| GraphToken, 2402.05862 | đã mở | GNN sinh soft prompt, LLM đóng băng (PaLM 2) | tăng tới 73 điểm trên GraphQA | Tiền lệ trực tiếp của "đồ thị thành token". Encoder học qua loss của LLM, một kiến trúc cho mỗi nhiệm vụ |
| TransNAR, 2406.09308 | đã mở | NAR (Triplet-GMPNN) học trước, đóng băng, transformer 70M cross-attend | CLRS-Text ngoài phân phối tăng hơn 20 điểm tuyệt đối ở vài lớp thuật toán | Tiền lệ của "học trước encoder rồi đóng băng". LLM rất nhỏ, cần đồ thị cho sẵn |
| C-RE-ACT, 2607.25828 | đã mở | GIN nén đồ thị nhân quả thành một soft token, Llama-3.1-8B đóng băng | câu hỏi đồ thị 92,4% so với 38% khi chỉ có text | Đã làm "causal graph soft token trên Llama-3.1-8B". Bài ứng dụng O-RAN, đồ thị cho sẵn |
| G-Retriever, 2402.07630 | đã mở | graph token cộng đồ thị dạng text | xem dòng token collapse | Kênh text lấn át kênh đồ thị |
| Graph Neural Prompting, 2309.15427 | đã mở | GNN prompt cho FLAN-T5 3B và 11B | ablation từng thành phần tăng vài điểm | Lợi ích nhỏ trên commonsense |

### 1.2 Bằng chứng chống lại ý này (tìm chủ động)

| Bài | Trạng thái | Phát hiện | Hệ quả cho thiết kế |
|---|---|---|---|
| Token Collapse, 2610.31572 | đã mở | Token đồ thị gần như giống nhau giữa các đầu vào; một **prompt hằng số không nhìn đồ thị** ngang hoặc hơn G-Retriever (85,56 so 85,56; 81,40 so 81,35; 71,25 so 70,33); bỏ phần text mất 19 đến 51 điểm | Bắt buộc có đối chứng `const` cùng số token và đối chứng hoán đổi đồ thị |
| Shirai và cộng sự, SURGeLLM 2026 (aclanthology 2026.surgellm-1.18) | đã mở | Graph token sụp khi khái quát: trên đồ thị 20 đến 100 nút: đếm nút 0,138 (SFT 0,418), bậc của nút 0,144 (SFT 0,982), DFS 0,560 (SFT 0,932, ngẫu nhiên 0,500); Phi-4-mini | Không để encoder học qua loss của LLM; đo khái quát theo cỡ ngay ở cổng CPU; LoRA text là đối thủ mạnh |
| When Graph Tokens Sink, 2606.03712 | đã mở | Token nổi bật về activation không mang thông tin đồ thị; cắt đi gần như không đổi | Phải đo bằng can thiệp đầu ra, không đo bằng attention |
| Revisiting Graph-Tokenizing LLMs, 2605.03514 | đã mở | Các GTokenLLM không hiểu graph token đầy đủ, dựa nhiều vào text | Như trên |
| Zhang và cộng sự, 2603.01385 | mở một phần | Lập luận rằng giám sát chỉ qua text gây thiên lệch về text | Ủng hộ việc giám sát encoder riêng |
| G1, 2505.18499 | đã mở | Chỉ text cộng RL: G1-7B đạt 46,46 so 23,94 của Qwen2.5-7B trên đồ thị 36 đến 100 nút | Khái quát theo cỡ có thể đạt không cần encoder |
| GREG, 2610.27439 | mở một phần | Positional encoding từ GNN đưa vào attention giữ được tới 2000 nút, G1-7B giảm mạnh | Đường can thiệp vào attention có thể tốt hơn prefix; thuộc hướng của agent khác |

### 1.3 Bộ nhớ, nén ngữ cảnh, KV, hypernetwork

| Bài | Trạng thái | Cơ chế và số liệu | Dùng được và cảnh báo |
|---|---|---|---|
| Prefix-Tuning, 2101.00190 | đã mở | prefix học theo từng tầng; ngoại suy sang chủ đề mới tốt hơn fine-tune | prefix tĩnh, không phụ thuộc đầu vào |
| Gist tokens, 2304.08467 | đã mở | nén chỉ dẫn vào ít token; một token không thua nhiều token | nén cái đã có trong text, không tính thêm gì |
| ICAE, 2307.06945 | đã mở | nén 512 token thành 32 đến 128 slot | như trên |
| Cache Me If You Can, 2506.17121 | mở một phần | cắt giảm KV; ngưỡng giữ lại tùy nhiệm vụ | về hiệu năng, không thêm tri thức |
| Knowledge Packs, 2604.03270 | đã mở | nạp KV tính sẵn cho đầu ra trùng RAG khi định dạng đúng (Qwen3-8B, Llama-3.1-8B) | **KV của cùng văn bản bằng đúng RAG**, nên không phải phương pháp mới |
| Doc-to-LoRA, 2602.15902 | đã mở | hypernetwork sinh LoRA từ tài liệu; đạt 82,5% so với trần in-context trên SQuAD | can thiệp weight, thuộc hướng khác |
| AutoBRANE, 2512.01113 | đã mở | mạng phân nhánh cho suy luận thuật toán đa nhiệm; phần text là cây các adapter LoRA trên Qwen-3-1.7B và Llama-3-1B, so với một adapter chung: CLRS-Text 73,3 so 69,4 | không phải phương pháp tiêm đồ thị; liên quan tới việc tách adapter theo nhiệm vụ |

### 1.4 Đồ thị dạng text, causal, RAG

| Bài | Trạng thái | Ghi chú |
|---|---|---|
| Talk like a Graph, 2310.04560 | đã mở | cách viết đồ thị thành text đổi kết quả nhiều; đối chứng text phải dùng cách viết tốt |
| CausalGraph2LLM, 2410.15939 | đã mở | cách mã hóa đồ thị nhân quả gây chênh tới 60% |
| Axiomatic training, 2407.07612 | đã mở | mô hình 67M học d-separation, khái quát sang đồ thị lớn hơn, chỉ text |
| CAT, 2509.01535 | đã mở | ép attention theo đồ thị nhân quả; Llama-3.1-8B ngoài phân phối 64,5 lên 90,5 ở một tập |
| CausalRAG, 2503.19878 | mở một phần | truy hồi theo đồ thị nhân quả cho văn bản dài; không phải suy luận trên đồ thị |
| CLRS-Text, 2406.04229 | mở một phần | benchmark thuật toán dạng text, đo khái quát theo cỡ |
| 2406.15992, 2412.17970 (CARL-GT) | mở một phần | graph LLM thường chỉ được đo trong phân phối; LLM yếu ở suy luận nhân quả trên đồ thị và bảng |
| 2506.11600, 2501.14892, 2607.22592, 2610.22017, 2604.12503, 2505.06321, 2402.10359, 2407.09506, 2508.07117, 2405.16506, 2605.28524, 2412.17483, 2510.20797, 2510.08907, 2607.19604, 2605.21928, 2608.23660, 2405.13551, 2608.27472, 2410.05130, 2508.10115, 2604.17897 | tìm | GraphRAG nhân quả, graph soft prompt khác, nén ngữ cảnh, xác suất cạnh từ logit |

Tổng: tìm được hơn 45 bài, mở 27 (20 đã mở, 7 mở một phần). Bài 2025 đến 2026: 10 trong nhóm đã mở, 14 nếu tính cả mở một phần.

Trong phạm vi tìm này chưa thấy bài nào ghép đủ bốn phần: đồ thị do chính mô hình viết, encoder quan hệ học trước chỉ tới mức closure, token theo cặp gắn với tên biến, và đối chứng bộ-đọc-đứng-một-mình. Từng phần đều có tiền lệ.

## 2. Phương pháp

### 2.1 Luồng

```
đề ──► LLM + LoRA (lượt 1): "Let X = ...; V1 = ...; Y = ..."  và  "V1->X,X->Y"
                │ parse regex (parse_written_graph), không gold, không engine
                ▼
        A ∈ [0,1]^{n×n} ──► PairEncoder (đóng băng, lặp n bước) ──► P ∈ R^{n×n×32}
                │ Projector (học)
                ▼
        m_ij, i ≠ j  (n(n-1) token)
đề ──► [m ; đề] ──► LLM + LoRA (lượt 2) ──► viết lại toàn bộ chuỗi local và "Answer: yes|no"
```

**Đồ thị lấy từ đâu lúc infer:** mô hình tự đọc từ đề và viết ra ở lượt 1, kể cả việc chọn X, Y. Không người, không engine. Chỉ nhận đồ thị khi dòng thứ ba đã bắt đầu, để không nhận dòng cạnh bị cắt. Nếu không parse được thì không có prefix. Với đề không nêu đồ thị, code có `edge_probs` (xác suất cạnh từ logit yes/no) để đưa đồ thị mềm vào A, nhưng **chưa thử và chưa có cổng**, nên phải coi là giới hạn.

### 2.2 Công thức

Khởi tạo: `P⁰_ij = f0([A_ij, A_ji, δ_ij])`, `E_ij = W_e [A_ij, A_ji]`.

Lặp n lần, trọng số dùng chung:

```
a_ij = max_k f1([P_ik, E_kj])
b_ij = max_k f2([E_ik, P_kj])
P_ij ← LayerNorm(P_ij + f_u([P_ij, a_ij, b_ij, P⁰_ij]))
```

Token: `m_ij = e(sym_i) + R e(sym_j) + exp(s) · proj(P_ij)`, với `e` là embedding đầu vào đóng băng của chính ký hiệu `X`, `V1`, ... (gắn token với tên), `R` hạng 64. Đánh số lại biến chỉ hoán vị tập token.

Encoder học trước trên đồ thị ngẫu nhiên 4 đến 6 nút: `L_enc = BCE(w·P_ij, anc(i,j))`. Sau đó đóng băng.

Huấn luyện chung: `L = CE(chuỗi local và đáp án | [m(G) ; đề])`, `labels = -100` ở vị trí m. Tham số học: LoRA r16 và Projector. **Memory dropout:** 40% mẫu huấn luyện không có prefix (`MEM_DROPOUT = 0.4`), vì lượt 1 lúc kiểm chạy không prefix; không có bước này thì lượt viết đồ thị là cấu hình chưa từng huấn luyện. Vòng huấn luyện theo `hgcd/distill.py`: trọng số học fp32, `GradScaler`, lịch cosine.

### 2.3 Chỗ gắn vào HuggingFace

Không vá module nào bên trong. Lấy `model.get_input_embeddings()` (`model.embed_tokens` ở cả `Qwen3ForCausalLM` và `LlamaForCausalLM`), ghép rồi truyền `inputs_embeds`, `attention_mask`, `position_ids`. Chọn soft token thay vì KV prefix vì KV prefix có thể bị bỏ qua khi bật gradient checkpointing. LoRA vào `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.

### 2.4 Chi phí

| Mục | Ước lượng |
|---|---|
| Encoder (đóng băng, học trên CPU khoảng 1 phút) | 17.952 tham số |
| Projector (hidden 4096) | khoảng 793 nghìn tham số |
| LoRA r16 Qwen3-8B (tính từ kích thước tầng) | khoảng 43,7 triệu tham số |
| Token thêm | trung bình 17,6 mỗi câu huấn luyện; 90 khi n = 10 |
| Bộ nhớ T4 thêm | dưới 100 MB |
| Giờ T4 | ba arm (`graph`, `const`, `off`); mỗi arm huấn luyện chặn 1,2 giờ cộng đánh giá hai lượt batch 16, ước chừng 2 đến 2,5 giờ. **Chưa đo.** Vượt trần pilot 2 giờ, nên phải giảm `--n_train`, `--e4a_n` hoặc tách kernel; không được để arm này dừng vì hết giờ còn arm kia thì không |

### 2.5 Đối chứng và ablation

| Arm | Trả lời câu hỏi |
|---|---|
| `--mem graph` (encoder closure) | phương pháp |
| `--mem const` (cùng số token, A = 0) | lợi ích có đến từ đồ thị hay chỉ từ soft prompt |
| `--mem off`, chạy bằng chính code này, cùng seed và số bước | cùng chuỗi text, không bộ nhớ. Số `local` của Round 110 chỉ để tham khảo vì khác vòng huấn luyện và giới hạn giờ |
| `graph` chạy với bộ nhớ của câu cặp (`*_swapped_graph`, không tốn huấn luyện thêm) | mô hình có thật sự dùng bộ nhớ |
| Bộ đọc đứng một mình trên bộ nhớ closure (CPU) | LLM có thêm gì ngoài encoder |
| Encoder back-door (CPU) | trần của "neural engine", **không** tuyên bố là phương pháp |
| Sau pilot: closure viết thành text trong prompt | token liên tục có hơn text cùng thông tin không |
| Sau pilot: LoRA rank tăng cho bằng 793 nghìn tham số thêm | cùng số tham số |

Hai đối chứng cuối chưa có trong code.

### 2.6 Ngưỡng bác bỏ cho pilot GPU (cần ghi vào REVIEW.md trước khi chạy)

Đo trên E4a 0 đến 149 và 60 cặp lớn dev của Round 110 (`big_pairs(60, 9001)`). Không đọc `big_sealed_r110`.

- H1: `graph` trừ `const` ít nhất +5 điểm cặp trên tập lớn, cận dưới bootstrap trên 0.
- H2: `graph` trừ `off` (cùng code) ít nhất +10 điểm cặp trên tập lớn, cận dưới trên 0.
- H3: `graph` cao hơn bộ đọc đứng một mình trên cùng bộ nhớ ít nhất 10 điểm. **Mốc chưa cố định:** trước khi đăng ký phải học bộ đọc tới khi điểm cặp đi ngang (hiện 0,767 trên 60 cặp lớn, 0,86 E4a, còn tăng). Nếu bộ đọc đi ngang quá 0,85 ở tập lớn thì không còn chỗ cho H3 và không chạy pilot.
- H4: dùng bộ nhớ của câu cặp làm độ đúng cặp giảm ít nhất 20 điểm. Không đạt thì bộ nhớ bị bỏ qua.
- Hỏng H1 hoặc H4: đóng hướng, không thử biến thể khác của prefix.

60 cặp cho công suất thấp: chênh 10 điểm có thể không đạt cận dưới trên 0. Tập lớn hơn phải sinh và đăng ký trước.

### 2.7 Quan hệ với Round 110

| Kết quả Round 110 | Làm gì với P1 |
|---|---|
| `local` đạt ít nhất 90 ở cả E4a và đồ thị lớn | Không chạy P1 cho back-door, không còn khoảng trống |
| `local` tốt ở E4a, kém ở đồ thị lớn | Trường hợp duy nhất nên chạy pilot P1. Đọc loại dòng sai trước: nếu sai ở bảng Parents, Descendants, Ancestors thì closure giúp đúng chỗ; nếu sai ở dòng tìm kiếm (Queue) thì closure có lẽ không đủ |
| Cả hai arm không quá 81 | Luật đã đăng ký đóng hướng; không dùng P1 để cứu nếu không đăng ký mới |

### 2.8 Vì sao lần này khác các hướng đã hỏng

- `trace_aux` thêm loss phụ đọc trạng thái ẩn và không cho lợi ích đo được. Ở đây không có loss phụ trên LLM, thông tin đi theo chiều ngược, ghi vào đầu vào.
- IIT ép can thiệp trên không gian con và sụp về mức đoán. Ở đây không có loss can thiệp.
- Probe kém khái quát theo đồ thị vì đọc từ biểu diễn của LLM. Encoder ở đây học trên đồ thị ngẫu nhiên, khái quát đo được trước khi dùng GPU (mục 3).

## 3. Cổng CPU: đã chạy

Ngưỡng ghi trong code trước lần chạy đầu: trong phân phối ít nhất 0,95; đồ thị 7 đến 10 nút ít nhất 0,85; hơn bản không message passing ít nhất 0,10 (balanced accuracy của "{Z} hoặc tập rỗng có hợp lệ không").

| Bộ nhớ | n=4 | n=6 | n=7 | n=8 | n=10 | cặp E4a 0–149 | cặp lớn 200 | cặp lớn, ≥3 đường | 60 cặp dev R110 |
|---|---|---|---|---|---|---|---|---|---|
| encoder học back-door | 1,000 | 0,9995 | 0,998 | 0,997 | 0,991 | 1,00 | 0,98 | 0,97 | 1,00 |
| đối chứng 0 bước message passing | 0,892 | 0,822 | 0,783 | 0,759 | 0,736 | 0,053 | 0,125 | 0,01 | chưa đo |
| encoder chỉ học closure, bộ đọc mới trên trạng thái đóng băng, 5.661 bước (post hoc) | 0,991 | 0,967 | 0,961 | 0,950 | 0,914 | 0,86 | 0,735 | 0,70 | 0,767 |

Đọc kết quả:

- Cổng đăng ký đạt với encoder back-door (0,991 ở n = 10, hơn đối chứng 25 điểm). Đạt cổng này cũng chính là dấu hiệu bộ nhớ đã chứa sẵn đáp án.
- Balanced accuracy theo câu hỏi trông cao hơn nhiều so với điểm cặp: 0,91 theo câu (n = 10) nhưng 0,735 theo cặp với bộ nhớ closure. Chỉ báo cáo điểm cặp.
- Bộ đọc trên bộ nhớ closure chưa hội tụ (loss dao động 0,06 đến 0,09; cặp lớn 200: 0,675 ở 2.639 bước, 0,735 ở 5.661 bước). Đó là **cận dưới** của lượng thông tin có trong bộ nhớ, không phải trần.
- Điểm cặp đo trên đồ thị vàng. Lúc infer thật còn thêm lỗi đọc cạnh.
- Encoder học trên đồ thị ngẫu nhiên **không loại** các hình CLADDER. Câu "đồ thị CLADDER chưa thấy" không áp dụng cho encoder này.

Lệnh tái lập (checkpoint nằm trong thư mục nháp, không lưu vào repo; encoder `enc.pt` được học trước khi đổi mức gradient clipping trong code, nên chạy lại có thể cho số hơi khác):

```
python proposals5/p1_prefix_memory.py --gate --ckpt enc.pt --steps 600                       # lặp lại để học tiếp
python proposals5/p1_prefix_memory.py --gate --layers 0 --ckpt enc0.pt --steps 1000
python proposals5/p1_prefix_memory.py --gate --target closure --ckpt encC.pt --steps 900
python proposals5/p1_prefix_memory.py --gate --probe encC.pt --ckpt probeC.pt --steps 1000   # lặp
python proposals5/p1_prefix_memory.py --gate --ckpt probeC.pt --steps 0 --eval
```

## 4. Selftest (đầu ra thật, Qwen3 và Llama tí hon khởi tạo ngẫu nhiên)

```
[0] fast back-door labels equal hgcd.causalengine2.backdoor_valid on 300 random cases
[1] qwen3: module off equals base (max diff 0.0e+00); memory on 5.43e-01; delete one edge 1.40e-02; reverse one edge 2.45e-02
[2] qwen3: renumbering variables permutes the 12 memory tokens (max diff 0.0e+00)
[3] qwen3: n=10 gives 90 tokens; cached generate equals full recomputation; batched left padding leaves row 0 unchanged
[4] qwen3: gradient checkpointing on, loss 4.737, projector grad sum 2.55e+01, frozen base and encoder have no gradient
[1] llama: module off equals base (max diff 0.0e+00); memory on 5.54e-01; delete one edge 8.51e-03; reverse one edge 9.35e-03
[2] llama: renumbering variables permutes the 12 memory tokens (max diff 0.0e+00)
[3] llama: n=10 gives 90 tokens; cached generate equals full recomputation; batched left padding leaves row 0 unchanged
[4] llama: gradient checkpointing on, loss 4.747, projector grad sum 2.16e+01, frozen base and encoder have no gradient
[5] frozen tiny LLM, identical text, graph only in memory: accuracy 1.000, with the memory of the other class 0.000 (120 steps)
[6] written-graph parser ok, a cut edge line is rejected
[7] LoRA-wrapped model: gradient reaches LoRA and projector, mixed batch [no graph, graph] trains and generates
selftest passed in 5.4 s
```

Mục [5] chỉ chứng minh đường dẫn thông tin hoạt động khi bộ nhớ là nguồn **duy nhất**. Trên CLADDER đồ thị cũng có trong text, nên mô hình thật vẫn có thể bỏ qua prefix.

Mục [7] chạy mô hình tí hon bọc LoRA. `run()` (pilot GPU) **chưa chạy lần nào**, kể cả với mô hình nhỏ, vì cần tokenizer thật, trọng số thật và CUDA. Phải chạy thử vài bước trước khi tính quota. Trên CPU chỉ mới kiểm được: 1600 chuỗi huấn luyện đều parse ra đúng tập cạnh vàng.

## 5. Ba lý do lớn nhất khiến nó thất bại

1. **Mô hình bỏ qua prefix** vì đồ thị và chuỗi local đã cho đủ thông tin trong text. Đây là kết quả token collapse, rất có khả năng lặp lại.
2. **Lỗi nằm ở bước tìm kiếm, không ở closure.** Bộ nhớ closure không làm bước "đường nào còn mở khi điều chỉnh Z" dễ hơn. Còn đổi sang bộ nhớ back-door thì đóng góp thuộc về encoder, không phải LLM.
3. **Thua LoRA text** khi ra đồ thị lớn, như Shirai và cộng sự đã đo: graph token khái quát kém hơn SFT. Encoder học riêng đỡ phần encoder, nhưng projector và LoRA vẫn chỉ thấy tối đa 30 token cặp lúc huấn luyện và phải đọc 90 token lúc kiểm.

Thêm một điểm về mục tiêu: người dùng muốn kết quả là của LLM, không phải rule base. Encoder không gọi luật, nhưng nó là một mạng được dạy để xấp xỉ một phần của thuật toán. Người phản biện có thể gọi nó là neural engine.

## 6. Tính mới, nói thận trọng

Không có thành phần nào mới: graph soft token (GraphToken), encoder học trước đóng băng (TransNAR), causal graph token trên Llama-3.1-8B (C-RE-ACT), hai lượt tự viết đồ thị. Phần có thể đóng góp là một **phép đo**: tăng dần mức thông tin trong bộ nhớ (kề, closure, back-door), và ở mỗi mức so LLM với bộ đọc đứng một mình để tách xem LLM thêm gì. Chưa đủ cho bài A*.

## 7. Tự chấm (1 đến 5)

| Tiêu chí | Điểm | Lý do |
|---|---|---|
| Khả thi | 4 | Không vá mô hình, ít token, cổng CPU và selftest đã chạy; pilot GPU chưa thử |
| Tính mới | 2 | Các thành phần đều có tiền lệ gần, kể cả cho đồ thị nhân quả |
| Tổng quát | 2 | Encoder khái quát theo cỡ, nhưng closure chỉ phục vụ truy vấn cấu trúc; ate, nde, nie cần số liệu mà bộ nhớ không mang; LLM thật chưa đo |
| Thực tế | 2 | Đề không nêu đồ thị mới chỉ có hàm `edge_probs` chưa kiểm; đồ thị rõ ràng thì engine rẻ hơn |

Khuyến nghị: **không ưu tiên P1**. Chỉ chạy pilot nếu Round 110 còn khoảng trống đúng ở đồ thị lớn và lỗi tập trung ở các dòng closure.
