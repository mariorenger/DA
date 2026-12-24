# P4. Đưa DAG vào attention: bias theo dòng cạnh do chính mô hình viết (24/12/2026)

Code: `proposals5/p4_dag_attention.py`. Chưa chạy GPU, chưa có kết quả nào về độ đúng.

## 0. Tóm tắt
Chọn **một** cơ chế: **edge-line bias**. Sau khi mô hình viết xong dòng cạnh, mỗi token suy luận được cộng một bias học được (theo lớp, theo head, có hướng) vào attention logit tới đúng các token cạnh chứa biến đang được xét. Đồ thị lấy từ **dòng cạnh mô hình tự viết từ đề**, không cần người đưa vào. Python chỉ tách chuỗi `a->b` / `a<-b`, không tính tổ tiên, collider, đường hay d-separation.

Điểm phải nói trước: bằng chứng cho bias mềm là lẫn lộn (mục 2), nên rủi ro số một là bias trơ. Đề xuất có luật bác bỏ riêng cho chuyện đó. Theo luật đã đăng ký của Round 110, nếu dạng `local` đạt thì không thêm thành phần nào cho back-door; P4 chỉ được chạy theo điều kiện ở mục 3.9.

## 1. Khảo sát
Trạng thái: **M** = đã mở toàn văn và đọc đoạn phương pháp cùng bảng hoặc đoạn kết quả chính (trích bằng pdftotext, không đọc trọn bài). **P** = đã tải, chỉ đọc tóm tắt và vài đoạn. **S** = chỉ thấy qua tìm kiếm. Venue chỉ ghi khi trang đầu của bài nêu.

### 1.1 Đã mở (M)
| arXiv, venue | Cơ chế; mô hình | Số liệu đọc được | Dùng được | Cảnh báo |
|---|---|---|---|---|
| 2106.05234 Graphormer, NeurIPS 2021 | Bias attention theo SPD và cạnh; train từ đầu, đồ thị phân tử | MAE 0,2276 còn 0,1427 khi thêm spatial encoding; cạnh qua attn bias 0,1304 so với qua node 0,1328 | Dạng `logit + b[quan hệ]` | Không phải LLM |
| 2210.13148 DAGformer, NeurIPS 2023 | Mask theo reachability, thêm depth PE | code2 test F1 0,1670 lên 0,1895 | Mask cấu trúc có hướng | Thêm SPD hay hướng cạnh không khác đáng kể; reachability là closure, ở đây bị cấm |
| 2605.10247 GTLM | Bias SPD, RRWP, magnetic vào Llama-3.2-1B và 3.1-8B, cộng LoRA | Bỏ magnetic (có hướng): edge count 57,2 còn 8,9; SPD không hơn nhiễu seed | Tiền lệ LLM pretrained + bias + LoRA; bias phải có hướng | Đồ thị là đầu vào cho sẵn |
| 2606.15633 GaLA, KDD | Bias theo SPD, hệ số theo head, LLM đóng băng Qwen2.5-3B/7B, lớp nửa đầu | Cora Qwen2.5-3B: 82,9 lên 90,4; 7B: GaLA 93,2 còn LoRA 96,57 | Bias cộng vào logit giữ nguyên hành vi khi hệ số 0 | Thua fine-tune ở 7B |
| 2610.27439 GREG | Mask lân cận có scalar học được, GNN PE, LoRA; Qwen reasoning | Ngang G1-7B (baseline train bằng RL) | Mask đồ thị trong LLM reasoning | Cần GNN ngoài; đồ thị cho sẵn |
| 2410.14485 CaT, ICLR 2026 | Mask theo DAG trong transformer, do() bằng đệ quy; dữ liệu bảng | eATE toy: DAG đúng 0,058; DAG sai 1,382; transformer thường 2,379 | do() trên kiến trúc có mask | DAG sai làm ước lượng sai hẳn. Không phải LLM |
| 2509.01535 CAT | Loss ép attention vào token nhân quả (nhãn do LLM phụ); tới Llama-3.1-8B | STG OOD Llama-3.1-8B LoRA trung bình 72,15 lên 81,81 | Attention giám sát được ở 8B | Đồ thị nhân tử tổng hợp; alpha quá lớn làm hỏng |
| 2607.10386 Structured Thoughts | SFT với mask che phần nháp đã xong; 8B | Bật pruning: 73,6 còn 67,2 (giảm 6,4 điểm) | Cách cài mask theo span | Tiền lệ gần của ý A. **Mask gây hại** |
| 2406.06467 Inductive scratchpad, NeurIPS 2024 | Mask và đánh lại vị trí, chỉ thấy trạng thái trước; transformer nhỏ train từ đầu | Parity 30 lên 50 đến 55 bit; cộng 10 lên 18 chữ số | Bằng chứng gốc cho ý A | Không phải LLM pretrained |
| 2605.22221 SSA | Mask cố định che các khối quyết định cũ; transformer nhỏ | State-rebuilt: SSA 93,4 so với causal 4,8 | Mask ép dựa vào trạng thái | Train từ đầu; bài toán search |
| 2607.18820 CASE | Che instruction tới answer lúc suy luận, cộng fine-tune; Llama-3.1-8B, Qwen3-8B | Chỉ mask: acc 86,2 còn 84,4, FT tăng | Ablation tách train và mask | Che quá mạnh làm hỏng chỉ số và acc |
| 2602.02834 RASA | Ablation mask kề, bias loại cạnh; transformer nhỏ, KG | MetaQA 3-hop: chỉ bias 12,9; chỉ mask 85,4; đủ 92,6; Graphormer 93,3 | Cần đối chứng mask và bias riêng | **Bias đơn thuần có thể vô dụng** (dù Graphormer cùng bảng vẫn cao) |
| 2609.38684 CGA | Bias đồ thị khái niệm vào self-attention T5 | Bias trung bình 0,002, không đổi câu trả lời nào; tỷ lệ attention gold/distractor vẫn 2,76 khi tắt bias; nhân 1000 lần F1 0,188 còn 0,157 | Đo độ lớn bias so với logit; đối chứng tắt cơ chế | **Bias học được có thể trơ**, attention đẹp không chứng minh gì |
| 2304.14767 Attention knockout | Che cạnh attention để dò luồng thông tin; GPT-2, GPT-J | Che subject làm xác suất giảm tới 60% | Công cụ probe cho can thiệp bias | Phân tích, không phải phương pháp |
| 2412.18487 MAS | Mask theo khối lúc prefill, fine-tune Llama-3.2 1B/3B | Tăng 1 đến 7% trên commonsense; HellaSwag giảm | Đổi mask được nếu fine-tune cùng mask | Lợi ích phụ thuộc tác vụ |

### 1.2 Đã tải, đọc một phần (P)
| arXiv | Ý chính đọc được |
|---|---|
| 2505.16901 Code Graph Models | Mask attention theo code graph trên Qwen2.5-72B; SWE-bench Lite 43,00%; tóm tắt ablation nêu mask là cần thiết |
| 2506.13734 InstABoost | Bias hằng cộng vào key chỉ dẫn, mọi lớp mọi head, đánh giá trên Llama-3-8B; riêng Figure 3, mô hình learned reasoner nhỏ, độ đúng sạch 99,6 còn 99,3 khi B = 2,5 |
| 2505.02130 | LLM trên đồ thị dạng chữ: xáo thông tin kết nối gần như không đổi kết quả, tức mô hình không dùng cạnh qua attention |
| 2605.10503 Slash the Sink | Làm sắc attention cấu trúc; lợi cho mô hình tổng quát, rất ít cho mô hình đã fine-tune |
| 2409.04183 GALLa | Đồ thị vào qua GNN phụ lúc train; lập luận rằng mask đồ thị trái với causal LM và cần train lại nhiều |
| 2505.12025 SpotLight (bản v2 2026) | Cộng log-bias vào span người dùng chỉ định, không train |
| 2402.08939 Premise order | Đảo thứ tự tiền đề làm LLM giảm hơn 30% |
| 2402.14735 | Lý thuyết: gradient descent mã hoá đồ thị nhân quả trong attention (mô hình 2 lớp) |
| 2503.02854 | Cơ chế theo dõi trạng thái của LM khi hợp thành hoán vị |
| 2601.03043 Lil | Sparse attention làm chuỗi sinh dài thêm (tới 90% theo tìm kiếm) |
| 2601.22657 NAG | Mô hình đồ thị và chữ không dùng encoder ngoài |
| 2403.02178 Masked Thought | Che ngẫu nhiên token trong CoT lúc train |
| 2307.03172 Lost in the middle | Vị trí thông tin trong ngữ cảnh ảnh hưởng mạnh độ đúng |

### 1.3 Chỉ thấy qua tìm kiếm (S), không dùng số
2009.08366 GraphCodeBERT, 2410.15939 CausalGraph2LLM, 2508.12495 CDCR-SFT, 2508.15928 (causal discovery có mask tri thức), 2506.07501, 2204.06674 GAP, 2507.08704 KG-Attention, 2510.08966, 2212.00975, 2501.02393, 2604.11087 CausalGaze, 2604.16158 AtManRL, 2506.19143 Thought Anchors, 2510.03223 SELF-ANCHOR, 2510.19875 STREAM, 2607.22925, 2607.22629, 2511.07378, 2507.13332, 2608.17634 (graph surgery và do()).

Tổng: 48 bài tìm được, 15 bài mức M, 13 bài mức P, 20 bài mức S. Trong mức M có ít nhất 9 bài 2025 đến 2026.

## 2. Tiền lệ gần nhất và bằng chứng chống
**Gần nhất.** (1) GTLM 2605.10247: bias cấu trúc có hướng + LoRA trên LLM pretrained (M). (2) GaLA 2606.15633: bias theo quan hệ đồ thị giữa token, khởi từ mô hình gốc (M). (3) Structured Thoughts 2607.10386: mask theo span bật dần giữa chừng khi sinh (M). Trong các tìm kiếm của lượt này **chưa thấy** bài dựng bias từ dòng cạnh do chính mô hình sinh ra rồi bật giữa chừng cho các dòng sau. Phạm vi tìm hẹp, không đủ để tuyên bố mới.

**Chống lại ý.** Bias trơ (2609.38684). Chỉ bias thì 12,9 (2602.02834, train từ đầu). SPD không hơn nhiễu (2605.10247). Fine-tune thường hơn bias (2606.15633, 7B). Mask làm giảm điểm (2607.10386). DAG sai gây sai lớn (2410.14485). Cạnh đã nằm sẵn trong văn bản và mô hình chép đúng, nên LoRA có thể tự học tra cứu mà không cần bias.

## 3. Đề xuất

### 3.1 Lỗi nhắm tới
13/13 câu CLADDER sai là bỏ sót đường cửa sau sau một dòng cạnh đúng; đồ thị V1->X, V1->Y, X->Y đúng 3%. Mô hình không tra lại cạnh khi viết dòng sau.

### 3.2 Công thức
Hai anchor của token i, đọc từ văn bản tới hết token i (biến chỉ tính là xong khi có dấu phân cách theo sau):
- `head(i)`: biến đầu tiên trong đoạn hiện tại (sau xuống dòng hoặc `;`), tức nút đang được liệt kê hay mở rộng.
- `last(i)`: biến cuối cùng trong đoạn đó, tức nút đang đứng khi đi dọc đường.

Cần hai anchor vì trong `V1: V2,X` anchor cuối trôi sang hàng xóm còn anchor đầu giữ V1.

Với token j thuộc cạnh e = (a, b) của dòng cạnh, ở lớp l, head h, kênh c ∈ {head, last}, u = anchor c của i:

    rel_c(i,j) = out   nếu u = a
                 in    nếu u = b
                 other nếu e không chạm u
    logit'(i,j) = q_i·k_j/√d + Σ_c w[l,h,c,rel_c(i,j)]

Token không thuộc dòng cạnh, token trước hoặc trên dòng cạnh, và đoạn không có biến: bias bằng 0 (cột 0 cố định). Khởi tạo w = 0, mô hình ban đầu đúng bằng mô hình gốc; gradient vẫn chảy vì w không bị nhân với cổng bằng 0.

### 3.3 Luồng dữ liệu
    đề bài -> [LLM] -> "Let X=...; V1=..."
                    -> "V1->X,V1->Y,X->Y"  --tách chuỗi--> khoá: token của từng cạnh (cố định từ đây)
                    -> token i -> đọc tiền tố -> (head, last) -> rel[2, i, j] -> + w vào logit lớp l head h -> token i+1

### 3.4 Gắn vào HuggingFace và KV cache
- Qwen3 và Llama: `model.layers[l].self_attn` (`Qwen3Attention`, `LlamaAttention`). `forward_pre_hook(with_kwargs=True)` sửa kwarg `attention_mask`, không sửa mã mô hình. Một pre-hook trên decoder `model` đọc `input_ids` và `cache.get_seq_length()` để tính `rel` một lần cho mỗi forward.
- Mask 4D của transformers 5.x dùng chung cho mọi lớp và với sdpa là kiểu bool. Hook đổi bool thành float (ô cấm bằng `finfo(float16).min`), cộng bias `B x H x q x kv`, chạy được cả `sdpa` và `eager`. Khi mask là `None` thì dựng mask causal trước.
- KV cache: K, V không đổi nghĩa; bias chỉ tác động hàng query mới. Mỗi hàng batch có một tracker tăng dần. Sau `cache.crop` tracker tự cắt và đọc lại.
- Chỉ dùng greedy hoặc sampling. Beam search đảo cache, chưa hỗ trợ.
- Lỗi đã sửa: khi thay đồ thị trong bias, gán cạnh theo chỉ số làm cạnh không đổi bị sai nhãn (55/66 cặp E4a khác hơn một vị trí sau khi sắp xếp); nay cạnh không đổi giữ đúng token của nó, selftest có kiểm.
- Chạy cả lượt áp đúng quy tắc theo từng hàng, không dùng đồ thị cuối cho token đứng trước nó.

### 3.5 do(X): cắt cạnh nào, và nó có nghĩa gì
- `do(X)` cắt cạnh **vào** X. Phép thử back-door trong `localtrace.py` bỏ mũi tên **ra** khỏi X. Hai phép khác nhau; code có riêng `cut_into` và `cut_out`.
- Cắt trong bias **không xoá thông tin**: dòng cạnh vẫn đọc được và K, V của các token sau đã mã hoá đồ thị cũ. Đây là probe hay can thiệp mềm trên một kênh, không phải do() trên mô hình. Đầu ra trước và sau cắt so được: crop cache về cuối dòng cạnh rồi sinh lại.
- Cạnh bị cắt chuyển sang loại `other`.

### 3.6 Dữ liệu, loss, tham số, chi phí
- Dữ liệu: `localtrace.train_items(1600, 100, pairs=True, "local")`, đúng tập của Round 110 (đồ thị 4 đến 6 biến, sinh bởi `synth.py`, không có đồ thị CLADDER). Không cần nhãn mới.
- Loss: cross-entropy trên lời giải như Round 110. Không loss phụ.
- QLoRA r 16, lr 1e-4; bias lr 0,03, không weight decay; accum 8; một epoch.
- Đánh giá tách kernel: `--load <outdir>` nạp adapter và bảng bias, `--sets` chọn bộ đo.
- Tham số thêm: L x H x 2 x 3. Qwen3-8B: 36 x 32 x 6 = 6912. Llama-3.1-8B: 32 x 32 x 6 = 6144.
- Bộ nhớ (ước lượng, chưa đo): train batch 1, L = 1400, bias tạm 32 x 1400 x 1400 float32, khoảng 250 MB mỗi lớp; có gradient checkpointing. Sinh tự do q = 1 thì không đáng kể. Prefill có lời giải ép sẵn tốn B x H x L x L nên code dùng batch 4. **Chưa kiểm**: với mask cần gradient, sdpa trên T4 có thể rơi về kernel math, chậm và tốn hơn.
- Giờ T4 (chưa đo). Mọi arm cùng số bước optimizer (câu quá dài bị loại trước khi train, không dừng theo giờ), `lm_head` chỉ tính ở vị trí đích, weight decay 0 như `distill.train`. Train 200 bước dự trù 1 đến 1,5 giờ (mốc: arm trace Round 83, 250 bước trong 54 phút, lời giải ngắn hơn và không bias). Đánh giá đầy đủ gồm khoảng 19 batch E4a, 19 batch đồ thị lớn ngân sách 1100 token, 11 batch CLADDER, 34 batch ép sẵn cỡ 4, cộng `ablate`: dự trù thêm 2 đến 3 giờ cho arm `bias`, nên **không** vừa một pilot 2 giờ. Chia: kernel train (`--sets none`) rồi kernel đánh giá (`--load`). Tổng bốn arm dự trù 10 đến 12 giờ GPU, ghi vào `docs/gpu_budget.md` trước khi push. Pilot tối thiểu: `bias` và `lora`, `--sets big --n_big 60`, chỉ để xem kênh có sống không, không dùng để kết luận ngưỡng.

### 3.7 Đối chứng và ablation
| Arm | Ý nghĩa |
|---|---|
| `lora` | Cùng script, cùng dữ liệu, không bias: baseline cùng chi phí |
| `perm` | **Đối chứng chính**: hoán vị nhãn biến của đồ thị trong bias (cố định mỗi câu). Cùng số cạnh, cùng bậc, cùng tham số, địa chỉ sai |
| `undirected` | Gộp out và in: đo giá trị của hướng |
| `hard` | Cạnh không chạm anchor bị che hẳn: so bias mềm với mask. Theo RASA và Structured Thoughts, chiều nào cũng có thể xảy ra |
| oracle (không cài) | Bias tổ tiên, collider: **vi phạm luật không engine**, chỉ được gọi là trần trên |

Không chọn ý A (mask tiền đề theo dòng) làm cơ chế chính: dòng cạnh là tiền đề của mọi dòng nên mask theo dòng không ép tra đúng cạnh; xác định tiền đề lúc sinh tự do gần với việc chạy thuật toán tìm kiếm; và 2607.10386 cho thấy mask có giá.

### 3.8 Phép đo
Cặp E4a 0 đến 149 (phát triển); 150 cặp đồ thị 7 đến 10 biến từ `big_pairs(150, 9001)` (phát triển, không đụng 300 cặp niêm phong); 165 câu CLADDER back-door (kiểm quên); tỷ lệ theo trạng thái của khảo sát M: `text_swap`, thay dòng cạnh bằng dòng của đồ thị đổi một cạnh. Ablation lúc suy luận trên mô hình `bias` đã train (`ablate`): đặt bảng bias về 0, và hoán vị địa chỉ. `bias_swap` (chữ giữ đồ thị A, bias theo đồ thị B) **chỉ mô tả**: bias nói nhìn vào đâu chứ không đổi nội dung ở đó, nên biến hàng xóm chỉ có ở B không nằm trong key hay value nào; đòi lời giải B chính xác gần như không đạt được ngay cả khi bias hoạt động. Đầu ra thô lưu `.jsonl.gz`.

### 3.9 Điều kiện chạy và ngưỡng đăng ký trước
**Cổng CPU trên đầu ra đã lưu của Round 110** (`--lookup_gate items_e4a.csv.gz`, `items_big.csv.gz`): trong các lời giải có dòng sai, ít nhất **40%** dòng sai đầu tiên phải là tra hàng xóm (bảng Parents, Children, Descendants, hoặc danh sách `Next` sai khi nút, hướng và luật đúng). Ở dạng `local` các bảng được viết ngay sau dòng cạnh và các dòng sau có thể đọc bảng, nên nếu lỗi nằm ở hàng đợi, collider hay quyết định dừng thì P4 không có gì để chữa.

**Chỉ chạy** nếu qua cổng đó và Round 110 để lại khoảng trống: `local` dưới 90% cặp E4a, hoặc đạt E4a nhưng kém trên đồ thị lớn (dưới 75% cặp hoặc dưới 75% lời giải không dòng sai). Nếu `local` đạt cả hai, không chạy P4 cho back-door. Nếu chạy theo dạng `line` thì ghi trước; dạng mặc định là `local`.

| Giả thuyết | Ngưỡng |
|---|---|
| H-P4a (**chính**) | 150 cặp đồ thị lớn: `bias` trừ `lora` ít nhất +8 điểm cặp, cận dưới bootstrap theo story > 0 |
| H-P4b | cùng bộ: `bias` trừ `perm` ít nhất +8, cận dưới > 0 (địa chỉ đúng là nguyên nhân) |
| H-P4c (kênh sống) | mô hình `bias` đã train, cùng bộ: đặt bảng về 0 **và** hoán vị địa chỉ, mỗi phép làm tỷ lệ lời giải không dòng sai giảm ít nhất 10 điểm |
| H-P4d (phụ) | E4a: `bias` không kém `lora` quá 3; CLADDER back-door không giảm quá 3 |
| Mô tả | `text_swap`, `bias_swap`, độ lớn \|w_out − w_other\| |

**Bác bỏ**: H-P4a, H-P4b hoặc H-P4c hỏng thì đóng, không cứu bằng thêm loại quan hệ. Công suất: 150 cặp cho khoảng tin cậy cỡ ±10 điểm (ước lượng thô), nên chênh nhỏ hơn sẽ không kết luận được.

### 3.10 Cổng CPU
| Cổng | Ngưỡng | Kết quả |
|---|---|---|
| Selftest cơ chế | tất cả đạt | đạt (mục 4) |
| Tách được dòng cạnh trên đầu ra thật đã lưu (Round 85, trace-v3) | ít nhất 95% | CLADDER 165/165, synthetic 199/199. Lần đầu 158/165; 7 câu viết `V1<-X`, đã thêm cú pháp này |
| Dòng sau dòng cạnh có anchor | mô tả | 382/661 và 504/796. Mẫu các dòng không có anchor ở CLADDER là dòng kết luận và dòng `Method k adjusts for nothing`. Độ phủ mỗi dòng, không phải tỷ lệ token. Đầu ra lưu bị cắt 1200 và 800 ký tự; dạng `line`, chưa có đầu ra `local` |
| Anchor trên lời giải vàng dạng `local` (400 câu train) | mô tả | dòng sau dòng cạnh có anchor 3905/5014 (77,9%); `head` đúng biến đang mở rộng 25456/25456 token ở dòng tìm kiếm, đúng biến đang liệt kê 13830/13830 token ở bảng Parents, Children. Đúng theo cách dựng định dạng, chỉ xác nhận không có lỗi cài đặt |
| Cổng lỗi tra cứu (Round 110) | ít nhất 40% | **chưa chạy**: chưa có đầu ra Round 110. Code đã thử trên lời giải giả |
| Smoke `run()` trên mô hình và tokenizer ký tự khởi tạo ngẫu nhiên, CPU | chạy hết | train `bias`, `lora`, `perm`; nạp lại bằng `--load`; các bộ e4a, follow, ablate. Mọi độ đúng 0 như mong đợi |

### 3.11 Lý do lớn nhất khiến thất bại
0. **Bảng làm thừa dòng cạnh.** Ở dạng `local`, bảng Parents và Children ghi lại hàng xóm; bias tới dòng cạnh chủ yếu chỉ giúp các dòng bảng.
1. **Bias trơ hoặc thừa.** Chữ đã chứa cạnh; LoRA tự học tra cứu, w gần 0, hoặc w lớn mà đầu ra không đổi.
2. **Lỗi không nằm ở tra cứu.** Nếu mô hình tra được cạnh mà sai ở hàng đợi, collider hay quyết định dừng, bias một bước không giúp. Bias cũng chỉ trỏ tới token cạnh, không nói phải làm gì với chúng.
3. **Anchor sai chỗ.** Ở dòng tìm kiếm `V1 up: ... Next X up, V2 down. Queue: ...`, `head` giữ V1 suốt dòng còn `last` trôi theo hàng đợi; khi quyết định phần tử kế tiếp cả hai có thể không phải biến cần tra. Quy tắc anchor gắn với định dạng lời giải.

### 3.12 Tổng quát và thực tế, giới hạn
- Đồ thị: mô hình tự đọc từ đề và viết ra. Đọc sai thì bias ép theo đồ thị sai, nên phải báo cáo độ đúng dòng cạnh. Với đề thật không nêu cạnh, bước đọc này chưa được kiểm.
- Chỉ áp cho lời giải có dòng cạnh dạng `a->b` và tên biến `X, Y, Vk`. Tên tự do cần sửa regex và bảng tên.
- Áp được cho loại câu khác nếu lời giải viết dòng cạnh; chưa có dữ liệu kiểm.
- Lúc trả lời không có engine luật; có một bộ tách chuỗi trong vòng sinh. Phải nêu rõ.

**Tính mới (nói thận trọng):** bias theo đồ thị trong attention đã có nhiều tiền lệ. Phần có thể khác là đồ thị do chính mô hình sinh, địa chỉ theo biến đang xét, bật giữa chừng, và phép đo `bias_swap`. Chưa đủ để tuyên bố mới.

**Tự chấm (1 đến 5):** khả thi **4** (cơ chế chạy đúng trên CPU, ít tham số, chưa đo chi phí GPU); tính mới **2** (ghép các thành phần đã có); tổng quát **2** (gắn với định dạng và một loại câu); thực tế **2** (chỉ hơn engine ở nơi engine không chạy được, mà P4 chưa mở được nơi đó). Xác suất qua cả H-P4a và H-P4b tôi đánh giá thấp; giá trị chắc hơn là phép đo mô hình có dùng cạnh qua attention hay không.

## 4. Code và selftest
`proposals5/p4_dag_attention.py`: `Tracker`, `EdgeLineBias`, `run()` (pilot: arm `lora|bias|perm|undirected|hard`), `gate()`, `selftest()`.

Đầu ra thật (`OMP_NUM_THREADS=1 python proposals5/p4_dag_attention.py --selftest`, bỏ các FutureWarning của transformers 5.26):

```
[0] causal annotation: 46 prefixes agree with the full text
[qwen3 1] zero table = base (max diff 0.0e+00); hooks removed = base bit for bit; rows up to the edge line unchanged; after it the bias moves logits by up to 4.76
[qwen3 2] one edge reversed in the bias only: logits move 4.23 after the edge line, 0 before; cutting the arrows out of X in the bias: 3.99
[qwen3 3] unparsable edge line: bias off, output equals the base model bit for bit
[qwen3 4] sdpa = eager in modes ('bias', 'perm', 'undirected', 'hard') (max diff 4.6e-06); the control modes differ from 'bias'
[qwen3 5] KV cache, token by token vs one pass: max logit diff 5.8e-06 (the bias itself moves this batch by 5.70); rows alone = rows in batch; crop+replay diff 5.0e-06; model.generate (12 new tokens x 2) equals the uncached argmax
[qwen3 6] gradient reaches the 72 bias parameters (all three types) and LoRA, nothing frozen; same with gradient checkpointing
[llama 1] zero table = base (max diff 0.0e+00); hooks removed = base bit for bit; rows up to the edge line unchanged; after it the bias moves logits by up to 5.53
[llama 2] one edge reversed in the bias only: logits move 4.75 after the edge line, 0 before; cutting the arrows out of X in the bias: 4.85
[llama 3] unparsable edge line: bias off, output equals the base model bit for bit
[llama 4] sdpa = eager in modes ('bias', 'perm', 'undirected', 'hard') (max diff 6.1e-06); the control modes differ from 'bias'
[llama 5] KV cache, token by token vs one pass: max logit diff 1.3e-05 (the bias itself moves this batch by 7.50); rows alone = rows in batch; crop+replay diff 7.9e-06; model.generate (12 new tokens x 2) equals the uncached argmax
[llama 6] gradient reaches the 72 bias parameters (all three types) and LoRA, nothing frozen; same with gradient checkpointing
selftest passed in 1.1 s
```

## 5. Chưa kiểm được
GPU, bitsandbytes 4 bit, autocast fp16 với mask float; backend sdpa khi mask cần gradient; bộ nhớ và giờ T4; tokenizer thật của Qwen3 và Llama (chỉ dùng tokenizer giả có mảnh tách và gộp); phiên bản transformers trên Kaggle; arm `undirected`, `hard` trong `run()` chưa chạy riêng; bất kỳ hiệu quả nào lên độ đúng; kết quả Round 110 chưa có khi viết.
