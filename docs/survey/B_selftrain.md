# Direction B: self-training trên own chains ở 7B đến 14B (survey update 2025 đến 2026)

Bổ sung cho `docs/survey/training_faithfulness.md` (P1 rank 1: DPO cộng NLL trên own right và wrong chains). Ngày viết: 2026-12-01. Mỗi nguồn dưới đây đã được mở (abstract hoặc HTML); cột Đọc ghi phần đã đọc. Những nguồn không mở được (ESSA 2507.04453 chỉ trả về PDF nén) không được dùng.

## 1. Bối cảnh số liệu của luận văn

* Qwen3-8B trên GSM-Plus numeric variants (Round 53, fp16, 402 questions): greedy 82.8%, majority của 4 samples 83.8%, oracle any-sample 89.1%. Qwen2.5-14B NF4: 84.9, 86.1, 91.3.
* Tính lại từ `results/vote/q3-8b/chains_text.csv` (không GPU): 13.9% questions có cả sample đúng và sai trong 4 samples (mixed), 10.9% sai cả 4. Độ dài chain trung bình khoảng 430 ký tự, tức khoảng 120 đến 150 tokens.
* Oracle gap khoảng 6 điểm cho thấy đáp án đúng nằm trong distribution của model ở khoảng một nửa số câu nó sai. Đây đúng là vùng mà self-training dạng sharpening có thể chạm tới. Phần còn lại (khoảng 11% sai cả 4 samples) nằm ngoài tầm của mọi method chỉ học từ own samples.

## 2. Kết quả 2025 đến 2026 liên quan

| Nguồn | Đọc | Setting | Kết quả chính | Ý nghĩa cho Round 58 |
|---|---|---|---|---|
| Yue et al., Does RL really incentivize reasoning capacity beyond the base model, NeurIPS 2025 oral, https://arxiv.org/abs/2504.13837 | abstract | RLVR trên nhiều model families, math, code, visual | RLVR thắng base ở pass@1 nhưng base thắng ở pass@k với k lớn; gain là sampling efficiency, bị chặn bởi base; distillation thì đưa vào pattern mới | Với Qwen3-8B, trần thực tế của self-training gần với oracle at N (89.1 ở N = 4), không cao hơn. Gain kỳ vọng là chuyển một phần của gap 82.8 đến 89.1 thành pass@1 |
| Shao et al., Spurious Rewards, ICML 2026, https://arxiv.org/abs/2506.10947 | abstract | GRPO trên Qwen2.5-Math-7B | Random reward cho plus 21.4 điểm MATH-500, ground truth plus 29.1; hiệu ứng thường không có ở Llama3 và OLMo2 | Gain trên Qwen ở benchmark công khai có thể không đến từ reward signal. Round 58 cần control: arm rft (không dùng negatives) và một benchmark ít bị nhiễm (GSM-Plus numeric variants có số mới) |
| Wu et al., Reasoning or Memorization, https://arxiv.org/abs/2507.10532 | abstract | Qwen2.5 series, MATH-500, AMC, AIME | Contamination là nguyên nhân chính của gain với spurious reward; trên RandomCalculation (sạch) chỉ reward đúng mới cho gain ổn định | Lý do chọn GSM-Plus numeric variants (số thay đổi) thay vì GSM8K test làm metric chính |
| Wang et al., RL with one training example, NeurIPS 2025, https://arxiv.org/html/2504.20571v3 | HTML (phần đầu) | GRPO, Qwen2.5-Math-1.5B và 7B, Llama-3.2-3B-Instruct, R1-Distill-Qwen-1.5B | Qwen2.5-Math-1.5B MATH500 36.0 lên 73.6 với một example; nhưng Llama-3.2-3B-Instruct chỉ 17.5 lên 19.0, R1-Distill 44.9 lên 46.3; batch 128 x 8 responses mỗi step, 500 steps | Gain lớn chỉ ở base models chưa post-train; model đã post-train (instruct, distilled) tăng 1 đến 2 điểm. Qwen3-8B thuộc nhóm thứ hai |
| Qwen3 Technical Report, https://arxiv.org/html/2505.09388v1 | HTML (post-training) | Qwen3-8B | 8B được post-train bằng strong-to-weak distillation (off-policy rồi on-policy logit distillation từ Qwen3-32B hoặc 235B); report so sánh RL trên 8B (17,920 GPU hours) với on-policy distillation (1,800 GPU hours) và distillation tốt hơn; non-thinking MATH-500 87.4 | Qwen3-8B đã được tối ưu mạnh trên math bằng teacher lớn; headroom cho self-training từ chính nó nhỏ. Dự báo gain ở mức của Step-DPO cho 7B đã tune (0 đến 1.5 điểm) |
| Iterative DPO, https://arxiv.org/html/2503.12854v3 | HTML | DPO một vòng trên own samples, nhãn outcome hoặc PRM; Qwen2.5-3B, 7B, Llama3.1-8B base; DPO-VP trên Qwen2.5-Math-7B | Qwen2.5-7B (base) GSM8K greedy 86.4 lên 89.8 với outcome labels (90.3 với PRM); Qwen2.5-3B 74.7 lên 83.8; Llama3.1-8B 47.4 lên 49.8. DPO-VP: 4 A800 dưới một ngày, sampling 2 đến 2.5 giờ mỗi vòng bằng vLLM, training khoảng 1 giờ | Bằng chứng gần nhất cho DPO với nhãn outcome ở 7B: plus 3.4 điểm GSM8K, nhưng trên base model (không phải instruct), full fine-tune, data từ 8K questions. Ở instruct model đã distill gain nhỏ hơn |
| Think, Prune, Train, Improve, https://arxiv.org/html/2504.18116v1 | HTML (results) | SFT lặp trên own correct chains (rejection sampling), 10 solutions mỗi question, 2000 examples mỗi vòng | Gemma-2-9B GSM8K 66.4 lên 81.1 (vòng 1), 82.4 (vòng 3); Gemma-2-2B 41.9 lên 57.6 | Rejection-sampling SFT cho gain lớn khi base yếu (66%); không áp dụng trực tiếp cho base 83% đã distill. Vòng 2 và 3 chỉ thêm khoảng 1 điểm: saturation nhanh |
| Self-Training with DPO, https://arxiv.org/html/2407.18248 | HTML (abstract, method) | Flan-T5, DPO step cộng SFT step lặp | Gain in-domain GSM8K và out-of-domain | Chỉ small models; nêu để đủ họ method |
| Unsloth GRPO tutorial, https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo | trang docs | QLoRA GRPO trên GPU 16 GB miễn phí | Quy tắc VRAM xấp xỉ bằng số tham số; khuyến nghị ít nhất 300 steps, khoảng 30 phút cho model nhỏ; không có số cho 8B trên T4, không nói về fp16 | GRPO online với group size 8 cho 8B trên T4 không có báo cáo compute đáng tin; giữ nguyên quyết định loại GRPO của survey trước |
| Memory-constrained RL, https://arxiv.org/html/2504.20834v1 | HTML | Qwen2-1.5B LoRA, GRPO full-token baseline | GRPO với LoRA không cải thiện base trên SVAMP (45.0 lên 46.7) trong khi biến thể của họ lên 70 | Rủi ro thêm cho LoRA GRPO ở budget nhỏ; small model, chỉ làm cảnh báo |

Nguồn của survey trước vẫn dùng: Step-DPO (Qwen2-7B GSM8K plus 0.3, MATH plus 1.0), Iterative RPO (NLL term là crucial), Setlur et al. (random pairs không thắng SFT, per-step credit thì có), RFT (Yuan et al.).

## 3. Gain và compute thực tế cho Round 58

* **Gain kỳ vọng.** Qwen3-8B là model đã distill từ teacher lớn với RL ở teacher. Các nguồn trên cùng chỉ một hướng: model đã post-train tăng 0 đến 2 điểm từ self-training (Step-DPO 7B plus 0.3 đến 0.5 GSM8K; 1-shot RLVR trên instruct và distilled models plus 1.4 đến 1.5), trong khi base models tăng 3 đến 37 điểm. Prior của Round 58: rft khoảng 0 (Round 34), dpo plus 0.5 đến 1.5 điểm trên GSM-Plus. Ngưỡng plus 2 của pre-registration là ngưỡng một kết quả có ích thực tế, không phải dự báo.
* **Trần.** Theo Yue et al., trần gần oracle at N; ở N = 4 là 89.1 (Round 53), tức tối đa khoảng 6 điểm. Nếu dpo đạt plus 2 điểm thì nó lấy khoảng một phần ba gap.
* **Data.** Các paper có gain dùng 2K đến 10K pairs hoặc examples. Với 2xT4 và HF generate, Round 58 có khoảng 4,000 chains (planning figure 10 chains mỗi phút mỗi T4 cho Qwen3-8B NF4, chưa đo; Round 53 đo khoảng 22 chains mỗi phút cho 8B fp16 trên hai GPU kể cả scoring), tức khoảng 150 đến 400 pairs. Đây là ít hơn một bậc so với literature, nên không có gain cũng là kết quả dễ xảy ra.
* **Compute.** DPO-VP: khoảng 1 ngày trên 4 A800. Round 58: khoảng 13 kernel giờ trên 2xT4 (chi tiết trong `docs/prereg/R58_B.md`). QLoRA với fp16 autocast và GradScaler (T4 không có bf16); LoRA weights fp32; adapter không merge vào NF4.
* **Không dùng trl.** DPO loss viết trực tiếp trong `hgcd/selftrain.py` (khoảng 30 dòng, cùng dạng với `hgcd/cfrl.py` Round 11), reference log-probs tính một lần trước khi gắn adapter. Lý do: trl đổi API DPOTrainer giữa các versions, và notebook cài transformers mới nhất với `-U`.

## 4. Điểm mới của Round 58 so với literature

Không paper nào ở trên đo vai trò causal của chain sau self-training. RFEval (trong survey trước) báo faithfulness và accuracy gần như độc lập ở RL objectives, nhưng bằng đo đạc kiểu binary (answer có đổi không). Round 58 dùng exact implied answers của `hgcd/gsmprop.py` trên cùng prefixes của base model cho mọi arm, nên tách được ba khả năng sau training: chain vẫn là mediator (propagate giữ nguyên), model học tự kiểm tra (repair tăng), hoặc chain bớt là mediator (other tăng).

## 5. Contamination và generality

* GSM-Plus numeric variants đổi số của GSM8K test questions, nên memorization của GSM8K test không cho đáp án đúng. Training chỉ trên GSM8K-train; GSM-Plus dẫn xuất từ test, không chồng lên train.
* Method không có code per-domain: nhãn duy nhất là gold final answer so với số sau the answer is. Parser equation chỉ có trong evaluation.
