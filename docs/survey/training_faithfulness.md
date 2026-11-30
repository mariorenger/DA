# Training methods that make CoT causally faithful or self-verifying (2023 to 2026)

Survey và đề xuất thí nghiệm cho luận văn về causal interventions trên chain-of-thought. Phạm vi: các phương pháp training làm cho CoT trở thành causal mediator thật sự hoặc làm cho model tự kiểm tra được bước suy luận. Tài liệu viết sau khi đọc REVIEW.md Round 33 đến 53 và `docs/research_constraints.md`. Ngày viết: 2026-11-30.

## 0. Bối cảnh từ luận văn (những gì survey phải giải thích)

* Round 33, 42: một cue ngắn sau chain làm follow rate của planted wrong result giảm từ 80 đến 100% xuống thấp: với cue recompute còn 8 đến 12% ở Qwen2.5-3B và 7B nhưng 32 đến 49% ở hai model Qwen3; với cue wait còn 0 đến 9% ở mọi model trừ Qwen2.5-3B (50 đến 54%). Copy là default, không phải incapacity.
* Round 36: cue distillation đổi được default (follow còn 2 đến 13%) nhưng tốn 2 đến 3 lần tokens và clean accuracy thay đổi từ minus 17.4 đến plus 3.2 điểm tùy model.
* Round 37 đến 39: conditional trigger chọn lọc hoàn hảo trên planted mismatch ở Qwen3 (99.5 so với 0.0) nhưng chỉ bắn trên 2 đến 3% natural wrong chains, repair 0 đến 2%.
* Round 40: train trigger trên chính lỗi của model: chỉ 7 đến 14% natural wrong chains được recompute sửa đúng, nên chỉ có 11 đến 37 positives; H-R1, H-R2, H-R3 đều fail.
* Round 11 H-B: counterfactual DPO kiểu FRODO trên CLUTRR giảm wrong-copy follow (26.7 xuống 4.5%) nhưng làm mất 5 đến 13 điểm accuracy trên long chains. Round 34: SFT trên own correct chains không đổi accuracy (không có headroom).
* Round 44 đến 49: với exact implied answer (`hgcd/gsmprop.py`), model propagate một do-intervention trên intermediate result trong 62 đến 79% trường hợp và repair 6 đến 12%; cue làm repair lên 48 đến 97%. SFT trên own chains không đổi propagate rate (H-G3). Ở 14B NF4: propagate 68.8, repair 19.4.
* Round 52 (Qwen3-8B, GSM-Plus numeric, base 79.3%): 112 trên 124 wrong chains là reasoning errors, chỉ 12 là arithmetic slips; không trigger nào thắng random trigger; oracle cue tại slip sửa 0 trên 12. Ở chain level, hidden-state probe tách wrong và right chain với AUROC 0.70 đến 0.76 (descriptive).
* Round 53 (đã pre-register, chưa có verdict khi viết): probe-weighted và confidence-weighted voting trên N = 4 samples.

Kết luận vận hành cho survey: mọi phương pháp dựa trên step-level repair tại inference đã thất bại ba lần; lỗi còn lại của model trên 7B chủ yếu là reasoning errors; đòn bẩy còn lại là (a) thay đổi first-pass policy bằng training trên lỗi tự sinh với tín hiệu từ gold answer hoặc rollouts, và (b) chọn ở chain level bằng một verifier.

## 1. Danh sách papers đã mở

Cột Verified: `full` nghĩa là đã mở HTML full text và kiểm tra các con số ghi ở đây; `abstract` nghĩa là chỉ mở trang arXiv abstract, các con số ghi lại là của abstract, model size hoặc benchmark numbers có thể thiếu. Các paper chỉ xuất hiện trong REVIEW.md (ReProbe, DeepConf, Beyond Uniform Credit, SSVPO, Self-Correction Bench, causal distillation của Wu et al.) không được liệt kê vì lần này không mở lại. CASE (arXiv 2607.18820) chỉ thấy trong search snippet nên bị loại.

### 1.1 Faithfulness rewards, counterfactual training, causal consistency losses

| Paper | Link | Verified | Nội dung đã kiểm tra |
|---|---|---|---|
| FRODO, Paul et al., EMNLP Findings 2024 | https://arxiv.org/abs/2402.13950 | full | Hai module: inference module train bằng DPO với implicit causal reward, reasoning module với loss L_LM + L_counter (answer sai khi rationale counterfactual) + margin ranking trên indirect effect (m = 1.0). Models T5-large 770M, T5-3B, LLaMA-2-7B, Mistral-7B. Datasets StrategyQA, QuaRel, OBQA, QASC (không có GSM8K trong phần training). LLaMA-2-7B StrategyQA 79.4 lên 81.5, QASC 54.6 lên 63.4; Mistral-7B QuaRel 70.8 lên 78.2; trung bình plus 4.1 so với SFT+CoT. Ablation: bỏ counterfactual loss mất khoảng 3.1. Robustness (CIE) StrategyQA 32.2 lên 39.9. Không có compute. |
| Causal Consistency Regularization / CSR, Akter và Shihab | https://arxiv.org/html/2509.01544v3 | full (phần đầu) | Editor nhỏ (6 layers, REINFORCE) đổi operator trong trace, verifier xác nhận trace bị phá, thêm KL term giữa answer distribution gốc và counterfactual, lambda 0.3 đến 0.7. Testbed chính Llama-2-13B, replication trên Llama-3-8B, Mistral-7B, Qwen2-7B, Gemma-2-9B. GSM8K: accuracy 80.5 so với PRM 81.7 (thấp hơn 1.2), COS faithfulness 85.1 so với 52.3. Overhead khoảng 9%. Preprint chưa được replicate, claim lớn; verifier operator-swap là code riêng cho arithmetic. |
| Counterfactual Simulation Training, Hase và Potts, COLM 2026 | https://arxiv.org/abs/2602.20710 | abstract | Reward CoT giúp simulator đoán output trên counterfactual inputs. Monitor accuracy trên cue-based counterfactuals plus 35 điểm, simulatability trên generic counterfactuals plus 2. Models tới 235B, tên không có trong abstract. Không báo accuracy gain trên task. |
| Measuring and curing reasoning rigidity, Basu và Chakraborty | https://arxiv.org/abs/2603.22816 | abstract | Metric SLRC (step necessity), training LC-CoSR. Đánh giá 16 frontier models. Abstract không có accuracy metric. Preprint, claim lớn, chưa replicate. |
| RFEval, Han et al. | https://arxiv.org/abs/2602.17053 | abstract | 7186 instances, 7 tasks, 12 open-source reasoning models; output-level counterfactual interventions. RL-style objective trên SFT có thể giảm faithfulness khi accuracy giữ nguyên; tương quan accuracy và faithfulness yếu, không significant. |
| On the Hardness of Faithful CoT, Tanneru et al. | https://arxiv.org/abs/2406.10625 | abstract | Thử ICL, fine-tuning, activation editing để tăng faithfulness: chỉ có gain nhỏ trong controlled settings, không generalize. |
| Measuring Faithfulness in CoT, Lanham et al. 2023 | https://arxiv.org/abs/2307.13702 | abstract | Interventions adding mistakes và paraphrasing; model lớn hơn thường kém faithful hơn trên đa số tasks. |
| Reasoning Models Don't Always Say What They Think, Chen et al. 2025 | https://arxiv.org/abs/2505.05410 | abstract | Outcome-based RL ban đầu tăng faithfulness rồi plateau. |
| Interchange Intervention Training, Geiger et al. | https://arxiv.org/abs/2112.00826 | abstract | Align biến của causal model với representation, train để model khớp counterfactual behaviour khi swap representation; tasks MNIST-PVR, ReaSCAN, MQNLI. Cần một causal model viết tay và alignment search, nên không hợp constraint general method. |

### 1.2 Process supervision và PRMs

| Paper | Link | Verified | Nội dung đã kiểm tra |
|---|---|---|---|
| Let's Verify Step by Step (PRM800K), Lightman et al. | https://arxiv.org/abs/2305.20050 | abstract | 800K human step labels; process supervision vượt outcome supervision; process-supervised model giải 78% một representative subset của MATH test. Base model và con số outcome supervision không có trong abstract. |
| Math-Shepherd, Wang et al. | https://arxiv.org/html/2312.08935 | full | Step label tự động: completer sinh N completions từ mỗi prefix, hard estimation = có ít nhất một completion đúng gold. Training data dùng LLemma-7B completer, N = 8. Trong quality analysis (completer khác: LLaMA2-70B fine-tuned trên MetaMATH), HE đạt 86% accuracy so với 160 human labels ở N = 4 và giảm khi N lớn hơn (false positives). Step-by-step PPO: Mistral-7B GSM8K 77.9 lên 84.1, MATH 28.6 lên 33.0; LLaMA2-7B 66.6 lên 73.2 và 19.2 lên 21.6. Best-of-256 với DeepSeek-67B: 93.3 GSM8K, 47.0 MATH500. |
| OmegaPRM, Luo et al. | https://arxiv.org/abs/2406.06592 | abstract | MCTS với binary search để tìm first error bằng MC rollouts, hơn 1.5M annotations. Gemini Pro MATH500 51 lên 69.4, Gemma2-27B 42.3 lên 58.2 (PRM + weighted self-consistency). |
| Rewarding Progress (PAV), Setlur et al. | https://arxiv.org/abs/2410.08146 | abstract | Process reward = progress (thay đổi xác suất thành công trước và sau step) dưới một prover policy khác base policy. Search hơn ORM trên 8% accuracy, 1.5 đến 5 lần compute-efficient; online RL sample efficiency 5 đến 6 lần. |
| The Lessons of Developing PRMs, Zhang et al. (Qwen) | https://arxiv.org/abs/2501.07301 | abstract | MC-estimated labels kém LLM-as-judge và human; consensus filtering giúp; BoN evaluation bị bias vì policy đúng đáp án bằng reasoning sai; nhiều PRM chấm như outcome judge. |
| ProcessBench, Zheng et al. | https://arxiv.org/abs/2412.06559 | abstract | 3400 cases, tìm earliest erroneous step; PRMs không generalize ra ngoài GSM8K và MATH, kém prompted critics. |

### 1.3 Self-verification và self-correction training

| Paper | Link | Verified | Nội dung đã kiểm tra |
|---|---|---|---|
| SCoRe, Kumar et al. | https://arxiv.org/abs/2409.12917 | abstract | Multi-turn online RL trên own corrections; Gemini 1.0 Pro và 1.5 Flash; self-correction plus 15.6 MATH, plus 9.1 HumanEval. SFT trên offline correction traces thất bại vì distribution mismatch và behavior collapse. |
| Critic-CoT, Zheng et al. | https://arxiv.org/html/2408.16326v3 | full (phần đầu) | Llama-3-70B-Instruct; critique data do GPT-4-Turbo viết, giữ theo gold answer; 126K GSM8K và 188K MATH instances. GSM8K 89.6 lên 91.7 (iterative refine 93.3), MATH500 50.4 lên 57.6. Majority vote alone: 94.8 GSM8K Maj1@96. Cần teacher mạnh. |
| Learning to Check, Zhang et al. | https://arxiv.org/html/2402.13035 | full | Checks do GPT-4 và GPT-3.5 viết; khoảng 4500 incorrect và 2000 correct paths; LLaMA-2-7B và 13B full fine-tuning. GSM8K 7B: CoT 32.6, Step CoT Check 27.9 lên 34.8 sau self-correction; 13B: 45.6, 45.3 lên 51.2. Error localization 30% (7B), 48% (13B). |
| SPC, Chen et al. | https://arxiv.org/abs/2504.19162 | abstract | Self-play giữa sneaky generator và critic, RL; ProcessBench 70.8 lên 77.7. Model sizes không có trong abstract. |
| Stepwise Think-Critique (STC), Xu et al. | https://arxiv.org/html/2512.15662 | full (phần đầu) | DS-Qwen-1.5B; SFT 5056 traces với critique do GPT-5 viết, rồi GRPO với reasoning reward, critique-consistency reward, format reward. Pass@1 trung bình năm benchmarks 41.2 lên 48.4; STC-SFT alone 39.1 (thấp hơn base). Compute khoảng 5 ngày trên 16 A100 40GB. |
| S2R, Ma et al. | https://arxiv.org/abs/2502.12853 | abstract | 3.1K behavior initialization samples, SFT rồi outcome và process RL; Qwen2.5-Math-7B 51.0 lên 81.6. |
| Self-rewarding correction, Xiong et al. | https://arxiv.org/abs/2502.19613 | abstract | Sequential rejection sampling tạo trajectories tự chấm và tự sửa, SFT rồi RL với rule-based signal; Llama-3 và Qwen-2.5, sizes không có trong abstract. |
| Small LMs Need Strong Verifiers to Self-Correct, Zhang et al., ACL Findings 2024 | https://arxiv.org/abs/2404.17140 | abstract | Critique data từ correct solutions làm hint, SFT; models 13B trở xuống; gain lớn khi verifier là GPT-4, hạn chế khi self-verifier yếu quyết định lúc nào sửa. |
| LLMs Cannot Self-Correct Reasoning Yet, Huang et al., ICLR 2024 | https://arxiv.org/abs/2310.01798 | abstract | Intrinsic self-correction không có external feedback thường không giúp, có khi làm tệ hơn. |
| Generative Verifiers (GenRM), Zhang et al., ICLR 2025 | https://arxiv.org/abs/2408.15240 | abstract | Verifier bằng next-token prediction, train chung với generation; GSM8K Best-of-N 73 lên 93.4; vượt discriminative, DPO verifiers và LLM-as-judge. Model sizes không có trong abstract. |
| V-STaR, Hosseini et al. | https://arxiv.org/html/2402.06457 | full (setup) | Verifier DPO trên correct và incorrect self-generated solutions; LLaMA2 và CodeLLaMA 7B, 13B, LoRA; 16 samples mỗi iteration, 3 iterations, 128 candidates lúc test. DPO verifier hơn ORM; plus 4 đến 17% so với baselines. Con số GSM8K chính xác chỉ có trong figures, không đọc được. |
| RISE, Qu et al. | https://arxiv.org/abs/2407.18219 | abstract | Fine-tune để revise sau failed attempts như multi-turn MDP; Llama2, Llama3, Mistral; gain tăng theo số turns. Không có con số trong abstract. |

### 1.4 Training trên chính lỗi và chính chain của model

| Paper | Link | Verified | Nội dung đã kiểm tra |
|---|---|---|---|
| STaR, Zelikman et al. 2022 | https://arxiv.org/abs/2203.14465 | abstract | Loop sinh rationale, rationalization với gold answer làm hint cho câu sai, fine-tune trên rationales đúng. CommonsenseQA ngang model lớn 30 lần. (2022, ngoài cửa sổ, giữ vì là gốc của nhánh này.) |
| RFT, Yuan et al. | https://arxiv.org/abs/2308.01825 | abstract | Rejection sampling fine-tuning; LLaMA-7B GSM8K 35.9 (SFT) lên 49.3 khi gộp rejection samples từ nhiều models; distinct reasoning paths quan trọng. |
| ReST-EM, Singh et al., TMLR | https://arxiv.org/abs/2312.06585 | abstract | Generate, filter bằng binary feedback, fine-tune, lặp; PaLM-2 trên MATH và APPS. |
| Iterative RPO, Pang et al. | https://arxiv.org/abs/2404.19733 | abstract | DPO + NLL term trên own correct và incorrect chains, nhãn từ gold answer; Llama-2-70B-Chat GSM8K 55.6 lên 81.6 (88.7 với maj@32). NLL term được mô tả là crucial. |
| RL on Incorrect Synthetic Data, Setlur et al. | https://arxiv.org/html/2406.14532 | full (phần đầu) | DeepSeek-Math-7B và LLaMA2-7B. Self-generated positives (RFT) gấp đôi efficiency; positives only có thể khuếch đại spurious correlations. Negatives với per-step credit: Q-value của prefix ước lượng bằng MC rollouts (best-of-K, K = 5), critical step = step đầu tiên có Q thấp nhất, pair chia sẻ prefix, per-step DPO; tương đương advantage-weighted RL, ngang khoảng 8 lần data. DPO trên random positive và negative pairs không thắng SFT. |
| Step-DPO, Lai et al. | https://arxiv.org/html/2406.18629 | full | First erroneous step tìm bằng tay hoặc GPT-4; preferred step lấy từ own samples có answer đúng gold; khoảng 10K pairs. Gain nhỏ ở 7B: Qwen2-7B-SFT MATH plus 1.0, GSM8K plus 0.3; DeepSeekMath-RL 7B plus 1.5 và plus 0.5; Qwen1.5-32B plus 2.0 và plus 0.9. Self-generated data tốt hơn GPT-4 data (out of distribution). |
| LEMA, An et al. | https://arxiv.org/abs/2310.20689 | abstract | GPT-4 làm corrector cho flawed paths, thêm mistake-correction pairs vào fine-tuning. Cần teacher. |
| Tina, Wang et al. | https://arxiv.org/abs/2504.15777 | abstract | LoRA trong RL trên model 1.5B, chi phí khoảng 9 USD; AIME24 43.33 pass@1. Cho thấy LoRA RL rẻ ở 1.5B, không nói gì về 8B trên T4. |
| GSM-Plus, Li et al. | https://arxiv.org/abs/2402.19255 | abstract | Benchmark robustness mở rộng GSM8K bằng perturbations; LLMs xa mới robust. Kích thước và loại perturbation không có trong abstract (luận văn dùng ba numeric types từ dataset trên Hugging Face, Round 52). |

## 2. Tổng hợp: survey nói gì về các dead ends của luận văn

1. **Vì sao Round 40 thất bại là điều có thể đoán trước.** SCoRe báo SFT trên offline correction traces bị distribution mismatch và behavior collapse; Huang et al. báo intrinsic self-correction không giúp; Zhang et al. (Small LMs Need Strong Verifiers) báo cần verifier mạnh quyết định lúc nào sửa. Round 40 là một SFT offline trên 11 đến 37 corrections, đúng chế độ mà ba paper này mô tả là không hiệu quả. Các phương pháp self-correction thành công trong survey đều dùng hoặc teacher mạnh (Critic-CoT, Learning to Check, LEMA, STC với GPT-5), hoặc online RL tốn kém (SCoRe, STC 5 ngày trên 16 A100, S2R). Cả hai đều ngoài constraint hoặc ngoài budget.
2. **Counterfactual DPO kiểu FRODO đã được thử trong Round 11.** FRODO báo plus 2 đến 9 điểm trên commonsense QA với 7B, nhưng không trên math; Round 11 tái hiện được hiệu ứng robustness (follow giảm mạnh) và cái giá accuracy trên long chains. CSR báo faithfulness tăng lớn nhưng accuracy giảm 1 đến 2 điểm so với PRM. Survey thống nhất: faithfulness losses thường không mua accuracy; RFEval báo hai đại lượng gần như độc lập.
3. **Nơi có accuracy gain từ tín hiệu tự động.** Hai họ có bằng chứng ở quy mô 7B: (a) preference training trên own right và wrong chains với nhãn gold (Iterative RPO; Setlur et al. với per-step credit), (b) process labels từ MC rollouts (Math-Shepherd, OmegaPRM, PAV) dùng cho PPO hoặc reranking. Gain lớn xuất hiện khi base yếu (Llama-2-70B-Chat 55.6, Mistral-7B 77.9 trên GSM8K). Ở model đã RL-tuned mạnh gain nhỏ: Step-DPO ở 7B chỉ plus 0.0 đến plus 0.5 GSM8K, plus 1.0 đến 1.5 MATH. Qwen3-8B (GSM-Plus 79.3%) gần nhóm thứ hai, nên kỳ vọng thực tế là 1 đến 3 điểm.
4. **Random pairs không đủ, cần localization.** Setlur et al.: DPO trên random positive và negative pairs không thắng SFT; per-step pairs tại critical step thì có. Step-DPO localize bằng tay hoặc GPT-4 (vi phạm constraint), Math-Shepherd và OmegaPRM localize bằng rollouts (hợp constraint). Lessons of PRMs cảnh báo MC labels nhiễu; điều này áp dụng cho mọi đề xuất dùng rollouts dưới đây.
5. **Verifier ở chain level.** GenRM và V-STaR: verifier train trên own correct và incorrect solutions (DPO hoặc next-token) hơn ORM classifier. Đây là phiên bản trong output space của probe ở Round 52 và 53. Điểm mạnh so với Round 40: ở 8B có hàng trăm natural wrong chains từ sampling, không bị data starvation như 11 đến 37 positives.
6. **Không ai đo exact propagation sau training.** FRODO đo indirect effect qua accuracy; CSR đo COS (answer có đổi không); RFEval đo output-level counterfactual. Không paper nào đã mở báo propagate so với repair theo exact implied answer trước và sau một training method. Đây là chỗ đóng góp của luận văn: dùng `hgcd/gsmprop.py` như một causal readout chung cho mọi training arm.

## 3. Ràng buộc chung cho mọi đề xuất

* **Model.** Qwen3-8B, non-thinking mode, là primary: base GSM-Plus numeric 79.3% ở fp16 (Round 52), headroom khoảng 20 điểm, GSM-Plus được xây từ GSM8K test nên training trên GSM8K-train là sạch. Qwen2.5-14B-Instruct NF4 chỉ là replication (Round 48 cho thấy khoảng 94% trên GSM8K, ít headroom).
* **Generality.** Training labels chỉ đến từ gold final answers và rollouts của chính model. `gsmprop.py` là GSM8K equation parser và chỉ được dùng trong evaluation (causal readout), không bao giờ trong training labels. Điều này loại FRODO-style và CSR-style losses cần implied answer hoặc operator-swap verifier.
* **Applicability.** Sau training, model là một LoRA adapter gắn vào base, dùng như LLM thường; P2 cần N samples lúc inference (test-time compute), các đề xuất còn lại là single pass.
* **Precision (một lựa chọn cho mọi đề xuất): all 4-bit.** Mọi model được đánh giá là Qwen3-8B NF4 với fp16 compute, base và trained arm load giống hệt nhau, mỗi model trên một T4 nên hai arms chạy song song. Hệ quả: (1) base accuracy và headroom ở 4-bit phải đo lại trong chính kernel, không mượn con số 79.3% của fp16; (2) không dùng lại base evaluation của Round 52 hay 53 (fp16) làm điểm so sánh; (3) chains fp16 của Round 53 vẫn dùng được làm training data (nhãn là gold, chỉ hơi off-policy so với model 4-bit) và, cho P2, làm tập samples chung mà mọi voting arm cùng chấm (so sánh vẫn paired vì mọi arm dùng đúng cùng samples). Lựa chọn thay thế (merge adapter vào fp16 để dùng lại eval của Round 53) bị loại vì fp16 8B chiếm cả hai T4, các arms phải chạy nối tiếp, và adapter train trên NF4 weights merge vào fp16 có mismatch nhỏ.
* **Throughput đã đo trong repo.** Round 48: Qwen2.5-14B NF4, batch 4, 500 greedy chains trong 86 phút (khoảng 5.8 chains mỗi phút trên hai T4). Round 52: Qwen3-8B fp16 trên hai T4, regenerate 598 continuations trong khoảng 51 phút; toàn kernel 316 phút. Planning figure: khoảng 5 GSM chains mỗi phút cho một Qwen3-8B NF4 trên một T4, tức khoảng 10 mỗi phút khi hai GPU chạy data parallel. Đây là ước lượng; mỗi notebook bắt đầu bằng timing pilot 10 phút với stop rule (throughput dưới 60% planning figure thì cắt pool theo cut list) và pilot cũng đặt số DPO pairs.
* **Memory và tốc độ training.** Round 36 OOM ở Qwen3-4B LoRA với micro-batch 4. Cho 8B QLoRA trên T4: micro-batch 1, gradient checkpointing, sequence tối đa khoảng 768 tokens, LoRA r = 16, fp16 compute (T4 không có bf16). Với DPO, reference log-probs được tính trước một lần (adapter tắt, forward only, vài phút), nên mỗi step chỉ còn forward và backward của hai sequences. Ước lượng 15 đến 25 giây mỗi pair trên T4 là thô; con số thật lấy từ pilot.
* **Power.** Pool GSM-Plus của các đề xuất là 400 problems (cùng cỡ với Round 53: 402). Minimum detectable paired difference khoảng 2.5 đến 3 điểm. Gain kỳ vọng từ survey ở model mạnh là 1 đến 3 điểm, nên một NO-GO phải đọc là no detectable gain at this sample size.
* **Causal readout paired.** Intervention jobs được tạo một lần từ own correct chains của base model trên GSM8K test (`gsmprop --mode result`), rồi cùng các prefix đó được continue bởi base và bởi từng trained arm; propagate, repair, other và intact-continuation accuracy được so trên đúng cùng jobs, như sft arm của Round 44 H-G3.
* **Số lượng phụ thuộc vào per-sample train accuracy a.** Gọi a là tỉ lệ samples đúng gold của Qwen3-8B trên GSM8K-train ở T = 0.7 (Round 53 in ra con số này trong kernel log: train chains correct). Với K samples mỗi question, tỉ lệ question có mixed outcomes là 1 minus a^K minus (1 minus a)^K; số wrong chains là (1 minus a) nhân số samples. Với K = 3: a = 0.85 cho 38% mixed, a = 0.90 cho 27%, a = 0.95 cho 14%. Mỗi đề xuất ghi ngưỡng a mà ở trên đó nó không còn viable và lúc đó phải thêm MATH train (numeric levels 2 đến 4, so final answer bằng normalization chung).
* **Budget.** Theo Round 53, khoảng 7.5 giờ còn lại trước Round 53, và Round 53 dự tính 2.5 đến 3 giờ mỗi model trên hai models, nên sau Round 53 chỉ còn khoảng 1.5 đến 2.5 giờ. Không đề xuất nào dưới đây chạy được trong phần còn lại đó; cần budget mới, hoặc chạy Round 53 cho một model để giữ khoảng 4.5 đến 5 giờ.
* **Data reuse.** `hgcd/vote.py` (Round 53) ghi `chains_text.csv` cho GSM-Plus greedy và N = 4 samples, nhưng không ghi 300 x 2 train chains. Thêm train chains vào dump trước khi launch Round 53 (thay đổi khoảng một dòng; survey này không sửa file khác) cho P1 và P2 khoảng 600 train chains miễn phí.

## 4. Đề xuất thí nghiệm (xếp hạng)

Mỗi đề xuất có một main design vừa 3 giờ trên một kernel 2xT4 (đây là design được pre-register), và một phần mở rộng nếu có budget.

### P1 (rank 1). Hard-but-solvable self-preference: DPO + NLL trên own right và wrong chains, với causal readout

**Hypothesis.** Preference training trên chính các chain đúng và sai của Qwen3-8B, chỉ trên train questions mà model giải được một phần (mixed outcomes), tăng single-pass accuracy trên GSM-Plus, vì nó nhắm vào reasoning errors mà model thật sự mắc trên distribution của chính nó (Step-DPO và Setlur et al. báo self-generated data tốt hơn teacher data), không qua cue hay repair nào.

**Main design (3 giờ, một kernel).**
1. Data: 200 GSM8K-train questions x K = 3 samples ở T = 0.7 (600 chains, khoảng 60 phút trên hai GPU). Nếu Round 53 đã dump train chains thì dùng 300 x 2 chains đó cộng thêm một sample mỗi question, và stage này còn khoảng 30 phút. Giữ mixed questions, tối đa 2 pairs mỗi question (chosen đúng gold, rejected sai).
2. Train trên GPU0: reference log-probs tính trước, rồi QLoRA với loss DPO (beta 0.1) + NLL trên chosen (theo Iterative RPO), 1 epoch. Song song trên GPU1: base NF4 greedy trên 400 GSM-Plus numeric questions (khoảng 80 phút).
3. Eval dpo NF4 trên cùng 400 questions (hai GPU, khoảng 40 phút). Tokens trung bình được báo.
4. Causal readout paired nếu còn thời gian theo stop rule: khoảng 150 jobs (một intervention mỗi chain, vị trí giữa), continue bởi base và dpo, khoảng 300 continuations, khoảng 30 phút.
Tổng khoảng 2.8 đến 3.2 giờ; nếu pilot chậm thì bước 4 chuyển sang phần mở rộng.

**Viability theo a.** Với 200 questions x K = 3: a = 0.85 cho khoảng 76 mixed questions và khoảng 120 pairs; a = 0.90 cho khoảng 54 questions và khoảng 90 pairs; a = 0.95 cho khoảng 28 questions. Ngưỡng: dưới 80 pairs (tức a trên khoảng 0.91) thì thay một nửa pool bằng MATH train numeric levels 2 đến 4.

**Pre-registered predictions.**
* H1 (practical). acc(dpo) minus acc(base) ít nhất plus 2 điểm trên GSM-Plus (400, NF4), paired bootstrap 95% CI trên 0.
* H3 (causal, direction viết trước). Trên cùng jobs, propagate rate của dpo nằm trong 8 điểm của base (gain là first-pass reasoning, chain vẫn là mediator). Nếu propagate giảm hơn 8 điểm và repair tăng, gain đi kèm một self-check học được; nếu propagate giảm và other tăng, training làm chain bớt là mediator (hướng RFEval báo cho RL objectives).

**Vì sao thỏa từng constraint.** Model 8B (14B replication trong phần mở rộng). Nhãn duy nhất là gold final answer, không code per-domain trong method. Sau training là LLM thường, single pass, tokens gần base. Gain đo trên GSM-Plus có headroom (đo lại ở NF4). Causal measurement exact qua `gsmprop`, chỉ trong evaluation.

**Mở rộng nếu có budget (khoảng 3 giờ thêm).** Control arm `rft` (SFT chỉ trên chosen, cùng số items) với H2: acc(dpo) minus acc(rft) ít nhất plus 1.5, CI trên 0, để tách hiệu ứng của negatives (Round 34 dự báo rft gần base); causal readout đầy đủ ba vị trí; MATH-500 subset 200 questions levels 3 đến 5; replication trên Qwen2.5-14B NF4.

**Nearest prior work.** Iterative RPO https://arxiv.org/abs/2404.19733 ; RFT https://arxiv.org/abs/2308.01825 ; Setlur et al. https://arxiv.org/html/2406.14532 ; Step-DPO https://arxiv.org/html/2406.18629 ; RFEval https://arxiv.org/abs/2602.17053 .

**Outcomes.** Positive: một recipe rẻ, general, cho gain đo được ở 8B trên T4, và một con số causal cho biết gain có giữ chain là mediator hay không. Negative: không có gain phát hiện được ở 400 problems; khớp với gain nhỏ của Step-DPO ở 7B; báo như no detectable gain, kèm số pairs và readout causal.

**Novelty risk.** Cao cho method (IRPO, RFT đã biết). Đóng góp nằm ở: setting 8B RL-tuned với QLoRA trên T4, transfer sang GSM-Plus, và exact propagate và repair trước và sau training trên cùng jobs, điều không paper nào đã mở báo.

### P2 (rank 2). Generative self-verifier trên natural wrong chains, dùng cho verifier-weighted voting, với intervention-sensitivity test

**Hypothesis.** Một LoRA adapter dạy Qwen3-8B trả lời Verdict: correct hoặc incorrect sau một chain (nhãn từ gold), train trên natural wrong chains của chính nó, chọn chain tốt hơn majority vote; và verdict của nó theo dõi tính đúng của computation viết ra, không chỉ giá trị final answer.

**Điều kiện.** Phụ thuộc Round 53. Nếu probe-weighted vote không hơn majority vote, kỳ vọng thấp vì verbal verifier chủ yếu là probe cộng LoRA capacity; khi đó chỉ chạy nếu Round 53 cho oracle gap (any sample right) ít nhất 8 điểm trên majority.

**Main design (3 giờ, một kernel, không phụ thuộc P1).**
1. Data: 300 GSM8K-train questions x K = 3 samples (900 chains, khoảng 90 phút); hoặc 0 phút nếu dùng train chains đã dump của Round 53 cộng data của P1.
2. Train trên một GPU: QLoRA, input = question + chain + câu hỏi verification cố định, target = một token correct hoặc incorrect (GenRM direct, không rationale vì không có teacher), class balanced, 1 epoch, khoảng 30 phút.
3. Scoring: `chains_text.csv` của Round 53 (402 GSM-Plus x N = 4 samples, fp16) được chấm bởi verifier NF4, forward only, khoảng 20 phút. Arms trên cùng samples: majority, surprisal-weighted (từ Round 53), verifier-weighted, verifier best-of-N, oracle. Vì mọi arm dùng cùng samples, precision của generation không ảnh hưởng tính paired.
4. Causal test (evaluation only): khoảng 150 jobs `gsmprop` từ base chains, base NF4 continue (khoảng 25 phút); mỗi continuation được xếp vào (b) propagate tới implied answer (nhất quán với state viết ra, final answer sai) hoặc (c) repair về gold; thêm (a) intact chains. Verifier score và surprisal score được tính cho mọi chain.
Tổng khoảng 2.8 giờ với data mới, khoảng 1.3 giờ nếu dùng lại data.

**Viability theo a.** Wrong chains từ 900 samples: khoảng 135 ở a = 0.85, khoảng 90 ở a = 0.90, khoảng 45 ở a = 0.95. Ngưỡng: dưới 100 negatives (a trên khoảng 0.89) thì thêm MATH train hoặc tăng K; mục tiêu 300 negatives chỉ đạt được trong phần mở rộng. Dù vậy 90 đến 135 negatives đã gấp 3 đến 10 lần 11 đến 37 positives của Round 40.

**Pre-registered predictions.**
* H1. Verifier-weighted vote hơn majority ít nhất 1.5 điểm, CI trên 0.
* H2. Verifier-weighted vote hơn surprisal-weighted vote ít nhất 1.0 điểm, CI trên 0.
* H3 (causal, test chính). (b) và (c) đều off-policy (cùng một số bị sửa), chỉ khác ở việc continuation propagate hay repair. Verifier theo process cho (c) score thấp như (b); verifier theo outcome cho (c) score cao như intact. Test: AUROC của verifier score tách (c) khỏi (b) (đúng gold so với sai) được báo cạnh AUROC của surprisal score trên cùng cặp; ngưỡng viết trước: AUROC verifier trên 0.75 và surprisal dưới 0.6 nghĩa là verifier là outcome-tracking (theo final answer) mà surprisal không bắt được; AUROC verifier dưới 0.6 nghĩa là verifier phạt cả chain có bước sai đã được repair (process-tracking). (a) so với (b) chỉ là pipeline check, vì Round 52 cho surprisal AUROC 1.000 trên intervened so với intact.

**Vì sao thỏa constraint.** 8B; nhãn từ gold; method không dùng parser (parser chỉ tạo test set causal); dùng như LLM thường với N samples và một prompt verification, cùng một base model. Gain đo trên GSM-Plus.

**Mở rộng nếu có budget.** 300 negatives (K = 4, 600 questions, thêm khoảng 2 giờ); joint adapter với NLL trên right chains để một adapter vừa sinh vừa chấm như GenRM; natural wrong chains làm loại (d).

**Nearest prior work.** GenRM https://arxiv.org/abs/2408.15240 ; V-STaR https://arxiv.org/html/2402.06457 ; Lessons of PRMs https://arxiv.org/abs/2501.07301 ; Small LMs Need Strong Verifiers https://arxiv.org/abs/2404.17140 .

**Outcomes.** Positive: một self-verifier không cần teacher, gain trên majority ở 8B, và bằng chứng exact về việc nó kiểm process hay outcome. Negative: verifier không hơn surprisal; đọc như output-level check ở 8B không vượt confidence, nhất quán với Round 52 và 53; phần H3 vẫn có giá trị vì Lessons of PRMs chỉ báo outcome bias gián tiếp qua BoN.

**Novelty risk.** Trung bình. Verifier-weighted voting đã biết; test (b) so với (c) bằng exact implied answers không thấy trong các paper đã mở.

### P3 (rank 3). Rollout-localized step preference (critical step DPO) không dùng teacher

**Hypothesis.** Nếu pairs được đặt tại critical step (step đầu tiên sau đó xác suất thành công, ước lượng bằng rollouts của chính model, rơi về 0), DPO sửa reasoning errors tốt hơn chain-level pairs của P1 ở cùng số pairs, như Setlur et al. báo cho 7B.

**Main design (3 giờ, cần data của P1 hoặc dump của Round 53).**
1. Lấy khoảng 100 wrong chains thuộc mixed questions. Localize bằng binary search kiểu OmegaPRM: khoảng 2 probes mỗi chain, K = 2 rollouts mỗi probe, khoảng 400 continuations (nửa chain trung bình), khoảng 45 phút trên hai GPU. Critical step = step đầu tiên mà sau đó không rollout nào đúng trong khi trước đó có rollout đúng.
2. Pair: shared prefix tới trước critical step; rejected = suffix gốc; chosen = một rollout thành công từ cùng prefix; DPO + NLL chỉ trên suffix, reference log-probs tính trước; khoảng 25 phút.
3. Eval step_dpo và base NF4 trên 400 GSM-Plus, hai GPU song song, khoảng 80 phút. chain_dpo được so bằng kết quả của P1 trên cùng pool và cùng precision.
Tổng khoảng 2.7 giờ, không có causal readout trong main design.

**Viability.** Cần ít nhất khoảng 80 wrong chains được localize thành công; với a = 0.90 và data của P1 (khoảng 60 wrong chains từ 600 samples) thì không đủ, phải có dump của Round 53 (khoảng 60 thêm) hoặc thêm sampling. Đây là một lý do P3 xếp thấp.

**Pre-registered predictions.** H1: acc(step_dpo) minus acc(base) ít nhất plus 2, CI trên 0. H2: acc(step_dpo) minus acc(chain_dpo) ít nhất plus 1.0 (ở 400 problems test này underpowered, báo như descriptive nếu CI chứa 0). Sanity check: trên các arithmetic slips có nhãn từ parser (evaluation only, khoảng 10 đến 20 trường hợp), critical step trùng hoặc ngay sau slip trong ít nhất 50%.

**Vì sao thỏa constraint.** Localization chỉ dùng rollouts và gold, không GPT-4 và không parser; còn lại như P1. Khác dead end: không có repair lúc inference (Round 37 đến 40, 52); lúc inference model sinh bình thường.

**Mở rộng nếu có budget.** 200 chains, K = 4 (Lessons of PRMs cảnh báo MC labels nhiễu với K nhỏ), causal readout paired, mô tả vị trí tương đối của critical steps đối chiếu với position effect của Round 44.

**Nearest prior work.** Setlur et al. https://arxiv.org/html/2406.14532 ; Step-DPO https://arxiv.org/html/2406.18629 ; Math-Shepherd https://arxiv.org/html/2312.08935 ; OmegaPRM https://arxiv.org/abs/2406.06592 ; PAV https://arxiv.org/abs/2410.08146 .

**Outcomes.** Positive: localization tự động đủ tốt ở 8B với K nhỏ, per-step credit thắng chain-level. Negative: K = 2 quá nhiễu nên step_dpo ngang chain_dpo; kết quả khi đó là một ước lượng về chi phí tối thiểu của MC localization trên T4.

**Novelty risk.** Trung bình đến cao (Setlur et al. đã làm ở 7B với synthetic data từ GPT-4 và Gemini). Phần mới: own-policy data trên model RL-tuned, K rất nhỏ, và causal readout.

### P4 (rank 4). Rationalization (STaR hint) và causal faithfulness: accuracy mua bằng faithfulness

**Hypothesis.** Thêm rationalized chains (model được cho gold answer làm hint trên questions mà mọi sample đều sai, rồi hint bị bỏ khỏi training input) tăng accuracy trên hard questions nhưng làm chain bớt là causal mediator, vì rationalization là post-hoc theo định nghĩa. Đây là test trực tiếp của tension faithfulness và accuracy mà RFEval và Lanham et al. mô tả, đo bằng exact implied answers.

**Design.** Hard pool: questions mà mọi sample đều sai; GSM8K-train chỉ có (1 minus a)^K của questions (dưới 1% ở a = 0.85, K = 3), nên cần MATH train numeric levels 3 đến 5. Arms: `rft` (own correct chains), `rft_rat` (cộng rationalized chains; lọc giữ chain dẫn tới gold khi model không có hint teacher-force phần trước final line, tiêu chí chung). Evaluation: GSM-Plus, MATH subset, causal readout paired cho cả hai arms. Prediction viết trước: propagate rate của `rft_rat` thấp hơn `rft` ít nhất 5 điểm, với repair hoặc other tăng.

**Không vừa 3 giờ.** MATH chains dài: 300 questions x 3 samples khoảng 900 chains dài (khoảng 3 giờ chỉ riêng data), rationalization khoảng 1 giờ, train và eval khoảng 3 giờ: tổng khoảng 7 giờ. Phiên bản cắt (150 hard questions, chỉ GSM-Plus eval) vẫn khoảng 4 giờ. Đây là lý do chính P4 xếp cuối.

**Vì sao thỏa constraint.** Nhãn và hint chỉ là gold answer; LLM thường sau training; có causal measurement. Không thỏa budget 3 giờ.

**Nearest prior work.** STaR https://arxiv.org/abs/2203.14465 ; ReST-EM https://arxiv.org/abs/2312.06585 ; Lanham et al. https://arxiv.org/abs/2307.13702 ; RFEval https://arxiv.org/abs/2602.17053 ; Chen et al. https://arxiv.org/abs/2505.05410 .

**Outcomes.** Positive theo cả hai hướng đều có giá trị: một con số exact cho cái giá faithfulness của rationalization. Negative: quá ít rationalized chains để thay đổi model, hoặc không có accuracy gain; khi đó chỉ còn phần đo.

**Novelty risk.** Trung bình; tension này được bàn rộng nhưng chưa thấy đo bằng exact propagation sau training trong các paper đã mở. Rủi ro thực tế cao vì budget.

## 5. Những hướng bị loại có lý do

* **Cue, trigger, recompute distillation và step-level repair lúc inference.** Đã thất bại ba lần trên natural errors (Round 37 đến 40, 52).
* **FRODO-style counterfactual DPO và CSR-style consistency loss.** Round 11 H-B đã chạy dạng này và mất accuracy; phiên bản trên GSM8K cần implied answer hoặc operator-swap verifier, tức per-domain code.
* **Online multi-turn RL (SCoRe, STC, S2R) và PPO với PRM (Math-Shepherd).** STC báo khoảng 5 ngày trên 16 A100; khoảng 10 chains mỗi phút cho 8B trên hai T4 làm online RL với group size 8 không khả thi trong 3 giờ. Round 11 GRPO ở 3B cũng không cho tín hiệu vì thiếu groups có reward variance.
* **Interchange intervention training.** Cần causal model viết tay và alignment search.
* **Teacher-written critiques (Critic-CoT, Learning to Check, LEMA, STC SFT).** Cần GPT-4 hoặc GPT-5; ngoài phạm vi method tự cung cấp nhãn.
* **Plain own-chain SFT.** Round 34 null; giữ lại chỉ như control arm `rft` trong phần mở rộng của P1.

## 6. Thứ tự chạy và budget

1. Trước khi launch Round 53: thêm train chains vào dump của `vote.py` (không làm trong survey này). Đọc a (train chains correct) trong kernel log của Round 53 và quyết định MATH train có cần hay không theo các ngưỡng ở trên.
2. P1 main design (khoảng 3 giờ).
3. P2 main design nếu Round 53 cho oracle gap ít nhất 8 điểm (khoảng 1.3 giờ với data dùng lại, khoảng 2.8 giờ nếu sinh data mới).
4. P3 chỉ khi P1 cho tín hiệu dương hoặc gần dương (khoảng 2.7 giờ).
5. P4 chỉ khi có budget mới lớn (khoảng 7 giờ).

Budget arithmetic: khoảng 7.5 giờ còn lại; Round 53 dùng 2.5 đến 3 giờ mỗi model trên hai models, còn khoảng 1.5 đến 2.5 giờ, không đủ cho P1 main design. Hai lựa chọn: xin thêm budget, hoặc chạy Round 53 chỉ trên Qwen3-8B (còn khoảng 4.5 đến 5 giờ, đủ cho P1 và P2 với data dùng lại).
