# Danh mục dữ liệu thực nghiệm

Sinh bởi `tools/build_data_catalog.py`. Mỗi thư mục trong `results/` ứng với một hoặc nhiều round; giả thuyết, ngưỡng đăng ký trước và verdict của từng round ở `REVIEW.md`; slide và báo cáo dùng nhãn TN (slide) và R, D, F, E, G (báo cáo).

| Thư mục | Round | Nhãn slide | Nội dung | Số file | Dung lượng (KB) | File chính |
|---|---|---|---|---|---|---|
| `results/blind/` | R15-R17, R32 | TN10, TN11 | answer-blind LOO, order reversal, compact chains, budget robustness | 120 | 20450 | `analysis_audit.csv`, `analysis_sft.csv`, `args.json`, `effective_stride_vs_accuracy.csv`, `prune.csv`, `sft_eval.csv` |
| `results/causaldec/` | R9 | TN6 | attention selection (MuSiQue), rule table (CLUTRR), ablation | 187 | 16042 | `by_k.csv`, `config.json`, `decisions.csv`, `summary.csv`, `summary.json` |
| `results/cfrl/` | R11-R12 | TN7, TN8 | DPO and GRPO, Qwen3, thinking, 7B | 62 | 8243 | `analysis.csv`, `config.json`, `decisions.csv`, `extras.csv`, `r12_analysis.csv`, `summary.csv` |
| `results/cftrain/` | R10 | TN7 | SFT on structured chains (CLUTRR) | 23 | 4049 | `analysis.csv`, `config.json`, `decisions.csv`, `summary.csv`, `summary.json` |
| `results/compress/` | R14, R19 | TN10, TN11 | step-importance estimators, pruning, SFT on pruned chains | 89 | 17318 | `analysis_score.csv`, `analysis_sft.csv`, `args.json`, `prune.csv`, `sft_eval.csv`, `sft_summary.csv` |
| `results/cuedistill/` | R36 | TN16 | distilling the recompute cue | 30 | 2976 | `args.json`, `clean_base.csv`, `clean_base_cue.csv`, `clean_dist_intact.csv`, `clean_dist_mix.csv`, `copy.csv` |
| `results/cuedistill_cond/` | R37-R39 | TN17 | conditional trigger; natural wrong chains | 47 | 3111 | `args.json`, `clean_base.csv`, `clean_cond_mix.csv`, `copy.csv`, `info.json`, `summary.csv` |
| `results/cuedistill_nat/` | R40 | TN20 | trigger trained on the model's own wrong chains | 28 | 2604 | `args.json`, `clean_base.csv`, `clean_nat_cond.csv`, `clean_nat_mix.csv`, `copy.csv`, `info.json` |
| `results/cuedistill_s1/` | ? | ? |  | 14 | 1329 | `args.json`, `clean_base.csv`, `clean_base_cue.csv`, `clean_dist_mix.csv`, `copy.csv`, `info.json` |
| `results/decoding/` | R5 | TN5 | decoding interventions (HGCD, CAD, calibration) | 39 | 3296 | `alpha_sweep_dev.csv`, `clutrr_decisions.csv`, `config.json`, `estimators.csv`, `musique_decisions.csv`, `summary.json` |
| `results/egen/` | R10b | TN7 | chains on MuSiQue and 2WikiMultihopQA | 18 | 1482 | `analysis.csv`, `config.json`, `decisions.csv`, `summary.csv`, `summary.json`, `summary_from_kernel_log.csv` |
| `results/gsmprop/` | R44 | TN23 | propagation of do-interventions on GSM8K chains, result-only (exact implied answers) | 19 | 926 | `args.json`, `changed_vs_propagate.csv`, `gsmprop.csv`, `info.json` |
| `results/gsmprop_family/` | R47 | TN23 | GSM8K propagation in other model families (SmolLM2, Phi-3.5-mini) | 6 | 298 | `args.json`, `gsmprop.csv`, `info.json` |
| `results/gsmprop_operand/` | R45 | TN24 | consistent interventions (operand and result changed together) | 15 | 548 | `args.json`, `gsmprop.csv`, `info.json` |
| `results/gsmprop_operand_s1/` | R49 | TN24 | second seed of the consistent interventions | 12 | 455 | `args.json`, `gsmprop.csv`, `info.json` |
| `results/gsmprop_s1/` | R46 | TN23 | second seed of the GSM8K propagation (result-only) | 12 | 502 | `args.json`, `gsmprop.csv`, `info.json` |
| `results/hall/` | R13 | TN9, TN14 | abstention and context faithfulness (MuSiQue); 7B and 8B check | 52 | 8504 | `abstain_metrics.csv`, `analysis.csv`, `config.json`, `decisions.csv`, `summary.csv`, `summary.json` |
| `results/intercheck/` | R35 | TN18 | null interventions as a check of fact extraction | 10 | 325 | `args.json`, `intercheck.csv` |
| `results/kaggle_main/` | early | - | first Kaggle outputs | 7 | 13 |  |
| `results/loadweight/` | R34 | TN19 | loss weighted by the load-bearing label | 8 | 1899 | `args.json`, `info.json`, `sft_eval.csv`, `sft_summary.csv` |
| `results/mediation_n500/` | R4 | TN4 | exact mediation analysis on MuSiQue, n = 500 | 16 | 1328 | `config.json`, `musique_decisions.csv`, `summary.json` |
| `results/pilot_cpu/` | pilot | - | pilot runs on CPU (early development) | 15 | 102 | `alpha_sweep_dev.csv`, `clutrr_decisions.csv`, `config.json`, `estimators.csv`, `musique_decisions.csv`, `summary.json` |
| `results/propagate/` | R43 | TN22 | propagation of do-interventions on the reasoning state (synthetic tasks) | 12 | 1356 | `args.json`, `info.json`, `propagate.csv` |
| `results/reliance_v1/` | R1-R3 pilot | TN1 to TN3 | first estimator benchmark and copy test | 3 | 10 | `positions.csv` |
| `results/reliance_v2/` | R1-R3 | TN1 to TN3 | estimator benchmark, volume-matched mask control, copy test (0.5B to 7B) | 45 | 4121 | `auc.csv`, `config.json`, `copy_wrong.csv`, `estimators.csv`, `positions_ci.csv`, `r1_triviality.csv` |
| `results/ruleverify/` | R41 (first version) | - | step-wise arms INVALID (stop-string bug); greedy, sc5, sym_full valid | 12 | 861 | `args.json`, `info.json`, `ruleverify.csv` |
| `results/ruleverify2/` | R41b | TN21 | fixed step-wise verifier with a rule table | 12 | 862 | `args.json`, `info.json`, `ruleverify.csv` |
| `results/scale/` | R18 | TN13 | copy rate of a wrong stated result, 0.5B to 32B | 34 | 342 | `analysis_scale.csv`, `args.json`, `copy.csv`, `info.json` |
| `results/stride/` | R20-R31 | TN12 | hop capacity per written step (pointer, cumsum, swap), budgets | 136 | 1473 | `analysis_stride.csv`, `args.json`, `stride_eval.csv` |
| `results/waitfix/` | R33 | TN15 | recheck cue after the chain (seed 0) | 18 | 916 | `args.json`, `info.json`, `wait.csv` |
| `results/waitfix_s1/` | R42 | TN15 | recheck cue, second seed | 18 | 913 | `args.json`, `info.json`, `wait.csv` |

Tổng: 1119 file, 106654 KB.

Công cụ phân tích: `tools/analyze_*.py` (mỗi round một script), dựng hình: `tools/make_figs.py`, dựng notebook Kaggle: `tools/build_notebook.py`. Mã thí nghiệm: `hgcd/`. Mọi số liệu trong slide và báo cáo có thể tái lập từ các CSV ở đây.
