"""Catalogue of the result directories: round, slide/report label, files, size, main files.

    python tools/build_data_catalog.py > docs/data_catalog.md
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
MAP = {
    "pilot_cpu": ("pilot", "-", "pilot runs on CPU (early development)"),
    "reliance_v1": ("R1-R3 pilot", "TN1 to TN3", "first estimator benchmark and copy test"),
    "reliance_v2": ("R1-R3", "TN1 to TN3", "estimator benchmark, volume-matched mask control, copy test (0.5B to 7B)"),
    "mediation_n500": ("R4", "TN4", "exact mediation analysis on MuSiQue, n = 500"),
    "decoding": ("R5", "TN5", "decoding interventions (HGCD, CAD, calibration)"),
    "causaldec": ("R9", "TN6", "attention selection (MuSiQue), rule table (CLUTRR), ablation"),
    "cftrain": ("R10", "TN7", "SFT on structured chains (CLUTRR)"),
    "egen": ("R10b", "TN7", "chains on MuSiQue and 2WikiMultihopQA"),
    "cfrl": ("R11-R12", "TN7, TN8", "DPO and GRPO, Qwen3, thinking, 7B"),
    "hall": ("R13", "TN9, TN14", "abstention and context faithfulness (MuSiQue); 7B and 8B check"),
    "compress": ("R14, R19", "TN10, TN11", "step-importance estimators, pruning, SFT on pruned chains"),
    "blind": ("R15-R17, R32", "TN10, TN11", "answer-blind LOO, order reversal, compact chains, budget robustness"),
    "scale": ("R18", "TN13", "copy rate of a wrong stated result, 0.5B to 32B"),
    "stride": ("R20-R31", "TN12", "hop capacity per written step (pointer, cumsum, swap), budgets"),
    "waitfix": ("R33", "TN15", "recheck cue after the chain (seed 0)"),
    "waitfix_s1": ("R42", "TN15", "recheck cue, second seed"),
    "cuedistill": ("R36", "TN16", "distilling the recompute cue"),
    "cuedistill_cond": ("R37-R39", "TN17", "conditional trigger; natural wrong chains"),
    "cuedistill_nat": ("R40", "TN20", "trigger trained on the model's own wrong chains"),
    "intercheck": ("R35", "TN18", "null interventions as a check of fact extraction"),
    "loadweight": ("R34", "TN19", "loss weighted by the load-bearing label"),
    "ruleverify": ("R41 (first version)", "-", "step-wise arms INVALID (stop-string bug); greedy, sc5, sym_full valid"),
    "ruleverify2": ("R41b", "TN21", "fixed step-wise verifier with a rule table"),
    "propagate": ("R43", "TN22", "propagation of do-interventions on the reasoning state (synthetic tasks)"),
    "gsmprop": ("R44", "TN23", "propagation of do-interventions on GSM8K chains, result-only (exact implied answers)"),
    "gsmprop_s1": ("R46", "TN23", "second seed of the GSM8K propagation (result-only)"),
    "gsmprop_family": ("R47", "TN23", "GSM8K propagation in other model families (SmolLM2, Phi-3.5-mini)"),
    "gsmprop_operand_s1": ("R49", "TN24", "second seed of the consistent interventions"),
    "gsmprop_operand": ("R45", "TN24", "consistent interventions (operand and result changed together)"),
    "kaggle_main": ("early", "-", "first Kaggle outputs"),
}


def size(p):
    return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(p) for f in fs)


print("# Danh mục dữ liệu thực nghiệm\n")
print("Sinh bởi `tools/build_data_catalog.py`. Mỗi thư mục trong `results/` ứng với một hoặc nhiều round; giả thuyết, "
      "ngưỡng đăng ký trước và verdict của từng round ở `REVIEW.md`; slide và báo cáo dùng nhãn TN (slide) và R, D, F, E, G (báo cáo).\n")
print("| Thư mục | Round | Nhãn slide | Nội dung | Số file | Dung lượng (KB) | File chính |")
print("|---|---|---|---|---|---|---|")
tot_f = tot_s = 0
for d in sorted(os.listdir(RES)):
    p = os.path.join(RES, d)
    if not os.path.isdir(p):
        continue
    files = [os.path.join(a, f) for a, _, fs in os.walk(p) for f in fs]
    main = sorted({os.path.basename(f) for f in files if f.endswith((".csv", ".json"))})[:6]
    r, tn, what = MAP.get(d, ("?", "?", ""))
    sz = size(p) // 1024
    tot_f += len(files)
    tot_s += sz
    print(f"| `results/{d}/` | {r} | {tn} | {what} | {len(files)} | {sz} | {', '.join(f'`{m}`' for m in main)} |")
print(f"\nTổng: {tot_f} file, {tot_s} KB.\n")
print("Công cụ phân tích: `tools/analyze_*.py` (mỗi round một script), dựng hình: `tools/make_figs.py`, dựng notebook Kaggle: "
      "`tools/build_notebook.py`. Mã thí nghiệm: `hgcd/`. Mọi số liệu trong slide và báo cáo có thể tái lập từ các CSV ở đây.")
