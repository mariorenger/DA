"""Bảng so sánh tổng hợp: mọi hệ trên cùng 1100 câu chưa từng đánh giá, năm mô hình, đọc lại từ các file kết quả đã lưu.
Chạy: python3 tools/make_comparison.py > docs/results_comparison_1100.md"""
import sys
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.reader import inputs, evidence_for
rec = inputs()
TAGS = ["q3-8b", "llama", "granite", "nemo", "phi4"]
NAME = {"q3-8b": "Qwen3-8B", "llama": "Llama-3.1-8B", "granite": "Granite-3.1-8B", "nemo": "Mistral-Nemo 12B (AWQ)", "phi4": "Phi-4 14B (AWQ)"}
CONF = {"q3-8b": "confirm_q3-8b", "llama": "confirm_llama", "granite": "confirm_granite", "nemo": "confirm_nemo", "phi4": "confirm_phi4"}
SC = {"q3-8b": "R79_c", "llama": "R79_c", "phi4": "R79_d", "granite": "R79_b", "nemo": "R79_b"}
POT = {"q3-8b": "R80_a", "llama": "R80_a", "phi4": "R80_a", "granite": "R80_b", "nemo": "R80_b"}
IDENT = {"ate", "ett", "nde", "nie", "backadj", "det-counterfactual"}
rng = np.random.default_rng(0)
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {k: np.where(cl == k)[0] for k in u}; df = (x - y).values
    v = [df[np.concatenate([idx[k] for k in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
rows, types = [], {}
for t in TAGS:
    r = rec[t]
    c = pd.read_csv(f"results/cladder4/{CONF[t]}/items.csv").drop_duplicates("id"); c["id"] = c["id"].astype(str)
    d = pd.DataFrame([dict(id=i, label=l, b1=b1, eng=(evidence_for(j0) or {}).get("verdict")) for i, (j0, b1, l) in r.items()])
    d = d.merge(c[["id", "story_id", "query_type", "demo_text", "tok_plain_nothink", "tok_demo_text", "tok_ret1"]], on="id")
    sc = pd.read_csv(f"results/kaggle_out_{SC[t]}/results/scbase_sc_{t}/items.csv"); sc["id"] = sc["id"].astype(str)
    p = pd.read_csv(f"results/kaggle_out_{POT[t]}/results/potcl_pc_{t}/items.csv"); p["id"] = p["id"].astype(str)
    d = d.merge(sc[["id", "sc", "tok_sc"]], on="id").merge(p[["id", "pot_zero", "pot_demo", "tok_pot_zero", "tok_pot_demo"]], on="id")
    for a in ("pot_zero", "pot_demo"):
        d[a + "_fb"] = np.where(d[a].notna(), d[a], d.b1)
    d["sys"] = np.where(d.eng.notna(), d.eng, d.b1)
    acc = lambda col: (d[col] == d.label).mean() * 100
    best = max(["b1", "demo_text"], key=acc)
    potbest = max(["pot_zero_fb", "pot_demo_fb"], key=acc)
    out = dict(model=NAME[t], n=len(d), engine_answers=d.eng.notna().mean() * 100,
               b1=acc("b1"), tok_b1=d.tok_plain_nothink.mean(), b4=acc("demo_text"), tok_b4=d.tok_demo_text.mean(),
               sc=acc("sc"), tok_sc=d.tok_sc.mean(), pot0=acc("pot_zero_fb"), pot1=acc("pot_demo_fb"), tok_pot=d["tok_" + potbest.replace("_fb", "")].mean(),
               sys=acc("sys"), tok_sys=d.tok_ret1.mean())
    for tag2, f, col in (("read_full", f"results/reader/items_{t}.csv.gz", "read_full"), ("read_v2", f"results/reader/items_v2_{t}.csv.gz", "read_v2")):
        try:
            q = pd.read_csv(f); q["id"] = q["id"].astype(str)
            m = d.merge(q[["id", col, "tok_" + col]], on="id", how="left")
            val = np.where(m.eng.notna(), m[col], m.b1)
            out[tag2] = (pd.Series(val) == m.label.values).mean() * 100
            out["tok_" + tag2] = (m.tok_ret1 + m["tok_" + col].fillna(0)).mean()
        except Exception:
            out[tag2] = float("nan"); out["tok_" + tag2] = float("nan")
    for nm, ref in (("vs_best_baseline", best), ("vs_sc", "sc"), ("vs_pot", potbest)):
        x = (d.sys == d.label).astype(float); y = (d[ref] == d.label).astype(float)
        out[nm] = boot(x, y, d.story_id.values)
    rows.append(out)
    for g, sub in d.groupby(d.query_type.isin(IDENT)):
        x = (sub.sys == sub.label).astype(float); y = (sub[potbest] == sub.label).astype(float)
        out[("ident" if g else "arith") + "_vs_pot"] = boot(x, y, sub.story_id.values)
    types[t] = d.groupby("query_type").apply(lambda s: pd.Series(dict(n=len(s), b1=(s.b1 == s.label).mean() * 100, b4=(s.demo_text == s.label).mean() * 100,
        sc=(s.sc == s.label).mean() * 100, pot=(s[potbest] == s.label).mean() * 100, engine=(s.sys == s.label).mean() * 100))).round(1)
f1 = lambda x: f"{x:.1f}"
fi = lambda x: f"{x:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]" if False else f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"
print("# Bảng so sánh tổng hợp trên 1100 câu chưa từng được đánh giá (CLadder, 23 câu chuyện)\n")
print("Sinh tự động bởi `tools/make_comparison.py` từ các file kết quả đã lưu (không nhập tay). Độ đúng là %, token là số token sinh trung bình mỗi câu; khoảng tin cậy 95% bootstrap theo cụm câu chuyện. Cùng một tập 1100 câu cho cả năm mô hình.\n")
print("Hệ sản phẩm = phán quyết engine (engine5) làm kết luận cố định, câu nào engine từ chối thì dùng suy luận ngắn. Token của hệ = bản dịch cộng suy luận dự phòng (chưa gồm lời giải thích của mô hình, thêm khoảng 70 đến 120 token).\n")
print("## 1. Độ đúng và token của từng hệ\n")
print("| Hệ | " + " | ".join(r["model"] for r in rows) + " |\n|---|" + "---|" * len(rows))
def line(label, key, tok=None):
    cells = []
    for r in rows:
        v = r[key]; cells.append("n/a" if v != v else f"{v:.1f}" + (f" ({r[tok]:.0f})" if tok and r[tok] == r[tok] else ""))
    print(f"| {label} | " + " | ".join(cells) + " |")
line("Suy luận ngắn (token)", "b1", "tok_b1"); line("Lời giải mẫu văn bản (RAG văn bản, token)", "b4", "tok_b4")
line("Tự nhất quán m=3 (token)", "sc", "tok_sc"); line("Program-of-thought, không ví dụ", "pot0"); 
print("| Program-of-thought, kèm ví dụ (token của arm tốt hơn) | " + " | ".join(f"{r['pot1']:.1f} ({r['tok_pot']:.0f})" for r in rows) + " |")
line("Engine, phán quyết khóa (hệ sản phẩm; token gồm dịch)", "sys", "tok_sys")
line("Mô hình viết, báo cáo cơ bản (Round 76; token gồm dịch và viết)", "read_full", "tok_read_full")
line("Mô hình viết, báo cáo tự đủ ý (Round 77; token gồm dịch và viết)", "read_v2", "tok_read_v2")
line("Engine trả lời (% số câu)", "engine_answers")
print("\n## 2. Hệ sản phẩm trừ từng baseline (điểm phần trăm)\n")
print("| So với | " + " | ".join(r["model"] for r in rows) + " |\n|---|" + "---|" * len(rows))
for lab, k in (("Baseline tốt nhất của (suy luận ngắn, lời giải mẫu văn bản)", "vs_best_baseline"), ("Tự nhất quán m=3 (token nhiều hơn)", "vs_sc"), ("Program-of-thought tốt nhất", "vs_pot")):
    print(f"| {lab} | " + " | ".join(fi(r[k]) for r in rows) + " |")
print("\n## 3. Tách theo loại câu so với program-of-thought\n")
print("Loại cần định danh: ate, ett, nde, nie, backadj, det-counterfactual (723 câu). Loại chỉ cần số học: marginal, correlation, exp_away, collider_bias (377 câu).\n")
print("| Nhóm | " + " | ".join(r["model"] for r in rows) + " |\n|---|" + "---|" * len(rows))
for lab, k in (("Cần định danh", "ident_vs_pot"), ("Chỉ cần số học", "arith_vs_pot")):
    print(f"| {lab}: hệ sản phẩm trừ PoT | " + " | ".join(fi(r[k]) for r in rows) + " |")
print("\n## 4. Độ đúng theo loại câu (hệ sản phẩm, program-of-thought tốt nhất, tự nhất quán, lời giải mẫu văn bản, suy luận ngắn)\n")
for t in TAGS:
    print(f"### {NAME[t]}\n")
    d = types[t]
    print("| Loại | n | Hệ sản phẩm | PoT | Tự nhất quán | Lời giải mẫu | Suy luận ngắn |\n|---|---|---|---|---|---|---|")
    for qt, rr in d.sort_values("engine", ascending=False).iterrows():
        print(f"| {qt} | {int(rr.n)} | {rr.engine} | {rr.pot} | {rr.sc} | {rr.b4} | {rr.b1} |")
    print()
