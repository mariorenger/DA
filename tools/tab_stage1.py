"""Tables of sections 4.2 and 4.3 (stage 1) from saved outputs. Usage: python3 tools/tab_stage1.py
Writes docs/bao_cao_huong/tab_gd1.tex (T1 to T3) and tab_gd1_buoc.tex (T4) and adds every number with its source to so_lieu.csv. A cell whose run is missing is printed as "chưa có" and the script says so."""
import csv, glob, os, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import r118_steps as ST, analyze_r120 as A      # A.boot: the registered interval of Round 120
MODELS = [("q3", "Qwen3-8B"), ("llama", "Llama-3.1-8B")]; MISS, SRC = [], {}
def boot(v, c, seed=2812):
    v = np.asarray(v, float); c = pd.factorize(np.asarray(c))[0]; a, n = np.bincount(c, v), np.bincount(c); i = np.random.default_rng(seed).integers(0, len(a), (4000, len(a))); b = a[i].sum(1) / np.maximum(n[i].sum(1), 1)
    return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
def cell(r, src):
    if r is None: return "chưa có"
    s = [f"{x:.1f}".replace(".", ",") for x in r]
    for x in s: SRC.setdefault(x.replace("-", ""), src)
    return f"{s[0]} \\cih{{{s[1]}}}{{{s[2]}}}"
def load(pats, arm, sets=("main", "hard")):
    o = []
    for s in sets:
        f = next((g for p in pats for g in sorted(glob.glob(f"{p}/items_{arm}_{s}.csv.gz"))), None)
        if f is None: MISS.append(f"{pats[0]} {arm} {s}"); return None, None
        x = pd.read_csv(f); o.append(x.assign(p=s + x.key.str[:-1], set=s))
    return pd.concat(o, ignore_index=True), f
def forced(pats, own, swap):
    (o, f), (s, _) = load(pats, own), load(pats, swap)
    if o is None or s is None: return None
    assert list(o.key) == list(s.key) and list(o.gold) == list(s.gold); other = o.gold.map(dict(yes="no", no="yes")); return pd.DataFrame(dict(p=o.p, qtype=o.qtype, right=o.pred == o.gold, turn=(o.pred == o.gold) & (s.pred == other), follow=s.pred == other)), os.path.dirname(f)
R18, R20 = lambda m: [f"results/r118/*s118_{m}", f"results/r118/**/*s118_{m}"], lambda m: [f"results/r120/threestage_s120_{m}", f"results/r118/*s118_{m}"]
def main():
    L = []; row = lambda name, c: L.append(f"{name} & " + " & ".join(c) + r" \\"); head = lambda t: L.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\textbf{{{t}}}}} \\")
    head("T1. Đảo một mũi tên, mô hình tự suy luận từng bước")
    for s, name in (("main", "Đúng cả hai câu, 100 cặp chính"), ("hard", "Đúng cả hai câu, 100 cặp khó")):
        c = []
        for m, _ in MODELS:
            x, f = load(R18(m), "cot", (s,)); c.append(cell(None if x is None else (lambda g: boot(g.to_numpy(), np.arange(len(g))))((x.pred == x.gold).groupby(x.p).all()), f))
        row(name, c)
    c = []
    for m, _ in MODELS:
        x, f = load(R18(m), "cot"); c.append(cell(None if x is None else (lambda g: boot(g.to_numpy(), np.arange(len(g))))(x.pred.fillna("").groupby(x.p).nunique() == 1), f))
    row("Trả lời hai câu giống nhau", c)
    for t, a, b, w in (("T2. Viết sẵn dòng công thức", "own", "swap", "công thức"), ("T3. Viết sẵn kết quả tính", "end_own", "end_swap", "kết quả")):
        L.append(r"\addlinespace"); head(t); F = [forced(R20(m), a, b) for m, _ in MODELS]
        for col, q, name in (("right", None, f"Đúng khi {w} là của chính câu hỏi"), ("turn", None, f"Đúng, rồi đổi theo {w} của câu song sinh"), ("turn", "ate", "\\quad câu hỏi tác động trung bình"), ("turn", "ett", "\\quad câu hỏi tác động trên nhóm đã nhận")):
            row(name, [cell(None if f is None else (lambda d: A.boot(d.groupby("p")[col].mean().to_numpy()))(f[0] if q is None else f[0][f[0].qtype == q]), f and f[1]) for f in F])
    open("docs/bao_cao_huong/tab_gd1.tex", "w").write("% sinh bởi tools/tab_stage1.py, không sửa tay\n" + "\n".join(L) + "\n"); print("\n".join(L)); L.clear()
    keep = lambda d: (d.id, d)
    for m, name in MODELS:
        d = []
        for s in ("main", "hard"):
            g = glob.glob(f"results/r118/*s118_{m}/items_icl_direct_{s}.csv.gz")
            if not g: MISS.append(f"r118 {m} icl_direct {s}"); continue
            d.append(ST.rows(g[0]).assign(id=lambda x: s + x.id))
        if len(d) < 2: row(name, ["chưa có"] * 5); continue
        d = pd.concat(d); f = os.path.dirname(g[0]); r = d[d.parsed]; rd = r[r.graph & r.num]; c = r[r.comp.notna()]
        row(name, [cell(boot(d.parsed, d.id), f), cell(boot(r.graph & r.num, r.id), f), cell(boot(rd.choose, rd.id), f) if len(rd) else "không có", cell(boot(c.comp.astype(bool), c.id), f) if len(c) else "không có", cell(boot(d.ok, d.id), f)])
    open("docs/bao_cao_huong/tab_gd1_buoc.tex", "w").write("% sinh bởi tools/tab_stage1.py, không sửa tay\n" + "\n".join(L) + "\n"); print("\n".join(L))
    f = "docs/bao_cao_huong/so_lieu.csv"; have = {r["gia_tri"].replace('"', "") for r in csv.DictReader(open(f))}
    if not MISS:
        with open(f, "a") as w: w.writelines(f'"{k}","giai đoạn 1, tools/tab_stage1.py",{v}\n' for k, v in SRC.items() if k not in have)
    print("MISSING:", *sorted(set(MISS)), sep="\n  ") if MISS else print("complete")
if __name__ == "__main__": main()
