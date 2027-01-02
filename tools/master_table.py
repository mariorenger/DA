"""Every number of the main tables from results/manifest.csv. Protocol: docs/quy_trinh_danh_gia.md.
python3 tools/master_table.py --write   rewrites the manifest from the list below (with sha256 of the files that exist)
python3 tools/master_table.py           checks the hashes, prints the matrix, writes docs/bang_tong_hop.md, results/master.csv and docs/bao_cao_huong/tab_master.tex"""
import csv, glob, hashlib, os, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, boxed
import r116_fair_engine as E
import stage3_runs as S3
NEW = S3.which() == "new"      # the corrected runs of Rounds 126 and 128 in the rows of stage 3
MAN = "results/manifest.csv"; NAMES = dict(cot="Chain-of-thought, chưa fine-tune", pot="Tự viết chương trình, chưa fine-tune", pot_demo="Tự viết chương trình, có bốn ví dụ", tool="Đọc đề kèm chương trình", ans="Huấn luyện chỉ đáp án", direct3="Huấn luyện nêu thẳng công thức, lần 1", direct3_s1="Huấn luyện nêu thẳng công thức, lần 2", local="Huấn luyện viết tìm kiếm, lần 1", local_s1="Huấn luyện viết tìm kiếm, lần 2", local_s2="Huấn luyện viết tìm kiếm, lần 3")
if NEW: NAMES = {k: v for a in NAMES for k, v in [(a, NAMES[a])] + ([(a[:-3] + "_mean", NAMES[a][:-5] + "trung bình")] if a in ("direct3_s1", "local_s2") else [])}
MODELS = dict(q3="Qwen3-8B", llama="Llama-3.1-8B"); SETS = ("main", "hard", "agree", "cl660")
def cells():
    R = []; add = lambda m, a, s, f, rnd, seed, prec, cap, st: R.append(dict(model=m, method=a, dataset=s, file=f, round=rnd, seed=seed, precision=prec, token_cap=cap, status=st))
    for m in MODELS:
        for s in SETS[:3]:
            add(m, "cot", s, f"results/r118/threestage_s118_{m}/items_cot_{s}.csv.gz", 118, "", "half", 2000, "opened 26/12"); add(m, "tool", s, f"results/r118/threestage_s118_{m}/items_read_{s}.csv.gz", 118, "", "half", 1100, "opened 26/12")
            add(m, "ans", s, f"results/r119/alltrace_s119_{m}_ans/items_{s}.csv.gz", 119, 1 if m == "q3" else 0, "4bit", 24, "opened 26/12")
            for a in ("pot", "pot_demo"): add(m, a, s, f"results/{'r118/threestage_s118' if (m, a) == ('llama', 'pot') else 'r120/threestage_s120'}_{m}/items_{a}_{s}.csv.gz", 120, "", "half", 1500, "opened 26/12")
            for a, S in S3.RUNS.items():
                for i in S: add(m, a + (f"_s{i}" if i else ""), s, S3.path(m, a, i, s), (126 if s == "main" else 128) if NEW else 123 if i else 117, i, "4bit", 2200, "opened 26/12" if NEW or i else "sealed until scored")
        c = f"results/cladder4/confirm_{'llama' if m == 'llama' else 'q3-8b'}/items.csv"
        add(m, "cot", "cl660", c + "#plain_nothink", 74 if m == "llama" else 69, "", "half", 1500, "held out"); add(m, "tool", "cl660", c + "#ret1", 74 if m == "llama" else 69, "", "half", 700, "held out")
        for a, k in (("pot", "pot_zero"), ("pot_demo", "pot_demo")): add(m, a, "cl660", f"results/kaggle_out_R80_a/results/potcl_pc_{'llama' if m == 'llama' else 'q3-8b'}/items.csv#{k}", 80, "", "half", 700, "held out")
        add(m, "ans", "cl660", f"results/alltrace_r115{'' if m == 'llama' else '_s1'}/alltrace_at_{m}_ans/items_cladder.csv.gz", 115, 1 if m == "q3" else 0, "4bit", 24, "held out")
        for a, S in S3.RUNS.items():
            for i in S:
                if S3.path(m, a, i, "cl660"): add(m, a + (f"_s{i}" if i else ""), "cl660", S3.path(m, a, i, "cl660"), 128 if NEW else dict(direct3=119, local=116)[a], i, "4bit", 900, "held out")
    return R
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] if os.path.exists(f) else ""
def tool(q, t):
    try: return E.solve(q, t[max(t.find("Let X"), 0):])
    except Exception: return None
IDS = [str(k) for k in pd.read_csv("results/sealed_r116/cl660_q3_local/items_cladder.csv.gz").key]
def load(r):
    """Series ok and answered indexed by question, in the fixed order of the data set; tokens or nan"""
    f, _, col = r["file"].partition("#")
    if not os.path.exists(f): return None
    x = pd.read_csv(f)
    if col: x["key"] = x["id"].astype(str); x = x.drop_duplicates("key"); x["pred"] = x[col]; x["gold"] = x["label"]; x["tokens"] = x["tok_" + col]
    x["key"] = x.key.astype(str)
    if r["method"] == "tool" and not col: x["pred"] = [tool(q, t) for q, t in zip(x.qtype, x.raw.fillna("").astype(str))]
    if r["method"].startswith("pot") and not col: from analyze_r120 import programs; x["pred"] = programs(f).pred
    if r["dataset"] == "cl660": x = x.set_index("key").loc[IDS].reset_index(); x["story"] = STORY.loc[IDS].to_numpy()
    if r["method"] == "cot" and not col: x = boxed.fill(x)
    x["ok"] = x.pred == x.gold; return x
STORY = pd.read_csv("results/cladder4/confirm_llama/items.csv").assign(id=lambda d: d["id"].astype(str)).drop_duplicates("id").set_index("id").story_id
def unit(x, s):
    ok = x.ok.to_numpy()
    if s in ("main", "hard"): n = len(ok) // 2; assert [k[:-1] for k in x.key[:n]] == [k[:-1] for k in x.key[n:]]; v = (ok[:n] & ok[n:]).astype(float); return v, np.arange(n)
    return ok.astype(float), pd.factorize(x.story)[0] if s == "cl660" else np.arange(len(ok))
def boot(v, c, seed=2812):
    rng = np.random.default_rng(seed); s, m = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); b = s[i].sum(1) / m[i].sum(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
vn = lambda x: f"{x:.1f}".replace(".", ",").replace("-", "−"); show = lambda r: f"{vn(r[0])} [{vn(r[1])}; {vn(r[2])}]"
DIFF = (("tool", "cot"), ("tool", "pot"), ("tool", "pot_demo")) + ((("local_mean", "cot"), ("local_mean", "ans"), ("local_mean", "direct3_mean"), ("local_mean", "tool")) if NEW else (("local", "cot"), ("local", "ans"), ("local", "direct3"), ("local_s1", "direct3"), ("local_s2", "direct3"), ("local", "tool"), ("local_s1", "tool"), ("local_s2", "tool")))
def main():
    if "--write" in sys.argv:
        R = [dict(r, sha256_16=sha(r["file"].split("#")[0])) for r in cells()]
        with open(MAN, "w", newline="") as h: w = csv.DictWriter(h, list(R[0])); w.writeheader(); w.writerows(R)
    M = list(csv.DictReader(open(MAN))); D, out = {}, []
    if [r["file"] for r in M] != [r["file"] for r in cells()]: raise SystemExit(f"results/manifest.csv lists other files than STAGE3={S3.which()}: run with --write")      # otherwise the old runs would be printed under the names of the new ones
    for r in M:
        if r["sha256_16"] and sha(r["file"].split("#")[0]) != r["sha256_16"]: raise SystemExit(f"changed after the manifest was written: {r['file']}")
        x = load(r); k = (r["model"], r["method"], r["dataset"])
        if x is None: out.append(dict(model=k[0], method=k[1], dataset=k[2], n="", value="", low="", high="", answered="", tokens="")); continue
        v, c = unit(x, k[2]); D[k] = v, c, list(x.key); b = boot(v, c); out.append(dict(model=k[0], method=k[1], dataset=k[2], n=len(v), value=round(b[0], 1), low=round(b[1], 1), high=round(b[2], 1), answered=round(100 * x.pred.notna().mean(), 1), tokens=round(x.tokens.mean()) if "tokens" in x else ""))
    if NEW:      # mean over the training runs, question by question
        for m in MODELS:
            for a, S in S3.RUNS.items():
                for s in SETS:
                    K = [D.get((m, a + (f"_s{i}" if i else ""), s)) for i in S]
                    if any(k is None for k in K): continue
                    assert all(k[2] == K[0][2] for k in K); D[m, a + "_mean", s] = np.mean([k[0] for k in K], 0), K[0][1], K[0][2]; b = boot(*D[m, a + "_mean", s][:2]); out.append(dict(model=m, method=a + "_mean", dataset=s, n=len(K[0][0]), value=round(b[0], 1), low=round(b[1], 1), high=round(b[2], 1), answered="", tokens=""))
    pd.DataFrame(out).to_csv("results/master.csv", index=False)
    for m in MODELS:
        for s in SETS: K = {tuple(D[k][2]) for k in D if k[0] == m and k[2] == s}; assert len(K) <= 1, ("different questions", m, s)
    H = dict(main="Tập chính", hard="Tập khó", agree="Đồng thuận", cl660="CLADDER 660"); L = ["# Bảng tổng hợp", "", "Sinh tự động bởi `tools/master_table.py`, không sửa tay. Tập chính và tập khó tính theo cặp, hai cột còn lại tính theo câu. Trong ngoặc là khoảng tin cậy 95%.", ""]
    tex = []
    for m in MODELS:
        L += [f"## {MODELS[m]}", "", "| Phương pháp | " + " | ".join(H.values()) + " |", "|---|" + "---|" * 4]; tex.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{MODELS[m]}}}}} \\")
        for a in NAMES: row = [show(boot(*D[m, a, s][:2])) if (m, a, s) in D else "không đo" if s == "cl660" and a[-3:-1] == "_s" else "chưa có" for s in SETS]; L.append(f"| {NAMES[a]} | " + " | ".join(row) + " |"); tex.append(NAMES[a] + " & " + " & ".join(row) + r" \\")
        L += ["", "| Hiệu ghép cặp | " + " | ".join(H.values()) + " |", "|---|" + "---|" * 4]
        for a, b in DIFF: L.append(f"| {NAMES[a]} trừ {NAMES[b][0].lower() + NAMES[b][1:]} | " + " | ".join(show(boot(D[m, a, s][0] - D[m, b, s][0], D[m, a, s][1])) if (m, a, s) in D and (m, b, s) in D else "chưa có" for s in SETS) + " |")
        L.append(""); tex.append(r"\midrule" if m == "q3" else "")
    miss = [f"{m}/{a}/{s}" for m in MODELS for a in NAMES for s in SETS if (m, a, s) not in D]; L += [f"Ô chưa có: {len(miss)} trên {len(M)}." + (" " + ", ".join(miss) if miss else "")]
    open("docs/bang_tong_hop.md", "w").write("\n".join(L) + "\n"); open("docs/bao_cao_huong/tab_master.tex", "w").write("\n".join(t for t in tex if t) + "\n")
    t = "\n".join(x for x in tex if x).split("\\midrule")      # one table per model for the slides, without the row that names the model
    for m, x in zip(MODELS, t): open(f"slides/figs/tab_master_{m}.tex", "w").write("\n".join(l for l in x.strip().split("\n") if "multicolumn" not in l) + "\n")
    print("\n".join(L))
if __name__ == "__main__": main()
