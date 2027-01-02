"""Stage 3 on the new sealed pairs of Round 126: one row per training run, the mean per method, the answer-only control (Round 128) and the two references saved before any output (results/synth/r126_refs.json).
Writes results/sealed_r126.csv, docs/bao_cao_huong/tab_sealed.tex tab_ref.tex (the method minus each reference; also in slides/figs) and slides/figs/tab_sealed_{q3,llama}.tex. usage: STAGE3=new python3 tools/sealed_table.py"""
import glob, gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import master_table as M, stage3_runs as S3
P = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r126.jsonl.gz", "rt")]; REF = json.load(open("results/synth/r126_refs.json")); SETS = ("main", "hard", "agree"); N = {"local": "Viết tìm kiếm", "direct3": "Nêu thẳng công thức", "ans": "Chỉ đáp án"}
def value(f, s):
    x = pd.read_csv(f); k = [p["id"] for p in P if p["set"] == s]; x = x if s != "agree" else x.assign(i=[k.index(q[:-1]) for q in x.key]).sort_values("i", ignore_index=True)          # the easy questions are saved by kind of question
    assert [q[:-1] for q in x.key[:len(k)]] == k; x["ok"] = x.pred == x.gold; return M.unit(x, s)[0]
if __name__ == "__main__":
    assert S3.which() == "new"; out = []; T = {}
    for m in M.MODELS:
        L = []
        def row(n, V, method, seed): L.append(n + " & " + " & ".join(M.show(M.boot(v, np.arange(len(v)))) if v is not None else "" for v in V) + r" \\"); out.extend(dict(model=m, method=method, seed=seed, dataset=s, n=len(v), **{k: round(z, 1) for k, z in zip(("value", "low", "high"), M.boot(v, np.arange(len(v))))}) for s, v in zip(SETS, V) if v is not None)
        D = {}
        for a, S in S3.RUNS.items():
            D[a] = [[value(S3.path(m, a, i, "sealed_" + s), s) for s in SETS] for i in S]
            for i, v in zip(S, D[a]): row(f"{N[a]}, lần {i + 1}", v, a, i)
            row(rf"\textbf{{{N[a]}, trung bình}}", [np.mean(z, 0) for z in zip(*D[a])], a, "mean")
        g = glob.glob(f"results/r128/alltrace_n128_{m}_ans/items_main.csv.gz")
        if g: row(N["ans"], [value(g[0].replace("_main", "_" + s), s) for s in SETS], "ans", 0)
        L.append(r"\addlinespace"); d = [np.mean(a, 0) - np.mean(b, 0) for a, b in zip(zip(*D["local"]), zip(*D["direct3"]))]; row("Hiệu trung bình hai cách viết", d, "local-direct3", "mean")
        R = {s: np.array([REF[s][p["id"]] for p in P if p["set"] == s], float) for s in ("main", "hard")}
        row("Bộ chọn dùng số đếm trên đồ thị", [R["main"][:, 0], R["hard"][:, 0], None], "chooser", ""); row("Chọn biến gần $Y$ nhất", [R["main"][:, 1], R["hard"][:, 1], None], "one-look rule", ""); row("Viết tìm kiếm, trung bình, trừ bộ chọn", [np.mean([v[j] for v in D["local"]], 0) - R[s][:, 0] for j, s in enumerate(("main", "hard"))] + [None], "local-chooser", "mean"); T[m] = L; row("", [np.mean([v[j] for v in D["local"]], 0) - R[s][:, 1] for j, s in enumerate(("main", "hard"))] + [None], "local-one-look rule", "mean"); L.pop()
    pd.DataFrame(out).to_csv("results/sealed_r126.csv", index=False)
    T = {m: [l.replace("−", "$-$") for l in L] for m, L in T.items()}; open("docs/bao_cao_huong/tab_sealed.tex", "w").write("\n\\midrule\n".join(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{M.MODELS[m]}}}}} \\" + "\n" + "\n".join(L) for m, L in T.items()) + "\n")
    for m, L in T.items(): open(f"slides/figs/tab_sealed_{m}.tex", "w").write("\n".join(L) + "\n")
    V = {(r["model"], r["method"], r["dataset"]): (r["value"], r["low"], r["high"]) for r in out}      # differences appear once per model and set
    def cell(r): a, b = M.show(r).replace("−", "$-$").split(" ", 1); return (rf"\textbf{{{a}}}" if r[1] > 0 else a) + " " + b
    REFS = (("Nêu thẳng công thức", "local-direct3"), ("Bộ chọn dùng số đếm", "local-chooser"), ("Chọn biến gần $Y$ nhất", "local-one-look rule"))
    for d in ("docs/bao_cao_huong", "slides/figs"): open(f"{d}/tab_ref.tex", "w").write("\n".join(n + " & " + " & ".join(cell(V[m, k, s]) for m in M.MODELS for s in ("main", "hard")) + r" \\" for n, k in REFS) + "\n")
    print(pd.DataFrame(out).to_string())
