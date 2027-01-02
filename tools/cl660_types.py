"""CLADDER 660 by question type: the search against the formula-only control. Post hoc, descriptive. Usage: python3 tools/cl660_types.py [--write]   (--write: tab_ctloai.tex in docs/bao_cao_huong and slides/figs; the slides define \\cih)"""
import os, sys; sys.path[:0] = ["tools", "."]
import pandas as pd
import numpy as np, master_table as T, stage3_runs as S3
F = ("direct3", "local"); TEX = []; print(S3.which(), "runs, mean over the trainings that exist")
for m in ("q3", "llama"):
    K = {k: [S3.path(m, k, i, "cl660") for i in S3.RUNS[k]] for k in F}; K = {k: [f for f in v if f and os.path.exists(f)] for k, v in K.items()}
    if not all(K.values()): print(m, "not available"); continue
    G = {k: [T.load(dict(file=f, method=k, dataset="cl660")) for f in v] for k, v in K.items()}; R = {k: v[0].assign(ok=np.mean([x.ok.to_numpy(float) for x in v], 0)) for k, v in G.items()}; assert list(R["direct3"].key) == list(R["local"].key); print({k: len(v) for k, v in G.items()})
    t = pd.DataFrame({k: v.ok.astype(float) for k, v in R.items()}).assign(q=R["local"].qtype, story=R["local"].story); print(m); print(t.groupby("q")[list(F)].mean().mul(100).round(1).assign(n=t.q.value_counts()))
    C = {}
    for n, k in (("all", t.q != ""), ("backadj", t.q == "backadj"), ("rest", t.q != "backadj")):
        x = t[k]; c = pd.factorize(x.story)[0]; b = {**{a: T.boot(x[a].to_numpy(), c) for a in F}, "local - direct3": T.boot((x.local - x.direct3).to_numpy(), c)}
        print(f"{n:8s} n {len(x)} stories {x.story.nunique()} ", "; ".join(f"{a} {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for a, v in b.items()))
        C[n] = b
    cell = lambda r, diff: (rf"\textbf{{{T.vn(r[0])}}}" if diff and r[1] > 0 else T.vn(r[0]).replace("−", "$-$")) + r" \cih{%s}{%s}" % tuple(T.vn(v).replace("−", "$-$") for v in r[1:])
    TEX.append(rf"\textbf{{{T.MODELS[m]}}} & & & \\" + "\n" + "\n".join(rf"\quad {h} & " + " & ".join(cell(C[n][a], "-" in a) for n in ("all", "backadj", "rest")) + r" \\" for h, a in (("Nêu thẳng công thức", "direct3"), ("Viết tìm kiếm", "local"), ("Mức cải thiện", "local - direct3"))))
if "--write" in sys.argv:
    for d in ("docs/bao_cao_huong", "slides/figs"): open(f"{d}/tab_ctloai.tex", "w").write("\n\\addlinespace\n".join(TEX) + "\n")
