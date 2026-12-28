"""CLADDER 660 by question type: the search against the formula-only control. Post hoc, descriptive. Usage: python3 tools/cl660_types.py"""
import os, sys; sys.path[:0] = ["tools", "."]
import pandas as pd
import master_table as T
F = dict(direct3="results/r119/alltrace_cl660_{}_direct3/items_cladder.csv.gz", local="results/sealed_r116/cl660_{}_local/items_cladder.csv.gz")
for m in ("q3", "llama"):
    if not all(os.path.exists(f.format(m)) for f in F.values()): print(m, "not available"); continue
    R = {k: T.load(dict(file=f.format(m), method=k, dataset="cl660")) for k, f in F.items()}; assert list(R["direct3"].key) == list(R["local"].key)
    t = pd.DataFrame({k: v.ok.astype(float) for k, v in R.items()}).assign(q=R["local"].qtype, story=R["local"].story); print(m); print(t.groupby("q")[list(F)].mean().mul(100).round(1).assign(n=t.q.value_counts()))
    for n, k in (("all", t.q != ""), ("backadj", t.q == "backadj"), ("rest", t.q != "backadj")):
        x = t[k]; c = pd.factorize(x.story)[0]; b = {**{a: T.boot(x[a].to_numpy(), c) for a in F}, "local - direct3": T.boot((x.local - x.direct3).to_numpy(), c)}
        print(f"{n:8s} n {len(x)} stories {x.story.nunique()} ", "; ".join(f"{a} {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for a, v in b.items()))
