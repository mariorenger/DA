"""Round 120_d by question type (post hoc, descriptive): how often the answer follows a stated result. Usage: python3 tools/r120d_types.py"""
import sys; sys.path[:0] = ["tools", "."]
import numpy as np, pandas as pd, boxed
from analyze_r120 import boot, T
def col(m, a):
    x = pd.concat([boxed.fill(pd.read_csv(f"results/r120/threestage_s120_{m}/items_{a}_{s}.csv.gz")).assign(set=s) for s in ("main", "hard")], ignore_index=True)
    return x.assign(u=x.set + x.key).set_index("u")
for m in ("q3", "llama"):
    o, w = col(m, "end_own"), col(m, "end_swap").loc[col(m, "end_own").index]; ans = w.pred.notna(); follow = ans & (w.pred != w.gold); c = pd.Series([u[:-1] for u in o.index], o.index)
    for q in ("ate", "ett"):
        k = (o.qtype == q).to_numpy(); g = lambda v: T(boot(pd.Series(np.asarray(v, float)[k]).groupby(c[k].to_numpy()).mean()))      # resampled by pair
        print(f"{m:5s} {q} n {k.sum()} | right result, answer right {g(o.ok)} | wrong result: follow {g(follow)}, return {g(w.ok)}, no answer {100 * (~ans)[k].mean():.1f} | right with the right result and turns with the wrong one {g(o.ok & follow)}")
