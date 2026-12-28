"""Post hoc, descriptive: Round 120 arms by question type for one model. Usage: python3 tools/r120_types.py q14"""
import sys; sys.path[:0] = [".", "tools"]
m = sys.argv.pop(1)      # analyze_r120 reads argv as its root folder
import pandas as pd
from analyze_r120 import get, boot, T
flip = dict(yes="no", no="yes")
def load(a): 
    D = [get(m, a, s) for s in ("main", "hard")]; return pd.concat([d.assign(p=lambda x, s=s: s + x.key.str[:-1]) for d, s in zip(D, ("main", "hard")) if d is not None], ignore_index=True)
c = lambda d, v: T(boot(pd.Series(v.to_numpy(float)).groupby(d.p.to_numpy()).mean().to_numpy()))
R = {a: load(a) for a in ("cot", "own", "swap", "end_own", "end_swap")}
for t in ("ate", "ett"):
    i = R["own"].qtype == t; f = lambda a: R[a][i.to_numpy()]
    print(m, t, int(i.sum()), "| cot", c(f("cot"), f("cot").ok), "| own", c(f("own"), f("own").ok), "| T2", c(f("own"), f("own").ok & (f("swap").pred == f("swap").gold.map(flip)).to_numpy()), "| end_own", c(f("own"), f("end_own").ok), "| T3", c(f("own"), f("end_own").ok.reset_index(drop=True).set_axis(f("own").index) & (f("end_swap").pred == f("end_swap").gold.map(flip)).to_numpy()))
x = pd.concat([get(m, "cot", s).assign(s=s) for s in ("main", "hard")]); y = pd.DataFrame(dict(p=x.s + x.key.str[:-1], pred=x.pred)).groupby("p").pred.agg(lambda v: v.nunique() == 1 and v.notna().all()); print("same answer to both twins", int(y.filter(like="main").sum()), int(y.filter(like="hard").sum()))
import r116_fair_engine as E
for s in ("main", "hard", "agree"):
    r = get(m, "read", s); ok = []
    for q, t, g in zip(r.qtype, r.raw, r.gold):
        try: ok.append(E.solve(q, t[max(t.find("Let X"), 0):], strict=True) == g)
        except Exception: ok.append(False)
    n = len(ok) // 2; print("read strict", s, 100 * sum(ok) / len(ok) if s == "agree" else 100 * sum(a and b for a, b in zip(ok[:n], ok[n:])) / n)
