"""Post hoc, descriptive: where the untrained model fails when the correct formula is given (Round 120, arm own). The last signed value it writes is compared with the value of the formula on the stated numbers, then the final answer with that sign. Usage: python3 tools/r120_sign.py"""
import re, sys; sys.path[:0] = ["tools", "."]
import pandas as pd
import r118_steps as ST
from analyze_r120 import get, boot, T
NUM = r"[-−]?\s?(?:\d+\.\d+|\.\d+|0|1)(?![\d%])"
def last(t):
    t = re.split(r"(?i)answer\s*:", t)[0]; m = re.findall(r"=\s*(" + NUM + ")", t); return float(m[-1].replace("−", "-").replace(" ", "")) if m else None
for m in ("q3", "llama"):
    o = pd.concat([get(m, "own", s).assign(p=lambda d: s + d.key.str[:-1]) for s in ("main", "hard")], ignore_index=True); e = pd.concat([get(m, "end_own", s) for s in ("main", "hard")], ignore_index=True); R = []
    for r in o.itertuples():
        q = ST.Q[r.key]; g = q["direct"]; v = ST.value(g, ST.formula(g), g); w = last(r.raw); up = "above 0" in g.split("Asked:")[1].split("\n")[0]
        assert ("yes" if (v > 0) == up else "no") == r.gold; R.append(dict(p=r.p, qtype=r.qtype, ok=r.ok, answered=isinstance(r.pred, str), read=w is not None and w != 0 and abs(w) <= 1, value=w is not None and abs(w - v) < .011, sign=w is not None and w * v > 0, follows=w is not None and r.pred == ("yes" if (w > 0) == up else "no")))
    d = pd.DataFrame(R).assign(end=e.ok)
    for t, g in d.groupby("qtype"):
        a = g[g.answered & g.read]; c = lambda x, k: T(boot(x.groupby("p")[k].mean().to_numpy()))
        print(f"{m:5s} {t} n {len(g)} | answered with a last value {len(a)}: value right {c(a, 'value')}, sign right {c(a, 'sign')}, answer agrees with the sign of the own value {c(a, 'follows')} | value right (n {a.value.sum()}): answer right {c(a[a.value], 'ok')} | result stated and right: answer right {c(g, 'end')}")
