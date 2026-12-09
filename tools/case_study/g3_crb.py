"""CRB gate G3 (Round 66): rule baselines for the controls field with every other field set to gold, scored by the benchmark's own scorer.
Rules: R0 controls = [] ; R1 controls = every other column of the data table. Reported on the scorable 126-item subset, by strategy,
with the story-like cluster (paper or textbook dataset) bootstrap.   python3 -I tools/case_study/g3_crb.py CRB_DIR"""
import copy, sys, json, collections
import numpy as np, pandas as pd
sys.path.insert(0, '/home/user/DA/tools/case_study')
import crb_common as C
root, q, gold, ev = C.load(sys.argv[1])
bad = set(C.unscorable(gold, ev))
rows = []
for k, x in q.items():
    g = gold[k]
    if g["strategy"] not in C.STRATS or k in bad:
        continue
    try:
        cols = list(pd.read_csv(root / x["data_path"], nrows=5).columns)
    except Exception as e:
        cols = None
    T, Y = set(g.get("treatments") or []), set(g.get("outcomes") or [])
    r = dict(k=k, strat=g["strategy"], paper=C.paper_of(x), ncols=len(cols) if cols else -1)
    for name, ctl in (("R0", []), ("R1", None if cols is None else [c for c in cols if c not in T | Y])):
        if ctl is None:
            r[name] = np.nan; continue
        p = copy.deepcopy(g); p["controls"] = ctl
        r[name] = float(ev.evaluate_identification(g, p)["identification_spec_correct"])
    rows.append(r)
d = pd.DataFrame(rows)
print("n", len(d), "data unreadable", int(d.R1.isna().sum()))
print(d.groupby("strat")[["R0", "R1"]].agg(["mean", "count"]).round(3).to_string())
print("all", d[["R0", "R1"]].mean().round(3).to_dict())
rng = np.random.default_rng(0); ps = d.paper.unique()
def cb(col):
    v = []
    for _ in range(4000):
        s = rng.choice(ps, len(ps)); x = pd.concat([d[d.paper == p] for p in s]); v.append(x[col].mean())
    return np.round(np.quantile(v, [.025, .975]), 3).tolist()
print("cluster CI R0", cb("R0"), "R1", cb("R1"))
d.to_csv("/tmp/g3.csv", index=False)
