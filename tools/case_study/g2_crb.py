"""CRB gate G2 (Round 66): does dependence on the treatment separate bad controls from minimal controls?
Per item with both a non-empty bad_controls (or post_treatment_variables) and a non-empty minimal_controlling_set that are columns of the
data table, each variable gets the score |Spearman correlation with the treatment column| (rank-based, complete cases). AUC = P(score of a bad
control > score of a minimal control), pairs formed within the item; the item AUC is averaged (ties count 1/2), clusters = paper or textbook set.
Registered threshold: AUC >= 0.70 per strategy.   python3 -I tools/case_study/g2_crb.py CRB_DIR"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/home/user/DA/tools/case_study')
import crb_common as C
root, q, gold, ev = C.load(sys.argv[1])
bad = set(C.unscorable(gold, ev))
rows, skipped = [], {"nodata": 0, "nobad": 0, "nomin": 0}
for k, x in q.items():
    g = gold[k]
    if g["strategy"] not in C.STRATS or k in bad:
        continue
    B = list(g.get("bad_controls") or []) + list(g.get("post_treatment_variables") or [])
    M = list(g.get("minimal_controlling_set") or [])
    if not B: skipped["nobad"] += 1; continue
    if not M: skipped["nomin"] += 1; continue
    try:
        df = pd.read_csv(root / x["data_path"])
    except Exception:
        skipped["nodata"] += 1; continue
    T = (g.get("treatments") or [None])[0]
    if T not in df.columns: skipped["nodata"] += 1; continue
    def score(v):
        if v not in df.columns or v == T: return np.nan
        s = df[[T, v]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(s) < 10 or s[T].nunique() < 2 or s[v].nunique() < 2: return np.nan
        return abs(s[T].rank().corr(s[v].rank()))
    sb = [score(v) for v in B]; sm = [score(v) for v in M]
    sb, sm = [a for a in sb if a == a], [a for a in sm if a == a]
    if not sb or not sm: skipped["nodata"] += 1; continue
    auc = np.mean([(a > b) + .5 * (a == b) for a in sb for b in sm])
    rows.append(dict(k=k, strat=g["strategy"], paper=C.paper_of(x), auc=auc, nb=len(sb), nm=len(sm)))
d = pd.DataFrame(rows)
print("items with both sets and data:", len(d), "skipped", skipped)
rng = np.random.default_rng(0)
def ci(sub):
    ps = sub.paper.unique(); v = []
    for _ in range(3000):
        s = rng.choice(ps, len(ps)); v.append(np.mean(np.concatenate([sub.auc[sub.paper == p].values for p in s])))
    return np.round(np.quantile(v, [.025, .975]), 3).tolist()
for name, sub in [("all", d)] + list(d.groupby("strat")):
    if len(sub): print(f"{name:28s} n={len(sub):3d} mean AUC={sub.auc.mean():.3f} cluster CI {ci(sub)}")
d.to_csv("/tmp/claude-0/s/820112132341/scratchpad/g2.csv", index=False)
