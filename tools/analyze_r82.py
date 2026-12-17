"""Round 82 analysis (registered in REVIEW.md): distillation of the engine into Qwen3-8B, scored on CLADDER (all graphs unseen).
usage: python3 tools/analyze_r82.py <runs dir containing results/distill_d_*>..."""
import sys, glob, json, os
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
runs = {}
for root in sys.argv[1:]:
    for f in glob.glob(os.path.join(root, "results", "distill_d_*", "items_cladder.csv")):
        runs[os.path.basename(os.path.dirname(f)).replace("distill_d_", "")] = pd.read_csv(f)
base = pd.read_csv(f"results/cladder4/confirm_{os.environ.get('BASE','q3-8b')}/items.csv").drop_duplicates("id"); base["id"] = base["id"].astype(str)
TR = {"ate", "backadj"}
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {k: np.where(cl == k)[0] for k in u}; df = (x - y)
    v = [df[np.concatenate([idx[k] for k in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
D = {}
for k, d in runs.items():
    d = d.copy(); d["id"] = d["id"].astype(str)
    d = d.merge(base[["id", "plain_nothink"]], on="id")
    d["ok"] = d.pred == d.label; d["base_ok"] = d.plain_nothink == d.label
    D[k] = d
ref = next(iter(D.values()))
print(f"items {len(ref)}; trained types {sorted(TR)}: n = {ref.query_type.isin(TR).sum()}; backadj n = {(ref.query_type=='backadj').sum()}, ate n = {(ref.query_type=='ate').sum()}")
print("\nAccuracy on the CLADDER items (all graphs unseen in training)")
rows = []
for k, d in D.items():
    t = d[d.query_type.isin(TR)]
    rows.append(dict(arm=k, all=d.ok.mean() * 100, trained_types=t.ok.mean() * 100, ate=d[d.query_type == "ate"].ok.mean() * 100, backadj=d[d.query_type == "backadj"].ok.mean() * 100,
                     other_types=d[~d.query_type.isin(TR)].ok.mean() * 100, base_trained=t.base_ok.mean() * 100, answered=d.pred.notna().mean() * 100))
print(pd.DataFrame(rows).round(1).to_string(index=False))
print("\nH-D1/H-D2/H-D3 on the trained types (ate + backadj), story-cluster bootstrap, points")
def cmp(a, b, label):
    da, db = D[a], D[b]
    m = da.merge(db[["id", "ok"]], on="id", suffixes=("", "_b"))
    t = m[m.query_type.isin(TR)]
    x, y = t.ok.astype(float).values, t.ok_b.astype(float).values
    r = boot(x, y, t.story_id.values)
    print(f"  {label}: {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}] (n={len(t)})")
for k, d in D.items():
    t = d[d.query_type.isin(TR)]
    r = boot(t.ok.astype(float).values, t.base_ok.astype(float).values, t.story_id.values)
    print(f"  {k} minus untrained plain CoT: {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]")
if "trace" in D and "ans" in D: cmp("trace", "ans", "trace minus ans")
if "trace" in D and "trace_s1" in D: cmp("trace", "trace_s1", "trace seed 0 minus trace seed 1 (noise)")
if "trace_aux" in D and "trace" in D: cmp("trace_aux", "trace", "trace_aux minus trace seed 0")
if "trace_aux" in D and "trace_s1" in D: cmp("trace_aux", "trace_s1", "trace_aux minus trace seed 1")
print("\nBy CLADDER graph (accuracy on trained types, n per graph in last row)")
g = pd.DataFrame({k: d[d.query_type.isin(TR)].groupby("graph_id").ok.mean() * 100 for k, d in D.items()}).round(1)
g["n"] = ref[ref.query_type.isin(TR)].groupby("graph_id").size()
print(g.to_string())
print("\nBackadj by graph"); gb = pd.DataFrame({k: d[d.query_type == "backadj"].groupby("graph_id").ok.mean() * 100 for k, d in D.items()}).round(1)
gb["n"] = ref[ref.query_type == "backadj"].groupby("graph_id").size(); print(gb.to_string())
