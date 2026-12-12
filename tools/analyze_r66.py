"""Round 66: analysis of the items.csv of hgcd/causci.py (per arm, per method, group-cluster bootstrap)."""
import sys, json, numpy as np, pandas as pd
rng = np.random.default_rng(0)
d = pd.read_csv(sys.argv[1])
arms = [a for a in ("pot", "pot_demo", "spec") if f"{a}_ok" in d]
print(f"n={len(d)}, groups={d.group.nunique()}")
for a in arms:
    print(f"{a}: {d[a+'_ok'].mean()*100:.1f}%  tokens {d['tok_'+a].mean():.0f}  by method:", d.groupby('method')[a+'_ok'].mean().round(2).to_dict())
if "spec_engine_ok" in d:
    ans = d.spec_engine.notna()
    print(f"spec parse+engine answered {ans.mean()*100:.1f}%, correct when answered {d.spec_engine_ok[ans].mean()*100:.1f}%, method acc {d.spec_method_ok.mean()*100:.1f}%, tvar acc {d.spec_tvar_ok.mean()*100:.1f}%")
g = {k: v.index.values for k, v in d.groupby("group")}; keys = list(g)
def cl(x, y):
    diff = (d[x + "_ok"].astype(float) - d[y + "_ok"].astype(float)).values
    s = [diff[np.concatenate([g[keys[p]] for p in rng.choice(len(keys), len(keys))])].mean() for _ in range(3000)]
    return diff.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
for x, y in [("spec", "pot"), ("spec", "pot_demo"), ("pot_demo", "pot")]:
    if x in arms and y in arms:
        m, lo, hi = cl(x, y); print(f"{x} - {y}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}] (group cluster)")
