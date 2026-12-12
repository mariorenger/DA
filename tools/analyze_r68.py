"""Round 68 analysis (registered in REVIEW.md): spec_v minus spec (paired item bootstrap, H-V1), spec_v minus pot (outcome-group cluster
bootstrap, H-V2), per-method split, number of specifications changed by the verifier and how many changes helped or hurt."""
import sys, numpy as np, pandas as pd
rng = np.random.default_rng(0)
d = pd.read_csv(sys.argv[1]); n = len(d)
ok = lambda a: d[a + "_ok"].astype(float).values
print(f"n={n}, groups={d.group.nunique()}")
for a in ("pot", "spec", "spec_v"):
    print(f"{a}: {ok(a).mean()*100:.1f}%  tokens {d['tok_'+a].mean():.0f}  by method:", d.assign(v=ok(a)).groupby("method").v.mean().round(2).to_dict())
ans = d.spec_engine.notna()
print(f"spec engine answered {ans.mean()*100:.1f}%, method acc {d.spec_method_ok.mean()*100:.1f}%, tvar acc {d.spec_tvar_ok.mean()*100:.1f}%")
ch = d.spec_v_changed.astype(bool).values; helped = ((ok("spec_v") > ok("spec")) & ch).sum(); hurt = ((ok("spec_v") < ok("spec")) & ch).sum()
print(f"verifier changed {ch.sum()} specs: helped {helped}, hurt {hurt}")
diff = ok("spec_v") - ok("spec")
item = np.percentile([diff[rng.integers(0, n, n)].mean() for _ in range(3000)], [2.5, 97.5]) * 100
print(f"H-V1 spec_v - spec: {diff.mean()*100:+.1f}  item bootstrap [{item[0]:+.1f}, {item[1]:+.1f}]  (needs >= +3.0 and lower bound > 0)")
g = {k: v.index.values for k, v in d.groupby("group")}; keys = list(g)
def cl(x, y):
    df_ = ok(x) - ok(y)
    s = [df_[np.concatenate([g[keys[p]] for p in rng.choice(len(keys), len(keys))])].mean() for _ in range(3000)]
    return df_.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
for x, y in [("spec_v", "pot"), ("spec", "pot")]:
    m, lo, hi = cl(x, y); print(f"{x} - {y}: {m:+.1f} group-cluster [{lo:+.1f}, {hi:+.1f}]" + ("  (H-V2 needs >= +8.0, lower bound > 0, tokens not above pot)" if x == "spec_v" else ""))
print("tokens spec_v / pot:", round(d.tok_spec_v.mean(), 1), "/", round(d.tok_pot.mean(), 1))
