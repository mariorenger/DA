"""Round 72 analysis (registered in REVIEW.md): spec_v against PoT with self-consistency on the 111 report items.
usage: python3 tools/analyze_r72.py <new items.csv with pot_sc> <stored items.csv.gz of Round 68 for the same model>"""
import sys, numpy as np, pandas as pd
rng = np.random.default_rng(0)
n_ = pd.read_csv(sys.argv[1]); o = pd.read_csv(sys.argv[2])
d = o.merge(n_[["id", "pot_sc", "tok_pot_sc", "pot_sc_n_valid"]], on="id", how="inner")
assert len(d) == len(o) == 111, (len(d), len(o))
within = lambda e, g: (pd.notna(e)) & ((e - g).abs() / g.abs().clip(lower=1e-9) <= 0.05)
d["pot_sc_ok"] = within(d.pot_sc, d.gold).astype(float)
ok = lambda a: d[a + "_ok"].astype(float).values
print(f"n={len(d)} groups={d.group.nunique()}")
for a in ("pot", "pot_sc", "spec", "spec_v"):
    print(f"{a}: {ok(a).mean()*100:.1f}%  tokens {d['tok_' + a].mean():.0f}")
print(f"pot_sc: valid samples per item {d.pot_sc_n_valid.mean():.2f}, items with no valid value {(d.pot_sc_n_valid == 0).sum()}")
g = {k: v.index.values for k, v in d.groupby("group")}; keys = list(g)
def cl(x, y):
    df_ = ok(x) - ok(y)
    s = [df_[np.concatenate([g[keys[p]] for p in rng.choice(len(keys), len(keys))])].mean() for _ in range(5000)]
    return df_.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
for x, y, lab in [("spec_v", "pot_sc", "H-B1/H-B2 spec_v - pot_sc (needs >= +8.0, lower bound > 0)"), ("pot_sc", "pot", "pot_sc - pot"), ("spec", "pot_sc", "spec - pot_sc")]:
    m, lo, hi = cl(x, y); print(f"{lab}: {m:+.2f} cluster [{lo:+.2f}, {hi:+.2f}]")
print("by method:", d.assign(a=ok("pot"), b=ok("pot_sc"), c=ok("spec_v")).groupby("method")[["a", "b", "c"]].mean().round(2).rename(columns={"a": "pot", "b": "pot_sc", "c": "spec_v"}).to_dict("index"))
