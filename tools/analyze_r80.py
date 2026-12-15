"""Round 80 analysis (registered in REVIEW.md): the product system against program-of-thought on CLADDER, overall and by type group.
usage: python3 tools/analyze_r80.py <tag> <potcl items.csv> <saved confirm items.csv>"""
import sys
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.reader import inputs, evidence_for
rng = np.random.default_rng(0)
tag, pp, cp = sys.argv[1:4]
rec = inputs()[tag]
p = pd.read_csv(pp); p["id"] = p["id"].astype(str)
c = pd.read_csv(cp).drop_duplicates("id"); c["id"] = c["id"].astype(str)
rows = [dict(id=i, label=l, b1=b1, eng=(evidence_for(j0) or {}).get("verdict")) for i, (j0, b1, l) in rec.items()]
d = pd.DataFrame(rows).merge(p.drop(columns=["label", "b1"]), on="id").merge(c[["id", "story_id", "query_type"]], on="id")
d["sys"] = np.where(d.eng.notna(), d.eng, d.b1)
ARMS = [a for a in ("pot_zero", "pot_demo") if a in d]
for a in ARMS:
    d[a + "_fb"] = np.where(d[a].notna(), d[a], d.b1)                     # fallback to plain CoT where no program answered
ok = lambda col: (d[col] == d.label).astype(float)
best = max(ARMS, key=lambda a: ok(a + "_fb").mean())
IDENT = {"ate", "ett", "nde", "nie", "backadj", "det-counterfactual"}
d["grp"] = np.where(d.query_type.isin(IDENT), "ident", "arith")
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {k: np.where(cl == k)[0] for k in u}; df = (x - y).values
    v = [df[np.concatenate([idx[k] for k in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
print(f"== {tag}: n={len(d)}, stories={d.story_id.nunique()}, best PoT arm (with plain-CoT fallback): {best}")
for a in ARMS:
    print(f"  {a}: executed {d[a].notna().mean()*100:.1f}%, accuracy of executed {(d[a][d[a].notna()]==d.label[d[a].notna()]).mean()*100:.1f}%, with fallback {ok(a+'_fb').mean()*100:.2f}, tokens {d['tok_'+a].mean():.0f}")
print(f"  plain CoT {ok('b1').mean()*100:.2f}; product system {ok('sys').mean()*100:.2f}")
m, lo, hi = boot(ok("sys"), ok(best + "_fb"), d.story_id.values)
print(f"  product system minus PoT: {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]")
for g, sub in d.groupby("grp"):
    x, y = (sub.sys == sub.label).astype(float), (sub[best + "_fb"] == sub.label).astype(float)
    m, lo, hi = boot(x, y, sub.story_id.values)
    print(f"  {g:5s} n={len(sub)}: system {x.mean()*100:.1f}, PoT {y.mean()*100:.1f}, difference {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
t = d.groupby("query_type").apply(lambda s: pd.Series(dict(n=len(s), system=(s.sys == s.label).mean() * 100, pot=(s[best + "_fb"] == s.label).mean() * 100))).round(1)
t["diff"] = (t.system - t.pot).round(1)
print(t.sort_values("diff").T.to_string())
