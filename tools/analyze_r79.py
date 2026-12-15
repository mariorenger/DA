"""Round 79 analysis (registered in REVIEW.md): the product system against plain CoT with self-consistency at a larger token cost.
usage: python3 tools/analyze_r79.py <tag> <scbase items.csv> <saved confirm items.csv> [reader read_v2 items.csv.gz]"""
import sys
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.reader import inputs, evidence_for
rng = np.random.default_rng(0)
tag, sp, cp = sys.argv[1:4]
rv = sys.argv[4] if len(sys.argv) > 4 else None
rec = inputs()[tag]
sc = pd.read_csv(sp); sc["id"] = sc["id"].astype(str)
c = pd.read_csv(cp).drop_duplicates("id"); c["id"] = c["id"].astype(str)
rows = [dict(id=i, label=lab, b1=b1, engine=(evidence_for(j0) or {}).get("verdict")) for i, (j0, b1, lab) in rec.items()]
d = pd.DataFrame(rows).merge(sc[["id", "sc", "tok_sc"]], on="id").merge(c[["id", "story_id", "tok_ret1", "tok_plain_nothink", "demo_text", "tok_demo_text"]], on="id")
eng = d.engine.notna()
d["sys"] = np.where(eng, d.engine, d.b1)
tok_read = 0.0
if rv:
    r = pd.read_csv(rv); r["id"] = r["id"].astype(str)
    d = d.merge(r[["id", "tok_read_v2"]], on="id", how="left"); d["tok_read_v2"] = d.tok_read_v2.fillna(0)
else:
    d["tok_read_v2"] = 0
d["tok_sys"] = d.tok_ret1 + d.tok_read_v2
ok = lambda col: (d[col] == d.label).astype(float)
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {k: np.where(cl == k)[0] for k in u}; df = (x - y).values
    v = [df[np.concatenate([idx[k] for k in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
print(f"== {tag}: n={len(d)}, stories={d.story_id.nunique()}")
print(f"  accuracy: plain CoT {ok('b1').mean()*100:.2f} ({d.tok_plain_nothink.mean():.0f} tok), text demonstrations {ok('demo_text').mean()*100:.2f} ({d.tok_demo_text.mean():.0f}), "
      f"CoT self-consistency m=3 {ok('sc').mean()*100:.2f} ({d.tok_sc.mean():.0f}), product system (engine verdict, locked) {ok('sys').mean()*100:.2f} ({d.tok_sys.mean():.0f} incl. explanation)")
m, lo, hi = boot(ok("sys"), ok("sc"), d.story_id.values)
print(f"  product system minus CoT self-consistency: {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]  (system tokens {d.tok_sys.mean():.0f} against {d.tok_sc.mean():.0f})")
m, lo, hi = boot(ok("sc"), ok("b1"), d.story_id.values)
print(f"  self-consistency minus plain CoT: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
