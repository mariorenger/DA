"""Round 78 analysis (registered in REVIEW.md): partial evidence for the items the engine refuses.
usage: python3 tools/analyze_r78.py <tag> <reader items.csv (arm read_partial)> <saved confirm items.csv>"""
import sys, json
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.reader import inputs, evidence_for
rng = np.random.default_rng(0)
tag, rp, sp = sys.argv[1:4]
rec = inputs()[tag]
r = pd.read_csv(rp); r["id"] = r["id"].astype(str)
s = pd.read_csv(sp).drop_duplicates("id"); s["id"] = s["id"].astype(str)
rows = []
for i, (j0, b1, label) in rec.items():
    ev = evidence_for(j0)
    rows.append(dict(id=i, label=label, b1=b1, engine=ev["verdict"] if ev else None))
d = pd.DataFrame(rows).merge(r[["id", "read_partial", "tok_read_partial"]], on="id", how="left").merge(s[["id", "story_id", "demo_text"]], on="id")
part = d.read_partial.notna() | d.tok_read_partial.gt(0)
eng = d.engine.notna()
d["sys0"] = np.where(eng, d.engine, d.b1)                                  # Engine system as in Round 74
d["sys1"] = np.where(eng, d.engine, np.where(part, d.read_partial, d.b1))   # partial evidence on the refused items with a valid specification
ok = lambda c: (d[c] == d.label).astype(float)
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}; df = (x - y).values
    v = [df[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
sub = d[part]
print(f"== {tag}: n={len(d)}, engine answers {eng.sum()}, refused with a valid specification {part.sum()} ({sub.story_id.nunique()} stories)")
print(f"  on those items: plain CoT {ok('b1')[part].mean()*100:.1f}, partial-evidence reader {ok('read_partial')[part].mean()*100:.1f}; parsed {sub.read_partial.notna().mean()*100:.1f}%")
m, lo, hi = boot(ok("read_partial")[part], ok("b1")[part], sub.story_id.values)
print(f"  reader minus plain CoT on refused items: {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]; tokens {sub.tok_read_partial.mean():.0f}")
print(f"  system accuracy: engine system (Round 74) {ok('sys0').mean()*100:.2f}, with partial evidence {ok('sys1').mean()*100:.2f}")
m, lo, hi = boot(ok("sys1"), ok("sys0"), d.story_id.values)
print(f"  system gain {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]")
