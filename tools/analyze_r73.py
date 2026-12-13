"""Round 73 analysis (registered in REVIEW.md): the engine against plain CoT and text demonstrations on the cross-fit dev set for a model family.
usage: python3 tools/analyze_r73.py <name> <dir with items*.csv shards>   (items.csv of hgcd.cladder4 with columns *_ok, ret1_raw, ret1_info, tok_*)"""
import sys, glob, json
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
name, d_ = sys.argv[1], sys.argv[2]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d_}/items*.csv"))], ignore_index=True).drop_duplicates("id")
n = len(d); print(f"{name}: n={n}, stories={d.story_id.nunique()}")
for a, lab in (("plain_nothink", "Suy luận ngắn"), ("demo_text", "Lời giải mẫu văn bản"), ("ret1", "Engine")):
    print(f"  {lab}: {d[a+'_ok'].mean()*100:.2f}%  tokens {d['tok_'+a].mean():.0f}")
ans = d.ret1_raw.notna()
q0 = d.ret1_info.map(lambda s: json.loads(s).get("q0")); nj = d.ret1_info.map(lambda s: json.loads(s).get("n_json", 0) > 0)
print(f"  engine answered {ans.mean()*100:.1f}%, JSON valid {nj.mean()*100:.1f}%, query type read {(q0 == d.query_type).mean()*100:.1f}%, accuracy when answered {(d.ret1_raw[ans] == d.label[ans]).mean()*100:.1f}%")
st = d.story_id.values; u = np.unique(st); idx = {c: np.where(st == c)[0] for c in u}
def cl(x, B=5000):
    s = [x[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return x.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
ok = lambda a: d[a + "_ok"].values.astype(float)
best = "plain_nothink" if ok("plain_nothink").mean() >= ok("demo_text").mean() else "demo_text"
for b in ("plain_nothink", "demo_text"):
    m, lo, hi = cl(ok("ret1") - ok(b)); print(f"  Engine - {b}: {m:+.2f} cluster [{lo:+.2f}, {hi:+.2f}]")
m, lo, hi = cl(ok("ret1") - ok(best))
print(f"H-M1 {name}: Engine - best baseline ({best}) = {m:+.2f} cluster [{lo:+.2f}, {hi:+.2f}]  (needs >= +5.0 and lower bound > 0): {'MET' if m >= 5 and lo > 0 else 'NOT MET'}")
print("by type, engine / best baseline:", {t: (round(g.ret1_ok.mean(), 3), round(g[best + '_ok'].mean(), 3)) for t, g in d.groupby("query_type")})
