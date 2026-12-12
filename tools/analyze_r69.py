"""Round 69 analysis (registered in REVIEW.md): confirmation on never-evaluated CLadder items of half A.
Engine4 and engine5 are both run on the SAME saved first translation (CPU). usage: python3 tools/analyze_r69.py <items.csv>"""
import sys, json
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.engine5 import answer5
from hgcd.cladder4 import run_engine
rng = np.random.default_rng(0)
d = pd.read_csv(sys.argv[1]).drop_duplicates("id").reset_index(drop=True)
old, new, mode = [], [], []
for r in d.itertuples():
    try:
        j = json.loads(json.loads(r.ret1_info)["j0"]) if isinstance(r.ret1_info, str) and json.loads(r.ret1_info).get("j0") else None
    except Exception:
        j = None
    a4 = run_engine(j); a5, m = answer5(j)
    old.append(a4 if a4 is not None else r.plain_nothink); new.append(a5 if a5 is not None else r.plain_nothink); mode.append(m or "fallback")
d["m1_e4_ok"] = (pd.Series(old) == d.label).astype(float).values; d["m1_e5_ok"] = (pd.Series(new) == d.label).astype(float).values; d["mode"] = mode
d["b1_ok"] = (d.plain_nothink == d.label).astype(float); d["b4_ok"] = (d.demo_text == d.label).astype(float)
print("n", len(d), "stories", d.story_id.nunique(), d.question_property.value_counts().to_dict())
def boot(x, y, cl):
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}; df = x - y
    v = [df[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(3000)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
for name, sub in [("all", d), ("easy+hard+commonsense", d[d.question_property != "nonsense"]), ("nonsense", d[d.question_property == "nonsense"])]:
    print(f"\n== {name} (n={len(sub)}, stories={sub.story_id.nunique()})")
    for a in ("b1", "b4", "m1_e4", "m1_e5"):
        print(f"  {a}: {sub[a+'_ok'].mean()*100:.2f}")
    for x, y, lab in [("m1_e5", "m1_e4", "H-E5 engine5 - engine4"), ("m1_e4", "b4", "H-E4 M1(engine4) - demo_text"), ("m1_e4", "b1", "M1(engine4) - B1")]:
        m, lo, hi = boot(sub[x + "_ok"].values, sub[y + "_ok"].values, sub.story_id.values)
        print(f"  {lab}: {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]")
    print("  modes:", sub["mode"].value_counts(normalize=True).round(3).to_dict(), " convention acc", round(sub[sub["mode"] == "convention"].m1_e5_ok.mean() * 100, 1))
a = d[d.question_property == "nonsense"].m1_e4_ok.mean() * 100; b = d[d.question_property != "nonsense"].m1_e4_ok.mean() * 100
print(f"\nH-E6 template dependence: nonsense {a:.2f} vs others {b:.2f}, gap {b-a:+.2f} (needs gap <= 5.0)")
print(d.groupby("query_type")[["b1_ok", "b4_ok", "m1_e4_ok", "m1_e5_ok"]].mean().round(3).to_string())
