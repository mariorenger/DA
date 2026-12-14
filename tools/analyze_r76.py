"""Round 76 analysis (registered in REVIEW.md): the language model writes the final answer from the engine report.
usage: python3 tools/analyze_r76.py <tag> <reader items.csv> <saved confirm items.csv>   (tag: q3-8b, llama, granite, nemo)"""
import re, sys
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd.cladder import load
rng = np.random.default_rng(0)
tag, rp, sp = sys.argv[1:4]
r = pd.read_csv(rp); r["id"] = r["id"].astype(str)
s = pd.read_csv(sp).drop_duplicates("id"); s["id"] = s["id"].astype(str)
d = r.merge(s[["id", "story_id", "query_type", "plain_nothink", "demo_text"]].rename(columns={"plain_nothink": "b1", "demo_text": "b4"}), on="id")
full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str); q = full.set_index("id").prompt.to_dict()
eng = d.evidence.notna()
ok = lambda col: (d[col] == d.label).astype(float)
d["engine5"] = np.where(eng, d.verdict, d.plain_nothink)
sysacc = {"b1": ok("b1"), "b4": ok("b4"), "engine5": (d.engine5 == d.label).astype(float)}
ARMS = [a for a in ("read_full", "read_value", "read_check", "read_v2") if a in d]
for arm in ARMS:
    if arm in d:
        sysacc[arm] = (pd.Series(np.where(eng, d[arm], d.plain_nothink), index=d.index) == d.label).astype(float)
def boot(x, y, cl, B=3000):
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}; df = (x - y).values
    v = [df[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return df.mean() * 100, np.percentile(v, 2.5) * 100, np.percentile(v, 97.5) * 100
print(f"== {tag}: n={len(d)}, stories={d.story_id.nunique()}, engine answers {eng.sum()} ({eng.mean()*100:.1f}%)")
for k, v in sysacc.items():
    print(f"  system accuracy {k:11s}: {v.mean()*100:.2f}")
best = "b1" if sysacc["b1"].mean() >= sysacc["b4"].mean() else "b4"
for arm in ARMS:
    m, lo, hi = boot(sysacc[arm], sysacc[best], d.story_id.values)
    m2, lo2, hi2 = boot(sysacc[arm], sysacc["engine5"], d.story_id.values)
    e = d[eng]
    keep = (e[arm] == e.verdict).mean() * 100
    ov = e[e[arm] != e.verdict]
    fixed = ((ov[arm] == ov.label) & (ov.verdict != ov.label)).sum(); broke = ((ov[arm] != ov.label) & (ov.verdict == ov.label)).sum()
    parsed = e[arm].notna().mean() * 100
    def nums(t):
        out = set()
        for x in re.findall(r"\d+\.\d+|\d+", t):
            v = float(x)
            if v == int(v) and v <= 3: continue                       # enumerations and 0, 1: not counted
            out.add(round(v, 2)); out.add(round(v / 100, 2))
        return out
    def faith(row):
        return nums(str(row[arm + "_text"])) <= (nums(q[row.id]) | nums(row.evidence) | {round(abs(float(x)), 2) for x in re.findall(r"[+-]?\d+\.\d+", row.evidence)})
    f = e.apply(faith, axis=1).mean() * 100
    print(f"\n-- {arm}: minus better baseline ({best}) {m:+.2f} story-cluster [{lo:+.2f}, {hi:+.2f}]; minus engine5 {m2:+.2f} [{lo2:+.2f}, {hi2:+.2f}]")
    print(f"   keeps engine verdict {keep:.1f}% of engine items; parsed {parsed:.1f}%; overrides {len(ov)} (fixed a wrong verdict {fixed}, broke a right one {broke}); numbers faithful (rounded to 2 decimals, integers up to 3 ignored) {f:.1f}%")
    print(f"   tokens per item written: {d['tok_' + arm][eng].mean():.0f}")
print("\nby query type (system accuracy):")
print(pd.DataFrame({k: v.groupby(d.query_type).mean().round(3) for k, v in sysacc.items()}).to_string())
