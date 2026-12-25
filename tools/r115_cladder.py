"""Round 115, descriptive: paired differences on the 440 CLADDER questions, story clusters. Usage: python3 tools/r115_cladder.py [q3 or llama] [ROOT]"""
import numpy as np, pandas as pd
import sys; M = sys.argv[1] if len(sys.argv) > 1 else "q3"; ROOT = sys.argv[2] if len(sys.argv) > 2 else "results/alltrace_r115"; R = f"{ROOT}/alltrace_at_{M}_"; rng = np.random.default_rng(3)
def ci(v, c):
    v = np.asarray(v, float); _, c = np.unique(c, return_inverse=True); s, m = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); b = s[i].sum(1) / m[i].sum(1); return f"{100*v.mean():+.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
d = pd.read_csv(f"results/cladder4/confirm_{'llama' if M == 'llama' else 'q3-8b'}/items.csv").drop_duplicates("id"); d["id"] = d["id"].astype(str)
for k in ("local", "direct", "ans"):
    x = pd.read_csv(f"{R}{k}/items_cladder.csv.gz"); d = d.merge(x.assign(id=x.key.astype(str))[["id", "ok"]].rename(columns={"ok": k}), on="id", how="inner")
x = pd.read_csv(f"{R}local/items_cladder.csv.gz"); d["qtype"] = d.id.map(dict(zip(x.key.astype(str), x.qtype))); print(len(d), "questions,", d.story_id.nunique(), "stories")
for a, b in (("local", "direct"), ("local", "ans"), ("local", "ret1_ok"), ("local", "plain_nothink_ok"), ("local", "demo_text_ok")):
    print(a, "minus", b, ci(d[a].astype(float) - d[b].astype(float), d.story_id), "| without backadj", ci((d[a].astype(float) - d[b].astype(float))[d.qtype != "backadj"], d.story_id[d.qtype != "backadj"]))
print([c for c in d.columns if c.endswith("_ok")])
think = [c for c in d.columns if "think" in c and c.endswith("_ok") and "nothink" not in c]
for c in think: print(c, 100 * d[c].mean(), ci(d["local"].astype(float) - d[c].astype(float), d.story_id))
