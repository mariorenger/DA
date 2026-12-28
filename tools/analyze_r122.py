"""Round 122 on the registered measures, written before any output was seen. Usage: python3 tools/analyze_r122.py results/r122/<local run> results/r122/<direct run> [pairs.jsonl.gz]"""
import gzip, json, sys; sys.path[:0] = ["."]
import re
import numpy as np, pandas as pd
from hgcd.twopair import say
rng = np.random.default_rng(122); f = sys.argv[3] if len(sys.argv) > 3 else "results/synth/r122_pilot.jsonl.gz"; R = [json.loads(l) for l in gzip.open(f, "rt")]
def boot(v): v = np.asarray(v, float); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return f"{100 * v.mean():.1f} [{100 * np.quantile(b, .025):.1f}, {100 * np.quantile(b, .975):.1f}]"
def used(t):                     # the set of the last formula line, by the model's own numbering
    m = re.findall(r"^Use (.*)$", t, re.M)
    if not m: return None
    w = re.match(r"the sum over (V\d+)(?: and (V\d+))? of", m[-1]); return tuple(sorted(x for x in w.groups() if x)) if w else () if m[-1].startswith("P(Y | X=1) - P(Y | X=0)") else None
top = lambda t: t.split("Asked:")[0].strip()
P = {}
for name, d in zip(("local", "direct"), sys.argv[1:3]):
    x = pd.read_csv(f"{d}/items_two.csv.gz").set_index("key"); r = []
    for p in R:
        for k in "ab":
            t = str(x.loc[p["id"] + k, "raw"]); q = p[k]; r.append(dict(id=p["id"], ok=x.loc[p["id"] + k, "pred"] == q["label"], read=top(t) == top(q["direct"]), choose=used(t) == tuple(sorted(q["used"])), answered=isinstance(x.loc[p["id"] + k, "pred"], str), size=len(q["used"]), qtype=q["qtype"]))
    d = pd.DataFrame(r); pair = d.groupby("id", sort=False).ok.all(); P[name] = pair.to_numpy(); z = d[d.read]
    print(f"{name:7s} pairs right {boot(pair)} | questions {100 * d.ok.mean():.1f}, answered {100 * d.answered.mean():.1f}, copied graph and numbers exactly {100 * d.read.mean():.1f}, right set given that {100 * z.choose.mean():.1f} (n {len(z)})")
    print("        by size of the valid set:", {int(s): f"ok {100 * g.ok.mean():.0f}, right set {100 * g.choose.mean():.0f} (n {len(g)})" for s, g in d.groupby("size")}, "| by type:", {s: f"{100 * g.ok.mean():.0f}" for s, g in d.groupby("qtype")})
if len(P) == 2: print("local - direct, pairs:", boot(P["local"].astype(float) - P["direct"]))
