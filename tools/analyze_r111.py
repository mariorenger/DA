"""Round 111 on the registered thresholds. Usage: python3 tools/analyze_r111.py DIR_NEW DIR_OLD (each holds localtrace_* folders)"""
import sys, glob, collections
sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from hgcd.localtrace import big_pairs
from hgcd.pairs import get_e4a
from r110_read import kind
N, O = sys.argv[1:3]; rng = np.random.default_rng(111)
F = {"local new": f"{N}/localtrace_lt_q3_local_h", "line new": f"{N}/localtrace_lt_q3_line_h", "local r110": f"{O}/localtrace_lt_q3_local_r110", "line r110": f"{O}/localtrace_lt_q3_line_r110"}
def ci(v, cl):
    v = np.asarray(v, float); _, c = np.unique(cl, return_inverse=True); s = np.bincount(c, v); m = np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); r = s[i].sum(1) / m[i].sum(1)
    return f"{100*v.mean():.1f} [{100*np.quantile(r,.025):.1f}, {100*np.quantile(r,.975):.1f}]"
B = big_pairs(150, 9102); pr = {}
for s, P in (("big", B), ("gold", B[:75]), ("e4a", get_e4a()[:150])):
    q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]; cl = np.array([p["story_id"] for p in P]); n = len(P); print(f"== {s}, {n} pairs")
    for k, d in F.items():
        if not glob.glob(f"{d}/items_{s}.csv.gz"): continue
        x = pd.read_csv(f"{d}/items_{s}.csv.gz"); assert list(x.key[:n]) == [p["id"] + "a" for p in P]; ok = x.ok.to_numpy(bool); pr[s, k] = ok[:n] & ok[n:]
        K = pd.DataFrame([kind(r, p, k.split()[0]) for r, p in zip(x.raw.astype(str), q)], columns=["lost", "edges", "follow"]); fo = K[K.follow.notna()]
        print(f"  {k:10s} pair {ci(pr[s,k], cl)} | edge set right {100*(K.edges=='right').mean():.1f} | name left out {100*K.lost.mean():.1f} | after the header right {100*fo.follow.astype(float).mean():.1f} (n={len(fo)}) | no answer {100*x.pred.isna().mean():.1f} | first wrong {dict(collections.Counter(x.error))}")
    for a, b in (("local new", "local r110"), ("line new", "line r110"), ("local new", "line new")):
        if (s, a) in pr and (s, b) in pr: print(f"    {a} minus {b}: {ci(pr[s,a].astype(float)-pr[s,b], cl)}")
for k, d in F.items():
    for f in glob.glob(f"{d}/items_cladder.csv.gz"): x = pd.read_csv(f); print("== CLADDER", k, round(100 * x.ok.mean(), 1), len(x), dict(collections.Counter(x.error)))
