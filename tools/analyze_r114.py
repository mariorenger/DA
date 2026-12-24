"""Round 114 on the registered thresholds. Usage: python3 tools/analyze_r114.py"""
import sys, glob; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hgcd.localtrace import big_pairs
from hgcd.pairs import get_e4a
rng = np.random.default_rng(114)
def ci(v, cl):
    v = np.asarray(v, float); _, c = np.unique(cl, return_inverse=True); s = np.bincount(c, v); m = np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); r = s[i].sum(1) / m[i].sum(1)
    return f"{100*v.mean():.1f} [{100*np.quantile(r,.025):.1f}, {100*np.quantile(r,.975):.1f}]"
R = {"read0": "r112/localtrace_lt_q3_read", "read1": "r112/localtrace_lt_q3_read_s1", "llama": "r112/localtrace_lt_llama_read", "ans8_0": "r114/localtrace_lt_q3_ans8_s0", "ans8_1": "r114/localtrace_lt_q3_ans8_s1", "ans8_llama": "r114/localtrace_lt_llama_ans8_s0"}
pr, B = {}, big_pairs(150, 9103)
for s, P in (("big", B), ("e4a", get_e4a()[:150])):
    cl = np.array([p["story_id"] for p in P]); n = len(P)
    for k, f in R.items():
        x = pd.read_csv(f"results/localtrace_{f}/items_{s}.csv.gz"); assert list(x.key) == [p["id"] + a for a in "ab" for p in P]
        ok = x.ok.to_numpy(bool); pr[s, k] = (ok[:n] & ok[n:]).astype(float); print(s, k, "pair", ci(pr[s, k], cl), "question", round(100 * ok.mean(), 1), "yes share", round((x.pred == "yes").mean(), 2))
    for a, b in (("read0", "ans8_0"), ("read0", "ans8_1"), ("read1", "ans8_0"), ("read1", "ans8_1"), ("llama", "ans8_llama")): print("  ", s, a, "minus", b, ci(pr[s, a] - pr[s, b], cl))
for k, f in R.items(): x = pd.read_csv(f"results/localtrace_{f}/items_cladder.csv.gz"); print("CLADDER", k, round(100 * x.ok.mean(), 1), len(x))
t = pd.read_csv("results/localtrace_r114/pcot_th_q3_big/items_big.csv.gz"); assert list(t.id) == [p["id"] for p in B[:50]]; cl = np.array([p["story_id"] for p in B[:50]]); th = t.pair_ok.astype(float).to_numpy(); m = (pr["big", "read0"][:50] + pr["big", "read1"][:50]) / 2
print("thinking pair", ci(th, cl), "read mean on the same 50", ci(m, cl), "difference", ci(m - th, cl)); fin = t.raw_a.str.contains("</think>") & t.raw_b.str.contains("</think>"); print("both answers finished", int(fin.sum()), "pair on those", round(100 * th[fin.to_numpy()].mean(), 1))
gold = [p["label_a"] for p in B[:50]] + [p["label_b"] for p in B[:50]]; print("thinking questions right", round(100 * np.r_[t.ok_a, t.ok_b].mean(), 1), "gold yes a/b", gold[:50].count("yes"), gold[50:].count("yes"))
g = np.array([p["graph_id"] for p in B])
for z in sorted(set(g)): print(z, (g == z).sum(), {k: round(100 * pr["big", k][g == z].mean(), 1) for k in R})
