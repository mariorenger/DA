"""Round 112 on the registered thresholds, written before the results. Usage: python3 tools/analyze_r112.py DIR (holds localtrace_lt_q3_read, _ans, _local_r111)"""
import sys, glob, collections; sys.path.insert(0, ".")
import networkx as nx, numpy as np, pandas as pd
from hgcd.localtrace import big_pairs, spec_of, read_graph, _local, verdicts_of
from hgcd.pairs import get_e4a
D = sys.argv[1]; rng = np.random.default_rng(112); F = {"read": ("lt_q3_read", "read"), "ans": ("lt_q3_ans", "ans"), "local": ("lt_q3_local_r111", "local"),
     "read_s1": ("lt_q3_read_s1", "read"), "llama": ("lt_llama_read", "read"), "ans_s0": ("lt_q3_ans_s0", "ans"), "ans_s1": ("lt_q3_ans_s1", "ans")}     # second line: Rounds 112b and 113
def ci(v, cl):
    v = np.asarray(v, float); _, c = np.unique(cl, return_inverse=True); s = np.bincount(c, v); m = np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); r = s[i].sum(1) / m[i].sum(1)
    return f"{100*v.mean():.1f} [{100*np.quantile(r,.025):.1f}, {100*np.quantile(r,.975):.1f}]"
def truth(sp):
    g = nx.DiGraph(); g.add_nodes_from(k for k, _ in sp["names"]); g.add_edges_from(sp["edges"]); return {str(i + 1): v for i, v in enumerate(_local(sp, g)[1])}
def graph_right(raw, sp, fmt):
    _, nm, W, _, _ = read_graph(raw, fmt); d = dict(sp["names"]); return {(nm.get(a), nm.get(b)) for a, b in W} == {(d[a], d[b]) for a, b in sp["edges"]}
B = big_pairs(150, 9103); pr = {}; gr = {}
for s, P in (("big", B), ("gold", B[:75]), ("e4a", get_e4a()[:150])):
    sp = [spec_of(p["prompt_" + k]) for k in "ab" for p in P]; cl = np.array([p["story_id"] for p in P]); n = len(P); print(f"== {s}, {n} pairs")
    for k, (f, fmt) in F.items():
        g = glob.glob(f"{D}/localtrace_{f}/items_{s}.csv.gz")
        if not g: continue
        x = pd.read_csv(g[0]); assert list(x.key) == [p["id"] + a for a in "ab" for p in P]; ok = x.ok.to_numpy(bool); pr[s, k] = ok[:n] & ok[n:]; t = f"  {k:7s} pair {ci(pr[s, k], cl)} | question {100*ok.mean():.1f} | no answer {100*x.pred.isna().mean():.1f}"
        if fmt != "ans":
            gr[s, k] = np.array([graph_right(str(r), q, fmt) for r, q in zip(x.raw, sp)]); v = np.mean([verdicts_of(str(r)) == truth(q) for r, q in zip(x.raw, sp)])
            t += f" | graph right {ci(gr[s, k], np.r_[cl, cl])} | no wrong line {100*(x.error=='none').mean():.1f} | both verdicts right {100*v:.1f} | first wrong {dict(collections.Counter(x.error))}"
        print(t)
    for b in ("ans", "local", "ans_s0", "ans_s1"):
        if (s, b) in pr and (s, "read") in pr: print(f"    read minus {b}, pairs: {ci(pr[s,'read'].astype(float) - pr[s,b], cl)}")
    if (s, "local") in gr: print(f"    read minus local, graph right: {ci(gr[s,'read'].astype(float) - gr[s,'local'], np.r_[cl, cl])}")
for k in ("read", "local", "read_s1", "llama"):
    if ("gold", k) in pr: print(f"  {k}: graph given minus own graph, first 75 pairs: {ci(pr['gold', k].astype(float) - pr['big', k][:75], np.arange(75))}")
for k, (f, _) in F.items():
    for g in glob.glob(f"{D}/localtrace_{f}/items_cladder.csv.gz"): x = pd.read_csv(g); print("== CLADDER", k, round(100 * x.ok.mean(), 1), len(x), dict(collections.Counter(x.error.fillna(""))))
