"""Gate 3b (REVIEW.md): twin pairs inside published causal networks, development families only. Usage: python3 tools/gate_idq/gate3b.py"""
import collections, json, pickle, sys; sys.path[:0] = [".", "tools/gate_idq"]
import networkx as nx, numpy as np
from hgcd.alltrace import clear
from ve import BN
C = pickle.load(open("/tmp/claude-0/s/820112132341/scratchpad/k1/cpds_all.pkl", "rb")); sp = json.load(open("tools/gate_idq/split.json")); R = []; stat = collections.Counter()
def relabel(g, x, y): return nx.relabel_nodes(g, {x: "X", y: "Y"})      # `clear` is label free; kept for clarity of the call
for fam in sp["dev_families"]:
    for n in sp["members"][fam]:
        if n not in C: stat["network without tables"] += 1; continue
        d = C[n]; g0 = nx.DiGraph(); g0.add_nodes_from(d["nodes"]); g0.add_edges_from(d["edges"]); bn = None; stat["networks"] += 1; two = [v for v in g0 if d["card"][v] == 2]; stat["networks with 3 or more binary variables"] += len(two) >= 3
        for a, b in g0.edges:
            if set(g0.predecessors(b)) != set(g0.predecessors(a)) | {a}: continue
            t = g0.copy(); t.remove_edge(a, b); t.add_edge(b, a)
            for z, x, g, h in ((a, b, g0, t), (b, a, t, g0)):          # g has z -> x, h has x -> z
                if d["card"][x] != 2: continue
                for y in (nx.descendants(g, x) & nx.descendants(h, x)):
                    if d["card"][y] != 2 or clear(g, x, y) or not clear(h, x, y): continue
                    dx = nx.descendants(g, x)
                    for w in two:
                        if w in (x, y) or w in dx or not clear(g, x, y, {w}): continue
                        keep = {x, y, z, w} | set().union(*(nx.ancestors(k, v) for k in (g, h) for v in (x, y, z, w)))
                        if not 4 <= len(keep) <= 9: stat["valid w, size outside 4 to 9"] += 1; continue
                        bn = bn or BN(d); r = bn.joint([x, y, w])
                        if r is None: stat["too large"] += 1; continue
                        vs, J = r; J = np.transpose(np.asarray(J), [list(vs).index(v) for v in (x, y, w)]); m = J.sum(1)
                        if (m <= 1e-12).any(): stat["zero cell"] += 1; continue
                        p = J[:, 0] / m; adj = float((J.sum((0, 1)) * (p[0] - p[1])).sum()); q = J.sum(2); raw = float(q[0, 0] / q[0].sum() - q[1, 0] / q[1].sum())
                        R.append(dict(fam=fam, net=n, x=x, y=y, z=z, w=w, deep=w != z, adj=adj, raw=raw, size=len(keep)))
print(dict(stat)); f = lambda S: (len({r["fam"] for r in S}), len({r["net"] for r in S}), len(S)); big = [r for r in R if min(abs(r["adj"]), abs(r["raw"])) >= .035]; opp = [r for r in big if r["adj"] * r["raw"] < 0]
print("(families, networks, pairs)"); [print(f"  {k}: {f(S)}, with w different from z {f([r for r in S if r['deep']])}") for k, S in (("graph condition and size", R), ("both effects at least 0.035", big), ("opposite signs", opp))]
print("Gate 3b met:", f(opp)[0] >= 15); [print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}) for r in opp[:12]]
