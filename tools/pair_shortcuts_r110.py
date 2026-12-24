"""Simple graph rules on the back-door choice pairs of Rounds 110 to 114 (CPU): how far does a solver get without following paths. Usage: python3 tools/pair_shortcuts_r110.py"""
import sys; sys.path.insert(0, ".")
import collections
import networkx as nx, numpy as np
from hgcd.localtrace import big_pairs, derive, spec_of, verdicts_of
from hgcd.pairs import get_e4a
def graph(p): s = spec_of(p); g = nx.DiGraph(); g.add_nodes_from(k for k, _ in s["names"]); g.add_edges_from(s["edges"]); return g, s, verdicts_of(derive(s, "local")[0])
common = lambda g: {v for v in g if v not in "XY" and g.has_edge(v, "X") and nx.has_path(g, v, "Y")}
near = lambda g, v: nx.has_path(g, v, "Y") and nx.has_path(g, v, "X")
# each rule: is adjusting for z needed (True) or should nothing be adjusted (False)
RULES = {"X has a parent": lambda g, z: g.in_degree("X") > 0, "z is a parent of X": lambda g, z: g.has_edge(z, "X"), "z is not a descendant of X": lambda g, z: z not in nx.descendants(g, "X"),
         "z causes X and Y": near, "z has an arrow to X and to Y": lambda g, z: g.has_edge(z, "X") and g.has_edge(z, "Y"),
         "X has a parent and z is not a descendant of X": lambda g, z: g.in_degree("X") > 0 and z not in nx.descendants(g, "X"),
         "some parent of X causes Y without X": lambda g, z: any(nx.has_path(g.subgraph(set(g) - {"X"}), u, "Y") for u in g.predecessors("X")),
         "the same, and z is not a descendant of X": lambda g, z: z not in nx.descendants(g, "X") and any(nx.has_path(g.subgraph(set(g) - {"X"}), u, "Y") for u in g.predecessors("X"))}
def run(name, P):
    R = {k: [] for k in RULES}; V = collections.Counter()
    for p in P:
        ok = {k: [] for k in RULES}
        for c in "ab":
            g, s, v = graph(p["prompt_" + c]); e = "1" if s["z"][0] is None else "2"; o = "2" if e == "1" else "1"; z = s["z"][int(o) - 1]; V["z " + ("valid" if v[o] else "not valid") + ", nothing " + ("valid" if v[e] else "not valid")] += 1
            q = p["prompt_" + c].split("more correct")[-1]; first = "1" if q.find("Method 1") < q.find("Method 2") else "2"; adjust = (first == o) == (p["label_" + c] == "yes")      # what the label says, also when neither method is valid
            for k, f in RULES.items(): ok[k].append(bool(f(g, z)) == adjust)
        for k in RULES: R[k].append(ok[k])
    print(f"\n{name}: {len(P)} pairs", dict(V)); [print(f"  pair {100 * np.mean([all(a) for a in R[k]]):5.1f}  question {100 * np.mean(R[k]):5.1f}  {k}") for k in RULES]
if __name__ == "__main__": run("larger pairs (Rounds 112 to 114)", big_pairs(150, 9103)); run("E4a, first 150", get_e4a()[:150])
