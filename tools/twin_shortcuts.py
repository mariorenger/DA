"""How far rules that skip the search get on the twin pairs of Round 115 (CPU). Every rule sees the true graph and the stated numbers.
Usage: python3 tools/twin_shortcuts.py"""
import re, sys; sys.path.insert(0, ".")
import networkx as nx, numpy as np
from hgcd.alltrace import EVAL, allowed, compute, twins
rng = np.random.default_rng(0)

def read(it):
    L = it["local"].split("\n"); pa = dict(re.findall(r"(\w+): ([\w,]+)", next(l for l in L if l.startswith("Parents: "))[9:])); g = nx.DiGraph(); g.add_nodes_from(pa); g.add_edges_from((u, v) for v, p in pa.items() if p != "none" for u in p.split(","))
    T = {}
    for e, c, p in re.findall(r"^P\((\w+)(?: \| ([^)]*))?\) = ([\d.]+)$", it["local"], re.M): T[e, frozenset((a, int(b)) for a, b in re.findall(r"(\w+)=(\d)", c))] = float(p)
    up = "above 0." in next(l for l in L if l.startswith("Asked:")); q = it["qtype"]; val = {z: compute(q, r, z, T, []) for r, z in allowed(q, list(pa), T)}
    return g, val, up

def answers(it):
    g, val, up = read(it); say = lambda v: "yes" if (v > 0) == up else "no"; root = not list(g.predecessors("X")); Z = [z for z in val if z]; ug = g.to_undirected(); dx, ay, ax = nx.descendants(g, "X"), nx.ancestors(g, "Y"), nx.ancestors(g, "X")
    pick = lambda C: say(val[C[0]]) if len(C) == 1 else None if not C else say(val[C[rng.integers(len(C))]]); orig = lambda C: pick(C or Z)
    r = {"raw difference always": say(val[None]), "random variable always": pick(Z)}
    A = {"flip the raw sign": say(-val[None]), "random variable": pick(Z), "variable nearest to X": pick([min(Z, key=lambda z: nx.shortest_path_length(ug, z, "X"))]), "variable nearest to Y": pick([min(Z, key=lambda z: nx.shortest_path_length(ug, z, "Y"))]),
         "first variable in the text": pick(Z[:1]), "a non-descendant of X": orig([z for z in Z if z not in dx]), "a non-descendant of X that causes Y": orig([z for z in Z if z not in dx and z in ay]), "a common cause of X and Y": orig([z for z in Z if z in ax and z in ay]), "a parent of Y, not a descendant of X": orig([z for z in Z if z not in dx and g.has_edge(z, "Y")]), "majority sign of all formulas": say(np.sign([val[z] for z in val]).sum())}
    r.update({f"X without parents: raw; else {k}": say(val[None]) if root else a for k, a in A.items()}); return r

if __name__ == "__main__":
    for s, v in EVAL.items():
        P = twins(*v); R = {}
        for _ in range(20):
            for p in P:
                a = [(p[k], answers(p[k])) for k in "ab" if s != "agree" or p[k]["rule"] == "back-door"]
                for k in a[0][1]: R.setdefault(k, []).append(all(x[k] == it["label"] for it, x in a))
        print(f"\n{s}: {len(P)} {'questions' if s == 'agree' else 'pairs'}")
        for k, x in R.items(): print(f"  {100 * np.mean(x):5.1f}  {k}")
