"""CPU gate for questions whose valid set needs two variables: pair accuracy of rules that look at the graph without the search. Usage: python3 tools/r122_gate.py [n]"""
import re, sys; sys.path[:0] = ["."]
import networkx as nx, numpy as np
from hgcd.twopair import twins2, valid
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 150
def graph(t):
    g = nx.DiGraph()
    for l in t.split("States:")[0].split("\n")[1:]:
        if " -> " in l: a, b = l.split(" -> ", 1); u = a.split()[-1]; g.add_node(u); g.add_edges_from((u, c.split()[-1]) for c in b.rstrip(".").split(", "))
    return g
def table(t): return {(e, frozenset((c or "").split(", ")) - {""}): float(p) for e, c, p in re.findall(r"^P\((\w+)(?: \| ([^)]*))?\) = ([\d.]+)$", t.split("Asked:")[0], re.M)}
def value(q, S, T):
    import itertools
    c0 = ["X=1"] if q == "ett" else []; s = 0
    for b in itertools.product((0, 1), repeat=len(S)):
        w = 1
        for i, v in enumerate(S): p = T[v, frozenset(c0 + [f"{a}={k}" for a, k in zip(S[:i], b)])]; w *= p if b[i] else 1 - p
        z = [f"{a}={k}" for a, k in zip(S, b)]; s += w * (T["Y", frozenset(["X=1"] + z)] - T["Y", frozenset(["X=0"] + z)])
    return s
D = lambda g: nx.descendants(g, "X"); A = lambda g, v: nx.ancestors(g, v)
nd = lambda g, L: [S for S in L if not set(S) & D(g)]
def pick(c, L): return c[0] if c else L[0]
RULES = {
 "nothing, always": lambda g, L: L[0],
 "largest set without a descendant of X": lambda g, L: max(nd(g, L), key=len),
 "smallest set without a descendant of X": lambda g, L: min(nd(g, L), key=len),
 "nothing if X has no cause, else largest set without a descendant": lambda g, L: max(nd(g, L), key=len) if g.in_degree("X") else (),
 "first set of causes of Y, no descendant of X": lambda g, L: pick([S for S in nd(g, L) if S and set(S) <= A(g, "Y")], L),
 "largest set of causes of Y, no descendant of X": lambda g, L: pick(sorted([S for S in nd(g, L) if set(S) <= A(g, "Y")], key=lambda S: -len(S)), L),
 "set with a direct cause of X": lambda g, L: pick([S for S in nd(g, L) if set(S) & set(g.predecessors("X"))], L),
 "last stated set": lambda g, L: L[-1],
 "the search": lambda g, L: pick([S for S in L if valid(g, S)], L)}
if __name__ == "__main__":
    P = twins2(N, 122001, (7, 8, 9)); r = {k: [] for k in RULES}; use = []; bad = 0
    for p in P:
        for k in "ab":
            q = p[k]; g = graph(q["open"] if "Let X" in q["open"] else q["direct"]); T = table(q["direct"]); up = "above 0" in q["direct"].split("Asked:")[1].split("\n")[0]; use.append((len(q["used"]), len(q["sets"])))
            for n, f in RULES.items(): r[n].append(("yes" if (value(q["qtype"], f(g, q["sets"]), T) > 0) == up else "no") == q["label"])
    print(f"{N} pairs; sizes of the valid set used (first, second question of a pair): {({s: sum(u[0] == s for u in use) for s in (0, 1, 2)})}")
    for n, v in r.items(): v = np.array(v).reshape(-1, 2); print(f"{n:68s} pair {100 * v.all(1).mean():5.1f}   question {100 * v.mean():5.1f}")
    for f in ("local", "direct"): L = [len(p[k][f]) for p in P for k in "ab"]; print(f, "characters, median and largest", int(np.median(L)), max(L))
