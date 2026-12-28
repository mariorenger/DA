"""Can number-identical twins need a valid set that does not contain every direct cause of X? (CPU, one minute). Twins with ONE reversed arrow at X cannot (tools/twin_parents.py). Here the second graph is reached by a walk of covered reversals,
so both graphs are Markov equivalent and every stated number is the same. Usage: python3 tools/twin_walk.py [seed] [seconds]"""
import collections, itertools, random, sys, time; sys.path[:0] = ["."]
import networkx as nx
from hgcd.alltrace import random_dag
from hgcd.twopair import valid
rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 1); end = time.time() + (float(sys.argv[2]) if len(sys.argv) > 2 else 45); c = collections.Counter(); rev = collections.Counter()
ok = lambda g: "Y" not in g.predecessors("X") and not nx.has_path(g, "Y", "X")
while time.time() < end:
    g = random_dag(rng, rng.choice((6, 7, 8)))
    if g is None or not ok(g): continue
    h = g.copy()
    for _ in range(25):
        E = [(u, v) for u, v in h.edges if set(h.predecessors(u)) == set(h.predecessors(v)) - {u}]
        if not E: break
        u, v = rng.choice(E); h.remove_edge(u, v); h.add_edge(v, u)
    c["pairs"] += 1
    if not ok(h) or set(g.predecessors("X")) == set(h.predecessors("X")): continue
    V = [v for v in g if v not in "XY"]; S = [s for k in range(4) for s in itertools.combinations(V, k)]; A = [s for s in S if valid(g, s)]; B = [s for s in S if valid(h, s)]
    if not A or not B or set(A) & set(B): continue
    c["different effect, both answerable"] += 1; full = lambda x, s: set(x.predecessors("X")) <= set(s); a, b = [s for s in A if not full(g, s)], [s for s in B if not full(h, s)]
    c["a set without all direct causes in the first"] += bool(a); c["in the second"] += bool(b); c["in both"] += bool(a and b); c["in both, two variables or more"] += bool([s for s in a if len(s) > 1] and [s for s in b if len(s) > 1])
    rev[len(set(g.edges) - set(h.edges))] += 1
print(dict(c)); print("arrows reversed", dict(sorted(rev.items())))
