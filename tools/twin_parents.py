"""Check of a structural fact on number-identical twins (CPU). g has z -> X, h is g with this covered edge reversed. Claim: if the effect of X on Y differs, z reaches Y by a directed path in h, and then every valid adjustment set of h
contains every direct cause of X in h, because X <- p -> z -> ... -> Y is open unless p itself is adjusted (everything after z is a descendant of X)."""
import itertools, random, sys; sys.path[:0] = ["."]
import networkx as nx
from hgcd.alltrace import random_dag
from hgcd.twopair import valid
rng = random.Random(5); n = sets = bad = reach = differ = 0
while n < 1500:
    g = random_dag(rng, rng.choice((5, 6, 7)))
    if g is None: continue
    C = [z for z in g if z not in "XY" and not nx.has_path(g, "X", z)]
    if not C: continue
    z = rng.choice(C); g.remove_edges_from([(u, "X") for u in list(g.predecessors("X"))]); g.add_edges_from([(u, "X") for u in list(g.predecessors(z)) + [z]])
    if "Y" in g.predecessors("X") or nx.has_path(g, "Y", "X"): continue
    h = g.copy(); h.remove_edge(z, "X"); h.add_edge("X", z); V = [v for v in g if v not in "XY"]; S = [s for k in range(len(V) + 1) for s in itertools.combinations(V, k)]
    n += 1; same = any(valid(g, s) and valid(h, s) for s in S); differ += not same; r = nx.has_path(h, z, "Y"); reach += r
    if not same: assert r, "effects may differ but z does not reach Y"
    if r:
        P = set(h.predecessors("X"))
        for s in S:
            if valid(h, s): sets += 1; bad += not P <= set(s)
print(f"{n} twins, z reaches Y in {reach}, no set valid in both graphs in {differ}; valid sets of the second graph {sets}, without a direct cause of X {bad}")
