"""Round 122, structure-only gate on twins reached by several covered reversals (CPU). A chooser learned from counts on the graph, no search, picks one of six listed sets; it is fitted on all twins of the generator and tested on twins in which,
in both graphs, no listed set holds every direct cause of X. Gate: at most 60% of those pairs with a valid set in both questions. Usage: python3 tools/r122_walk_gate.py make seed seconds out.pkl | python3 tools/r122_walk_gate.py fit a.pkl b.pkl ... [direct]"""
import collections, itertools, pickle, random, sys, time; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np
from hgcd.alltrace import random_dag
from hgcd.twopair import valid
from r122_learned import feats
ok = lambda g: "Y" not in g.predecessors("X") and "X" in nx.ancestors(g, "Y")


def make(rng):
    g = random_dag(rng, rng.choice((6, 7, 8)))
    if g is None or not ok(g): return None
    h = g.copy()
    for _ in range(25):
        E = [(u, v) for u, v in h.edges if set(h.predecessors(u)) == set(h.predecessors(v)) - {u}]
        if not E: break
        u, v = rng.choice(E); h.remove_edge(u, v); h.add_edge(v, u)
    if not ok(h) or set(g.predecessors("X")) == set(h.predecessors("X")): return None
    V = [v for v in g if v not in "XY"]; S = [s for k in range(3) for s in itertools.combinations(V, k)]; A = [s for s in S if valid(g, s)]; B = [s for s in S if valid(h, s)]
    if not A or not B or set(A) & set(B): return None
    full = lambda x, s: set(x.predecessors("X")) <= set(s); a, b = [s for s in A if not full(g, s)], [s for s in B if not full(h, s)]; hard = bool(a and b)
    if hard: A, B = a, b
    w, e = rng.choice(A), rng.choice(B); D = [s for s in S if s not in A + B and not valid(g, s) and not valid(h, s)]
    if hard: D = [s for s in D if not full(g, s) and not full(h, s)]
    dg, dh = nx.descendants(g, "X"), nx.descendants(h, "X"); clean = [s for s in D if s and not set(s) & (dg | dh)]; rng.shuffle(clean); rng.shuffle(D)
    L = list(dict.fromkeys([w, e, *clean[:2], *D]))[:6]
    if len(L) < 6: return None
    rng.shuffle(L); val = collections.defaultdict(float)
    return dict(hard=hard, two=len(w) == 2 and len(e) == 2, q=[(np.array([feats(x, s, L, val) for s in L], float), np.array([valid(x, s) for s in L])) for x in (g, h)], g=list(g.edges), h=list(h.edges), L=L)


if sys.argv[1] == "make":
    rng = random.Random(int(sys.argv[2])); end = time.time() + float(sys.argv[3]); out = []; n = collections.Counter()
    while time.time() < end:
        p = make(rng)
        if p and (p["hard"] or n["easy"] < 1200): out.append(p); n["hard" if p["hard"] else "easy"] += 1
    pickle.dump(out, open(sys.argv[4], "wb")); print(dict(n))
else:
    from sklearn.ensemble import GradientBoostingClassifier
    P = [p for f in sys.argv[2:] if f != "direct" for p in pickle.load(open(f, "rb"))]; DIRECT = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 20, 23, 24]      # counts read from single arrows; the others (ancestors, descendants, distance) are results of a search
    if "direct" in sys.argv: P = [dict(p, q=[(f[:, DIRECT], v) for f, v in p["q"]]) for p in P]
    E = [p for p in P if not p["hard"]]; H = [p for p in P if p["hard"]]; two = [p for p in H if p["two"]]; print(len(E), "ordinary pairs,", len(H), "hard pairs,", len(two), "of them with two variables in both; valid sets per hard question", np.mean([v.sum() for p in H for _, v in p["q"]]).round(2))
    fit = lambda Q: GradientBoostingClassifier(random_state=0).fit(np.vstack([f for p in Q for f, _ in p["q"]]), np.concatenate([v for p in Q for _, v in p["q"]]))
    acc = lambda m, Q: "%.1f" % (100 * np.mean([all(v[int(np.argmax(m.predict_proba(f)[:, 1]))] for f, v in p["q"]) for p in Q])) if Q else "-"
    print("random listed set, both questions valid: %.1f" % (100 * np.mean([np.prod([v.mean() for _, v in p["q"]]) for p in H])))
    k = len(E) * 4 // 5; m = fit(E[:k]); print("fitted on ordinary pairs: ordinary held out", acc(m, E[k:]), "| hard", acc(m, H), "| hard, two variables", acc(m, two))
    k = len(H) // 2; print("fitted on hard pairs only, two halves: hard", acc(fit(H[:k]), H[k:]), acc(fit(H[k:]), H[:k]))
