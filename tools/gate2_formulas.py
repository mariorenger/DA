"""Gate 2, CPU: can the estimand of every CLADDER question type be chosen from the graph and the stated numbers alone?
The formula is picked here by graph rules (back-door, instrument, front-door, mediator), never read from CLADDER's own solution; only the number table and the final sign are taken from it.
Usage: python3 tools/gate2_formulas.py"""
import collections, itertools, re, sys; sys.path.insert(0, ".")
import networkx as nx
from hgcd.cladder import load
from hgcd.synth import backdoor_paths

def valid(g, S, x="X", y="Y"):
    h = nx.relabel_nodes(g, {x: "X", y: "Y"}) if (x, y) != ("X", "Y") else g
    return not (S & nx.descendants(h, "X")) and all(b for _, b in backdoor_paths(h, S))

def instrument(g, z):
    """z causes X and, once the edges out of X are removed, is separated from Y."""
    h = g.copy(); h.remove_edges_from(list(g.out_edges("X"))); return g.has_edge(z, "X") and nx.is_d_separator(h, {z}, {"Y"}, set())

def table(r):
    T = {}
    for ev, gv, p in re.findall(r"^P\((\w+)=1(?: \| ([^)]*))?\) = ([\d.]+)$", r, re.M):
        T[ev, frozenset((a, int(b)) for a, b in re.findall(r"(\w+)=(\d)", gv))] = float(p)
    return T

def estimate(q, g, T):
    """(name of the rule, value) from the first rule that the graph allows and the numbers support."""
    P = lambda v, **c: T[v, frozenset(c.items())]; V = [v for v in g if v not in ("X", "Y")]; has = lambda v, *c: (v, frozenset(c)) in T
    w = lambda p, b: p if b else 1 - p
    if q == "marginal": return "total probability", P("X") * P("Y", X=1) + (1 - P("X")) * P("Y", X=0) - 0.5
    if q == "exp_away":
        z = V[0]; a, b, x = P("Y", X=1, **{z: 1}), P("Y", X=0, **{z: 1}), P("X"); return "condition on collider", a - (x * a + (1 - x) * b)
    if q in ("ate", "ett", "nie") and has("Y", ("X", 0)) and has("Y", ("X", 1)) and valid(g, set()):
        if q != "nie" or not g.has_edge("X", "Y"): return "no adjustment", P("Y", X=1) - P("Y", X=0)
    M = [v for v in V if g.has_edge("X", v) and v in nx.ancestors(g, "Y")]
    if q in ("ate", "ett", "nie"):
        for z in V:                                                   # one adjusted variable
            if q != "nie" and valid(g, {z}) and has("Y", ("X", 0), (z, 0)):
                if q == "ate" and has(z): return "back-door", sum(w(P(z), b) * (P("Y", X=1, **{z: b}) - P("Y", X=0, **{z: b})) for b in (0, 1))
                if q == "ett" and has(z, ("X", 1)): return "back-door, treated", sum(w(P(z, X=1), b) * (P("Y", X=1, **{z: b}) - P("Y", X=0, **{z: b})) for b in (0, 1))
        for z in V:                                                   # instrument
            if q == "ate" and instrument(g, z):
                if has("Y", (z, 0)) and has("X", (z, 0)): return "instrument", (P("Y", **{z: 1}) - P("Y", **{z: 0})) / (P("X", **{z: 1}) - P("X", **{z: 0}))
        for m in M:                                                   # front-door
            if not g.has_edge("X", "Y") and has(m, ("X", 0)) and has("Y", ("X", 0), (m, 0)):
                d = P(m, X=1) - P(m, X=0)
                if q == "ett": return "front-door, treated", d * (P("Y", X=1, **{m: 1}) - P("Y", X=1, **{m: 0}))
                if has("X"): return "front-door", d * sum(w(P("X"), h) * (P("Y", X=h, **{m: 1}) - P("Y", X=h, **{m: 0})) for h in (0, 1))
    if q in ("nde", "nie"):
        for m in M:
            if has(m, ("X", 0)) and has("Y", ("X", 0), (m, 0)):
                if q == "nie": return "mediator, indirect", sum(P("Y", X=0, **{m: b}) * (w(P(m, X=1), b) - w(P(m, X=0), b)) for b in (0, 1))
                return "mediator, direct", sum(w(P(m, X=0), b) * (P("Y", X=1, **{m: b}) - P("Y", X=0, **{m: b})) for b in (0, 1))
            for c in V:
                if c != m and has(c) and has(m, ("X", 0), (c, 0)) and has("Y", ("X", 0), (m, 0)):
                    D = lambda x, b: sum(w(P(c), k) * w(P(m, X=x, **{c: k}), b) for k in (0, 1))
                    if q == "nie": return "mediator with covariate, indirect", sum(P("Y", X=0, **{m: b}) * (D(1, b) - D(0, b)) for b in (0, 1))
                    return "mediator with covariate, direct", sum(D(0, b) * (P("Y", X=1, **{m: b}) - P("Y", X=0, **{m: b})) for b in (0, 1))
    return "none", None

if __name__ == "__main__":
    f = load("full_v1.5_default.csv"); C = collections.defaultdict(collections.Counter); ex = {}
    for q, gid, r in zip(f.query_type, f.graph_id, f.reasoning.fillna("").astype(str)):
        if q in ("backadj", "collider_bias", "det-counterfactual", "correlation"): continue
        L = [x for x in r.split("\n") if x.strip()]; g = nx.DiGraph(re.findall(r"(\w+)->(\w+)", L[1])); last = re.search(r"(-?[\d.]+) (<|>|=) (0(?:\.5)?)\s*$", L[-1])
        try: name, v = estimate(q, g, table(r))
        except (KeyError, ZeroDivisionError) as e: name, v = f"missing {e}", None
        s = "unsolved" if v is None else "no sign in source" if not last else "near zero" if abs(v) < 0.005 or last[2] == "=" else "same sign" if (v > 0) == (last[2] == ">") else "other sign"
        C[q, gid, name][s] += 1; ex.setdefault((q, gid, name, s), r)
    for k in sorted(C): print(*k, dict(C[k]))
    t = sum((c for c in C.values()), collections.Counter()); print("total", dict(t))
    for k, r in ex.items():
        if k[3] in ("unsolved", "other sign"): print("\n##", k, "\n", r)
