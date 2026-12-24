"""Gate 2: derivations in the local format for eight question types, on random graphs whose numbers come from a real binary causal model.
Every identification step is a search over the written tables; the estimand is never named before the search that licenses it.
The value of each formula is checked against the effect computed by intervening in the model (selftest). Usage: python3 -m hgcd.alltrace --selftest [--n N]"""
from __future__ import annotations

import argparse, collections, itertools, random
from typing import Dict, List, Optional

import networkx as nx

from .localtrace import _reading, _spread, cladder_graph  # noqa: F401
from .synth import is_cladder_like, names

TYPES = ("ate", "ett", "nde", "nie", "marginal", "correlation", "exp_away", "collider_bias")
f2 = lambda x: f"{x:.2f}"
f4 = lambda x: f"{x:.4f}".rstrip("0").rstrip(".") if abs(x) >= 5e-5 else "0"


class Model:
    """Binary Bayesian network with exact probabilities by enumeration."""
    def __init__(s, g, rng):
        s.g, s.o = g, list(nx.topological_sort(g)); s.pa = {v: list(g.predecessors(v)) for v in s.o}
        s.t = {v: {c: rng.uniform(.03, .97) for c in itertools.product((0, 1), repeat=len(s.pa[v]))} for v in s.o}
        s.w = [(dict(zip(s.o, a)), s._w(dict(zip(s.o, a)), {})) for a in itertools.product((0, 1), repeat=len(s.o))]

    def _w(s, a, do):
        p = 1.0
        for v in s.o:
            if v in do:
                if a[v] != do[v]: return 0.0
                continue
            q = s.t[v][tuple(a[u] for u in s.pa[v])]; p *= q if a[v] else 1 - q
        return p

    def p(s, ev: Dict[str, int], gv: Dict[str, int] = {}, do: Optional[Dict[str, int]] = None):
        W = s.w if not do else [(a, s._w(a, do)) for a, _ in s.w]
        n = d = 0.0
        for a, w in W:
            if all(a[k] == v for k, v in gv.items()):
                d += w; n += w if all(a[k] == v for k, v in ev.items()) else 0
        return n / d if d > 1e-9 else float("nan")

    def ett(s):
        """E[Y(1) - Y(0) | X=1]: the variables X does not cause keep their distribution given X=1, the others follow from their own mechanisms."""
        de = nx.descendants(s.g, "X"); r = [0.0, 0.0]; d = 0.0
        for a in ({**dict(zip(s.o, t))} for t in itertools.product((0, 1), repeat=len(s.o))):
            w = 1.0
            for v in s.o:
                c = {**a, "X": 1} if v not in de else a; q = s.t[v][tuple(c[u] for u in s.pa[v])]
                w *= (q if v == "X" else q if a[v] else 1 - q)
            r[a["X"]] += w * a["Y"]
            if a["X"]: d += w
        return (r[1] - r[0]) / d


def random_dag(rng, n) -> Optional[nx.DiGraph]:
    o = [f"N{i}" for i in range(n)]; rng.shuffle(o); p = rng.choice([.35, .45, .55]); g = nx.DiGraph(); g.add_nodes_from(o)
    g.add_edges_from((a, b) for i, a in enumerate(o) for b in o[i + 1:] if rng.random() < p)
    if g.number_of_edges() < n - 1 or not nx.is_weakly_connected(g): return None
    i, j = sorted(rng.sample(range(n), 2)); rest = [v for v in o if v not in (o[i], o[j])]; rng.shuffle(rest)
    return nx.relabel_nodes(g, {o[i]: "X", o[j]: "Y", **{v: f"V{k + 1}" for k, v in enumerate(rest)}})


def search(pa, ch, start, src, target, z, out: List[str], title: str) -> bool:
    """Queue search used by every separation check: same wording as hgcd.localtrace._local, any source and target. True when the target is reached."""
    anc = set()
    if z: _, anc = _spread(None, z, pa, "<-"); anc = anc | {z}
    w = lambda Q: ", ".join(f"{a} {b}" for a, b in Q) or "empty"; q = list(start); seen = set(q); out.append(f"{title} Queue: {w(q)}")
    while q:
        v, d = q.pop(0)
        if v == target: out.append(f"{v} {d}: {v} is reached."); return True
        up, down = [], []
        if d == "up":
            why = "adjusted, stop" if v == z else "free"
            if v != z: up, down = pa[v], ch[v]
        else:
            if v != z: down = ch[v]
            if v in anc: up = pa[v]
            why = ("collider open" if v in anc else "collider closed") + (", adjusted" if v == z else ", chain free")
        new = [(u, "up") for u in up if u != src] + [(u, "down") for u in down if u != src]
        for x in new:
            if x not in seen: seen.add(x); q.append(x)
        out.append(f"{v} {d}: {why}." + ("" if v == z and d == "up" else f" Next {w(new)}.") + f" Queue: {w(q)}")
    return False


def tables(g, order):
    k = {v: i for i, v in enumerate(order)}
    return {v: sorted(g.predecessors(v), key=k.get) for v in order}, {v: sorted(g.successors(v), key=k.get) for v in order}


def backdoor(pa, ch, desc, z, out, x="X", y="Y", note="") -> bool:
    j = lambda L: ",".join(L) or "none"
    if z and z in desc: out.append(f"Adjust for {z}: {z} is a descendant of {x}, not allowed."); return False
    if z:
        t, anc = _spread(None, z, pa, "<-"); out.append(f"Adjust for {z}: not a descendant of {x}. Ancestors of {z}: {t}. Opened as colliders: {j(sorted(anc | {z}))}.")
    else: out.append(f"Adjust for nothing{note}. Opened as colliders: none.")
    r = search(pa, ch, [(p, "up") for p in pa[x]], x, y, z, out, f"Go up from {x}.")
    out.append(f"{y} is reached, so adjusting for {z or 'nothing'} is not valid." if r else f"{y} is not reached, so adjusting for {z or 'nothing'} is valid."); return not r


def identify(q, g, order, T, hidden=()):
    """(lines, formula name, variable) for ate, ett, nde, nie, using only the variables the numbers T mention."""
    pa, ch = tables(g, order); j = lambda L: ",".join(L) or "none"; has = lambda v, *c: (v, frozenset(c)) in T
    txt, desc = _spread(g, "X", ch, "->")
    out = ["Parents: " + "; ".join(f"{v}: {j(pa[v])}" for v in order), "Children: " + "; ".join(f"{v}: {j(ch[v])}" for v in order), f"Descendants of X: {txt}. So {j(sorted(desc, key=order.index))}."]
    obs = [v for v in order if v not in ("X", "Y") and v not in hidden]
    if q == "nie" and "Y" not in ch["X"]:
        out.append("X has no arrow to Y, so the indirect effect is the whole effect."); q = "ate"
    if q in ("nde", "nie"):
        for m in obs:
            if m in ch["X"] and has(m, ("X", 0)) and has("Y", ("X", 0), (m, 0)):
                out.append(f"{m} is a child of X with P({m} | X) and P(Y | X, {m}) given, so {m} is the mediator."); return out, "mediator", m
            for c in obs:
                if m in ch["X"] and c != m and has(c) and has(m, ("X", 0), (c, 0)):
                    out.append(f"{m} is a child of X with P({m} | X, {c}), P({c}) and P(Y | X, {m}) given, so {m} is the mediator, averaged over {c}."); return out, "mediator+", (m, c)
        return out, None, None
    ok0 = backdoor(pa, ch, desc, None, out)
    if ok0 and has("Y", ("X", 0)): return out, "none", None
    for z in obs:
        if has("Y", ("X", 0), (z, 0)) and (has(z) if q == "ate" else has(z, ("X", 1))):
            if backdoor(pa, ch, desc, z, out): return out, "back-door", z
    if q == "ate":
        for z in obs:
            if has("Y", (z, 0)) and has("X", (z, 0)):
                if z not in pa["X"]: out.append(f"{z} is not a parent of X."); continue
                h = {v: ([] if v == "X" else ch[v]) for v in order}; hp = {v: [u for u in pa[v] if u != "X"] for v in order}
                out.append(f"Instrument {z}: parent of X. Cut the arrows out of X.")
                if not search(hp, h, [(p, "up") for p in hp[z]] + [(c, "down") for c in h[z]], z, "Y", None, out, f"Go from {z}."):
                    out.append(f"Y is not reached, so {z} is an instrument."); return out, "instrument", z
                out.append(f"Y is reached, so {z} is not an instrument.")
    for m in obs:
        if has(m, ("X", 0)) and has("Y", ("X", 0), (m, 0)) and (has("X") or q == "ett"):
            t, d = _spread(g, "X", {v: [u for u in ch[v] if u != m] for v in order}, "->"); out.append(f"Front-door {m}. Descendants of X without {m}: {t}.")
            if "Y" in d: out.append(f"Y is reached without {m}, so {m} is not a front-door variable."); continue
            if search(pa, ch, [(p, "up") for p in pa["X"]], "X", m, None, out, "Go up from X."): out.append(f"So the effect of X on {m} is not direct to read."); continue
            out.append(f"{m} is not reached, so X on {m} needs no adjustment.")
            if search(pa, ch, [(p, "up") for p in pa[m]], m, "Y", "X", out, f"Go up from {m}, adjusting for X."): out.append(f"So X does not block {m} and Y."); continue
            out.append(f"Y is not reached, so {m} is a front-door variable."); return out, "front-door", m
    return out, None, None


def compute(q, rule, z, T, out) -> float:
    if q == "nie" and not rule.startswith("mediator"): q = "ate"
    """Arithmetic on the rounded numbers, one operation per clause; returns the value."""
    P = lambda v, **c: T[v, frozenset(c.items())]; W = lambda p: (round(1 - p, 2), p)
    def total(parts):
        s = 0.0; txt = []
        for w, a, b in parts: d = round(a - b, 2); t = round(w * d, 4); s += t; txt.append(f"{f2(w)}*({f2(a)} - {f2(b)}) = {f2(w)}*{f2(d)} = {f4(t)}")
        out.append("; ".join(txt) + f"; sum {f4(s)}"); return s
    if rule == "none": out.append("Use P(Y | X=1) - P(Y | X=0)."); v = round(P("Y", X=1) - P("Y", X=0), 2); out.append(f"{f2(P('Y', X=1))} - {f2(P('Y', X=0))} = {f2(v)}"); return v
    if rule == "back-door":
        w = W(P(z) if q == "ate" else P(z, X=1)); out.append(f"Use the sum over {z} of P({z}{'' if q == 'ate' else ' | X=1'}) * (P(Y | X=1, {z}) - P(Y | X=0, {z})).")
        return total([(w[b], P("Y", X=1, **{z: b}), P("Y", X=0, **{z: b})) for b in (0, 1)])
    if rule == "instrument":
        out.append(f"Use (P(Y | {z}=1) - P(Y | {z}=0)) / (P(X | {z}=1) - P(X | {z}=0))."); a, b = round(P("Y", **{z: 1}) - P("Y", **{z: 0}), 2), round(P("X", **{z: 1}) - P("X", **{z: 0}), 2)
        if b == 0: return float("nan")
        out.append(f"{f2(P('Y', **{z: 1}))} - {f2(P('Y', **{z: 0}))} = {f2(a)}; {f2(P('X', **{z: 1}))} - {f2(P('X', **{z: 0}))} = {f2(b)}; {f2(a)} / {f2(b)} = {f2(a / b)}"); return a / b
    if rule == "front-door":
        d = round(P(z, X=1) - P(z, X=0), 2); w = W(P("X")) if q == "ate" else (0, 1)
        out.append(f"Use (P({z} | X=1) - P({z} | X=0)) * " + ("the sum over x of P(X=x) * (P(Y | X=x, %s=1) - P(Y | X=x, %s=0))." % (z, z) if q == "ate" else f"(P(Y | X=1, {z}=1) - P(Y | X=1, {z}=0)).")); out.append(f"{f2(P(z, X=1))} - {f2(P(z, X=0))} = {f2(d)}")
        if q == "ett": e = round(P("Y", X=1, **{z: 1}) - P("Y", X=1, **{z: 0}), 2); out.append(f"{f2(P('Y', X=1, **{z: 1}))} - {f2(P('Y', X=1, **{z: 0}))} = {f2(e)}")
        else: e = total([(w[x], P("Y", X=x, **{z: 1}), P("Y", X=x, **{z: 0})) for x in (0, 1)])
        out.append(f"{f2(d)}*{f4(e)} = {f4(d * e)}"); return d * e
    m, c = z if rule == "mediator+" else (z, None)
    if c:
        w = W(P(c)); M = []
        for x in (0, 1):
            t = [round(w[k] * P(m, **{"X": x, c: k}), 4) for k in (0, 1)]; M.append(round(sum(t), 2))
            out.append(f"P({m} | X={x}) = {f2(w[0])}*{f2(P(m, **{'X': x, c: 0}))} + {f2(w[1])}*{f2(P(m, **{'X': x, c: 1}))} = {f4(t[0])} + {f4(t[1])} = {f2(M[x])}")
    else: M = [P(m, X=0), P(m, X=1)]
    if q == "nde":
        out.append(f"Use the sum over {m} of P({m} | X=0) * (P(Y | X=1, {m}) - P(Y | X=0, {m}))."); w = W(M[0])
        return total([(w[b], P("Y", X=1, **{m: b}), P("Y", X=0, **{m: b})) for b in (0, 1)])
    out.append(f"Use (P({m} | X=1) - P({m} | X=0)) * (P(Y | X=0, {m}=1) - P(Y | X=0, {m}=0))."); d, e = round(M[1] - M[0], 2), round(P("Y", X=0, **{m: 1}) - P("Y", X=0, **{m: 0}), 2)
    out.append(f"{f2(M[1])} - {f2(M[0])} = {f2(d)}; {f2(P('Y', X=0, **{m: 1}))} - {f2(P('Y', X=0, **{m: 0}))} = {f2(e)}; {f2(d)}*{f2(e)} = {f4(d * e)}"); return d * e


def nested(M: Model, m, kind) -> float:
    """Natural direct or indirect effect when no variable confounds m and Y (checked by the caller)."""
    r = 0.0
    for b in (0, 1):
        pm = lambda x: M.p({m: b}, do={"X": x}); y = lambda x: M.p({"Y": 1}, do={"X": x, m: b})
        r += pm(0) * (y(1) - y(0)) if kind == "nde" else (pm(1) - pm(0)) * y(0)
    return r


# ---- questions

def blocks(q, rule, z) -> List[tuple]:
    """The numbers a formula needs, as (event variable, given)."""
    yx = [("Y", dict(X=x)) for x in (0, 1)]; yxz = lambda v: [("Y", {"X": x, v: b}) for b in (0, 1) for x in (0, 1)]
    if rule == "none": return yx
    if rule == "back-door": return ([(z, {})] if q != "ett" else [(z, dict(X=x)) for x in (0, 1)]) + yxz(z)
    if rule == "instrument": return [("Y", {z: b}) for b in (0, 1)] + [("X", {z: b}) for b in (0, 1)]
    if rule == "front-door": return [(z, dict(X=x)) for x in (0, 1)] + yxz(z) + ([("X", {})] if q != "ett" else [])
    if rule == "mediator": return yxz(z) + [(z, dict(X=x)) for x in (0, 1)]
    m, c = z; return yxz(m) + [(m, {"X": x, c: k}) for x in (0, 1) for k in (0, 1)] + [(c, {})]


RULES = dict(ate=("none", "back-door", "instrument", "front-door"), ett=("none", "back-door", "front-door"), nde=("mediator", "mediator+"), nie=("mediator", "mediator+", "none", "front-door"))


def make(rng: random.Random, q: str, rule: Optional[str] = None) -> Optional[dict]:
    g = random_dag(rng, rng.choice([3, 4, 4, 5, 5, 6]))
    if g is None or is_cladder_like(g): return None
    V = [v for v in g if v not in ("X", "Y")]; rule = rule or (rng.choice(RULES[q]) if q in RULES else None); nx_anc = nx.ancestors(g, "Y")
    nm = dict(zip(["X", "Y"] + sorted(V), names(rng, len(g), rng.random() < .4))); r2 = lambda ev, gv: round(M.p({ev: 1}, gv), 2)
    hidden = (); want = []; z = None
    if q in RULES:
        if not (q == "nie" and rule in ("none", "front-door") and g.has_edge("X", "Y")) and V: z = {"none": None, "mediator+": tuple(rng.sample(V, 2)) if len(V) > 1 else None}.get(rule, rng.choice(V)) if rule != "none" else None
        else: return None
        if rule == "mediator+" and (z is None or not g.has_edge(z[1], z[0]) or not g.has_edge("X", z[0]) or g.has_edge("X", z[1])): return None
        if "X" not in nx_anc and rng.random() < .8: return None
        if rule in ("instrument", "front-door"):
            C = [v for v in V if v != z and g.has_edge(v, "X") and g.has_edge(v, "Y")]
            if not C: return None
            hidden = (rng.choice(C),)
        B = [blocks(q, rule, z)]
        if rng.random() < .5:                                    # a second block of numbers that a wrong reading of the graph would use
            alt = [("none", None)] + [("back-door", v) for v in V if v not in hidden]; a = rng.choice(alt)
            if a != (rule, z) and q in ("ate", "ett"): B.append(blocks(q, *a))
        rng.shuffle(B); want = list(dict.fromkeys((e, frozenset(c.items())) for b in B for e, c in b))
    elif q == "marginal": want = [("X", frozenset())] + [("Y", frozenset({("X", x)})) for x in (0, 1)]
    elif q == "exp_away" or q == "collider_bias":
        C = [v for v in V if v in g["X"] and v in g["Y"]]
        if not C: return None
        z = rng.choice(C)
        if q == "exp_away": want = [("X", frozenset())] + [("Y", frozenset({("X", x), (z, b)})) for x in (0, 1) for b in (0, 1)]
    if q in ("ate", "ett") or (q == "nie" and not rule.startswith("mediator")):      # graph checks first, the numbers of the model are expensive
        if identify(q, g, ["X"] + sorted(V) + ["Y"], {k: .5 for k in want}, hidden)[1] is None: return None
    M = Model(g, rng); T = {k: r2(k[0], dict(k[1])) for k in want}
    if any(t != t or t in (0.0, 1.0) for t in T.values()): return None
    # text, in CLADDER's order: edges by cause, numbers, question
    by = collections.OrderedDict(); E = list(g.edges); rng.shuffle(E)
    for a, b in E: by.setdefault(a, []).append(b)
    ls = lambda L: L[0] if len(L) == 1 else ", ".join(L[:-1]) + " and " + L[-1]; cap = lambda t: t[0].upper() + t[1:]
    S = [f"{cap(nm[a])} has a direct effect on {ls([nm[b] for b in B_])}." for a, B_ in by.items()] + [f"{cap(nm[h])} is unobserved." for h in hidden]
    lit = lambda v, b: ("" if b else "not ") + nm[v]
    for e, c in want:
        c = sorted(c, key=lambda t: (t[0] != "X", t[0])); p = f"{round(100 * T[e, frozenset(c)])}%"
        S.append(f"For those who are {' and '.join(lit(v, b) for v, b in c)}, the probability of {nm[e]} is {p}." if c else f"The overall probability of {nm[e]} is {p}.")
    order = ["X"] + [v for v in dict.fromkeys(x for a, b in ((a, b) for a in by for b in by[a]) for x in (a, b)) if v not in ("X", "Y")] + ["Y"]
    ren = {v: v if v in ("X", "Y") else f"V{i}" for i, v in enumerate(order)}; h = nx.relabel_nodes(g, ren); order = [ren[v] for v in order]
    T = {(ren[e], frozenset((ren[a], b) for a, b in c)): p for (e, c), p in T.items()}; name = {ren[v]: n for v, n in nm.items()}; seq = [(ren[a], ren[b]) for a in by for b in by[a]]
    rz = tuple(ren[v] for v in z) if isinstance(z, tuple) else ren.get(z); X, Y = nm["X"], nm["Y"]; up = rng.random() < .5; hid = tuple(ren[v] for v in hidden)
    out = []; truth = None
    head = ["Let " + "; ".join(f"{v} = {name[v]}" for v in order) + "."] + _reading(dict(names=list(name.items()), seq=seq, edges=seq, z=[]))[:-1] + ([f"Unobserved: {','.join(hid)}."] if hid else [])
    num = [f"P({e}{' | ' + ', '.join(f'{a}={b}' for a, b in sorted(c, key=lambda t: (t[0] != 'X', t[0]))) if c else ''}) = {f2(p)}" for (e, c), p in T.items()]
    if q in RULES:
        ask = {"ate": f"Will {X} {'increase' if up else 'decrease'} the chance of {Y}?", "ett": f"For those who are {X}, would it be {'less' if up else 'more'} likely to see {Y} if they had been not {X}?",
               "nde": f"If we disregard the mediation effect through {nm.get(z if not isinstance(z, tuple) else z[0], '')}, would {X} {'positively' if up else 'negatively'} affect {Y}?",
               "nie": f"Does {X} {'positively' if up else 'negatively'} affect {Y} through {ls([nm[v] for v in V if v in nx.descendants(g, 'X') and v in nx_anc] or ['other variables']) if not isinstance(z, tuple) and rule != 'mediator' else nm[z[0] if isinstance(z, tuple) else z]}?"}[q]
        out.append("Asked: " + {"ate": "effect of X on Y", "ett": "effect of X on Y for those with X=1", "nde": "direct effect of X on Y", "nie": "effect of X on Y through the mediator"}[q] + f", is it {'above' if up else 'below'} 0.")
        L, rl, rz2 = identify(q, h, order, T, hid); out += L
        if rl is None: return None
        v = compute(q, rl, rz2, T, out)
        if v != v or abs(v) < .03: return None
        if q == "ate" or (q == "nie" and not rl.startswith("mediator")): truth = M.p({"Y": 1}, do={"X": 1}) - M.p({"Y": 1}, do={"X": 0})
        elif q == "ett": truth = M.ett()
        else:
            m = z[0] if isinstance(z, tuple) else z; k = nx.relabel_nodes(g, {"X": "A", m: "X"}); from .synth import backdoor_paths
            if not all(b for _, b in backdoor_paths(k, {"A"})) or not all(b for _, b in backdoor_paths(g, set())): return None      # m and Y, X and Y must be unconfounded
            k = nx.relabel_nodes(g, {"Y": "B", m: "Y"})
            if not all(b for _, b in backdoor_paths(k, set())): return None
            truth = nested(M, m, q)
        if rl == "instrument" and (v > 0) != (truth > 0): return None        # the Wald ratio is the average effect only when effects are homogeneous
        lab = (v > 0) == up; out.append(f"{f4(v) if rl != 'none' else f2(v)} is {'above' if v > 0 else 'below'} 0.")
    elif q == "marginal":
        a, b, c = T["X", frozenset()], T["Y", frozenset({("X", 1)})], T["Y", frozenset({("X", 0)})]; t = round(a * b, 4), round((1 - a) * c, 4); v = sum(t); truth = M.p({"Y": 1}) - .5; ask = f"Is {Y} {'more' if up else 'less'} likely than not {Y} overall?"
        out += [f"Asked: P(Y), is it {'above' if up else 'below'} 0.5.", "Use P(X)*P(Y | X=1) + (1 - P(X))*P(Y | X=0).", f"{f2(a)}*{f2(b)} + {f2(1 - a)}*{f2(c)} = {f4(t[0])} + {f4(t[1])} = {f4(v)}", f"{f4(v)} is {'above' if v > .5 else 'below'} 0.5."]; rl = "total"; lab = (v > .5) == up; v -= .5
        if abs(v) < .01: return None
    elif q == "correlation":
        px, b, a = r2("X", {}), round(M.p({"X": 1, "Y": 1}), 2), round(M.p({"X": 0, "Y": 1}), 2)
        if min(px, 1 - px, a, b) < .02: return None
        u, w = round(b / px, 2), round(a / (1 - px), 2); v = u - w; truth = M.p({"Y": 1}, {"X": 1}) - M.p({"Y": 1}, {"X": 0}); ask = f"Is the chance of {Y} {'larger' if up else 'smaller'} when observing {X}?"
        S += [f"The overall probability of {X} is {round(100 * px)}%.", f"The probability of not {X} and {Y} is {round(100 * a)}%.", f"The probability of {X} and {Y} is {round(100 * b)}%."]; num = [f"P(X) = {f2(px)}", f"P(X=0, Y) = {f2(a)}", f"P(X=1, Y) = {f2(b)}"]
        out += [f"Asked: P(Y | X=1) - P(Y | X=0), is it {'above' if up else 'below'} 0. Observing, so no graph check.", "Use P(X=1, Y)/P(X) - P(X=0, Y)/(1 - P(X)).", f"{f2(b)}/{f2(px)} - {f2(a)}/{f2(1 - px)} = {f2(u)} - {f2(w)} = {f2(v)}", f"{f2(v)} is {'above' if v > 0 else 'below'} 0."]; rl = "observe"; lab = (v > 0) == up
        if abs(v) < .03: return None
    elif q == "exp_away":
        a, b = T["Y", frozenset({("X", 1), (rz, 1)})], T["Y", frozenset({("X", 0), (rz, 1)})]; v = a - b; truth = M.p({"Y": 1}, {"X": 1, z: 1}) - M.p({"Y": 1}, {z: 1}); ask = f"If we look at those who are {nm[z]}, does the chance of {Y} {'increase' if up else 'decrease'} when {X}?"
        out += [f"Asked: among {rz}=1, does X=1 {'raise' if up else 'lower'} P(Y). Observing, so no graph check.", f"Compare P(Y | X=1, {rz}=1) with P(Y | X=0, {rz}=1).", f"{f2(a)} - {f2(b)} = {f2(v)}", f"{f2(v)} is {'above' if v > 0 else 'below'} 0."]; rl = "condition"; lab = (v > 0) == up
        if abs(v) < .02: return None
    else:
        c = M.p({"X": 1, "Y": 1}, {z: 1}) - M.p({"X": 1}, {z: 1}) * M.p({"Y": 1}, {z: 1}); c /= (M.p({"X": 1}, {z: 1}) * M.p({"X": 0}, {z: 1}) * M.p({"Y": 1}, {z: 1}) * M.p({"Y": 0}, {z: 1})) ** .5
        S.append(f"For those who are {nm[z]}, the correlation between {X} and {Y} is {c:.2f}."); num = [f"Correlation of X and Y given {rz}=1: {c:.2f}"]; ask = f"If we look at those who are {nm[z]}, does it mean that {X} {'does not affect' if up else 'affects'} {Y}?"
        txt, d = _spread(h, "X", tables(h, order)[1], "->"); aff = "Y" in d; v = truth = 1.0 if aff else -1.0
        out += [f"Asked: does X {'not ' if up else ''}cause Y. The correlation is within {rz}=1, a common effect, so the graph decides.", f"Descendants of X: {txt}.", f"Y is {'' if aff else 'not '}a descendant of X, so X {'affects' if aff else 'does not affect'} Y."]; rl = "collider"; lab = aff != up
    prompt = "Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships: " + " ".join(S) + " " + ask
    return dict(prompt=prompt, target="\n".join(head + num + out) + f"\nAnswer: {'yes' if lab else 'no'}", label="yes" if lab else "no", qtype=q, rule=rl, value=v, truth=truth, n=len(g))


def generate(n, seed, types=TYPES, seen=None) -> List[dict]:
    rng = random.Random(seed); out = []; seen = seen if seen is not None else set(); c = collections.Counter()
    cells = [(q, r) for q in types for r in RULES.get(q, (None,))]
    while len(out) < n:
        q, r = cells[len(out) % len(cells)]; want = "yes" if (len(out) // len(cells)) % 2 else "no"
        for _ in range(200000):
            it = make(rng, q, r)
            if it and it["prompt"] not in seen and it["label"] == want and (r is None or it["rule"] == r): break
        else: raise RuntimeError((q, r, want))
        seen.add(it["prompt"]); out.append(it); c[q, it["rule"]] += 1
    return out


def selftest(n=400, seed=1):
    I = generate(n, seed); C = collections.defaultdict(list)
    for it in I: C[it["qtype"], it["rule"]].append(((it["value"] > 0) == (it["truth"] > 0), abs(it["value"] - it["truth"]), len(it["target"].split()), it["label"] == "yes"))
    for k, v in sorted(C.items()): print(f"{k[0]:14s}{k[1]:12s} n {len(v):4d} | sign equals the model's true effect {100*sum(x[0] for x in v)/len(v):5.1f} | largest gap {max(x[1] for x in v):.3f} | words {max(x[2] for x in v):4d} | yes {sum(x[3] for x in v)/len(v):.2f}")
    return I


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--show", nargs="*", default=[])
    a = ap.parse_args(); I = selftest(a.n, a.seed)
    for k in a.show: it = next(i for i in I if f"{i['qtype']}/{i['rule']}" == k); print("\n##", k, "\n" + it["prompt"], "\n--\n" + it["target"])
