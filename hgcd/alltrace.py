"""Round 115: derivations in the local format for all CLADDER question types, on random graphs whose numbers come from a real binary causal model.

Formats: paths   (Round 124) as local, but the search is replaced by the list of all paths, one per line, each judged on its own
         local   names, graph, numbers, then the separation searches over the written tables, then the formula and the arithmetic
         direct  the same lines without tables and searches: the formula (or the verdict on each method) is stated at once
         ans     the answer only
Primary measure: twin pairs. Both questions state the same numbers; one arrow Z -> X is turned round. The arrow is a covered edge, so both graphs carry the same joint
distribution, the right formula changes and so does the answer: a solver that ignores the graph gets no pair right.
Usage: python3 -m hgcd.alltrace --selftest [--seed S] | --model M --outdir D --fmt local"""
from __future__ import annotations

import argparse, re, collections, hashlib, itertools, json, os, random
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

from .localtrace import _reading, _spread
from .synth import is_cladder_like, names

f2 = lambda x: f"{x + 0.0:.2f}" if abs(x) >= .005 else "0.00"
f4 = lambda x: f"{x:.4f}".rstrip("0").rstrip(".") if abs(x) >= 5e-5 else "0"
J = lambda L: ",".join(L) or "none"


# ---- the causal model

class Model:
    """Binary network; the joint is a tensor with one axis per variable, conditional tables are P(v=1 | parents)."""
    def __init__(s, g, t):
        s.g, s.o = g, list(nx.topological_sort(g)); s.ax = {v: i for i, v in enumerate(s.o)}; s.pa = {v: sorted(g.predecessors(v), key=s.ax.get) for v in s.o}; s.t = t; s.w = s.joint()

    @staticmethod
    def draw(g, rng):
        o = list(nx.topological_sort(g)); ax = {v: i for i, v in enumerate(o)}
        return Model(g, {v: np.array([rng.uniform(.03, .97) if rng.random() < .5 else rng.choice([rng.uniform(.03, .2), rng.uniform(.8, .97)]) for _ in range(2 ** g.in_degree(v))]).reshape((2,) * g.in_degree(v)) for v in o})

    def factor(s, v):
        t = np.stack([1 - s.t[v], s.t[v]], -1); d = s.pa[v] + [v]; k = sorted(range(len(d)), key=lambda i: s.ax[d[i]]); sh = [1] * len(s.o)
        for u in d: sh[s.ax[u]] = 2
        return np.transpose(t, k).reshape(sh)

    def joint(s, do=None):
        w = np.ones((2,) * len(s.o))
        for v in s.o:
            if do and v in do: sh = [1] * len(s.o); sh[s.ax[v]] = 2; w = w * np.array([1 - do[v], do[v]], float).reshape(sh)
            else: w = w * s.factor(v)
        return w

    def p(s, ev, gv={}, do=None, w=None):
        w = w if w is not None else s.w if not do else s.joint(do); i = lambda c: tuple(c.get(v, slice(None)) for v in s.o); d = w[i(gv)].sum()
        return float(w[i({**gv, **ev})].sum() / d) if d > 1e-12 else float("nan")

    def ate(s): return s.p({"Y": 1}, do={"X": 1}) - s.p({"Y": 1}, do={"X": 0})

    def ett(s):
        """E[Y(1) - Y(0) | X=1]: what X does not cause keeps its distribution given X=1, the rest follows from its own mechanism."""
        de = nx.descendants(s.g, "X"); w = np.ones((2,) * len(s.o)); i = [slice(None)] * len(s.o); i[s.ax["X"]] = slice(1, 2)
        for v in s.o:
            f = s.factor(v); w = w * (f if v in de else f[tuple(i)] if f.shape[s.ax["X"]] == 2 else f)
        k = [slice(None)] * len(s.o); r = []
        for x in (0, 1): k[s.ax["X"]] = x; q = w[tuple(k)]; a = s.ax["Y"] - (s.ax["Y"] > s.ax["X"]); r.append(q.take(1, a).sum() / q.sum())
        return float(r[1] - r[0])

    def nested(s, m, kind):
        """Natural direct or indirect effect when nothing confounds m and Y (checked by the caller)."""
        r = 0.0
        for b in (0, 1):
            pm = lambda x: s.p({m: b}, do={"X": x}); y = lambda x: s.p({"Y": 1}, do={"X": x, m: b}); r += pm(0) * (y(1) - y(0)) if kind == "nde" else (pm(1) - pm(0)) * y(0)
        return r

    def turned(s, z):
        """The model of the graph with z -> X turned into X -> z, refitted to the same joint."""
        g = s.g.copy(); g.remove_edge(z, "X"); g.add_edge("X", z); o = list(nx.topological_sort(g)); ax = {v: i for i, v in enumerate(o)}; t = {}
        for v in o:
            P = sorted(g.predecessors(v), key=ax.get); t[v] = np.array([s.p({v: 1}, dict(zip(P, c))) for c in itertools.product((0, 1), repeat=len(P))]).reshape((2,) * len(P))
        return Model(g, t)


# ---- graph steps

def tables(g, order):
    k = {v: i for i, v in enumerate(order)}
    return {v: sorted(g.predecessors(v), key=k.get) for v in order}, {v: sorted(g.successors(v), key=k.get) for v in order}


def search(pa, ch, start, src, target, z, out, title) -> bool:
    """Queue search with the wording of hgcd.localtrace._local, for any source and target. True when the target is reached."""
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


def allowed(q, order, T, hidden=()):
    """The formulas the stated numbers can fill, in the order in which they are examined."""
    has = lambda v, *c: (v, frozenset(c)) in T; obs = [v for v in order if v not in ("X", "Y") and v not in hidden]; r = []
    if q in ("nde", "nie"):
        for m in obs:
            if has("Y", ("X", 0), (m, 0)):
                if has(m, ("X", 0)): r.append(("mediator", m))
                r += [("mediator+", (m, c)) for c in order if c not in (m, "X", "Y") and has(c) and has(m, ("X", 0), (c, 0))]        # the numbers of c are stated, so c may be called unobserved
    if q in ("ate", "ett", "nie"):
        a = "ate" if q == "nie" else q
        if has("Y", ("X", 0)): r.append(("none", None))
        r += [("back-door", z) for z in obs if has("Y", ("X", 0), (z, 0)) and (has(z) if a == "ate" else has(z, ("X", 1)))]
        r += [("instrument", z) for z in obs if a == "ate" and has("Y", (z, 0)) and has("X", (z, 0))]
        r += [("front-door", m) for m in obs if has(m, ("X", 0)) and has("Y", ("X", 0), (m, 0)) and (has("X") or a == "ett")]
    return r


SAY = {"none": lambda z: "adjusting for nothing", "back-door": lambda z: f"adjusting for {z}", "instrument": lambda z: f"instrument {z}", "front-door": lambda z: f"front-door {z}", "mediator": lambda z: f"mediator {z}", "mediator+": lambda z: f"mediator {z[0]} averaged over {z[1]}"}


def identify(q, g, order, T, hidden=()):
    """(lines, formula name, variable): the first formula that the numbers allow and the graph licenses."""
    pa, ch = tables(g, order); txt, desc = _spread(g, "X", ch, "->"); A = allowed(q, order, T, hidden)
    out = ["Numbers allow: " + "; ".join(SAY[r](z) for r, z in A) + ".", "Parents: " + "; ".join(f"{v}: {J(pa[v])}" for v in order), "Children: " + "; ".join(f"{v}: {J(ch[v])}" for v in order),
           f"Descendants of X: {txt}. So {J(sorted(desc, key=order.index))}."]
    whole = q == "nie" and "Y" not in ch["X"]
    if whole: out.append("X has no arrow to Y, so the indirect effect is the whole effect.")
    for r, z in A:
        if r.startswith("mediator"):
            if whole and any(k == "none" or k == "front-door" for k, _ in A): continue
            m = z if r == "mediator" else z[0]
            if m in ch["X"]: out.append(f"{m} is a child of X, so {m} is the mediator."); return out, r, z
            out.append(f"{m} is not a child of X."); continue
        if q == "nie" and not whole: continue
        if r in ("none", "back-door"):
            if z and z in desc: out.append(f"Adjusting for {z}: {z} is a descendant of X, not valid."); continue
            if z: t, anc = _spread(None, z, pa, "<-"); out.append(f"Adjusting for {z}: not a descendant of X. Ancestors of {z}: {t}. Opened as colliders: {J(sorted(anc | {z}))}.")
            else: out.append("Adjusting for nothing. Opened as colliders: none.")
            bad = search(pa, ch, [(p, "up") for p in pa["X"]], "X", "Y", z, out, "Go up from X."); out.append(f"Adjusting for {z or 'nothing'} is " + ("not valid." if bad else "valid, Y is not reached."))
            if not bad: return out, r, z
        elif r == "instrument":
            if z not in pa["X"]: out.append(f"Instrument {z}: not a parent of X, not valid."); continue
            hc = {v: [] if v == "X" else ch[v] for v in order}; hp = {v: [u for u in pa[v] if u != "X"] for v in order}
            bad = search(hp, hc, [(p, "up") for p in hp[z]] + [(c, "down") for c in hc[z]], z, "Y", None, out, f"Instrument {z}: parent of X. Without the arrows out of X, go from {z}.")
            out.append(f"Instrument {z} is " + ("not valid." if bad else "valid, Y is not reached."))
            if not bad: return out, r, z
        else:
            t, d = _spread(g, "X", {v: [u for u in ch[v] if u != z] for v in order}, "->"); out.append(f"Front-door {z}. Descendants of X without {z}: {t}.")
            if "Y" in d: out.append(f"Front-door {z} is not valid, X reaches Y without {z}."); continue
            if search(pa, ch, [(p, "up") for p in pa["X"]], "X", z, None, out, f"Go up from X to {z}."): out.append(f"Front-door {z} is not valid."); continue
            if search(pa, ch, [(p, "up") for p in pa[z]], z, "Y", "X", out, f"Go up from {z} to Y, X adjusted."): out.append(f"Front-door {z} is not valid."); continue
            out.append(f"Front-door {z} is valid."); return out, r, z
    return out, None, None


def compute(q, rule, z, T, out) -> float:
    """Arithmetic on the stated numbers, one operation per clause; every result is written once and reused as written."""
    if q == "nie" and not rule.startswith("mediator"): q = "ate"
    P = lambda v, **c: T[v, frozenset(c.items())]; W = lambda p: (round(1 - p, 2), p)
    def total(parts):
        s = 0.0; txt = []
        for w, a, b in parts: d = round(a - b, 2); t = round(w * d, 4); s += t; txt.append(f"{f2(w)}*({f2(a)} - {f2(b)}) = {f2(w)}*{f2(d)} = {f4(t)}")
        s = round(s, 4); out.append("; ".join(txt) + f"; sum {f4(s)}"); return s
    if rule == "none": out.append("Use P(Y | X=1) - P(Y | X=0)."); v = round(P("Y", X=1) - P("Y", X=0), 2); out.append(f"{f2(P('Y', X=1))} - {f2(P('Y', X=0))} = {f2(v)}"); return v
    if rule == "back-door":
        w = W(P(z) if q == "ate" else P(z, X=1)); out.append(f"Use the sum over {z} of P({z}{'' if q == 'ate' else ' | X=1'}) * (P(Y | X=1, {z}) - P(Y | X=0, {z})).")
        return total([(w[b], P("Y", X=1, **{z: b}), P("Y", X=0, **{z: b})) for b in (0, 1)])
    if rule == "instrument":
        out.append(f"Use (P(Y | {z}=1) - P(Y | {z}=0)) / (P(X | {z}=1) - P(X | {z}=0))."); a, b = round(P("Y", **{z: 1}) - P("Y", **{z: 0}), 2), round(P("X", **{z: 1}) - P("X", **{z: 0}), 2)
        if b == 0: return float("nan")
        v = round(a / b, 2); out.append(f"{f2(P('Y', **{z: 1}))} - {f2(P('Y', **{z: 0}))} = {f2(a)}; {f2(P('X', **{z: 1}))} - {f2(P('X', **{z: 0}))} = {f2(b)}; {f2(a)} / {f2(b)} = {f2(v)}"); return v
    if rule == "front-door":
        d = round(P(z, X=1) - P(z, X=0), 2)
        out.append(f"Use (P({z} | X=1) - P({z} | X=0)) * " + (f"the sum over x of P(X=x) * (P(Y | X=x, {z}=1) - P(Y | X=x, {z}=0))." if q == "ate" else f"(P(Y | X=1, {z}=1) - P(Y | X=1, {z}=0)).")); out.append(f"{f2(P(z, X=1))} - {f2(P(z, X=0))} = {f2(d)}")
        if q == "ett": e = round(P("Y", X=1, **{z: 1}) - P("Y", X=1, **{z: 0}), 2); out.append(f"{f2(P('Y', X=1, **{z: 1}))} - {f2(P('Y', X=1, **{z: 0}))} = {f2(e)}")
        else: w = W(P("X")); e = total([(w[x], P("Y", X=x, **{z: 1}), P("Y", X=x, **{z: 0})) for x in (0, 1)])
        v = round(d * e, 4); out.append(f"{f2(d)}*{f4(e)} = {f4(v)}"); return v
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
    out.append(f"Use (P({m} | X=1) - P({m} | X=0)) * (P(Y | X=0, {m}=1) - P(Y | X=0, {m}=0))."); d, e = round(M[1] - M[0], 2), round(P("Y", X=0, **{m: 1}) - P("Y", X=0, **{m: 0}), 2); v = round(d * e, 4)
    out.append(f"{f2(M[1])} - {f2(M[0])} = {f2(d)}; {f2(P('Y', X=0, **{m: 1}))} - {f2(P('Y', X=0, **{m: 0}))} = {f2(e)}; {f2(d)}*{f2(e)} = {f4(v)}"); return v


# ---- wording

STATE = [("{}", "not {}"), ("high {}", "low {}"), ("active {}", "inactive {}"), ("{} present", "{} absent"), ("having {}", "not having {}"), ("strong {}", "weak {}"), ("receiving {}", "not receiving {}"), ("increased {}", "decreased {}"), ("{} approved", "{} denied"), ("good {}", "poor {}")]
GROUP = ["For those with {}, ", "For people with {}, ", "For cases of {}, ", "When there is {}, ", "For units with {}, "]
cap = lambda t: t[0].upper() + t[1:]
ls = lambda L: L[0] if len(L) == 1 else ", ".join(L[:-1]) + " and " + L[-1]
STORY = "Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal relationships: "


def path_list(pa, ch, start, src, target, z, out, title) -> bool:
    """Round 124, the control for search: the same decision reached by writing every simple path from src to target, one per line, and judging each path on its own. Same arguments and result as search."""
    desc = set()
    if z: _, desc = _spread(None, z, pa, "<-"); desc = desc | {z}
    P = []
    def go(p, D):
        v = p[-1]
        if v == target: P.append((list(p), list(D))); return
        for u, d in [(u, "<-") for u in pa[v]] + [(u, "->") for u in ch[v]]:
            if u != src and u not in p: go(p + [u], D + [d])
    for v, d in start: go([src, v], ["<-" if d == "up" else "->"])
    say = lambda p, D: p[0] + "".join(d + v for v, d in zip(p[1:], D)); T = title.replace("Go up from X to", "Paths that start with an arrow into X, to").replace("Go up from X.", "Paths from X to Y that start with an arrow into X.").replace("go from", "paths from").replace("Go up from", "Paths that start with an arrow into")
    k = "Path 1: " + say(*P[0]) if P else None; out.append(T if P else f"{T} None.")
    if not P: return False
    if k in out: out[-1] = f"{T} The same {len(P)} as above."      # the list is written once, every later set refers to it by number
    else: out += [f"Path {i}: {say(*x)}" for i, x in enumerate(P, 1)] + [f"No other path, {len(P)} in all."]
    for i, (p, D) in enumerate(P, 1):
        w, ok = [], True
        for j in range(1, len(p) - 1):
            v = p[j]; col = D[j - 1] == "->" and D[j] == "<-"; free = v in desc if col else v != z; w.append(f"{v} " + (("collider open" if free else "collider closed") if col else ("free" if free else "adjusted, stop")))
            if not free: ok = False; break
        out.append(f"Check path {i}: {', '.join(w) or 'no variable between'}. " + (f"Open, {target} is reached." if ok else "Blocked."))
        if ok: return True
    return False


class Text:
    """Names, the two states of every variable and the edge sentences of one question. Symbols follow the order of the text, X and Y are fixed by the question."""
    def __init__(s, g, rng, share=None):
        V = sorted(v for v in g if v not in ("X", "Y")); s.g = g
        if share: s.nm, s.st, s.gr, by = share.nm, share.st, share.gr, None
        else:
            s.nm = dict(zip(["X", "Y"] + V, names(rng, len(g), rng.random() < .4))); s.gr = rng.choice(GROUP); one = rng.choice(STATE) if rng.random() < .3 else None
            s.st = {v: [(one or rng.choice(STATE))[1 - b].format(s.nm[v]) for b in (0, 1)] for v in g}
        E = list(g.edges); rng.shuffle(E); by = collections.OrderedDict()
        for a, b in E: by.setdefault(a, []).append(b)
        s.by = by; s.seq = [(a, b) for a in by for b in by[a]]; s.edges = [f"{cap(s.nm[a])} has a direct effect on {ls([s.nm[b] for b in B])}." for a, B in by.items()]
        s.order = ["X"] + [v for v in dict.fromkeys(x for a in by for x in [a] + by[a]) if v not in ("X", "Y")] + ["Y"]; s.ren = {v: v if v in ("X", "Y") else f"V{i}" for i, v in enumerate(s.order)}

    def number(s, e, c, p):
        c = sorted(c, key=lambda t: (t[0] != "X", t[0])); return (s.gr.format(" and ".join(s.st[v][b] for v, b in c)) + f"the probability of {s.st[e][1]} is {round(100 * p)}%.") if c else f"The overall probability of {s.st[e][1]} is {round(100 * p)}%."

    def head(s, hidden=(), used=None):
        r = s.ren; n = {r[v]: s.nm[v] for v in s.order}; q = [(r[a], r[b]) for a, b in s.seq]; u = [v for v in s.order if used is None or v in used]
        return ["Let " + "; ".join(f"{v} = {n[v]}" for v in n) + "."] + _reading(dict(names=list(n.items()), seq=q, edges=q, z=[]))[:-1] + ([f"Unobserved: {J([r[h] for h in hidden])}."] if hidden else []) + ["States: " + "; ".join(f"{r[v]}=1 {s.st[v][1]}" for v in u) + "."]

    def renamed(s, T): return {(s.ren[e], frozenset((s.ren[a], b) for a, b in c)): p for (e, c), p in T.items()}


def lines_of(T): return [f"P({e}{' | ' + ', '.join(f'{a}={b}' for a, b in sorted(c, key=lambda t: (t[0] != 'X', t[0]))) if c else ''}) = {f2(p)}" for (e, c), p in T.items()]


def item(head, num, ident, comp, lab, q, rule, text, **kw):
    a = f"\nAnswer: {'yes' if lab else 'no'}"
    return dict(prompt=text, label="yes" if lab else "no", qtype=q, rule=rule, local="\n".join(head + num + ident + comp), direct="\n".join(head + num + comp), open="\n".join(head + num) + "\n", ans=a, **kw)


def closing(q, v, up, half=False):
    c = "0.5" if half else "0"; s = "above" if v > (.5 if half else 0) else "below"; w = "above" if up else "below"; return f"{f4(v)} is {s} {c}. Asked {w} {c}, so {'yes' if s == w else 'no'}.", s == w


ASKED = {"ate": "effect of X on Y", "ett": "effect of X on Y for those with X=1", "nde": "direct effect of X on Y", "nie": "effect of X on Y through the mediator"}


def effect_item(q, tx, T, hidden, up, want=None, med=None, **kw):
    """One question on an effect, from a text, the rounded numbers T (own symbols) and the direction asked. None when nothing is identified or the value is near zero."""
    R = tx.renamed(T); g = nx.relabel_nodes(tx.g, tx.ren); order = [tx.ren[v] for v in tx.order]; hid = tuple(tx.ren[h] for h in hidden); L, rl, z = identify(q, g, order, R, hid)
    if rl is None or (want and rl != want): return None
    c = []; v = compute(q, rl, z, R, c)
    if v != v or abs(v) < .03: return None
    end, lab = closing(q, v, up); X, Y = tx.st["X"], tx.st["Y"]
    ask = {"ate": f"Will {X[1]} {'increase' if up else 'decrease'} the chance of {Y[1]}?", "ett": f"{cap(tx.gr.format(X[1]))}would it be {'less' if up else 'more'} likely to see {Y[1]} if there had been {X[0]}?",
           "nde": f"If we disregard the mediation effect through {'' if isinstance(med, list) else tx.nm.get(med, '')}, would {tx.nm['X']} {'positively' if up else 'negatively'} affect {tx.nm['Y']}?", "nie": f"Does {tx.nm['X']} {'positively' if up else 'negatively'} affect {tx.nm['Y']} through {ls([tx.nm[m] for m in (med if isinstance(med, list) else [med])]) if med else 'the other variables'}?"}[q]
    ks = list(T); used = {e for e, _ in ks} | {a for _, c_ in ks for a, _ in c_}; text = STORY + " ".join(tx.edges + [f"{cap(tx.nm[h])} is unobserved." for h in hidden] + [tx.number(e, c_, T[e, c_]) for e, c_ in ks]) + " " + ask
    return item(tx.head(hidden, used | {"X", "Y"}), lines_of(R) + [f"Asked: {ASKED[q]}, is it {'above' if up else 'below'} 0."], L, c + [end], lab, q, rl, text, value=v, n=len(g), **kw)


# ---- graphs and questions

def random_dag(rng, n) -> Optional[nx.DiGraph]:
    o = [f"N{i}" for i in range(n)]; rng.shuffle(o); P = [(a, b) for i, a in enumerate(o) for b in o[i + 1:]]; m = rng.randint(n - 1, min(len(P), n + 2 if n < 7 else n + 4)); g = nx.DiGraph(); g.add_nodes_from(o); g.add_edges_from(rng.sample(P, m))
    if not nx.is_weakly_connected(g): return None
    i, j = sorted(rng.sample(range(n), 2)); rest = [v for v in o if v not in (o[i], o[j])]; rng.shuffle(rest)
    return nx.relabel_nodes(g, {o[i]: "X", o[j]: "Y", **{v: f"V{k + 1}" for k, v in enumerate(rest)}})


def blocks(q, rule, z) -> List[tuple]:
    yx = [("Y", dict(X=x)) for x in (0, 1)]; yxz = lambda v: [("Y", {"X": x, v: b}) for x in (0, 1) for b in (0, 1)]
    if rule == "none": return yx
    if rule == "back-door": return ([(z, {})] if q != "ett" else [(z, dict(X=x)) for x in (0, 1)]) + yxz(z)
    if rule == "instrument": return [("Y", {z: b}) for b in (0, 1)] + [("X", {z: b}) for b in (0, 1)]
    if rule == "front-door": return [(z, dict(X=x)) for x in (0, 1)] + yxz(z) + ([("X", {})] if q != "ett" else [])
    if rule == "mediator": return yxz(z) + [(z, dict(X=x)) for x in (0, 1)]
    m, c = z; return yxz(m) + [(m, {"X": x, c: k}) for x in (0, 1) for k in (0, 1)] + [(c, {})]


key = lambda B: list(dict.fromkeys((e, frozenset(c.items())) for b in B for e, c in b))


def clear(g, a, b, S=frozenset()) -> bool:
    """No open path from a to b that starts with an arrow into a, given S (S holds no descendant of a)."""
    A = set(S) | {u for v in S for u in nx.ancestors(g, v)}; q = [(p, 1) for p in g.predecessors(a)]; seen = set(q)
    while q:
        v, up = q.pop()
        if v == b: return False
        if v == a: continue
        N = ([] if v in S else [(u, 1) for u in g.predecessors(v)] + [(u, 0) for u in g.successors(v)]) if up else ([] if v in S else [(u, 0) for u in g.successors(v)]) + ([(u, 1) for u in g.predecessors(v)] if v in A else [])
        for x in N:
            if x not in seen: seen.add(x); q.append(x)
    return True



def effect(rng, q, rule, n=None):
    g = random_dag(rng, n or rng.choice([4, 4, 5, 5, 6] if rule in ("instrument", "front-door", "mediator+") else [3, 4, 4, 5, 5, 6]))
    if g is None: return None
    V = [v for v in g if v not in ("X", "Y")]
    if rule in ("instrument", "front-door", "mediator+") and len(V) > 1:        # plant the arrows the formula needs; the checks below still decide
        z, c = rng.sample(V, 2); g.remove_edges_from([("X", "Y")] if rule == "front-door" else []); g.add_edges_from({"instrument": [(z, "X"), (c, "X"), (c, "Y")], "front-door": [(c, "X"), (c, "Y"), ("X", z), (z, "Y")], "mediator+": [("X", z), (z, "Y"), (c, z)]}[rule])
        if not nx.is_directed_acyclic_graph(g) or (len(g) < 7 and g.number_of_edges() > len(g) + 2): return None
    if is_cladder_like(g): return None
    anc = nx.ancestors(g, "Y"); hidden, z, med = (), None, None
    if "X" not in anc and rng.random() < .8: return None
    if rule != "none":
        if not V: return None
        z = rng.choice(V)
        if rule == "mediator+":
            c = [v for v in V if v != z and g.has_edge(v, z) and not nx.has_path(g, "X", v)]
            if not c: return None
            z = (z, rng.choice(c)); hidden = (z[1],) if rng.random() < .5 else ()
    m = z[0] if isinstance(z, tuple) else z
    if rule.startswith("mediator"):
        if m not in g["X"] or m not in anc or not (clear(g, "X", "Y") and clear(g, "X", m) and clear(g, m, "Y", {"X"})): return None
        med = m
    elif q == "nie":
        if g.has_edge("X", "Y"): return None
        med = [v for v in V if v in g["X"] and v in anc] or None
    if rule in ("instrument", "front-door"):
        C = [v for v in V if v != z and g.has_edge(v, "X") and g.has_edge(v, "Y")]
        if not C: return None
        hidden = (rng.choice(C),)
    B = [blocks(q, rule, z)]
    if q in ("ate", "ett") and rng.random() < .8:                 # numbers for a formula that the graph may forbid
        a = rng.choice([("none", None)] + [("back-door", v) for v in V if v not in hidden])
        if a != (rule, z): B.append(blocks(q, *a))
    rng.shuffle(B); K = key(B); tx = Text(g, rng)
    if identify(q, g, tx.order, {k: .5 for k in K}, hidden)[1] != rule: return None
    M = Model.draw(g, rng); T = {k: round(M.p({k[0]: 1}, dict(k[1])), 2) for k in K}
    if any(t != t or not 0 < t < 1 for t in T.values()): return None
    truth = M.ett() if q == "ett" else M.nested(m, q) if rule.startswith("mediator") else M.ate(); it = effect_item(q, tx, T, hidden, rng.random() < .5, rule, med, truth=truth)
    return None if it and rule == "instrument" and (it["value"] > 0) != (truth > 0) else it       # the Wald ratio is the average effect only when effects are homogeneous


def twin(rng, q, n, deep=None, extra=0, flip=True) -> Optional[List[dict]]:
    """Two questions with the same numbers: z -> X in one, X -> z in the other. The edge is covered, so both graphs carry the same joint. The numbers are given for
    an adjustment variable w; deep: w is not z, so the turned arrow is not next to w and its validity takes more than one look-up.
    extra: that many other variables also have their numbers stated; adjusting for any of them is wrong in the graph with z -> X and, with flip, gives the wrong sign.
    flip: the right adjusted difference and the raw difference have opposite signs (the two answers differ); otherwise the same sign (the two answers agree)."""
    g = random_dag(rng, n)
    if g is None: return None
    C = [z for z in g if z not in ("X", "Y") and not nx.has_path(g, "X", z)]
    if not C: return None
    z = rng.choice(C); g.remove_edges_from([(u, "X") for u in list(g.predecessors("X"))]); g.add_edges_from([(u, "X") for u in list(g.predecessors(z)) + [z]])       # makes z -> X covered
    if "Y" in g.predecessors("X") or "X" not in nx.ancestors(g, "Y") or not nx.is_weakly_connected(g): return None
    h = g.copy(); h.remove_edge(z, "X"); h.add_edge("X", z)
    if clear(g, "X", "Y") or not clear(h, "X", "Y"): return None
    dx = nx.descendants(g, "X"); dh = nx.descendants(h, "X"); W = [w for w in g if w not in ("X", "Y") and w not in dx and w in dh and clear(g, "X", "Y", {w}) and (deep is None or (w != z) == deep)]
    if not W or is_cladder_like(g) or is_cladder_like(h): return None
    w = rng.choice(W); D = [d for d in g if d not in ("X", "Y", w) and (d in dx or not clear(g, "X", "Y", {d}))]
    if len(D) < extra or (extra and all(d in dx for d in D)): return None
    D = rng.sample(D, extra)
    if extra and all(d in dx for d in D): return None              # at least one wrong variable that the list of descendants of X does not rule out
    easy = [d for d in [w] + D if g.has_edge(d, "Y") and d not in dx]
    if extra and easy == [w] and rng.random() < .7: return None    # keeps the rule "take the parent of Y that X does not cause" from solving most pairs
    B = [blocks(q, "none", None)] + [blocks(q, "back-door", d) for d in [w] + D]; rng.shuffle(B); K = key(B)
    for _ in range(60):
        M = Model.draw(g, rng); a = M.ate() if q == "ate" else M.ett(); b = M.p({"Y": 1}, {"X": 1}) - M.p({"Y": 1}, {"X": 0})
        if (a * b < 0) != flip or min(abs(a), abs(b)) < .035: continue
        c = [sum(M.p({d: k}, {} if q == "ate" else {"X": 1}) * (M.p({"Y": 1}, {"X": 1, d: k}) - M.p({"Y": 1}, {"X": 0, d: k})) for k in (0, 1)) for d in D]
        if not flip or all(u * a < 0 and abs(u) > .035 for u in c): break
    else: return None
    N = M.turned(z); T = {k: round(M.p({k[0]: 1}, dict(k[1])), 2) for k in K}
    if any(not 0 < t < 1 for t in T.values()): return None
    tx = Text(g, rng); ty = Text(h, rng, tx); up = rng.random() < .5; r = [effect_item(q, tx, T, (), up, "back-door", truth=a, gap=0.0), effect_item(q, ty, T, (), up, "none", truth=N.ate() if q == "ate" else N.ett(), gap=float(max(abs(N.p({v: 1}, {"X": x, z: k}) - M.p({v: 1}, {"X": x, z: k})) for v in g if v not in ("X", z) for x in (0, 1) for k in (0, 1))))]
    if None in r or (r[0]["label"] != r[1]["label"]) != flip or any((i["value"] > 0) != (i["truth"] > 0) for i in r): return None
    for i in r: i["deep"], i["flip"], i["extra"] = w != z, flip, extra
    if rng.random() < .5: r.reverse()
    return r


def observed(rng, q, n=None):
    """marginal, correlation, exp_away, collider_bias: no search is needed, the graph is still read."""
    g = random_dag(rng, n or rng.choice([3, 4, 4, 5, 5, 6]))
    if g is None or is_cladder_like(g): return None
    M = Model.draw(g, rng); tx = Text(g, rng); up = rng.random() < .5; X, Y = tx.st["X"], tx.st["Y"]; r2 = lambda e, c={}: round(M.p(e, c), 2); r = lambda v: tx.ren[v]; F = frozenset; z = None
    if q in ("exp_away", "collider_bias"):
        C = [v for v in g if g.has_edge("X", v) and g.has_edge("Y", v)]
        if not C: return None
        z = rng.choice(C)
    if q == "marginal": T = {k: r2({k[0]: 1}, dict(k[1])) for k in [("X", F())] + [("Y", F({("X", x)})) for x in (0, 1)]}
    elif q == "exp_away": T = {k: r2({k[0]: 1}, dict(k[1])) for k in [("X", F())] + [("Y", F({("X", x), (z, b)})) for x in (0, 1) for b in (0, 1)]}
    else: T = {}
    if any(not 0 < t < 1 for t in T.values()): return None
    S = [tx.number(e, c, p) for (e, c), p in T.items()]; num = lines_of(tx.renamed(T)); ident = []; w = "above" if up else "below"
    if q == "marginal":
        a, b, c = T["X", F()], T["Y", F({("X", 1)})], T["Y", F({("X", 0)})]; t = round(a * b, 4), round((1 - a) * c, 4); v = round(sum(t), 4); truth = M.p({"Y": 1}) - .5
        if abs(v - .5) < .01: return None
        end, lab = closing(q, v, up, True); ask = f"Is {Y[1]} {'more' if up else 'less'} likely than {Y[0]} overall?"; num.append(f"Asked: P(Y), is it {w} 0.5."); comp = ["Use P(X)*P(Y | X=1) + (1 - P(X))*P(Y | X=0).", f"{f2(a)}*{f2(b)} + {f2(1 - a)}*{f2(c)} = {f4(t[0])} + {f4(t[1])} = {f4(v)}", end]; v -= .5
    elif q == "correlation":
        p, b, a = r2({"X": 1}), r2({"X": 1, "Y": 1}), r2({"X": 0, "Y": 1})
        if min(p, 1 - p, a, b) < .02: return None
        u, k = round(b / p, 2), round(a / (1 - p), 2); v = round(u - k, 2); truth = M.p({"Y": 1}, {"X": 1}) - M.p({"Y": 1}, {"X": 0})
        if abs(v) < .03: return None
        S += [f"The overall probability of {X[1]} is {round(100 * p)}%.", f"The probability of {X[0]} and {Y[1]} is {round(100 * a)}%.", f"The probability of {X[1]} and {Y[1]} is {round(100 * b)}%."]
        num += [f"P(X) = {f2(p)}", f"P(X=0, Y) = {f2(a)}", f"P(X=1, Y) = {f2(b)}", f"Asked: P(Y | X=1) - P(Y | X=0), is it {w} 0."]; end, lab = closing(q, v, up); ask = f"Is the chance of {Y[1]} {'larger' if up else 'smaller'} when observing {X[1]}?"
        comp = ["Observing, no graph check. Use P(X=1, Y)/P(X) - P(X=0, Y)/(1 - P(X)).", f"{f2(b)}/{f2(p)} - {f2(a)}/{f2(1 - p)} = {f2(u)} - {f2(k)} = {f2(v)}", end]
    elif q == "exp_away":
        a, b = T["Y", F({("X", 1), (z, 1)})], T["Y", F({("X", 0), (z, 1)})]; v = round(a - b, 2); truth = M.p({"Y": 1}, {"X": 1, z: 1}) - M.p({"Y": 1}, {z: 1})
        if abs(v) < .02: return None
        end, lab = closing(q, v, up); ask = f"If we look at those with {tx.st[z][1]}, does the chance of {Y[1]} {'increase' if up else 'decrease'} when {X[1]}?"; num.append(f"Asked: among {r(z)}=1, change of P(Y) when X=1, is it {w} 0."); comp = [f"Observing, no graph check. Use P(Y | X=1, {r(z)}=1) - P(Y | X=0, {r(z)}=1).", f"{f2(a)} - {f2(b)} = {f2(v)}", end]
    else:
        J1 = {z: 1}; a, b = M.p({"X": 1}, J1), M.p({"Y": 1}, J1); c = (M.p({"X": 1, "Y": 1}, J1) - a * b) / max(1e-9, (a * (1 - a) * b * (1 - b)) ** .5); S.append(f"For those with {tx.st[z][1]}, the correlation between {X[1]} and {Y[1]} is {c:.2f}.")
        h = nx.relabel_nodes(g, tx.ren); txt, d = _spread(h, "X", tables(h, [r(v) for v in tx.order])[1], "->"); aff = "Y" in d; v = truth = 1.0 if aff else -1.0; lab = aff != up; ask = f"If we look at those with {tx.st[z][1]}, does it mean that {X[1]} {'does not affect' if up else 'affects'} {Y[1]}?"
        num += [f"Correlation of X and Y given {r(z)}=1: {c:.2f}", f"Asked: does X {'not cause' if up else 'cause'} Y."]; ident = [f"Descendants of X: {txt}."]; comp = [f"The correlation is within {r(z)}=1, a common effect, so the graph decides. X {'causes' if aff else 'does not cause'} Y, so {'yes' if lab else 'no'}."]
    used = {"X", "Y"} | ({z} if z else set())
    return item(tx.head((), used), num, ident, comp, lab, q, "observe", STORY + " ".join(tx.edges + S) + " " + ask, value=v, truth=truth, n=len(g))


def logic(rng, n=None):
    """Deterministic counterfactual: every variable is a Boolean function of its parents; set X, keep the other roots, substitute in causal order."""
    g = random_dag(rng, n or rng.choice([3, 4, 4, 5, 5]))
    if g is None or is_cladder_like(g) or "X" not in nx.ancestors(g, "Y") or max(d for _, d in g.in_degree()) > 3: return None
    tx = Text(g, rng); r = tx.ren; o = list(nx.topological_sort(g)); eq = {}; single = collections.OrderedDict(); S = []
    for v in o:
        P = sorted(g.predecessors(v), key=o.index)
        if not P: continue
        op = rng.choice(["or", "and"]) if len(P) > 1 else ""; neg = [rng.random() < .15 for _ in P] if len(P) > 1 else [False]; flip = rng.random() < (.4 if len(P) == 1 else .1); eq[v] = (P, op, neg, flip)
        if len(P) == 1: single.setdefault(P[0], []).append(tx.st[v][0 if flip else 1])
        else: S.append(f"{f' {op} '.join(tx.st[p][0 if k else 1] for p, k in zip(P, neg))} causes {tx.st[v][0 if flip else 1]}.")
    S = [f"{tx.st[p][1]} causes {ls(L)}." for p, L in single.items()] + S; S = ["We know that " + S[0]] + [cap(s) for s in S[1:]]
    roots = [v for v in o if v not in eq and v != "X"]; ev = {v: rng.randint(0, 1) for v in roots}; x = rng.randint(0, 1); val = dict(ev, X=x)
    sub = []; form = []
    for v in o:
        if v not in eq: continue
        P, op, neg, flip = eq[v]; f = f" {op} ".join(("not " if k else "") + r[p] for p, k in zip(P, neg)); f = (f"not ({f})" if len(P) > 1 else f"not {f}") if flip else f
        if v == "X": continue                                    # the equation of X is replaced by the intervention
        b = [val[p] ^ k for p, k in zip(P, neg)]; val[v] = (any(b) if op == "or" else all(b)) ^ flip; val[v] = int(val[v]); form.append(f"{r[v]} = {f}")
        t = f" {op} ".join(str(int(k)) for k in b); sub.append(f"{r[v]} = " + ((f"not ({t})" if len(P) > 1 else f"not {t}") if flip else t) + f" = {val[v]}")
    y = rng.randint(0, 1); lab = val["Y"] == y; obs = [f"We observed {ls([tx.st[v][ev[v]] for v in roots])}."] if roots else []
    text = STORY + " ".join(tx.edges + S + obs) + f" Would there be {tx.st['Y'][y]} if {tx.st['X'][x]} instead of {tx.st['X'][1 - x]}?"
    num = ["Equations: " + "; ".join(form) + "."] + (["Observed: " + "; ".join(f"{r[v]} = {ev[v]}" for v in roots) + "."] if roots else []) + [f"Asked: with X set to {x}, is Y {y}."]
    return item(tx.head(), num, [], sub + [f"Y is {val['Y']}. Asked {y}, so {'yes' if lab else 'no'}."], lab, "det-counterfactual", "logic", text, value=1.0, truth=1.0, n=len(g))


def _methods_paths(L, s, v) -> str:
    """Round 124: the queue of each method replaced by the list of paths, every other line kept."""
    g = nx.DiGraph(); order = [k for k, _ in s["names"]]; g.add_nodes_from(order); g.add_edges_from(s["edges"]); pa, ch = tables(g, order); out = []; k = 0; skip = False
    for l in L:
        m = re.match(r"Method (\d) adjusts for .*Opened as colliders", l)
        if m: k = int(m[1])
        if l.startswith("Go up from X. Queue:"): bad = path_list(pa, ch, [(p, "up") for p in pa["X"]], "X", "Y", s["z"][k - 1], out, "Go up from X."); assert bad != v[str(k)]; skip = True; continue
        if skip and re.match(r"Method \d is ", l): skip = False
        if not skip: out.append(l)
    return "\n".join(out)


def methods(n, seed) -> List[dict]:
    """Back-door choice between two methods (Rounds 110 to 114), edge-swap partners included. direct keeps the verdict on each method and drops the tables and the searches."""
    from .localtrace import derive, spec_of, train_items, verdicts_of
    out = []
    for it in train_items(n, seed, True, "read"):
        L = it["trace"].split("\n"); s = spec_of(it["prompt"]); h = len(_reading(s)) + 1; v = verdicts_of(it["trace"]); D = [f"Method {k} is {'valid' if v[k] else 'not valid'}." for k in ("1", "2")]
        t = it["trace"] if search is not path_list else _methods_paths(L, s, v)
        out.append(dict(prompt=it["prompt"], label=it["label"], qtype="backadj", rule="methods", local=t, direct="\n".join(L[:h] + D + L[-1:]), open="\n".join(L[:h]) + "\n", ans=f"\nAnswer: {it['label']}", value=1.0, truth=1.0, n=len(s["names"])))
    return out


CELLS = [("twin", "ate", 8), ("twin", "ett", 5), ("ate", "none", 1), ("ate", "back-door", 1), ("ate", "instrument", 2), ("ate", "front-door", 2), ("ett", "none", 1), ("ett", "back-door", 1), ("ett", "front-door", 2), ("nde", "mediator", 2), ("nde", "mediator+", 1),
         ("nie", "mediator", 2), ("nie", "mediator+", 1), ("nie", "none", 1), ("nie", "front-door", 1), ("marginal", None, 2), ("correlation", None, 2), ("exp_away", None, 1), ("collider_bias", None, 1), ("det-counterfactual", None, 3)]        # weights, of 40, the methods questions come on top


def one(rng, q, rule, n=None): return logic(rng, n) if q == "det-counterfactual" else effect(rng, q, rule, n) if rule else observed(rng, q, n)


def generate(n, seed, sizes=None, seen=None) -> List[dict]:
    """n questions in the proportions of CELLS, twins next to each other, answers balanced in every cell."""
    rng = random.Random(seed); out = []; seen = seen if seen is not None else set(); W = [c for c in CELLS for _ in range(c[2])]; cnt = collections.Counter(); k = 0
    while len(out) < n:
        a, b, _ = W[(k * 17) % len(W)]; k += 1; size = lambda lo: rng.choice(sizes) if sizes else lo
        while True:
            if a == "twin": m = cnt[a, b] % 4; r = twin(rng, b, size(rng.choice([5, 6, 6] if m else [3, 4, 4, 5, 5, 6, 6])), m > 0, [0, 1, 1, 2][m], (cnt[a, b] // 4) % 2 == 0 if m else True)
            else: r = one(rng, a, b, size(None)); r = [r] if r and (r["label"] == "yes") == (cnt[a, b] % 2 == 0) else None
            if r and not any(i["prompt"] in seen for i in r): break
        cnt[a, b] += 1; seen |= {i["prompt"] for i in r}; out += [dict(i, twin=a == "twin") for i in r]
    return out[:n]


def twins(n, seed, sizes, deep=None, extra=0, flip=True) -> List[dict]:
    """n pairs for evaluation: two thirds ate, one third ett, sizes in turn, which graph comes first is balanced by the generator."""
    rng = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        q = "ett" if len(out) % 3 == 2 else "ate"; r = None
        while not r or r[0]["prompt"] in seen: r = twin(rng, q, sizes[len(out) % len(sizes)], deep, extra, flip)
        seen.add(r[0]["prompt"]); out.append(dict(id=f"twin{seed}_{len(out)}", a=r[0], b=r[1]))
    return out


def selftest(seed=1, n=400):
    I = generate(n, seed); C = collections.defaultdict(list)
    for it in I: C[it["qtype"], it["rule"], it["twin"]].append(((it["value"] > 0) == (it["truth"] > 0), len(it["local"].split()), it["label"] == "yes"))
    for k, v in sorted(C.items()): print(f"{k[0]:18s} {k[1]:10s} {'twin' if k[2] else '':4s} n {len(v):4d} sign {100 * sum(x[0] for x in v) / len(v):.1f} words {max(x[1] for x in v)} yes {sum(x[2] for x in v) / len(v):.2f}")
    for sizes in ((5, 6), (7, 8, 9)):
        P = twins(24, seed + 50, sizes, True, 1); num = lambda t: t.split("relationships: ")[1].split(". ")
        for p in P:
            a, b = p["a"], p["b"]; assert a["label"] != b["label"] and max(a["gap"], b["gap"]) < 1e-9 and sorted(x for x in num(a["prompt"]) if "%" in x) == sorted(x for x in num(b["prompt"]) if "%" in x)
        print("twins", sizes, len(P), "same numbers, same joint, opposite answers; words", max(len(p[k]["local"].split()) for p in P for k in "ab"), "first is yes", np.mean([p["a"]["label"] == "yes" for p in P]))
    return I


def _part(t): return generate(*t)


def build(n, seed, sizes=None, step=150) -> List[dict]:
    """generate in seeded parts, several processes, same result whatever the number of processes."""
    from multiprocessing import get_context
    A = [(min(step, n - i), 100000 * seed + i // step, sizes) for i in range(0, n, step)]
    with get_context("fork").Pool(min(4, os.cpu_count() or 1)) as pool: out = [x for r in pool.map(_part, A, chunksize=1) for x in r]
    seen = set(); return [x for x in out if not (x["prompt"] in seen or seen.add(x["prompt"]))]


EVAL = dict(big=(200, 9115, (7, 8, 9), True, 2, True), agree=(75, 9117, (7, 8, 9), True, 2, False), small=(60, 9116, (5, 6), True, 1, True))      # n, seed, sizes, deep, extra, flip; development data


def colliders(n, seed, skip=()) -> List[dict]:
    """collider_bias questions in equal numbers over the four cells X causes Y or not, answer yes or no (Round 117; the generator above balances only the answer)."""
    rng = random.Random(seed); out = []; seen = set(skip)
    while len(out) < n:
        c = len(out) % 4; r = observed(rng, "collider_bias")
        if r and r["prompt"] not in seen and (r["value"] > 0, r["label"] == "yes") == (c // 2 == 1, c % 2 == 1): seen.add(r["prompt"]); out.append(dict(r, twin=False))
    return out


def training(a) -> List[dict]:
    """local and direct: the same questions, full target up to 6 variables, names, graph and numbers only at 7 to 9. ans: more questions, answers at both sizes."""
    I = build(a.n_train, 11) + methods(a.n_methods, 100) + (methods(a.methods_add, 101) if getattr(a, "methods_add", 0) else []); H = build(a.header_n, 12, (7, 8, 9)); k = getattr(a, "collider_n", 0)
    if k: I = [x for x in I if x["qtype"] != "collider_bias"] + colliders(k, 117)      # Round 117: only these questions change
    ev = {p[k]["prompt"] for v in EVAL.values() for p in twins(*v) for k in "ab"}
    if a.fmt == "ans": out = [dict(prompt=x["prompt"], trace="", label=x["label"], aux=[-1] * 5) for x in I + H]
    else: out = [dict(prompt=x["prompt"], trace=x["local" if a.fmt == "paths" else a.fmt], label=x["label"], aux=[-1] * 5) for x in I] + [dict(prompt=x["prompt"], trace=x["open"], label=x["label"], aux=[-1] * 5, open=True) for x in H]
    return [x for x in out if x["prompt"] not in ev]


def from_file(a) -> List[dict]:
    import gzip
    b = gzip.open(one_file(a.items_file), "rb").read(); assert hashlib.sha256(b).hexdigest() == a.items_sha and a.fmt in ("self", "local")
    return [dict(prompt=x["prompt"], trace=x["trace"], label=x["label"], aux=[-1] * 5, **({"open": True} if x.get("open") else {})) for x in map(json.loads, b.decode().splitlines())]


def training_two(a) -> List[dict]:
    """Round 122: questions with sets of up to two variables at 5 and 6 variables, their opening part only at 7 to 9, and a replay of the earlier questions. local and direct draw from the same streams, direct takes more of them."""
    from .twopair import twins4
    if a.two_file: import json; raw = open(one_file(a.two_file)).read(); assert hashlib.sha256(raw.encode()).hexdigest() == a.two_sha; P = [json.loads(l) for l in raw.splitlines()][:a.two_n // 2]      # pilot 2: chosen for coverage of the search steps
    else: P = twins4(a.two_n // 2, 12201, (5, 6))
    H = twins4(a.two_header // 2, 12202, (7, 8, 9)); one = lambda P: [p[k] for p in P for k in "ab"]; R = build(a.replay_n, 13) if a.replay_n else []; ev = {p[k]["prompt"] for v in EVAL.values() for p in twins(*v) for k in "ab"}
    out = [dict(prompt=x["prompt"], trace=x[a.fmt], label=x["label"], aux=[-1] * 5) for x in one(P) + R] + [dict(prompt=x["prompt"], trace=x["open"], label=x["label"], aux=[-1] * 5, open=True) for x in one(H)]
    return [x for x in out if x["prompt"] not in ev]


def one_file(p):
    import glob
    g = sorted(glob.glob(p, recursive=True)); assert len(g) == 1, (p, g); return g[0]


def conversations(a) -> List[dict]:
    """Round 129: the general conversations the model wrote itself (hgcd/selftalk.py), the same ones that passed the gate on CPU."""
    import gzip
    from . import selftalk as T
    I = T.select([json.loads(l) for l in gzip.open(one_file(a.mix_file), "rt")], a.mix_n); assert T.sha(I) == a.mix_sha, "not the conversations of the gate"
    return [dict(x, label="", aux=[-1] * 5) for x in I]


def written_start(p, k, fmt, swap):
    """Round 121: the correct solution of question k of a pair up to and including the formula line; with swap that line is the one of the twin, in the variable names of this question."""
    t, o = p[k][fmt], p["b" if k == "a" else "a"][fmt]; cut = t.rindex("\nUse ") + 1; names = lambda x: dict(e.split(" = ") for e in re.search(r"^Let (.*)\.$", x, re.M)[1].split("; "))
    line = lambda x: x[x.rindex("\nUse ") + 1:].split("\n")[0]; new = line(t)
    if swap: a, b = names(o), {v: v_ for v_, v in names(t).items()}; new = re.sub(r"\bV\d+\b", lambda m: b[a[m[0]]], line(o))
    return t[:cut] + new + "\n"


def main(a):
    import pandas as pd
    from . import distill as D
    from .cladder import load, parse_yes
    from .cladder4 import ANS
    from .lm import LM
    from .reader import inputs
    if a.fmt == "paths": globals()["search"] = path_list      # Round 124: the derivation called local below is written with the list of paths
    a.arm = "ans" if a.fmt == "ans" else "trace"; a.epochs = 1.0; a.aux_lambda = 0.0; a.aux_layer = -1
    os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    if a.two_n or not a.adapter_glob: I = (training_two(a) if a.two_n else from_file(a) if a.items_file else training(a)) + (conversations(a) if a.mix_file else []); D._log(f"{a.fmt}: {len(I)} items, md5 {hashlib.md5(''.join(i['prompt'] for i in I).encode()).hexdigest()[:12]}")
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit); summ = dict(fmt=a.fmt)
    if a.adapter_glob:
        import glob
        from peft import PeftModel
        g = sorted(glob.glob(a.adapter_glob, recursive=True)); assert len(g) == 1, g
        lm.model = PeftModel.from_pretrained(lm.model, os.path.dirname(g[0]), is_trainable=bool(a.two_n)); lm.model.eval(); summ["adapter"] = g[0]
    if a.two_n or not a.adapter_glob: summ["train"] = D.train(lm, I, a)
    D._log(str(summ))

    def gen(ps, budget, bs):         # halves the batch when the GPU is full
        import torch
        out = []; i = 0
        while i < len(ps):
            try: out += lm.generate(ps[i:i + bs], max_new_tokens=budget, batch_size=bs, stop=lm.tok.eos_token); i += bs; continue
            except torch.cuda.OutOfMemoryError: assert bs > 1
            torch.cuda.empty_cache(); bs = max(1, bs // 2); D._log(f"out of memory, batch {bs}")
        return out

    def ev(name, qs, budget, starts=None):        # qs: (key, type, prompt, gold)
        L = [len(lm.tok(q[2]).input_ids) for q in qs]; o = sorted(range(len(qs)), key=lambda i: L[i]); outs = [None] * len(qs)
        pt = [lm.prompt([{"role": "user", "content": q[2] + ANS}]) for q in qs]; pt = [x + y for x, y in zip(pt, starts or [""] * len(pt))]; g = gen([pt[i] for i in o], 24 if a.fmt == "ans" else budget, a.bs if budget < 1500 else a.bs_long)
        for i, r in zip(o, g): outs[i] = r
        first = [parse_yes(r) for r in outs]; cue = {"local": "Numbers allow:", "paths": "Numbers allow:", "direct": "Use"}.get(a.fmt)       # an output that ends right after the numbers is continued with the opening words of the next line, the same rule for both formats
        C = [i for i in o if cue and first[i] is None and outs[i].strip().split("\n")[-1].startswith("Asked:") and qs[i][1] in ("ate", "ett")]
        for i, r in zip(C, gen([pt[i] + outs[i].strip() + "\n" + cue for i in C], budget, a.bs if budget < 1500 else a.bs_long)): outs[i] = outs[i].strip() + "\n" + cue + r
        D._log(f"{name}: {len(C)} outputs continued after the numbers")
        d = pd.DataFrame(dict(pred_first=first, continued=[i in set(C) for i in range(len(qs))], key=[q[0] for q in qs], qtype=[q[1] for q in qs], gold=[q[3] for q in qs], pred=[parse_yes(r) for r in outs], raw=outs)); d["ok"] = d.pred == d.gold; d.to_csv(f"{a.outdir}/items_{name}.csv.gz", index=False)
        s = dict(n=len(d), acc=float(d.ok.mean()), by_type=d.groupby("qtype").ok.mean().round(3).to_dict(), answered=float(d.pred.notna().mean()))
        if name in ("big", "small", "main", "hard", "check", "two"): k = len(d) // 2; ok = d.ok.to_numpy(); s["pair"] = float((ok[:k] & ok[k:]).mean())
        summ[name] = s; json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str); D._log(f"{name} {s}")
    if a.pairs_file:                 # Round 116: a sealed file instead of the development sets, opened only when the adapter reproduces its saved answers
        if not a.two_n:              # Round 122 trains the adapter further, so there is nothing saved to compare with
            P = twins(*EVAL["big"])[:10]; ev("check", [(p["id"] + k, p[k]["qtype"], p[k]["prompt"], p[k]["label"]) for k in "ab" for p in P], 2200)
            x, y = pd.read_csv(f"{a.outdir}/items_check.csv.gz"), pd.read_csv(one_file(a.saved_items)).set_index("key"); same = int((x.pred.fillna("") == y.loc[x.key, "pred"].fillna("").to_numpy()).sum()); D._log(f"check: {same} of {len(x)} answers as saved"); assert same >= a.check_min, "wrong adapter or setting"
        raw = open(one_file(a.pairs_file)).read(); assert hashlib.sha256(raw.encode()).hexdigest() == a.pairs_sha; R = [json.loads(l) for l in raw.splitlines()]
        if a.forced:
            for name in ("main", "hard"):
                for arm in ("own", "swap"): K = [(p, k) for k in "ab" for p in R if p["set"] == name]; ev(f"{arm}_{name}", [(p["id"] + k, p[k]["qtype"], p[k]["prompt"], p[k]["label"]) for p, k in K], 300, [written_start(p, k, a.fmt, arm == "swap") for p, k in K])
            return
        for name in a.sets.split(","): ev(name, [(p["id"] + k, p[k]["qtype"], p[k]["prompt"], p[k]["label"]) for k in "ab" for p in R if p["set"] == name and (name != "agree" or p[k]["rule"] == "back-door")], a.budget)
    if a.extra_file:                 # Round 117: further questions with their own answers, one set after the other
        raw = open(one_file(a.extra_file)).read(); assert hashlib.sha256(raw.encode()).hexdigest() == a.extra_sha; R = [json.loads(l) for l in raw.splitlines()]
        for name in dict.fromkeys(r["set"] for r in R): ev(name, [(r["key"], r["qtype"], r["prompt"], r["label"]) for r in R if r["set"] == name], 900)
    for name, v in ({} if a.pairs_file or a.cladder_from else EVAL).items():
        P = twins(*v)[:a.eval_n]; ev(name, [(p["id"] + k, p[k]["qtype"], p[k]["prompt"], p[k]["label"]) for k in "ab" for p in P if name != "agree" or p[k]["rule"] == "back-door"], 1300 if name == "small" else 2200)      # agree: only the questions that need an adjustment
    if not a.cladder_n: return
    rec = inputs()["llama"]; f = load("full_v1.5_default.csv"); f["id"] = f["id"].astype(str); f = f.set_index("id"); ids = list(rec); random.Random(115).shuffle(ids)
    ev("cladder", [(i, f.loc[i, "query_type"], f.loc[i, "prompt"], rec[i][2]) for i in ids[a.cladder_from:a.cladder_from + a.cladder_n]], 900)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--show", nargs="*", default=[])
    ap.add_argument("--model"); ap.add_argument("--outdir"); ap.add_argument("--fmt", choices=("local", "paths", "direct", "ans", "self")); ap.add_argument("--items_file", default="", help="Round 125: training items from a file, solutions the model wrote itself"); ap.add_argument("--items_sha", default=""); ap.add_argument("--mix_file", default="", help="Round 129: general conversations to mix in"); ap.add_argument("--mix_sha", default=""); ap.add_argument("--mix_n", type=int, default=2100); ap.add_argument("--n_train", type=int, default=1500); ap.add_argument("--n_methods", type=int, default=200); ap.add_argument("--header_n", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--lora_r", type=int, default=16); ap.add_argument("--max_len", type=int, default=2400); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_hours", type=float, default=1.8); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--two_n", type=int, default=0, help="Round 122: continue the adapter of adapter_glob on this many two-variable questions"); ap.add_argument("--two_file", default=""); ap.add_argument("--two_sha", default=""); ap.add_argument("--two_header", type=int, default=100); ap.add_argument("--replay_n", type=int, default=200); ap.add_argument("--budget", type=int, default=2200); ap.add_argument("--forced", action="store_true"); ap.add_argument("--device_map", default="auto"); ap.add_argument("--cladder_n", type=int, default=440); ap.add_argument("--adapter_glob", default="", help="evaluate a saved adapter instead of training"); ap.add_argument("--bs_long", type=int, default=10); ap.add_argument("--pairs_file", default=""); ap.add_argument("--sets", default="main,agree,hard"); ap.add_argument("--pairs_sha", default=""); ap.add_argument("--saved_items", default=""); ap.add_argument("--extra_file", default=""); ap.add_argument("--extra_sha", default=""); ap.add_argument("--methods_add", type=int, default=0, help="Round 117: more methods questions from another seed, so that the larger training set contains the smaller one"); ap.add_argument("--collider_n", type=int, default=0, help="Round 117: replace the collider_bias questions by this many balanced ones"); ap.add_argument("--check_min", type=int, default=17); ap.add_argument("--cladder_from", type=int, default=0); ap.add_argument("--eval_n", type=int, default=1000, help="for a smoke run")
    a = ap.parse_args()
    if a.outdir: main(a)
    else:
        I = selftest(a.seed + 1, a.n)
        for k in a.show: it = next(i for i in I if f"{i['qtype']}/{i['rule']}" == k); print("\n##", k, "\n" + it["prompt"], "\n-- local\n" + it["local"] + it["ans"], "\n-- direct\n" + it["direct"])
