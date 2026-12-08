"""A general causal engine for binary causal models given as text (Round 54 gate and method).

Input: a graph (directed edges; variables flagged latent), a query type with treatment X and outcome Y, and a table of the
probabilities stated in the problem. No code is specific to a story or to one of the ten CLadder graphs:
  identification   y0 (ID algorithm) for E[Y | do(X)] on the mixed graph (latents become bidirected edges); if not
                   identifiable and an instrument exists, the Wald ratio;
  counterfactuals  NDE, NIE, ETT by the mediation and effect-of-treatment-on-the-treated formulas with the pre-treatment
                   adjustment set Z = observed non-descendants of X among the parents of X, of the mediators and of Y;
  evaluation       a probability oracle over the stated table: direct lookup, complement, dropping conditioning variables
                   that are d-separated from the target, ratio of joints, and marginalisation over parents (depth bounded).
"""

from __future__ import annotations

import itertools
import re
from typing import Dict, FrozenSet, List, Optional, Tuple

import networkx as nx

Key = Tuple[FrozenSet[Tuple[str, int]], FrozenSet[Tuple[str, int]]]      # (event, condition)


class Oracle:
    def __init__(self, dag: nx.DiGraph, observed: List[str], table: Dict[Key, float]):
        self.g, self.obs, self.t = dag, set(observed), dict(table)
        self.cache: Dict[Key, Optional[float]] = {}

    def _dsep(self, a: str, b: str, given: set) -> bool:
        f = getattr(nx, "is_d_separator", None) or nx.d_separated
        return f(self.g, {a}, {b}, set(given))

    def p(self, event: Dict[str, int], cond: Dict[str, int], depth: int = 0) -> Optional[float]:
        key = (frozenset(event.items()), frozenset(cond.items()))
        if key in self.cache:
            return self.cache[key]
        self.cache[key] = None                       # guard against cycles
        v = self._p(event, cond, depth)
        self.cache[key] = v
        return v

    def _p(self, event, cond, depth):
        if not event:
            return 1.0
        if any(k in cond and cond[k] != v for k, v in event.items()):
            return 0.0
        event = {k: v for k, v in event.items() if k not in cond}
        if not event:
            return 1.0
        key = (frozenset(event.items()), frozenset(cond.items()))
        if key in self.t:
            return self.t[key]
        if len(event) == 1:
            (a, va), = event.items()
            comp = (frozenset({(a, 1 - va)}), frozenset(cond.items()))
            if comp in self.t:
                return 1 - self.t[comp]
            for c in list(cond):                     # drop a conditioning variable d-separated from a
                rest = {k: v for k, v in cond.items() if k != c}
                if self._dsep(a, c, set(rest)):
                    r = self.p(event, rest, depth)
                    if r is not None:
                        return r
        else:                                        # chain rule P(A, B | C) = P(A | B, C) P(B | C)
            items = sorted(event.items())
            for i in range(len(items)):
                a = dict([items[i]])
                b = dict(items[:i] + items[i + 1:])
                r1, r2 = self.p(a, {**cond, **b}, depth), self.p(b, cond, depth)
                if r1 is not None and r2 is not None:
                    return r1 * r2
        if cond:                                     # ratio of joints P(A | C) = P(A, C) / P(C)
            j, m = self.p({**event, **cond}, {}, depth + 1) if depth < 3 else None, None
            if j is not None:
                m = self.p(dict(cond), {}, depth + 1)
                if m:
                    return j / m
        if depth < 4 and len(event) == 1:            # marginalise over a parent not yet conditioned on
            (a, va), = event.items()
            par = sorted(self.g.predecessors(a))
            others = sorted(v for v in self.obs if v not in par and v != a)
            for u in par + others:
                if u in cond or u not in self.obs:
                    continue
                tot, ok = 0.0, True
                for uv in (0, 1):
                    r1 = self.p(event, {**cond, u: uv}, depth + 1)
                    r2 = self.p({u: uv}, cond, depth + 1)
                    if r1 is None or r2 is None:
                        ok = False
                        break
                    tot += r1 * r2
                if ok:
                    return tot
        return None


def mixed_graph(edges: List[Tuple[str, str]], latent: set):
    from y0.graph import NxMixedGraph
    directed = [(a, b) for a, b in edges if a not in latent and b not in latent]
    undirected = []
    for u in latent:
        ch = [b for a, b in edges if a == u]
        undirected += list(itertools.combinations(sorted(ch), 2))
    nodes = {x for e in edges for x in e} - latent
    g = NxMixedGraph.from_edges(directed=directed, undirected=undirected)
    for n in nodes:
        if n not in g.directed.nodes:
            g.directed.add_node(n)
            g.undirected.add_node(n)
    return g


def eval_y0(expr, orc: Oracle, assign: Dict[str, int]) -> Optional[float]:
    """Evaluate a y0 expression (Sum, Product, Fraction, Probability) over binary variables."""
    from y0.dsl import Fraction, Probability, Product, Sum
    if isinstance(expr, Probability):
        dist = expr.distribution
        ev, co = {}, {}
        for v in dist.children:
            nm = v.name
            ev[nm] = assign[nm]
        for v in dist.parents:
            co[v.name] = assign[v.name]
        return orc.p(ev, co)
    if isinstance(expr, Product):
        r = 1.0
        for e in expr.expressions:
            x = eval_y0(e, orc, assign)
            if x is None:
                return None
            r *= x
        return r
    if isinstance(expr, Sum):
        tot = 0.0
        rng = [v.name for v in expr.ranges]
        for vals in itertools.product((0, 1), repeat=len(rng)):
            x = eval_y0(expr.expression, orc, {**assign, **dict(zip(rng, vals))})
            if x is None:
                return None
            tot += x
        return tot
    if isinstance(expr, Fraction):
        a, b = eval_y0(expr.numerator, orc, assign), eval_y0(expr.denominator, orc, assign)
        return None if a is None or not b else a / b
    return None


def _do(gm, orc, X, Y, x) -> Optional[float]:
    from y0.algorithm.identify import identify_outcomes
    from y0.dsl import Variable
    try:
        e = identify_outcomes(gm, treatments={Variable(X)}, outcomes={Variable(Y)})
    except Exception:
        e = None
    if e is None:
        return None
    return eval_y0(e, orc, {X: x, Y: 1})


def answer(edges: List[Tuple[str, str]], latent: set, qtype: str, X: str, Y: str, table: Dict[Key, float],
           cond_var: Optional[str] = None) -> Optional[float]:
    dag = nx.DiGraph(edges)
    for n in (X, Y):
        dag.add_node(n)
    obs = [n for n in dag.nodes if n not in latent]
    orc = Oracle(dag, obs, table)
    E = lambda x, extra={}: orc.p({Y: 1}, {X: x, **extra})
    desc = nx.descendants(dag, X)
    if qtype == "marginal":
        return orc.p({Y: 1}, {})
    if qtype == "correlation":
        a, b = E(1), E(0)
        return None if a is None or b is None else a - b
    if qtype in ("exp_away", "collider_bias"):
        c = cond_var
        if c is None:
            return None
        a = orc.p({Y: 1}, {X: 1, c: 1})
        b = orc.p({Y: 1}, {X: 0, c: 1}) if qtype == "collider_bias" else orc.p({Y: 1}, {c: 1})
        return None if a is None or b is None else a - b
    if qtype in ("ate", "ett", "nde", "nie", "collider_bias") and not nx.has_path(dag, X, Y):
        return 0.0                                     # no directed path: every causal effect of X on Y is zero
    stated = {v for (ev, co) in table for v, _ in list(ev) + list(co)}
    unmeasured = {v for v in obs if v not in stated and v not in (X, Y)}
    mediators = sorted(m for m in desc if m != Y and m in obs and nx.has_path(dag, m, Y))
    cands = sorted(v for v in obs if v not in (X, Y) and v not in desc)
    latent_conf = any(l in latent for l in dag.nodes)
    dsep = getattr(nx, "is_d_separator", None) or nx.d_separated

    def backdoor_ok(T, Z, outcome):
        g2 = dag.copy()
        g2.remove_edges_from([(T, c) for c in list(dag.successors(T))])
        return dsep(g2, {T}, {outcome}, set(Z))

    def subsets(pool):
        for k in range(len(pool) + 1):
            for Z in itertools.combinations(pool, k):
                yield list(Z)

    def adjusted(weight_cond):
        """Sum_z P(z | weight_cond) [E(Y | x1, z) - E(Y | x0, z)] over the first valid backdoor set that evaluates."""
        for Z in subsets(cands):
            if latent_conf and any(dag.has_edge(l, X) for l in latent):
                break
            if not backdoor_ok(X, Z, Y):
                continue
            tot, good = 0.0, True
            for zs in itertools.product((0, 1), repeat=len(Z)):
                zd = dict(zip(Z, zs))
                pz, a, b = orc.p(zd, dict(weight_cond)), E(1, zd), E(0, zd)
                if None in (pz, a, b):
                    good = False
                    break
                tot += pz * (a - b)
            if good:
                return tot
        return None

    if qtype == "ate":
        v = adjusted({})
        if v is not None:
            return v
        if latent_conf or unmeasured:                  # variables with no stated probability are treated as latent
            lat = set(latent) | unmeasured
            gm = mixed_graph(edges, lat)
            orc = Oracle(dag, [n for n in dag.nodes if n not in lat], table)
            a, b = _do(gm, orc, X, Y, 1), _do(gm, orc, X, Y, 0)
            if a is not None and b is not None:
                return a - b
            for iv in obs:                             # instrument: affects X, no other path to Y
                if iv in (X, Y) or not dag.has_edge(iv, X):
                    continue
                d2 = dag.copy()
                d2.remove_edge(iv, X)
                if nx.has_path(d2, iv, Y):
                    continue
                py = [orc.p({Y: 1}, {iv: k}) for k in (1, 0)]
                px = [orc.p({X: 1}, {iv: k}) for k in (1, 0)]
                if None not in py + px and px[0] != px[1]:
                    return (py[0] - py[1]) / (px[0] - px[1])
        return None
    if qtype == "ett":
        return adjusted({X: 1})
    if qtype in ("nde", "nie"):
        if not dag.has_edge(X, Y):                              # no direct edge: NDE = 0, NIE = total effect
            return 0.0 if qtype == "nde" else answer(edges, latent, "ate", X, Y, table)
        M = mediators
        for Z in subsets(cands):
            if not backdoor_ok(X, Z, Y) or not all(backdoor_ok(X, Z, m) for m in M):
                continue
            g3 = dag.copy()
            for m in M:
                g3.remove_edges_from([(m, c) for c in list(dag.successors(m))])
            if not all(dsep(g3, {m}, {Y}, set(Z) | {X}) for m in M):
                continue
            tot, good = 0.0, True
            for zs in itertools.product((0, 1), repeat=len(Z)):
                zd = dict(zip(Z, zs))
                pz = orc.p(zd, {})
                if pz is None:
                    good = False
                    break
                for ms in itertools.product((0, 1), repeat=len(M)):
                    md = dict(zip(M, ms))
                    pm0, pm1 = orc.p(md, {X: 0, **zd}), orc.p(md, {X: 1, **zd})
                    y1, y0 = orc.p({Y: 1}, {X: 1, **md, **zd}), orc.p({Y: 1}, {X: 0, **md, **zd})
                    need = (pm0, y1, y0) if qtype == "nde" else (pm0, pm1, y0)
                    if None in need:
                        good = False
                        break
                    tot += pz * (pm0 * (y1 - y0) if qtype == "nde" else (pm1 - pm0) * y0)
                if not good:
                    break
            if good:
                return tot
        return None
    return None


# ----------------------------------------------------------------------------- parsing the CLadder gold reasoning (gate only)

PROB = re.compile(r"^P\((.+?)\)\s*=\s*([0-9.]+)$")


def _assign(s: str) -> Dict[str, int]:
    out = {}
    for part in s.split(","):
        part = part.strip()
        m = re.match(r"([A-Za-z0-9]+)\s*=\s*([01])", part)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def parse_gold(reasoning: str):
    lines = [l.strip() for l in reasoning.strip().split("\n") if l.strip()]
    names = dict(re.findall(r"([A-Z][0-9]*)\s*=\s*([^;]+?)(?:;|\.$|$)", lines[0]))
    latent = {k for k, v in names.items() if "unobserved" in v}
    edges = [tuple(e.split("->")) for e in lines[1].split(",") if "->" in e]
    table = {}
    for l in lines:
        m = PROB.match(l.replace("P(Y=1|", "P(Y=1 |"))
        if not m:
            continue
        body, val = m.group(1), float(m.group(2))
        body = body.replace("=1=1", "=1").replace("=0=1", "=0")      # CLadder writes P(X=1=1) for P(X=1)
        if "|" in body:
            ev, co = body.split("|", 1)
        else:
            ev, co = body, ""
        table[(frozenset(_assign(ev).items()), frozenset(_assign(co).items()))] = val
    m = re.search(r"=\s*(-?[0-9.]+)\s*$", lines[-2])
    gold_val = float(m.group(1)) if m else None
    return edges, latent, table, gold_val
