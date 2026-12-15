"""engine5 = engine4 (principled identification) plus a flagged convention layer for three CLadder estimand families that the
identification algorithm abstains on because the stated numbers do not identify them in the strict sense:

  ett, graph without a direct X to Y edge and with a mediator (front-door shape):  P(Y | X=1) - sum_m P(Y | X=1, m) P(m | X=0)
  ett, confounded graph where P(z | X=1) is not stated:                           sum_z P(z) [P(Y | X=1, z) - P(Y | X=0, z)]
  nde, nie, a covariate z of the mediator that is not conditioned on in the Y term (CLadder's mediation template):
        nde = sum_{z,m} P(z) P(m | X=0, z) [P(Y | X=1, m) - P(Y | X=0, m)];  nie = sum_{z,m} P(z) P(Y | X=0, m) [P(m | X=1, z) - P(m | X=0, z)]

Pool agreement with the gold labels (5491 items, no model): ett confounding 110/111, ett front-door 106/106, nde 73/76, nie 79/80.
Every answer carries its mode, 'principled' or 'convention', and reports must give the two separately: the convention layer encodes how
CLadder defines these quantities and is not a general identification result.
"""
from __future__ import annotations

import itertools
from typing import Optional, Tuple

import networkx as nx

from .cladder import threshold, to_table
from .causalengine import Oracle


def _convention_value(j: dict) -> Optional[float]:
    q = j.get("query")
    edges = [tuple(map(str, e)) for e in j["edges"] if len(e) == 2]
    X, Y = str(j.get("treatment", "X")), str(j.get("outcome", "Y"))
    dag = nx.DiGraph(edges)
    dag.add_nodes_from([X, Y])
    orc = Oracle(dag, list(dag.nodes), to_table(j.get("probabilities")))
    desc = nx.descendants(dag, X)
    others = [v for v in dag.nodes if v not in (X, Y)]
    M = sorted(m for m in desc if m != Y and nx.has_path(dag, m, Y))

    def pr(ev, given):
        return orc.p(ev, given)

    def tot(vars_, fn):
        s = 0.0
        for vs in itertools.product((0, 1), repeat=len(vars_)):
            t = fn(dict(zip(vars_, vs)))
            if t is None:
                return None
            s += t
        return s

    if q == "ett":
        if not dag.has_edge(X, Y) and M:
            def term(m):
                a, b = pr({Y: 1}, {X: 1, **m}), pr(m, {X: 0})
                return None if a is None or b is None else a * b
            r = tot(M, term)
            p1 = pr({Y: 1}, {X: 1})
            return None if r is None or p1 is None else p1 - r
        Z = [v for v in others if v not in desc and (nx.has_path(dag, v, Y) or nx.has_path(dag, v, X))]

        def term(z):
            pz, a, b = pr(z, {}), pr({Y: 1}, {X: 1, **z}), pr({Y: 1}, {X: 0, **z})
            return None if None in (pz, a, b) else pz * (a - b)
        return tot(Z, term)
    if q in ("nde", "nie"):
        if not M:
            return None
        Z = [v for v in others if v not in desc and any(dag.has_edge(v, m) for m in M)]

        def term(zm):
            z = {k: v for k, v in zm.items() if k in Z}
            m = {k: v for k, v in zm.items() if k in M}
            pz = pr(z, {}) if z else 1.0
            y1, y0 = pr({Y: 1}, {X: 1, **m}), pr({Y: 1}, {X: 0, **m})
            pm0, pm1 = pr(m, {X: 0, **z}), pr(m, {X: 1, **z})
            need = (pz, pm0, y1, y0) if q == "nde" else (pz, pm0, pm1, y0)
            if None in need:
                return None
            return pz * (pm0 * (y1 - y0) if q == "nde" else (pm1 - pm0) * y0)
        return tot(Z + M, term)
    return None


def convention_answer(j: Optional[dict]) -> Optional[str]:
    """Answer from the convention layer alone (None when it does not apply); the caller has already tried the principled engine."""
    if not isinstance(j, dict) or j.get("query") not in ("ett", "nde", "nie") or j.get("yes_if") not in ("greater", "less"):
        return None
    try:
        v = _convention_value(j)
    except Exception:                                                  # noqa: BLE001
        return None
    if v is None:
        return None
    big = v > threshold(j["query"])
    return "yes" if big == (j["yes_if"] == "greater") else "no"


def answer5(j: Optional[dict]) -> Tuple[Optional[str], Optional[str]]:
    """(answer, mode); mode is 'principled', 'convention' or None when the engine abstains."""
    from .cladder4 import run_engine
    a = run_engine(j)
    if a is not None:
        return a, "principled"
    c = convention_answer(j)
    return (c, "convention") if c is not None else (None, None)
