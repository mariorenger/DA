"""Text answer layer: a deterministic account of the engine's computation, written from the formal specification.

The engine of hgcd/causalengine.py returns a number (or a verdict); this module turns the specification and that number into the
text a user of a question answering system reads: the graph in words, the quantity asked, how it is identified, the value and the
conclusion. No language model is involved, so the text cannot disagree with the engine. The language model of the pipeline may
rephrase it, but the verdict line is fixed by the engine."""

from __future__ import annotations

from typing import Optional

import networkx as nx

from .causalengine import answer
from .cladder import threshold, to_table
from .cladder3 import NONNUM, engine3

QUANT = dict(
    marginal="the overall probability of {Y}",
    correlation="the association between {X} and {Y}, P({Y}=1 | {X}=1) - P({Y}=1 | {X}=0)",
    ate="the average causal effect of {X} on {Y}, E[{Y} | do({X}=1)] - E[{Y} | do({X}=0)]",
    ett="the effect of {X} on {Y} among those who actually have {X}=1",
    nde="the natural direct effect of {X} on {Y} (the part not passing through a mediator)",
    nie="the natural indirect effect of {X} on {Y} (the part passing through a mediator)",
    exp_away="how {Y} changes with {X} among units selected on {C}",
    collider_bias="the effect of {X} on {Y} when units are selected on {C}",
)


def _graph_words(j) -> str:
    nm = {k: v for k, v in (j.get("variables") or {}).items()}
    nm = lambda v, _n=nm: _n.get(v, v)
    parts = [f"{nm(a)} affects {nm(b)}" for a, b in j["edges"] if len(j["edges"][0]) == 2]
    return "; ".join(parts) if parts else "no causal arrows are stated"


def explain(j: dict) -> Optional[dict]:
    """Returns dict(verdict, text, value) or None when the engine abstains."""
    q = j.get("query")
    verdict = engine3(j) if q in NONNUM else None
    value = None
    if q not in NONNUM:
        j = dict(j)
        j["threshold"] = threshold(q)
        edges = [tuple(map(str, e)) for e in j["edges"] if len(e) == 2]
        try:
            value = answer(edges, set(j.get("unobserved") or []), q, j.get("treatment", "X"), j.get("outcome", "Y"),
                           to_table(j.get("probabilities")), j.get("condition"))
        except Exception:                                      # noqa: BLE001
            value = None
        if value is None:
            return None
        big = value > j["threshold"]
        verdict = "yes" if big == (j.get("yes_if", "greater") == "greater") else "no"
    if verdict is None:
        return None
    nm = j.get("variables") or {}
    X, Y, C = j.get("treatment", "X"), j.get("outcome", "Y"), j.get("condition")
    N = lambda v: nm.get(v, v)
    dag = nx.DiGraph([tuple(e) for e in j["edges"] if len(e) == 2])
    dag.add_nodes_from([X, Y])
    lines = [f"Causal structure: {_graph_words(j)}."]
    if q in QUANT:
        lines.append("Quantity asked: " + QUANT[q].format(X=N(X), Y=N(Y), C=N(C) if C else "the selection variable") + ".")
        conf = sorted(set(nx.ancestors(dag, X)) & set(nx.ancestors(dag, Y)))
        med = sorted(m for m in nx.descendants(dag, X) if m != Y and nx.has_path(dag, m, Y))
        if q in ("ate", "ett", "nde", "nie", "correlation"):
            if conf and q != "correlation":
                lines.append(f"Confounders of {N(X)} and {N(Y)}: {', '.join(map(N, conf))}; the engine adjusts for them where the data allow.")
            if med and q in ("nde", "nie", "ate"):
                lines.append(f"Mediators on the path from {N(X)} to {N(Y)}: {', '.join(map(N, med))}.")
            if q != "correlation" and not nx.has_path(dag, X, Y):
                lines.append(f"There is no directed path from {N(X)} to {N(Y)}, so the causal effect is zero.")
        lines.append(f"Computed value: {value:+.3f}.")
        direction = "greater" if j.get("yes_if", "greater") == "greater" else "less"
        lines.append(f"The question is answered yes when this value is {direction} than 0.")
    elif q == "backadj":
        lines.append(f"Adjustment sets offered: {{{', '.join(map(N, j.get('adjust1') or [])) or 'none'}}} and "
                     f"{{{', '.join(map(N, j.get('adjust2') or [])) or 'none'}}}; each is tested against the back-door criterion.")
    else:
        lines.append("The counterfactual is solved from the structural equations given the evidence and the intervention.")
    lines.append(f"Answer: {verdict}.")
    return dict(verdict=verdict, text="\n".join(lines), value=value)
