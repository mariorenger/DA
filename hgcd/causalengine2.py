"""Coverage extension of the general causal engine (Round 57 preparation): the two non-numeric CLadder query types.

Nothing here is specific to a story or to one of the CLadder graphs, and hgcd.causalengine is not modified, so every
answer of the Round 54 to 56 engine is unchanged (tools/cladder_gate2.py reruns the old gate to show it).

  backdoor adjustment   backdoor_valid(edges, X, Y, Z): the backdoor criterion of Pearl on the full graph (latent
                        variables included): no element of Z is a descendant of X, and Z d-separates X from Y in the
                        graph without the edges out of X. backadj_answer compares two candidate sets: Method 1 is more
                        correct than Method 2 when Method 1 is a valid adjustment set and Method 2 is not.
  deterministic         detcf_answer: a structural-equation evaluator for boolean equations (constants, not, and, or,
  counterfactuals       parentheses) under an intervention do(X = x) and observed values of exogenous variables; the
                        counterfactual outcome is computed by fixed-point evaluation; returns None when a variable the
                        outcome depends on stays undetermined (nothing is guessed).

The functions parse_gold_detcf and gold_backadj read the CLadder gold annotation for the CPU gate and the demonstrations
only (like causalengine.parse_gold); the method never sees them.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

_dsep = getattr(nx, "is_d_separator", None) or nx.d_separated


# ----------------------------------------------------------------------------- backdoor criterion

def backdoor_valid(edges: List[Tuple[str, str]], X: str, Y: str, Z: Iterable[str]) -> bool:
    g = nx.DiGraph([tuple(e) for e in edges])
    g.add_nodes_from([X, Y])
    Z = set(Z) - {X, Y}
    for z in Z:
        g.add_node(z)
    if Z & nx.descendants(g, X):
        return False
    g2 = g.copy()
    g2.remove_edges_from([(X, c) for c in list(g.successors(X))])
    return bool(_dsep(g2, {X}, {Y}, Z))


def backadj_answer(edges, X: str, Y: str, set1: Iterable[str], set2: Iterable[str], prefer_smaller: bool = True) -> Optional[str]:
    """Is it more correct to use Method 1 (adjust for set1) than Method 2 (adjust for set2). A valid set beats an invalid
    one; when both are valid and prefer_smaller, the smaller set is preferred (parsimony: adjusting for a variable that
    is not needed is not more correct). Strict rule (prefer_smaller False): yes only if set1 is valid and set2 is not."""
    try:
        set1, set2 = set(set1), set(set2)
        v1, v2 = backdoor_valid(edges, X, Y, set1), backdoor_valid(edges, X, Y, set2)
    except Exception:
        return None
    if v1 and v2 and prefer_smaller:
        return "yes" if len(set1) < len(set2) else "no"
    return "yes" if (v1 and not v2) else "no"


# ----------------------------------------------------------------------------- boolean structural equations

_TOK = re.compile(r"\s*(\(|\)|[A-Za-z_][A-Za-z0-9_]*|[01])")


def _tokens(s: str) -> List[str]:
    s, out, i = str(s).strip(), [], 0
    while i < len(s):
        m = _TOK.match(s, i)
        if not m:
            raise ValueError(f"bad token in {s!r} at {i}")
        out.append(m.group(1))
        i = m.end()
        while i < len(s) and s[i].isspace():
            i += 1
    return out


def parse_expr(s: str):
    """Expression tree: ('const', v) | ('var', name) | ('not', e) | ('and', [e..]) | ('or', [e..]); or binds weakest."""
    toks = _tokens(s)
    pos = [0]

    def peek():
        return toks[pos[0]].lower() if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def p_or():
        a = [p_and()]
        while peek() == "or":
            take()
            a.append(p_and())
        return a[0] if len(a) == 1 else ("or", a)

    def p_and():
        a = [p_not()]
        while peek() == "and":
            take()
            a.append(p_not())
        return a[0] if len(a) == 1 else ("and", a)

    def p_not():
        if peek() == "not":
            take()
            return ("not", p_not())
        return p_atom()

    def p_atom():
        t = peek()
        if t is None:
            raise ValueError("unexpected end")
        if t == "(":
            take()
            e = p_or()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return e
        tok = take()
        if tok in ("0", "1"):
            return ("const", int(tok))
        if tok.lower() in ("true", "false"):
            return ("const", int(tok.lower() == "true"))
        if tok.lower() in ("and", "or", ")"):
            raise ValueError(f"unexpected {tok}")
        return ("var", tok)

    e = p_or()
    if pos[0] != len(toks):
        raise ValueError(f"trailing tokens in {s!r}")
    return e


def _ev(e, val: Dict[str, int]) -> Optional[int]:
    k = e[0]
    if k == "const":
        return e[1]
    if k == "var":
        return val.get(e[1])
    if k == "not":
        a = _ev(e[1], val)
        return None if a is None else 1 - a
    xs = [_ev(x, val) for x in e[1]]
    if k == "and":
        if 0 in xs:
            return 0
        return None if None in xs else 1
    if 1 in xs:                                         # or
        return 1
    return None if None in xs else 0


def evaluate_scm(equations: Dict[str, str], do: Dict[str, int], evidence: Dict[str, int]) -> Dict[str, Optional[int]]:
    """Values of all variables in the submodel M_do: do overrides equations; evidence fixes variables without an equation
    (exogenous background). An equation for an evidence variable that is not intervened on is kept (its value is then
    implied by the model), and evidence is used only where the equation leaves the variable undetermined."""
    eqs = {str(k): parse_expr(v) for k, v in (equations or {}).items()}
    val: Dict[str, Optional[int]] = {k: int(v) for k, v in (do or {}).items()}
    for k, v in (evidence or {}).items():
        if k not in val and k not in eqs:
            val[k] = int(v)
    for _ in range(len(eqs) + 2):                       # fixed point; acyclic systems settle within |eqs| passes
        changed = False
        for k, e in eqs.items():
            if k in (do or {}) or val.get(k) is not None:
                continue
            r = _ev(e, val)
            if r is not None:
                val[k] = r
                changed = True
        if not changed:
            break
    for k, v in (evidence or {}).items():               # evidence on an endogenous variable that stayed undetermined
        if val.get(k) is None and k not in (do or {}):
            val[k] = int(v)
            for _ in range(len(eqs) + 2):
                ch = False
                for kk, e in eqs.items():
                    if kk in (do or {}) or val.get(kk) is not None:
                        continue
                    r = _ev(e, val)
                    if r is not None:
                        val[kk] = r
                        ch = True
                if not ch:
                    break
    return val


def equations_consistent(edges, equations: Dict[str, str]) -> bool:
    """Every variable in the equation of V is a parent of V in the stated graph (a check on a translation or annotation)."""
    par: Dict[str, set] = {}
    for a, b in edges:
        par.setdefault(b, set()).add(a)

    def vars_of(e):
        if e[0] == "var":
            return {e[1]}
        if e[0] == "const":
            return set()
        if e[0] == "not":
            return vars_of(e[1])
        return set().union(*[vars_of(x) for x in e[1]])
    try:
        return all(vars_of(parse_expr(v)) <= par.get(k, set()) for k, v in (equations or {}).items())
    except Exception:
        return False


def detcf_answer(equations: Dict[str, str], do: Dict[str, int], evidence: Dict[str, int], outcome: str,
                 target: int) -> Optional[str]:
    """Would the outcome take the value target under do. None when the outcome is undetermined or the input malformed."""
    try:
        y = evaluate_scm(equations, do, evidence).get(outcome)
    except Exception:
        return None
    if y is None:
        return None
    return "yes" if int(y) == int(target) else "no"


# ----------------------------------------------------------------------------- gold annotation (gate and demonstrations only)

_CF = re.compile(r"^([A-Z][0-9]*)_\{([A-Z][0-9]*)=([01])\}\s*=\s*([01])\s*\|\s*(.*)$")


def parse_gold_detcf(reasoning: str):
    """CLadder gold reasoning of a det-counterfactual item -> edges, equations, do, evidence, outcome, target, gold truth."""
    lines = [l.strip() for l in str(reasoning).strip().split("\n") if l.strip()]
    edges = [tuple(e.split("->")) for e in lines[1].split(",") if "->" in e]
    m = _CF.match(lines[2])
    if not m:
        return None
    outcome, X, x, y, ev = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)
    evidence = {a: int(b) for a, b in re.findall(r"([A-Z][0-9]*)\s*=\s*([01])", ev)}
    eqs = {}
    for l in lines[4:-2]:
        mm = re.match(r"^([A-Z][0-9]*)\s*=\s*(.+)$", l)
        if mm and mm.group(1) not in evidence:
            eqs[mm.group(1)] = mm.group(2)
    truth = lines[-1].strip()
    return dict(edges=edges, equations=eqs, do={X: x}, evidence=evidence, outcome=outcome, target=y,
                truth=("yes" if truth == "1" else "no" if truth == "0" else None))


def _names(reasoning: str) -> Dict[str, str]:
    first = str(reasoning).strip().split("\n")[0]
    return {k: v.strip() for k, v in re.findall(r"([A-Z][0-9]*)\s*=\s*([^;]+?)(?:;|\.$|$)", first)}


_METH = re.compile(r"Method ([12]): (.*?)\.(?= Method| To understand|$)")


def backadj_sets_from_prompt(prompt: str, names: Dict[str, str]):
    """Gold sets of the two methods from the CLadder template text (gate only): in general means the empty set; case by
    case according to A and B names a set of variables by their descriptions."""
    rev = {v.lower(): k for k, v in names.items()}
    out, unmatched = {}, 0
    for k, body in _METH.findall(prompt):
        if "in general" in body and "according to" not in body:
            out[int(k)] = []
            continue
        m = re.search(r"according to (.*)$", body)
        if not m:
            return None, 1
        parts = [p.strip().lower() for p in re.split(r",\s*|\s+and\s+", m.group(1)) if p.strip()]
        s = []
        for p in parts:
            if p in rev:
                s.append(rev[p])
            else:
                unmatched += 1
        out[int(k)] = s
    if set(out) != {1, 2}:
        return None, unmatched + 1
    return (out[1], out[2]), unmatched


def gold_backadj(row, siblings):
    """Graph and variable letters of a backadj item from a sibling item of the same story and graph with gold reasoning."""
    edges, names = None, None
    for _, s in siblings.iterrows():
        if isinstance(s.reasoning, str) and "->" in s.reasoning:
            lines = s.reasoning.strip().split("\n")
            names = _names(s.reasoning)
            edges = [tuple(e.split("->")) for e in lines[1].split(",") if "->" in e]
            break
    if edges is None:
        return None
    sets, unmatched = backadj_sets_from_prompt(row.prompt, names)
    if sets is None or unmatched:
        return None
    return dict(edges=edges, names=names, set1=sets[0], set2=sets[1])
