"""Round 82 data: an engine-as-teacher generator of CLADDER-style causal questions on random graphs that are not the ten CLADDER graphs.

Every item is self-contained text (edges, stated probabilities, one question), a gold answer computed from the stated numbers by the
formula the graph licenses, and a derivation trace in the CLADDER reasoning format with an explicit identification step (back-door
paths, adjustment set). Distractor probabilities are always stated, so the stated numbers alone do not reveal the right formula: the
graph does. Query types: marginal, correlation, ate, backadj. Graphs: 4 or 5 observed variables, role-labelled X and Y, never
isomorphic (as role-labelled observed graphs) to a CLADDER graph, so every CLADDER graph is an unseen structure.
    python -m hgcd.synth --n 20 --seed 0     # prints items
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from typing import Dict, List, Optional, Tuple

import networkx as nx

from .causalengine2 import backdoor_valid

SYL = ["ri", "xe", "zu", "ph", "vo", "ka", "mi", "ne", "lo", "ta", "bu", "qi", "do", "fa", "gi", "wu", "ho", "ze", "ju", "ky"]
PLAIN = ["weather", "price", "income", "stress", "sleep", "diet", "exercise", "rent", "demand", "salary", "traffic", "noise", "fatigue", "mood",
         "wealth", "health", "pollution", "yield", "rainfall", "harvest", "tuition", "grades", "attendance", "bonus", "fitness"]


def _word(rng: random.Random) -> str:
    return "".join(rng.choice(SYL) for _ in range(rng.choice([2, 2, 3])))


def names(rng: random.Random, k: int, plain: bool) -> List[str]:
    out, pool = [], PLAIN[:]
    while len(out) < k:
        w = rng.choice(pool) if plain else _word(rng)
        if w not in out:
            out.append(w)
    return out


def _cladder_graphs() -> List[nx.DiGraph]:
    """Role-labelled observed subgraphs of the ten CLADDER graphs, from the gold specifications."""
    from .cladder import load
    from . import cladder4 as c4
    full = load("full_v1.5_default.csv")
    seen, out = set(), []
    for r in full.itertuples():
        if r.graph_id in seen:
            continue
        j = c4.demo_json4(r, full)
        if j is None:
            continue
        seen.add(r.graph_id)
        un = set(j.get("unobserved") or [])
        g = nx.DiGraph([tuple(e) for e in j["edges"] if len(e) == 2 and e[0] not in un and e[1] not in un])
        for v in ("X", "Y"):
            g.add_node(v)
        out.append(g)
    return out


_CL = None


def _role(g: nx.DiGraph) -> nx.DiGraph:
    h = nx.DiGraph(g)
    for v in h.nodes:
        h.nodes[v]["r"] = v if v in ("X", "Y") else "o"
    return h


def is_cladder_like(g: nx.DiGraph) -> bool:
    global _CL
    if _CL is None:
        _CL = [_role(c) for c in _cladder_graphs()]
    h = _role(g)
    nm = lambda a, b: a["r"] == b["r"]
    return any(nx.is_isomorphic(h, c, node_match=nm) for c in _CL)


def random_graph(rng: random.Random, n: int) -> Optional[nx.DiGraph]:
    nodes = ["X", "Y"] + [f"V{i}" for i in range(1, n - 1)]
    order = nodes[:]
    rng.shuffle(order)
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if rng.random() < 0.5:
                g.add_edge(a, b)
    if not nx.is_weakly_connected(g) or g.number_of_edges() > 6 or nx.has_path(g, "Y", "X"):   # Y never causes X, as in CLADDER
        return None
    return g


def backdoor_paths(g: nx.DiGraph, S: set) -> List[Tuple[List[str], bool]]:
    """Simple paths X ... Y in the skeleton that start with an arrow into X, with whether the set S blocks each."""
    und = g.to_undirected()
    res = []
    for p in nx.all_simple_paths(und, "X", "Y"):
        if not g.has_edge(p[1], "X"):
            continue
        blocked = False
        for i in range(1, len(p) - 1):
            a, m, b = p[i - 1], p[i], p[i + 1]
            collider = g.has_edge(a, m) and g.has_edge(b, m)
            if collider:
                if not (m in S or (nx.descendants(g, m) & S)):
                    blocked = True
            elif m in S:
                blocked = True
        res.append((p, blocked))
    return res


def fmt_path(g: nx.DiGraph, p: List[str]) -> str:
    s = p[0]
    for a, b in zip(p[:-1], p[1:]):
        s += "<-" + b if g.has_edge(b, a) else "->" + b
    return s


COMPOUND = False   # generator v3 wording switch; the Round 82 to 84 data were generated with False


def _pct(rng: random.Random) -> float:
    return rng.randint(3, 97) / 100


def _lab(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".") if abs(x) >= 0.005 else "0"


def make_item(rng: random.Random, qtype: Optional[str] = None, n_nodes: Optional[int] = None) -> Optional[dict]:
    qtype = qtype or rng.choice(["ate", "ate", "backadj", "backadj", "marginal", "correlation"])
    n = n_nodes or rng.choice([4, 5, 6] if COMPOUND else [4, 5])
    g = random_graph(rng, n)
    if g is None or is_cladder_like(g):
        return None
    plain = rng.random() < 0.4
    others = [v for v in g.nodes if v not in ("X", "Y")]
    nm = dict(zip(["X", "Y"] + others, names(rng, len(g.nodes), plain)))
    letters = ", ".join(f"{('V' + str(i + 2)) if False else v} = {nm[v]}" for v, i in zip(["X"] + others + ["Y"], range(len(g.nodes))))
    head = "Let " + "; ".join(f"{v} = {nm[v]}" for v in ["X"] + others + ["Y"]) + "."
    edges = sorted(g.edges)
    edge_line = ",".join(f"{a}->{b}" for a, b in edges)
    if COMPOUND:        # v3 wording: edges of one cause in one sentence ("A has a direct effect on B and C."), as CLADDER states them
        by = {}
        for a, b in edges:
            by.setdefault(a, []).append(nm[b])
        sents = []
        for a in by:
            t = by[a]
            lst = t[0] if len(t) == 1 else ", ".join(t[:-1]) + " and " + t[-1]
            sents.append((f"{nm[a].capitalize()} directly affects {lst}." if rng.random() < 0.25 else f"{nm[a].capitalize()} has a direct effect on {lst}."))
        story = ("Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal "
                 "relationships: " + " ".join(sents))
    else:
        story = ("Imagine a self-contained, hypothetical world with only the following conditions, and without any unmentioned factors or causal "
                 "relationships: " + " ".join(f"{nm[a].capitalize()} has a direct effect on {nm[b]}." for a, b in edges))
    cap = lambda s: s[0].upper() + s[1:]
    X, Y = nm["X"], nm["Y"]
    cond = lambda assign: " and ".join((f"{nm[v]}" if val else f"not {nm[v]}") if True else "" for v, val in assign)
    def given(assign):
        return "For those who are " + " and ".join(("" if val else "not ") + nm[v] if True else "" for v, val in assign) + ", "
    if qtype == "marginal":
        p_x, p_y0, p_y1 = _pct(rng), _pct(rng), _pct(rng)
        val = p_x * p_y1 + (1 - p_x) * p_y0
        if abs(val - 0.5) < 0.01:
            return None
        text = (f"{story} The overall probability of {X} is {round(p_x*100)}%. {given([('X', 0)])}the probability of {Y} is {round(p_y0*100)}%. "
                f"{given([('X', 1)])}the probability of {Y} is {round(p_y1*100)}%. Is {Y} more likely than not {Y} overall?")
        trace = (f"{head}\n{edge_line}\nP(Y)\nP(Y | X=1)*P(X=1) + P(Y | X=0)*P(X=0)\nP(X=1) = {_lab(p_x)}\nP(Y=1 | X=0) = {_lab(p_y0)}\n"
                 f"P(Y=1 | X=1) = {_lab(p_y1)}\n{_lab(p_x)}*{_lab(p_y1)} + {_lab(1-p_x)}*{_lab(p_y0)} = {_lab(val)}\n{_lab(val)} > 0.5")
        label = "yes" if val > 0.5 else "no"
    elif qtype == "correlation":
        px, a, b = _pct(rng), _pct(rng), _pct(rng)
        px = round(px, 2)
        a = round(min(a, 1 - px - 0.01) if 1 - px > 0.02 else a, 2)
        b = round(min(b, px - 0.01) if px > 0.02 else b, 2)
        a, b = max(a, 0.01), max(b, 0.01)
        val = b / px - a / (1 - px)
        if abs(val) < 0.02:
            return None
        larger = rng.random() < 0.5
        text = (f"{story} The overall probability of {X} is {round(px*100)}%. The probability of not {X} and {Y} is {round(a*100)}%. "
                f"The probability of {X} and {Y} is {round(b*100)}%. Is the chance of {Y} {'larger' if larger else 'smaller'} when observing {X}?")
        trace = (f"{head}\n{edge_line}\nP(Y | X)\nP(X = 1, Y = 1)/P(X = 1) - P(X = 0, Y = 1)/P(X = 0)\nP(X=1) = {_lab(px)}\n"
                 f"P(Y=1, X=0) = {_lab(a)}\nP(Y=1, X=1) = {_lab(b)}\n{_lab(b)}/{_lab(px)} - {_lab(a)}/{_lab(1-px)} = {_lab(val)}\n"
                 f"{_lab(val)} {'>' if val > 0 else '<'} 0")
        label = "yes" if ((val > 0) == larger) else "no"
    elif qtype == "backadj":
        cand = [v for v in others]
        if not cand:
            return None
        sv = rng.choice(cand)
        S = {sv}
        v1 = backdoor_valid(edges, "X", "Y", S)             # validity of the single-variable set (name kept for the aux features)
        v2 = backdoor_valid(edges, "X", "Y", set())
        set_first = rng.random() < 0.5                       # CLADDER states the adjusted method first or second
        m_set, m_gen = (1, 2) if set_first else (2, 1)
        ans = "yes" if (set_first and v1 and not v2) or ((not set_first) and v2 and not v1) or ((not set_first) and v1 and v2) else "no"
        if v1 and v2:
            ans = "yes" if not set_first else "no"           # both valid: the smaller set (the empty one) is more correct
        paths = backdoor_paths(g, S)
        desc_ok = not (S & nx.descendants(g, "X"))
        if (desc_ok and all(b for _, b in paths)) != v1:
            return None
        lines = [f"{fmt_path(g, p)}: {'blocked' if bl else 'open'} given {nm[sv]}" for p, bl in paths]
        paths0 = backdoor_paths(g, set())
        open0 = [fmt_path(g, p) for p, bl in paths0 if not bl]
        wording = rng.random() < 0.5
        case_by_case = (f"We look at how {X} correlates with {Y} case by case according to {nm[sv]}." if wording else
                        f"We look at this correlation case by case according to {nm[sv]}.")
        direct = f"We look directly at how {X} correlates with {Y} in general."
        mtxt = {m_set: case_by_case, m_gen: direct}
        text = (f"{story} Method 1: {mtxt[1]} Method 2: {mtxt[2]} To understand how {X} affects {Y}, is it more correct to use the Method 1 than Method 2?")
        vs = (f"{sv} is a descendant of X, so adjusting for it is not allowed." if not desc_ok else
              ("all back-door paths are blocked by " + sv + "." if v1 else "a back-door path stays open given " + sv + "."))
        v2s = ("no back-door path exists, so it is valid." if not paths0 else
               ("all back-door paths are blocked without adjustment, so it is valid." if v2 else f"open back-door paths without adjustment: {', '.join(open0)}, so it is not valid."))
        set_line = f"Method {m_set} adjusts for {sv}: " + ("; ".join(lines) if lines else "no back-door path") + f"; {vs}"
        gen_line = f"Method {m_gen} adjusts for nothing: {v2s}"
        first_line, second_line = (set_line, gen_line) if set_first else (gen_line, set_line)
        verdict = ("Method 1 is valid and Method 2 is not." if (ans == "yes" and not (v1 and v2) and set_first) else
                   "Method 1 is valid and Method 2 is not." if (ans == "yes" and not (v1 and v2) and not set_first) else
                   "Both are valid, the smaller set is more correct." if (v1 and v2) else "Method 1 is not more correct.")
        if v1 and v2:
            verdict += f" Method {m_gen} adjusts for nothing."
        trace = (f"{head}\n{edge_line}\nBack-door paths from X to Y: {', '.join(fmt_path(g, p) for p, _ in paths0) if paths0 else 'none'}\n"
                 f"{first_line}\n{second_line}\n{verdict}")
        label = ans
    else:   # ate
        if not nx.has_path(g, "X", "Y") or len(others) < 2:
            return None
        valid0 = backdoor_valid(edges, "X", "Y", set())
        Z = None
        if not valid0:
            nd = [v for v in others if v not in nx.descendants(g, "X")]
            for v in nd:
                if backdoor_valid(edges, "X", "Y", {v}):
                    Z = v
                    break
            else:
                return None
        # Three candidate formulas are always stated: no adjustment (two rows) and an adjustment block for each of two other variables.
        # Only the graph tells which one is right; the order of the blocks is random.
        blocks_nodes = ([Z] if Z else []) + [v for v in rng.sample(others, len(others)) if v != Z]
        blocks_nodes = blocks_nodes[:2]
        def rows():
            return {(x, z): _pct(rng) for x in (0, 1) for z in (0, 1)}
        p0, p1 = _pct(rng), _pct(rng)
        info = {"N": dict(p0=p0, p1=p1)}
        for v in blocks_nodes:
            info[v] = dict(pz=_pct(rng), r=rows())
        def adj(v):
            pz, r = info[v]["pz"], info[v]["r"]
            return (1 - pz) * (r[(1, 0)] - r[(0, 0)]) + pz * (r[(1, 1)] - r[(0, 1)])
        cand = {"N": p1 - p0, **{v: adj(v) for v in blocks_nodes}}
        val = cand[Z] if Z else cand["N"]
        wrong = [c for k, c in cand.items() if k != (Z or "N")]
        if abs(val) < 0.03 or all(abs(c) < 0.01 for c in wrong):
            return None
        if not any((c > 0) != (val > 0) for c in wrong):
            return None                     # the structure must matter: some wrong formula gives the other sign
        maj_correct = sum((c > 0) == (val > 0) for c in cand.values()) >= 2
        if rng.random() < (0.35 if maj_correct else 1.0) and False:
            return None
        P = []
        stmts = {}
        stmts["N"] = [f"{given([('X', 0)])}the probability of {Y} is {round(p0*100)}%.", f"{given([('X', 1)])}the probability of {Y} is {round(p1*100)}%."]
        P += [dict(event={'Y': 1}, given={'X': 0}, p=p0), dict(event={'Y': 1}, given={'X': 1}, p=p1)]
        for v in blocks_nodes:
            pz, r = info[v]["pz"], info[v]["r"]
            st = [f"The overall probability of {nm[v]} is {round(pz*100)}%."]
            P.append(dict(event={v: 1}, given={}, p=pz))
            for (x, z), pp in sorted(r.items(), key=lambda t: (t[0][1], t[0][0])):
                st.append(f"{given([('X', x), (v, z)])}the probability of {Y} is {round(pp*100)}%.")
                P.append(dict(event={'Y': 1}, given={'X': x, v: z}, p=pp))
            stmts[v] = st
        order = list(stmts)
        rng.shuffle(order)
        stmt = [t for k in order for t in stmts[k]]
        pp0 = backdoor_paths(g, set())
        if Z is None:
            ident_full = "P(Y=1|X=1) - P(Y=1|X=0)"
            adj_line = ("There is no back-door path, so no adjustment is needed." if not pp0 else
                        "Every back-door path is already blocked (by a collider), so no adjustment is needed.")
            num_lines = [f"P(Y=1 | X=0) = {_lab(p0)}", f"P(Y=1 | X=1) = {_lab(p1)}", f"{_lab(p1)} - {_lab(p0)} = {_lab(val)}"]
        else:
            r, pz = info[Z]["r"], info[Z]["pz"]
            ident_full = f"\\sum_{Z} P({Z}) [P(Y=1|X=1,{Z}) - P(Y=1|X=0,{Z})]"
            adj_line = f"Open back-door paths: {', '.join(fmt_path(g, p) for p, bl in pp0 if not bl)}. Adjust for {Z}, which blocks them and is not a descendant of X."
            num_lines = [f"P({Z}=1) = {_lab(pz)}"] + [f"P(Y=1 | X={x}, {Z}={z}) = {_lab(pp)}" for (x, z), pp in sorted(r.items(), key=lambda t: (t[0][1], t[0][0]))]
            num_lines.append(f"{_lab(1-pz)}*({_lab(r[(1,0)])} - {_lab(r[(0,0)])}) + {_lab(pz)}*({_lab(r[(1,1)])} - {_lab(r[(0,1)])}) = {_lab(val)}")
        for v in blocks_nodes:
            if v != Z:
                adj_line += (f" {v} is a descendant of X, so it is not adjusted for." if v in nx.descendants(g, "X") else f" {v} is not needed.")
        inc = rng.random() < 0.5
        q = f"Will {X} {'increase' if inc else 'decrease'} the chance of {Y}?"
        text = f"{story} " + " ".join(stmt) + f" {q}"
        trace = (f"{head}\n{edge_line}\nE[Y | do(X = 1)] - E[Y | do(X = 0)]\n{adj_line}\n{ident_full}\n" + "\n".join(num_lines) + f"\n{_lab(val)} {'>' if val > 0 else '<'} 0")
        label = "yes" if ((val > 0) == inc) else "no"
        spec = dict(variables={v: nm[v] for v in g.nodes}, edges=[list(e) for e in edges], unobserved=[], query='ate', treatment='X', outcome='Y',
                    condition=None, probabilities=P, threshold=0.0, yes_if='greater' if inc else 'less')
    # stable edge key for splitting by structure
    key = ",".join(f"{a}>{b}" for a, b in edges)
    L = locals()
    first = L.get("set_first")
    aux = [int(nx.has_path(g, "X", "Y")), int(any(not b for _, b in backdoor_paths(g, set()))),
           (int(not L["desc_ok"]) if qtype == "backadj" else -1), (int(L["v1"]) if qtype == "backadj" else -1),
           (int(L["Z"] is not None) if qtype == "ate" else -1)]
    return dict(prompt=text, trace=trace, label=label, qtype=qtype, graph=key, n_nodes=len(g.nodes), spec=L.get("spec"), aux=aux, order=first,
                vset=(int(L['v1']) if qtype == 'backadj' else None), vgen=(int(L['v2']) if qtype == 'backadj' else None))


QUOTA = {"ate": 0.35, "backadj": 0.35, "marginal": 0.15, "correlation": 0.15}


def generate(n: int, seed: int = 0, types: Optional[List[str]] = None) -> List[dict]:
    """Items with the quota of QUOTA per type and a balanced yes/no within each type (rejection on the running count)."""
    rng = random.Random(seed)
    types = types or list(QUOTA)
    w = [QUOTA[t] for t in types]
    tot = sum(w)
    cap = {t: int(round(n * QUOTA[t] / tot)) for t in types}
    cnt = {}
    out, tries = [], 0
    while len(out) < n and tries < n * 600:
        tries += 1
        t = rng.choices(types, weights=w)[0]
        if sum(v for (tt, _, _), v in cnt.items() if tt == t) >= cap[t]:
            continue
        it = make_item(rng, t)
        if not it:
            continue
        cell = (t, it["label"], it["order"])                 # backadj is balanced within each order of the two methods, so that the order alone says nothing
        ncell = 4 if t == "backadj" else 2
        if cnt.get(cell, 0) >= (cap[t] + ncell - 1) // ncell:
            continue
        cnt[cell] = cnt.get(cell, 0) + 1
        out.append(it)
    rng.shuffle(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for it in generate(a.n, a.seed):
        print("=" * 80, it["qtype"], it["graph"], "->", it["label"])
        print(it["prompt"]); print("--- trace:"); print(it["trace"])
