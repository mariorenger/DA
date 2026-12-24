"""Gate 2, CPU: the derivation code used for training (hgcd.alltrace: identify, compute) applied to every CLADDER question and compared with the label.
The graph and the number table are read from CLADDER's own annotation; the formula, the arithmetic and the direction asked are not.
Usage: python3 tools/gate2_labels.py"""
import collections, re, sys; sys.path.insert(0, ".")
import networkx as nx
from hgcd.alltrace import compute, identify
from hgcd.cladder import load
from tools.gate2_formulas import table

UP = {"ate": r"\bincrease\b", "nde": r"\bpositively\b", "nie": r"\bpositively\b", "marginal": r"\bmore likely\b", "correlation": r"\b(larger|higher)\b", "exp_away": r"\bincrease\b", "ett": r"\bless likely\b"}
DOWN = {"ate": r"\bdecrease\b", "nde": r"\bnegatively\b", "nie": r"\bnegatively\b", "marginal": r"\bless likely\b", "correlation": r"\b(smaller|lower)\b", "exp_away": r"\bdecrease\b", "ett": r"\bmore likely\b"}


def solve(q, r, prompt):
    """(state, answer) for one question."""
    L = [x for x in r.split("\n") if x.strip()]; g = nx.DiGraph(re.findall(r"(\w+)->(\w+)", L[1])); T = {(e, frozenset(c)): p for (e, c), p in table(r).items()}
    ask = [s for s in re.split(r"(?<=[.?])\s+", prompt.strip()) if s.endswith("?")][-1]; hid = [v for v, n in re.findall(r"(\w+) = ([^;.]+)", L[0]) if re.search(re.escape(n.strip()) + r" is unobserved", prompt, re.I)]
    if q == "collider_bias": aff = nx.has_path(g, "X", "Y"); return "ok", "yes" if aff != ("not affect" in ask) else "no"
    up = bool(re.search(UP[q], ask)); assert up != bool(re.search(DOWN[q], ask)), ask
    P = lambda v, **c: T[v, frozenset(c.items())]; V = [v for v in g if v not in ("X", "Y")]
    if q == "marginal": v = P("X") * P("Y", X=1) + (1 - P("X")) * P("Y", X=0) - .5
    elif q == "exp_away": v = P("Y", X=1, V3=1) - P("Y", X=0, V3=1)
    elif q == "correlation":
        a = {k: float(x) for k, x in re.findall(r"^P\((X=1|Y=1, X=0|Y=1, X=1)=1\) = ([\d.]+)$", r, re.M)}; v = a["Y=1, X=1"] / a["X=1"] - a["Y=1, X=0"] / (1 - a["X=1"])
    else:
        _, rl, z = identify(q, g, ["X"] + sorted(V) + ["Y"], T, tuple(hid))
        if rl is None: return "no formula", None
        v = compute(q, rl, z, T, [])
        if v != v: return "division by zero", None
    return ("near zero" if abs(v) < .02 else "ok"), "yes" if (v > 0) == up else "no"


if __name__ == "__main__":
    f = load("full_v1.5_default.csv"); C = collections.defaultdict(collections.Counter); bad = []
    for q, gid, r, p, y in zip(f.query_type, f.graph_id, f.reasoning.fillna("").astype(str), f.prompt, f.label):
        if q in ("backadj", "det-counterfactual"): continue
        try: s, a = solve(q, r, p)
        except (KeyError, IndexError, AssertionError, ZeroDivisionError) as e: s, a = f"not read: {type(e).__name__}", None
        C[q, gid][s + ("" if a is None else ", right" if a == y else ", wrong")] += 1
        if s == "ok" and a != y: bad.append((q, gid, p.split("relationships:")[-1], r, y))
        if s.startswith("not") and len(bad) < 400: bad.append((s, q, gid, p[-160:], r[:200]))
    for k in sorted(C): print(*k, dict(C[k]))
    T = collections.defaultdict(collections.Counter)
    for k, c in C.items(): T[k[0]] += c
    for q in T: print("==", q, dict(T[q]))
    if "-v" in sys.argv:
        for b in bad[:: max(1, len(bad) // 5)][:5]: print("\n##", *b, sep="\n")
