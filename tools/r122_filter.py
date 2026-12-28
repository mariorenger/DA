"""Round 122: keep the two-variable pairs on which every simple rule of the filter list fails, then score rules that were NOT used in the filter. Usage: python3 tools/r122_filter.py seed n out.json"""
import json, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np
from r122_gate import RULES, graph, table, value, nd, A, D, pick
from hgcd.twopair import twins2, twins3
big = lambda L, S0: max(L, key=len) if L else S0
MORE = {   # rules that name a set
 "smallest nonempty set of causes of Y": lambda g, L: pick(sorted([S for S in nd(g, L) if S and set(S) <= A(g, "Y")], key=len), L),
 "largest set of causes of X or Y": lambda g, L: big([S for S in nd(g, L) if set(S) <= A(g, "Y") | A(g, "X")], L[0]),
 "largest set of common causes": lambda g, L: big([S for S in nd(g, L) if set(S) <= A(g, "Y") & A(g, "X")], L[0]),
 "largest set without a variable that has two causes": lambda g, L: big([S for S in nd(g, L) if all(g.in_degree(v) < 2 for v in S)], L[0]),
 "most direct causes of Y": lambda g, L: max(nd(g, L), key=lambda S: (len(set(S) & set(g.predecessors("Y"))), len(S))),
 "most direct causes of X": lambda g, L: max(nd(g, L), key=lambda S: (len(set(S) & set(g.predecessors("X"))), len(S)))}
HELD = {   # never used to filter
 "held out: smallest set without a variable that has two causes": lambda g, L: min([S for S in nd(g, L) if S and all(g.in_degree(v) < 2 for v in S)] or [L[0]], key=len),
 "held out: most direct neighbours of X or Y": lambda g, L: max(nd(g, L), key=lambda S: len(set(S) & (set(g.predecessors("X")) | set(g.predecessors("Y")) | set(g.successors("Y"))))),
 "held out: fewest variables with two causes, then largest": lambda g, L: max(nd(g, L), key=lambda S: (-sum(g.in_degree(v) > 1 for v in S), len(S))),
 "held out: highest total degree (in the filter from the second set on)": lambda g, L: max(nd(g, L), key=lambda S: sum(g.degree(v) for v in S)),
 "held out: last set without a descendant": lambda g, L: nd(g, L)[-1]}
def score(p):
    r = {}
    for k in "ab":
        q = p[k]; g = graph(q["open"] if "Let X" in q["open"] else q["direct"]); T = table(q["direct"]); up = "above 0" in q["direct"].split("Asked:")[1].split("\n")[0]; L = [()] + [S for S in q["sets"] if S]      # nothing first, the others in the stated order
        say = lambda v: ("yes" if (v > 0) == up else "no") == q["label"]; val = {S: value(q["qtype"], S, T) for S in L}
        for n, f in {**RULES, **MORE, **HELD}.items(): r.setdefault(n, []).append(say(val[f(g, L)]))
        r.setdefault("majority of all stated sets", []).append(say(sum(np.sign(v) for v in val.values()) or val[L[0]])); r.setdefault("majority of sets without a descendant", []).append(say(sum(np.sign(val[S]) for S in nd(g, L)) or val[L[0]]))
        r.setdefault("opposite of the unadjusted sign", []).append(say(-val[L[0]])); r.setdefault("held out: mean over all stated sets", []).append(say(np.mean(list(val.values()))))
    return r
if __name__ == "__main__":
    seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; P = (twins3 if "--v3" in sys.argv else twins2)(n, seed, (7, 8, 9)); rows = []
    for i, p in enumerate(P):
        r = score(p); keep = not any(all(v) for k, v in r.items() if k != "the search" and not k.startswith("held out")); rows.append(dict(i=i, seed=seed, keep=keep, size=[len(p[k]["used"]) for k in "ab"], qtype=p["a"]["qtype"], label=p["a"]["label"], rules={k: [bool(x) for x in v] for k, v in r.items()}))
    json.dump(rows, open(out, "w"))
