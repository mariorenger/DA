"""Round 110 diagnosis (CPU): which step of the derivation written by the fine-tuned model is the first wrong one?
Every step is checked against what follows from the model's own earlier lines (edges as written), so errors are local.
    python3 tools/r110_steps.py"""
import re, sys, collections
import pandas as pd, networkx as nx
sys.path.insert(0, ".")
from hgcd.synth import backdoor_paths, fmt_path
from hgcd.causalengine2 import backdoor_valid

def split_paths(s):
    return [] if s.strip().startswith("none") else [p.strip() for p in s.split(", ") if p.strip()]

def check(raw):
    L = [x.strip() for x in str(raw).split("\n") if x.strip()]
    if len(L) < 6: return "format", None
    es = re.findall(r"(\w+)->(\w+)", L[1]); g = nx.DiGraph(es); g.add_nodes_from(["X", "Y"])
    if not nx.is_directed_acyclic_graph(g): return "edges cyclic", g
    gold = {fmt_path(g, p) for p, _ in backdoor_paths(g, set())}
    m = re.search(r"Back-door paths from X to Y: (.*)", raw)
    if not m: return "format", g
    got = set(split_paths(m.group(1)))
    if got != gold: return ("path invented" if got - gold else "path missed"), g
    val = []
    for k in (1, 2):
        m = re.search(rf"Method {k} adjusts for (\w+): (.*)", raw)
        if not m: return "format", g
        S = set() if m.group(1) == "nothing" else {m.group(1)}
        if S - set(g.nodes): return "set not in graph", g
        d = bool(S & nx.descendants(g, "X")); v = backdoor_valid(list(g.edges), "X", "Y", S)
        t = m.group(2)
        said = not re.search(r"not valid|not allowed|stays open", t)
        if said != v: return f"validity ({'descendant' if d else 'blocking'})", g
        val.append((v, len(S)))
    (v1, s1), (v2, s2) = val
    ans = "yes" if v1 and (not v2 or s1 < s2) else "no"
    m = re.findall(r"Answer: (yes|no)", raw)
    if not m or m[-1] != ans: return "conclusion", g
    return "all steps right", g

if __name__ == "__main__":
    D = "results/kaggle_out_R85_b/distill_d_trace_v3/"
    for f in ("items_synth_val.csv", "items_cladder.csv"):
        d = pd.read_csv(D + f); c = collections.Counter(); w = collections.Counter(); hard = collections.defaultdict(list)
        for r in d.itertuples():
            s, g = check(r.raw); c[s] += 1
            if not r.ok: w[s] += 1
            if g is not None: hard[len(backdoor_paths(g, set())) if nx.is_directed_acyclic_graph(g) else -1].append(s.startswith("path"))
        print(f, "n", len(d), "answer right", round(100 * d.ok.mean(), 1)); print("  first wrong step, all:", dict(c)); print("  among wrong answers:", dict(w))
        print("  path-line error rate by number of true back-door paths:", {k: (round(100 * sum(v) / len(v)), len(v)) for k, v in sorted(hard.items())})
