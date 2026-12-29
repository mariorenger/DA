"""Is a branch of the written search done worse when it was rare in training? Post hoc, CPU only. Every line of the search is judged against what stands above it in the same output (edge lines, opened set, queue), so an early error is not counted again later.
Training counts: the 1500 full solutions of build(1500, 11), graphs of 4 to 6 variables. Outputs: `local`, three seeds, two models, sealed pairs of Round 117, without the extra text of the cut token.
usage: python3 tools/r127_branches.py"""
import glob, re, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, pandas as pd
import r127_first_fault as F
from r126_artifact import extra
from r127_replay import RUNS
S = lambda s: [] if s.strip(" .") in ("empty", "") else [tuple(x.split()) for x in s.strip(" .").split(", ")]
def lines(t):
    """(branch, right) for every decision the search writes"""
    G = nx.DiGraph(F.own(t)); G.add_nodes_from(["X", "Y"]); i = t.find("\nAdjusting for "); o = []
    if i < 0: return o
    D = nx.descendants(G, "X"); z, op, q, seen = None, set(), None, set()
    for l in t[i + 1:].split("\n"):
        if l.startswith("Front-door") or l.startswith("Use "): break
        if (m := re.match(r"Adjusting for (nothing|V\d+)(:|\.)", l)):
            z = None if m[1] == "nothing" else m[1]; q = None
            if z and z in G: o.append(("set: is a descendant of X" if z in D else "set: is not a descendant of X", ("not a descendant" in l) == (z not in D)))
            if "Opened as colliders" in l:
                op = {v.strip() for v in l.split("Opened as colliders: ")[1].strip(" .").split(",")} - {"none"}
                if z and z in G: o.append(("opened colliders", op == nx.ancestors(G, z) | {z}))
        elif l.startswith("Go up from X. Queue:"): q = S(l.split("Queue:")[1]); seen = set(q)
        elif (m := re.match(r"(\w+) (up|down): (.*)$", l)) and q:
            v, d, r = m[1], m[2], m[3]
            if v == "Y" or v not in G or v == "X": q = None; continue
            up, dn = [(a, "up") for a in G.predecessors(v)], [(a, "down") for a in G.successors(v)]
            if d == "up": b, new = ("up: adjusted, stop", None) if v == z else ("up: free", up + dn)
            elif v == z: b, new = "down: collider open, adjusted", up
            elif v in op: b, new = "down: collider open, chain free", up + dn
            else: b, new = "down: collider closed", dn
            why = {"up: free": "free", "up: adjusted, stop": "adjusted, stop"}.get(b, b.split(": ")[1])
            o.append((b, r.startswith(why))); o.append(("queue: next item taken", (v, d) == q[0]))
            w = S(r.split("Queue:")[1]) if "Queue:" in r else []
            if new is not None and r.startswith(why):
                k = {a for a in new if a[0] != "X"}; got = set(S(r.split("Next ")[1].split(". Queue")[0])) if "Next " in r else None
                o.append((f"neighbours: {min(len(k), 5)}{'+' if len(k) > 4 else ''}", got == k))
                if got is not None and all(len(a) == 2 for a in got): o.append(("queue: update", set(w) == {a for a in q if a != (v, d)} | {a for a in got if a not in seen}))
            q = w; seen |= set(w)
    return o
if __name__ == "__main__":
    from hgcd.alltrace import build
    T = pd.DataFrame([x for it in build(1500, 11) if it["qtype"] in ("ate", "ett", "nie") for x in lines(it["local"])], columns=["branch", "right"]); assert T.right.all(), T[~T.right].branch.value_counts()
    tr = T.branch.value_counts(); R = {}
    for m, s, p in RUNS:
        for k in ("main", "hard"):
            x = pd.read_csv(sorted(glob.glob(f"results/{p}/items_{k}.csv.gz"))[0]); x = x[~extra(x.raw).to_numpy()]
            R.setdefault(m, []).extend(e for t in x.raw for e in lines(re.sub(r"[ \t]+$", "", str(t), flags=re.M)))
    t = pd.DataFrame({"training": tr})
    for m, v in R.items(): d = pd.DataFrame(v, columns=["branch", "right"]).groupby("branch").right.agg(["mean", "size"]); t[m + " right %"], t[m + " n"] = (100 * d["mean"]).round(1), d["size"]
    print(t.fillna(0).sort_values("training").to_string())
