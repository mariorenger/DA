"""Which step fails first when a `local` model answers wrongly? Post hoc, CPU only, saved outputs. It applies the rule of docs/proposals5/README.md, which chooses between the five surveyed directions by the first wrong line.
The header is judged against the question. Every later step is judged against the graph and numbers that the model itself wrote, so a misread edge is not counted again as an error of the search.
usage: python3 tools/r127_first_fault.py"""
import glob, re, sys; sys.path[:0] = [".", "tools"]
from collections import Counter
import networkx as nx, pandas as pd
from r118_steps import Q, edges, numbers, formula, value
from r126_artifact import extra
STEPS = ["graph misread", "numbers misread", "no search written", "list of allowed formulas", "Parents table", "Children table", "Descendants", "verdict of the search", "formula against own verdict", "arithmetic or sign"]
def own(t):                       # the edges by the labels the model gave
    E = set()
    for l in t.split("States:")[0].split("\n")[1:]:
        if " -> " in l:
            a, b = l.split(" -> ", 1); E |= {(a.split()[-1], c.split()[-1]) for c in b.rstrip(". ").split(", ") if c.split()}
    return E
def table(t, w):
    m = re.search(rf"^{w}: (.*)$", t, re.M)
    if not m: return None
    return {(p.split(": ")[0].strip(), v) for p in m[1].strip().rstrip(".").split("; ") if ": " in p for v in p.split(": ", 1)[1].split(",") if v.strip() != "none" for v in [v.strip()]}
def valid(G, z):                  # back-door criterion for a set of at most one variable
    if z and z in nx.descendants(G, "X"): return False
    H = G.copy(); H.remove_edges_from(list(G.out_edges("X"))); return nx.is_d_separator(H, {"X"}, {"Y"}, {z} if z else set())
def verdicts(t):
    o = {}
    for m in re.finditer(r"^Adjusting for (nothing|\w+)(?: is (valid)|[^\n]*?(not valid))", t, re.M): o[None if m[1] == "nothing" else m[1]] = m[2] is not None
    return o
def options(t): return set(re.findall(r"adjusting for (nothing|V\d+)", (re.search(r"^Numbers allow: (.*)$", t, re.M) or [0, ""])[1]))
def allowed(t):                   # what the written numbers of the model allow
    n = numbers(t); return {"nothing"} | {v for v in set(re.findall(r"\bV\d+\b", t.split("Asked:")[0])) if re.search(rf"^P\(Y \| X=0, {v}=0\)", t, re.M)}
def fault(r):
    q = Q[r.key]; g = q["direct"]; t = re.sub(r"[ \t]+$", "", str(r.raw), flags=re.M)
    if edges(t) != edges(g): return 0
    if numbers(t) != numbers(g): return 1
    if table(t, "Parents") is None or not verdicts(t): return 2
    E = own(t); G = nx.DiGraph(E); G.add_nodes_from(["X", "Y"])
    if not nx.is_directed_acyclic_graph(G): return 0
    if options(t) != allowed(t): return 3
    if table(t, "Parents") != {(b, a) for a, b in E}: return 4
    if table(t, "Children") != E: return 5
    m = re.search(r"^Descendants of X: .*So (.*)\.$", t, re.M); d = nx.descendants(G, "X")
    if not m or {v.strip() for v in m[1].split(",")} - {"none"} != d: return 6
    V = verdicts(t); back = {}
    if any(z is not None and z not in G or v != valid(G, z) for z, v in V.items()): return 7
    if formula(t) != formula(g):
        return 8
    return 9
KINDS = ["descendant check of the set", "ancestors or opened colliders", "start of the queue", "state taken from the queue", "rule at a node (free, open, closed)", "neighbours looked up", "queue update", "verdict line against the search above it"]
def first_search_fault(t):        # every line of the search against the graph, the opened set and the queue written just above it
    G = nx.DiGraph(own(t)); G.add_nodes_from(["X", "Y"]); D = nx.descendants(G, "X"); S = lambda s: [] if s.strip(" .") in ("empty", "") else [tuple(x.split()) for x in s.strip(" .").split(", ")]
    z = None; op = set(); q = seen = None; hit = False
    for l in t[t.index("Descendants of X"):].split("\n")[1:]:
        if m := re.match(r"Adjusting for (nothing|\w+)(: not a descendant|: a descendant|: \w+ is a descendant|\. Opened)", l):
            z = None if m[1] == "nothing" else m[1]; hit = False; q = None
            if z and ((z in D) != (": not a" not in l)): return 0
            if "Opened as colliders" in l:
                op = {v.strip() for v in l.split("Opened as colliders: ")[1].strip(" .").split(",")} - {"none"}
                if op != ((nx.ancestors(G, z) | {z}) if z and z in G else set()): return 1
        elif l.startswith("Go up from X. Queue:"):
            q = S(l.split("Queue:")[1]); seen = set(q)
            if set(q) != {(p, "up") for p in G.predecessors("X")}: return 2
        elif (m := re.match(r"(\w+) (up|down): (.*)$", l)) and q is not None:
            v, d, r = m[1], m[2], m[3]
            if not q or (v, d) != q[0]: return 3
            if v == "Y": hit = True; continue
            if v not in G: return 5
            if d == "up": why, new = ("adjusted" if v == z else "free"), [] if v == z else [(a, "up") for a in G.predecessors(v)] + [(a, "down") for a in G.successors(v)]
            else: why, new = ("collider open" if v in op else "collider closed") + (", adjusted" if v == z else ", chain free"), ([(a, "up") for a in G.predecessors(v)] if v in op else []) + ([(a, "down") for a in G.successors(v)] if v != z else [])
            if not r.startswith(why): return 4
            new = {a for a in new if a[0] != "X"}
            if "Next" in r and set(S(r.split("Next ")[1].split(". Queue")[0])) != new: return 5
            w = S(r.split("Queue:")[1]) if "Queue:" in r else []; ex = q[1:] + [a for a in new if a not in seen]
            if set(w) != set(ex): return 6
            q = w; seen |= set(w)
        elif m := re.match(r"Adjusting for (nothing|\w+) is (not )?valid", l):
            if q is not None and (hit != (m[2] is not None) or (not hit and q)): return 7
    return 8
if __name__ == "__main__":
    R = [("Qwen3-8B", 0, "r117/alltrace_s117_q3_local"), ("Qwen3-8B", 1, "r123/alltrace_s123_q3_local_s1*"), ("Qwen3-8B", 2, "r123/alltrace_s123_q3_local_s2*"), ("Llama", 0, "r117/alltrace_s117_llama_local"), ("Llama", 1, "r123/alltrace_s123_llama_local_s1*"), ("Llama", 2, "r123/alltrace_s123_llama_local_s2*")]
    A = []
    for n, s, p in R:
        for k in ("main", "hard"):
            x = pd.read_csv(sorted(glob.glob(f"results/{p}/items_{k}.csv.gz"))[0]); x["model"], x["seed"], x["set"] = n, s, k; x["ok"] = x.pred == x.gold; x["extra"] = extra(x.raw).to_numpy(); x["f"] = [fault(r) for r in x.itertuples()]; A.append(x)
    A = pd.concat(A); A["step"] = [STEPS[i] for i in A.f]
    A.loc[A.ok & (A.f == 9), "step"] = "no fault"
    for name, B in (("all outputs", A), ("outputs without the extra text of the cut token", A[~A.extra])):
        print(f"\n== {name}"); W = B[~B.ok]
        for m, w in list(W.groupby("model")) + [("both", W)]:
            c = Counter(w.step); print(f"{m}: {len(w)} wrong of {len(B if m == 'both' else B[B.model == m])}; first fault: " + "; ".join(f"{k} {100 * c[k] / len(w):.0f}% ({c[k]})" for k in STEPS if c[k]))
    C = A[~A.extra]; print("\n== the same steps in right and wrong outputs, without the extra text: share of outputs whose first fault is there, and how often the answer is still right")
    for m, w in C.groupby("model"):
        print(m, "; ".join(f"{k} {100 * (w.step == k).mean():.1f}% -> right {100 * w.ok[w.step == k].mean():.0f}%" for k in STEPS + ["no fault"] if (w.step == k).any()))
    print("\n== inside the search, outputs without the extra text, header and tables right: first line that breaks the rule")
    for m, w in list(C[C.f >= 7].groupby("model")) + [("both", C[C.f >= 7])]:
        i = [first_search_fault(str(x)) for x in w.raw]; bad = w.f.to_numpy() == 7
        c = Counter(j for j, b in zip(i, bad) if b); a = Counter(i)
        print(f"{m}: wrong verdict in {int(bad.sum())} of {len(w)}: " + "; ".join(f"{KINDS[j] if j < 8 else 'no line breaks a rule'} {n}" for j, n in c.most_common()) + f" | lines broken in any of these outputs {sum(v for j, v in a.items() if j < 8)}")
