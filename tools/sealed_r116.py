"""Sealed set of Round 116 (CPU): 100 main twin pairs with the settings of Round 115, 100 hard pairs on which the best one-look rule fails whatever variable it picks, 75 `agree` questions.
Usage: python3 tools/sealed_r116.py OUT.jsonl.gz"""
import gzip, hashlib, json, random, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np
import hgcd.alltrace as A, twin_shortcuts as S
BEST = "X without parents: raw; else a parent of Y, not a descendant of X"

def can_solve(it):
    """True when some choice of the best one-look rule gives the right answer."""
    g, val, up = S.read(it); say = lambda v: "yes" if (v > 0) == up else "no"
    if not list(g.predecessors("X")): return say(val[None]) == it["label"]
    dx = nx.descendants(g, "X"); Z = [z for z in val if z]; C = [z for z in Z if z not in dx and g.has_edge(z, "Y")] or Z
    return any(say(val[z]) == it["label"] for z in C)

def hard(n, seed, sizes):
    rng = random.Random(seed); out = []; seen = set(); tried = 0
    while len(out) < n:
        q = "ett" if len(out) % 3 == 2 else "ate"; r = None
        while not r or r[0]["prompt"] in seen or all(can_solve(x) for x in r): r = A.twin(rng, q, sizes[len(out) % len(sizes)], True, 2, True); tried += bool(r)
        seen.add(r[0]["prompt"]); out.append(dict(id=f"hard{seed}_{len(out)}", a=r[0], b=r[1]))
    print("hard pairs: built", tried, "kept", n); return out

def graph(it): g, _, _ = S.read(it); return nx.weisfeiler_lehman_graph_hash(nx.set_node_attributes(g, {v: v if v in "XY" else "V" for v in g}, "k") or g, node_attr="k")

if __name__ == "__main__":
    sz = (7, 8, 9); sets = dict(main=A.twins(100, 116001, sz, True, 2, True), hard=hard(100, 116002, sz), agree=A.twins(75, 116003, sz, True, 2, False))
    class a: fmt, n_train, n_methods, header_n = "local", 1500, 200, 400
    old = {x["prompt"] for x in A.training(a)} | {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"}; new = [p[k] for P in sets.values() for p in P for k in "ab"]
    dev = {graph(p["a"]) for p in A.twins(*A.EVAL["big"])}; print("prompts also in training or development:", sum(x["prompt"] in old for x in new), "| graphs also in the development set (up to names):", {s: sum(graph(p["a"]) in dev for p in P) for s, P in sets.items()})
    for s, P in sets.items():
        R = {}
        for _ in range(20):
            for p in P:
                b = [(p[k], S.answers(p[k])) for k in "ab" if s != "agree" or p[k]["rule"] == "back-door"]
                for k in b[0][1]: R.setdefault(k, []).append(all(x[k] == it["label"] for it, x in b))
        print(f"\n{s}: {len(P)}", "types", {q: sum(p['a']['qtype'] == q for p in P) for q in ("ate", "ett")}, "sizes", {n: sum(p['a']['n'] == n for p in P) for n in sz}, "first is yes", sum(p["a"]["label"] == "yes" for p in P))
        for k, x in sorted(R.items(), key=lambda t: -np.mean(t[1])): print(f"  {100 * np.mean(x):5.1f}  {k}")
    rows = [json.dumps(dict(set=s, id=p["id"], **{k: p[k] for k in "ab"}), default=str) for s, P in sets.items() for p in P]; t = "\n".join(rows) + "\n"
    with open(sys.argv[1], "wb") as h, gzip.GzipFile(fileobj=h, mode="wb", mtime=0) as z: z.write(t.encode())
    print("\nsha256 of the text", hashlib.sha256(t.encode()).hexdigest())
