"""Post hoc (28/12/2026): a chooser learned from counts on the graph, without the search, tested on the opened Round 117 pairs. It answers how much of these pairs a model could solve without searching.
Usage: python3 tools/r117_learned.py gen seed n small|large out.jsonl ; python3 tools/r117_learned.py fit file1,file2 ..."""
import gzip, json, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np
from hgcd.alltrace import twins
from hgcd.twopair import valid
from twin_shortcuts import read
N = "size desc_X anc_X anc_Y common_anc parent_X parent_Y parent_both parents_X_left_out parents_Y_left_out n_parents_X indeg outdeg deg collider n_anc n_desc neighbour_XY position n edges".split(); LOCAL = [i for i, k in enumerate(N) if k not in ("desc_X", "anc_X", "anc_Y", "common_anc", "n_anc", "n_desc")]


def feats(g, S, L):
    D, ax, ay = nx.descendants(g, "X"), nx.ancestors(g, "X"), nx.ancestors(g, "Y"); px, py = set(g.predecessors("X")), set(g.predecessors("Y")); s = set(S); u = g.to_undirected(); n = lambda c: len(s & c)
    return [len(s), n(D), n(ax), n(ay), n(ax & ay), n(px), n(py), n(px & py), len(px - s), len(py - s - {"X"}), len(px), sum(g.in_degree(v) for v in s), sum(g.out_degree(v) for v in s), sum(g.degree(v) for v in s), sum(g.in_degree(v) > 1 for v in s), sum(len(nx.ancestors(g, v)) for v in s), sum(len(nx.descendants(g, v)) for v in s), n(set(u["X"]) | set(u["Y"])), L.index(S), len(g), g.number_of_edges()]


def load(R):
    out = []
    for p in R:
        r = []
        for k in "ab":
            g, val, up = read(p[k]); L = [(z,) if z else () for z in val]; r.append(([feats(g, S, L) for S in L], [valid(g, S) for S in L], [(("yes" if (v > 0) == up else "no") == p[k]["label"]) for v in val.values()]))
        out.append(r)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        s, n, size, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]; P = twins(n, s, (5, 6) if size == "small" else (7, 8, 9), True, 1 if size == "small" else 2)
        open(out, "w").write("\n".join(json.dumps(p, default=str) for p in P)); sys.exit()
    from sklearn.ensemble import GradientBoostingClassifier
    R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; T = {s: load([p for p in R if p["set"] == s]) for s in ("main", "hard")}
    for fs in sys.argv[2:]:
        A = load([json.loads(l) for f in fs.split(",") for l in open(f)]); X = np.array([f for p in A for q in p for f in q[0]], float); y = np.array([v for p in A for q in p for v in q[1]]); print(f"fit on {len(A)} pairs, {len(y)} sets, {100 * y.mean():.1f}% valid ({fs.split('/')[-1]})")
        for name, c in (("all counts", list(range(len(N)))), ("counts on direct arrows only", LOCAL)):
            m = GradientBoostingClassifier(random_state=0, n_estimators=80).fit(X[:, c], y); o = []
            for s, P in T.items(): h = [all(q[2][int(np.argmax(m.predict_proba(np.array(q[0], float)[:, c])[:, 1]))] for q in p) for p in P]; o.append(f"{s} pair {100 * np.mean(h):.1f}")
            print(f"  {name:30s}", " | ".join(o), [N[c[i]] for i in np.argsort(-m.feature_importances_)[:3]])
