"""Round 122: a chooser LEARNED from features of the graph (no search), fitted on unfiltered pairs, tested on the hard pairs. Usage: python3 tools/r122_learned.py all1.jsonl,all2.jsonl hard1.jsonl,hard2.jsonl [direct]"""
import json, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from r122_gate import graph, table, value
from hgcd.twopair import valid
DIRECT = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 20, 21, 22, 23, 24]      # counts of single arrows, position and size of the numbers; the others (ancestors, descendants, distance) are results of a search
rows = lambda fs: [json.loads(l) for f in fs.split(",") for l in open(f)]


def feats(g, S, L, val):
    X, Y = "X", "Y"; D, ax, ay = nx.descendants(g, X), nx.ancestors(g, X), nx.ancestors(g, Y); px, py = set(g.predecessors(X)), set(g.predecessors(Y)); s = set(S); u = g.to_undirected(); h = u.copy(); h.remove_nodes_from([v for v in s if v in h]); n = lambda c: len(s & c)
    dist = nx.shortest_path_length(h, X, Y) if nx.has_path(h, X, Y) else 9
    return [len(s), n(D), n(ax), n(ay), n(ax & ay), n(px), n(py), n(px & py), len(px - s), len(py - s - {X}), len(px), sum(g.in_degree(v) for v in s), sum(g.out_degree(v) for v in s), sum(g.degree(v) for v in s), sum(g.in_degree(v) > 1 for v in s), sum(len(nx.ancestors(g, v)) for v in s), sum(len(nx.descendants(g, v)) for v in s), n(set(u[X]) | set(u[Y])), int(len(s) == 2 and (g.has_edge(*S) or g.has_edge(*S[::-1]))), dist, L.index(S), abs(val[S]), abs(val[S] - val[()]), len(g), g.number_of_edges()]


def load(R):
    out = []
    for p in R:
        pair = []
        for k in "ab":
            q = p[k]; g = graph(q["open"] if "Let X" in q["open"] else q["direct"]); T = table(q["direct"]); L = [()] + [tuple(S) for S in q["sets"] if S]; val = {S: value(q["qtype"], S, T) for S in L}; up = "above 0" in q["direct"].split("Asked:")[1].split("\n")[0]
            for v in {v for S in L for v in S}: g.add_node(v)
            pair.append(([feats(g, S, L, val) for S in L], [valid(g, S) for S in L], [(("yes" if (val[S] > 0) == up else "no") == q["label"]) for S in L]))
        out.append(pair)
    return out


if __name__ == "__main__":
    A, H = load(rows(sys.argv[1])), load(rows(sys.argv[2]))
    if "direct" in sys.argv: A, H = ([[([[f[i] for i in DIRECT] for f in q[0]], q[1], q[2]) for q in p] for p in R] for R in (A, H))
    X = np.array([f for p in A for q in p for f in q[0]], float); y = np.array([v for p in A for q in p for v in q[1]]); print("fit on", len(A), "pairs,", len(y), "candidate sets,", f"{100 * y.mean():.1f}% valid; hard pairs", len(H))
    print("valid sets per hard question", np.mean([sum(q[1]) for p in H for q in p]).round(2), "| a random stated set gives the right answer on", (100 * np.mean([np.mean(q[2]) for p in H for q in p])).round(1), "% of questions, on both", (100 * np.mean([np.mean(p[0][2]) * np.mean(p[1][2]) for p in H])).round(1))
    for name, m in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))), ("boosted trees", GradientBoostingClassifier(random_state=0))):
        k = len(A) * 4 // 5; n = sum(len(q[0]) for p in A[:k] for q in p); acc = lambda m, P: (lambda c: (100 * np.mean(c), 100 * np.mean([all(x) for x in c])))([[q[2][int(np.argmax(m.predict_proba(np.array(q[0], float))[:, 1]))] for q in p] for p in P])
        m.fit(X[:n], y[:n]); u = acc(m, A[k:]); m.fit(X, y); h = acc(m, H); print(f"{name:14s} unfiltered, held-out fifth: question {u[0]:.1f}, pair {u[1]:.1f} | hard: question {h[0]:.1f}, pair {h[1]:.1f}")
    k = len(H) // 2; r = []      # strictest case: fitted on the hard pairs themselves, two halves
    for a, b in ((H[:k], H[k:]), (H[k:], H[:k])):
        m = GradientBoostingClassifier(random_state=0).fit(np.array([f for p in a for q in p for f in q[0]], float), np.array([v for p in a for q in p for v in q[1]])); r += [[q[2][int(np.argmax(m.predict_proba(np.array(q[0], float))[:, 1]))] for q in p] for p in b]
    print(f"boosted trees fitted on hard pairs, two halves: question {100 * np.mean(r):.1f}, pair {100 * np.mean([all(x) for x in r]):.1f}")
