"""Two references without a language model on the sealed pairs of Round 126, saved per pair before any model output exists: the learned chooser of Round 117 (same fitting pairs, all counts, not refitted on anything new; it must give 74.0 and 61.0 on the Round 117 pairs) and the best one-look rule of the new main pairs.
Usage: python3 tools/r126_refs.py L1.jsonl,L2.jsonl,L3.jsonl,L4.jsonl   (made by tools/r117_learned.py gen 911..914 250|500 large)"""
import gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, twin_shortcuts as S
from sklearn.ensemble import GradientBoostingClassifier
from r117_learned import load
RULE = "X without parents: raw; else variable nearest to Y"
A = load([json.loads(l) for f in sys.argv[1].split(",") for l in open(f)]); X = np.array([f for p in A for q in p for f in q[0]], float); y = np.array([v for p in A for q in p for v in q[1]]); m = GradientBoostingClassifier(random_state=0, n_estimators=80).fit(X, y); print(f"fit on {len(A)} pairs"); out = {}
for r in ("117", "126"):
    R = [json.loads(l) for l in gzip.open(f"results/synth/twin_sealed_r{r}.jsonl.gz", "rt")]
    for s in ("main", "hard"):
        P = [p for p in R if p["set"] == s]; h = [all(q[2][int(np.argmax(m.predict_proba(np.array(q[0], float))[:, 1]))] for q in p) for p in load(P)]
        o = np.mean([[all(S.answers(p[a])[RULE] == p[a]["label"] for a in "ab") for p in P] for _ in range(100)], 0); print(r, s, f"chooser {100 * np.mean(h):.1f}, rule {100 * o.mean():.1f}")
        if r == "126": out[s] = {p["id"]: [int(a), round(float(b), 4)] for p, a, b in zip(P, h, o)}
json.dump(out, open("results/synth/r126_refs.json", "w"))
