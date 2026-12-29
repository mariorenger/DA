"""Round 127 training data. Three sets with the same number of questions and the same question types and answers; only the ate and ett questions differ, all on graphs of 4 to 6 variables.
  local     the set of Round 126 (build(1500, 11)), nothing changed
  branch    ate and ett questions drawn from a pool so that every branch of the written search is seen often: greedy maximum of the weighted sum over branches of log(1 + count)
  length    control of the same cost: for every question of `branch` another question of the pool with the same type, answer and number of variables and nearly the same solution length, chosen to hold as few of the rare branches as possible
usage: python3 tools/r127_make.py            (needs the pool, about 2 minutes: python3 tools/r127_make.py --pool SEED for 127..131, can run side by side)"""
import collections, glob, gzip, json, os, pickle, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np
import hgcd.alltrace as A
from r127_branches import lines
D = os.environ.get("R127_POOL", "/tmp/r127_pool"); SEEDS = range(127, 131); Q = ("ate", "ett")
RARE = ("down: collider open, chain free", "set: is a descendant of X", "neighbours: 3", "neighbours: 4", "neighbours: 5+", "up: adjusted, stop")
WEIGHT = {"set: is a descendant of X": 6, "set: is not a descendant of X": 0, "opened colliders": 0, "queue: update": 0, "queue: next item taken": 0}      # the last four always come with other branches; the first is a yes or no question whose yes must not be rare
def tag(x): x["br"] = collections.Counter(b for b, _ in lines(x["local"])); x["L"] = len(x["local"]); x["nv"] = len(re.findall(r"^Parents: (.*)$", x["local"], re.M)[0].split("; ")) if "Parents:" in x["local"] else 0; return x
def pool():
    P = [x for s in SEEDS for x in pickle.load(open(f"{D}/pool{s}.pkl", "rb")) if x["qtype"] in Q]; seen = set(); out = []
    for f in glob.glob("results/synth/*r1[12]*.jsonl.gz"):
        for l in gzip.open(f, "rt"):
            r = json.loads(l); seen |= {r[k]["prompt"] for k in "ab" if isinstance(r.get(k), dict)} | ({r["prompt"]} if "prompt" in r else set())
    seen |= {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"}
    for x in P:
        if x["prompt"] not in seen: seen.add(x["prompt"]); out.append(tag(x))
    return out
def greedy(P, quota, names):
    M = np.array([[x["br"][b] for b in names] for x in P], float); g = [(x["qtype"], x["label"]) for x in P]; left = dict(quota); c = np.zeros(len(names)); w = np.array([WEIGHT.get(b, 1) for b in names]); free = np.ones(len(P), bool); pick = []
    while sum(left.values()):
        ok = free & np.array([left.get(k, 0) > 0 for k in g]); s = ((np.log1p(c + M) - np.log1p(c)) * w).sum(1) / np.array([x["L"] for x in P]); s[~ok] = -1; i = int(s.argmax()); pick.append(i); free[i] = False; left[g[i]] -= 1; c += M[i]
    return pick
def control(P, pick):
    by = collections.defaultdict(list); used = set(pick); out = []
    for i, x in enumerate(P):
        if i not in used: by[x["qtype"], x["label"], x["nv"]].append(i)
    for i in sorted(pick, key=lambda i: -P[i]["L"]):
        x = P[i]; C = by[x["qtype"], x["label"], x["nv"]]; j = min(C, key=lambda j: (3 * sum(P[j]["br"][b] for b in RARE)) + abs(P[j]["L"] - x["L"]) / 40); C.remove(j); out.append(j)
    return out
def show(name, X):
    c = collections.Counter()
    for x in X: c += x["br"]
    print(f"\n{name}: {len(X)} questions, mean length of the solution {np.mean([x['L'] for x in X]):.0f} characters, variables {dict(sorted(collections.Counter(x['nv'] for x in X).items()))}"); return c
if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    if sys.argv[1:2] == ["--pool"]: pickle.dump(A.build(6000, int(sys.argv[2])), open(f"{D}/pool{sys.argv[2]}.pkl", "wb")); sys.exit()
    B = A.build(1500, 11); L = [tag(x) for x in B if x["qtype"] in Q]; P = pool(); names = sorted({b for x in P for b in x["br"]}); quota = collections.Counter((x["qtype"], x["label"]) for x in L)
    b = greedy(P, quota, names); k = control(P, b); S = dict(local=L, branch=[P[i] for i in b], length=[P[i] for i in k]); C = {n: show(n, X) for n, X in S.items()}
    print(f"\npool {len(P)}\n{'branch':36s}" + "".join(f"{n:>9s}" for n in S)); [print(f"{t:36s}" + "".join(f"{C[n][t]:9d}" for n in S)) for t in sorted(names, key=lambda t: C["local"][t])]
    if "--write" in sys.argv:
        from r127_write import write; write(B, S)
