"""Round 122 pilot, `local`: each queue step written by the model is replayed by the rule on the model's own graph; the kinds of the first wrong step (post hoc). Usage: python3 tools/r122_first_error.py <run> [pairs]"""
import collections, gzip, json, re, sys; sys.path[:0] = ["tools", "."]
import pandas as pd, r118_steps as ST
f = sys.argv[2] if len(sys.argv) > 2 else "results/synth/r122_pilot.jsonl.gz"; P = [json.loads(l) for l in gzip.open(f, "rt")]; Q = {p["id"] + k: p[k] for p in P for k in "ab"}
x = pd.read_csv(sys.argv[1] + "/items_two.csv.gz"); C = collections.Counter(); steps = bad = 0; ex = collections.defaultdict(list)
def blocks(t):
    o = {}
    for b in re.split(r"^(?=Adjusting for )", t, flags=re.M)[1:]:
        L = b.split("\nUse ")[0].strip().split("\n")
        if len(L) > 1: o[L[0].split(":")[0]] = L
    return o
for r in x.itertuples():
    t, g = str(r.raw), Q[r.key]["local"]
    if ST.edges(t) != ST.edges(g) or ST.numbers(t) != ST.numbers(g) or t.split("\n")[0] != g.split("\n")[0]: C["reading differs, skipped"] += 1; continue
    B, G = blocks(t), blocks(g); kind = None; u = v = ""
    for h, L in G.items():
        if h not in B: kind = "set not examined"; break
        for u, v in zip(L, B[h] + [""] * 99):
            steps += 1
            if u.strip() != v.strip():
                bad += 1; a, b = u.split(". "), v.split(". "); kind = "adds X to the queue" if "X down" in v and "X down" not in u else "header" if u is L[0] else "order only" if sorted(re.findall(r"\w+ (?:up|down)", u)) == sorted(re.findall(r"\w+ (?:up|down)", v)) and a[0] == b[0] else "state of the variable" if a[0] != b[0] else "next or queue"; break
        if kind: break
    kind = kind or "search all right"; C[kind + (" -> right" if r.pred == r.gold else " -> wrong")] += 1; ex[kind].append((u, v) if kind != "search all right" else "")
for k, n in C.most_common(): print(n, k)
print("first errors", bad, "in", steps, "steps read up to them")
for k in ex:
    if k != "search all right": print(k, *ex[k][:3], sep="\n   ")
