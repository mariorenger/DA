"""Round 122 pilot 2, data. A pool of ordinary training pairs (5 and 6 variables) and a greedy choice of 300 pairs so that every kind of search step is frequent; 40 new development pairs, none of pilot 1."""
import collections, gzip, hashlib, json, os, random, sys; sys.path[:0] = [".", "tools"]
from multiprocessing import Pool
from hgcd.twopair import twins4
from r122_coverage import freq, kinds
def part(s): return twins4(250, 12300 + s, (5, 6))
def save(f, L):
    b = "".join(json.dumps(x) + "\n" for x in L).encode(); open(f, "wb").write(gzip.compress(b, 9, mtime=0)); print(f, len(L), "pairs", os.path.getsize(f) // 1024, "kB, sha256", hashlib.sha256(b).hexdigest())
if __name__ == "__main__":
    with Pool(os.cpu_count()) as pool: A = [p for r in pool.map(part, range(int(sys.argv[1])), chunksize=1) for p in r]
    seen, B = set(), []
    for p in A:
        if p["a"]["prompt"] not in seen and p["b"]["prompt"] not in seen: seen |= {p["a"]["prompt"], p["b"]["prompt"]}; B.append(p)
    K = [[kinds(p[k]["local"]) for k in "ab"] for p in B]; every = sorted(set().union(*(s for k in K for s in k))); C = collections.Counter(); left = set(range(len(B))); out = []; want = {"ate": 2, "ett": 1}; print(len(B), "pairs in the pool", len(every), "kinds of step")
    while len(out) < 300:                       # the pair that adds most to the kinds that are rare so far; two average effects to one effect on the treated as before
        q = "ett" if len(out) % 3 == 2 else "ate"; two = len(out) % 2 == 0
        i = max((i for i in left if B[i]["a"]["qtype"] == q and (not two or max(len(B[i][k]["used"]) for k in "ab") == 2)), key=lambda i: (sum(1 / (5 + C[s]) ** 2 for s in every if s in K[i][0] or s in K[i][1]), -i))
        left.remove(i); out.append(B[i])
        for s in K[i]: C.update(s)
    for n in (200, 300):
        f = freq([p[k]["local"] for p in out[:n] for k in "ab"]); print(n, "pairs, percent of questions with each kind:", {k: round(v, 1) for k, v in sorted(f.items(), key=lambda x: x[1])})
    keep = ("prompt", "local", "direct", "label", "qtype", "used", "n"); print("keys", list(out[0]["a"]))
    save("results/synth/r122b_train.jsonl.gz", [dict(id=p["id"], **{k: {x: p[k][x] for x in keep if x in p[k]} for k in "ab"}) for p in out])
    P = [json.loads(l) for l in gzip.open("results/synth/r122_pilot.jsonl.gz", "rt")]; have = {p["id"] for p in P}; D = [json.loads(l) for l in gzip.open("results/synth/r122_dev_two.jsonl.gz", "rt")]; new = [d for d in D if d["id"] not in have]
    A, E = [d for d in new if d["a"]["qtype"] == "ate"], [d for d in new if d["a"]["qtype"] == "ett"]; r = random.Random(1222); N = r.sample(A, 27) + r.sample(E, 13); print("dev new", sum(any("up: free. Next empty" in d[k]["local"] for k in "ab") for d in N), "of 40 pairs have the step; shared prompts with training", len({p[k]["prompt"] for p in out for k in "ab"} & {d[k]["prompt"] for d in N for k in "ab"}))
    save("results/synth/r122b_dev.jsonl.gz", [dict(p, set="two") for p in N])
