"""Sealed pairs of Round 126 (CPU): 100 main pairs, 100 hard pairs, 75 agree questions, settings of Round 117, new seeds. Checked against the training questions of both arms, the development pairs and the opened pairs of Rounds 116 and 117.
Usage: python3 tools/sealed_r126.py OUT_DIR"""
import collections, gzip, hashlib, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np
import hgcd.alltrace as A, twin_shortcuts as S
from sealed_r116 import graph, hard
from sealed_r117 import save
if __name__ == "__main__":
    sz = (7, 8, 9); sets = dict(main=A.twins(100, 126001, sz, True, 2, True), hard=hard(100, 126002, sz), agree=A.twins(75, 126003, sz, True, 2, False))
    class a: fmt, n_train, n_methods, methods_add, header_n, collider_n = "local", 4500, 200, 400, 1200, 0
    class c(a): n_train, methods_add, header_n = 1500, 0, 400
    past = [json.loads(l) for r in ("116", "117") for l in gzip.open(f"results/synth/twin_sealed_r{r}.jsonl.gz", "rt")]; dev = [p for v in A.EVAL.values() for p in A.twins(*v)]
    old = {x["prompt"] for v in (a, c) for x in A.training(v)} | {p[k]["prompt"] for p in dev + past for k in "ab"}; new = [p[k]["prompt"] for P in sets.values() for p in P for k in "ab"]
    print("prompts", len(new), "different", len(set(new)), "already used", sum(x in old for x in new)); g = {graph(p["a"]) for p in dev + past}; print("graphs already used, up to names:", {s: sum(graph(p["a"]) in g for p in P) for s, P in sets.items()})
    for s, P in sets.items():
        R = {}
        for _ in range(20):
            for p in P:
                q = [(p[k], S.answers(p[k])) for k in "ab" if s != "agree" or p[k]["rule"] == "back-door"]
                for k in q[0][1]: R.setdefault(k, []).append(all(x[k] == it["label"] for it, x in q))
        print(f"{s}: {len(P)}", dict(collections.Counter(p["a"]["qtype"] for p in P)), "first is yes", sum(p["a"]["label"] == "yes" for p in P), "| best one-look rules", [f"{100 * np.mean(x):.1f} {k}" for k, x in sorted(R.items(), key=lambda t: -np.mean(t[1]))[:3]])
    save([dict(set=s, id=p["id"], **{k: p[k] for k in "ab"}) for s, P in sets.items() for p in P], f"{sys.argv[1]}/twin_sealed_r126.jsonl")
