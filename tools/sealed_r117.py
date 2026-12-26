"""Sealed files of Round 117 (CPU). OUT_DIR/twin_sealed_r117.jsonl(.gz): 100 main, 100 hard pairs, 75 agree questions, settings of Round 116, new seeds.
OUT_DIR/collider_r117.jsonl(.gz): collider_bias questions, the CLADDER ones no model of this project has answered with a trained adapter (cl_collider) and 100 synthetic ones, X causes Y (syn_causes) or not (syn_not).
Usage: python3 tools/sealed_r117.py OUT_DIR"""
import collections, gzip, hashlib, json, os, sys; sys.path[:0] = [".", "tools"]
import numpy as np
import hgcd.alltrace as A, twin_shortcuts as S
from sealed_r116 import graph, hard
from hgcd.cladder import load
from hgcd.reader import inputs

def save(rows, path):
    t = "".join(json.dumps(r, default=str) + "\n" for r in rows)
    with open(path + ".gz", "wb") as h, gzip.GzipFile(fileobj=h, mode="wb", mtime=0) as z: z.write(t.encode())
    print("sha256", os.path.basename(path), hashlib.sha256(t.encode()).hexdigest())

if __name__ == "__main__":
    D = sys.argv[1]; sz = (7, 8, 9); sets = dict(main=A.twins(100, 117001, sz, True, 2, True), hard=hard(100, 117002, sz), agree=A.twins(75, 117003, sz, True, 2, False))
    class a: fmt, n_train, n_methods, methods_add, header_n, collider_n = "local", 4500, 200, 400, 1200, 0
    class b(a): n_train, methods_add, header_n, collider_n = 1500, 0, 400, 80
    class c(b): collider_n = 0
    T = {k: {x["prompt"] for x in A.training(v)} for k, v in dict(three=a, balanced=b, one=c).items()}; print("training questions", {k: len(v) for k, v in T.items()}, "| of the 1x set, in the 3x set", len(T["one"] & T["three"]), "| 1x and balanced differ by", len(T["one"] - T["balanced"]), len(T["balanced"] - T["one"]))
    r116 = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r116.jsonl.gz", "rt")]; old = set().union(*T.values()) | {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"} | {p[k]["prompt"] for p in r116 for k in "ab"}
    new = [p[k]["prompt"] for P in sets.values() for p in P for k in "ab"]; print("sealed prompts", len(new), "different", len(set(new)), "in training, development or Round 116:", sum(x in old for x in new))
    dev = {graph(p["a"]) for p in A.twins(*A.EVAL["big"])} | {graph(p["a"]) for p in r116}; print("graphs also in development or Round 116, up to names:", {s: sum(graph(p["a"]) in dev for p in P) for s, P in sets.items()})
    for s, P in sets.items():
        R = {}
        for _ in range(20):
            for p in P:
                q = [(p[k], S.answers(p[k])) for k in "ab" if s != "agree" or p[k]["rule"] == "back-door"]
                for k in q[0][1]: R.setdefault(k, []).append(all(x[k] == it["label"] for it, x in q))
        print(f"\n{s}: {len(P)}", collections.Counter(p["a"]["qtype"] for p in P), "first is yes", sum(p["a"]["label"] == "yes" for p in P))
        for k, x in sorted(R.items(), key=lambda t: -np.mean(t[1]))[:3]: print(f"  {100 * np.mean(x):5.1f}  {k}")
    print(); save([dict(set=s, id=p["id"], **{k: p[k] for k in "ab"}) for s, P in sets.items() for p in P], f"{D}/twin_sealed_r117.jsonl")
    f = load("full_v1.5_default.csv"); f["id"] = f["id"].astype(str); f = f[f.query_type == "collider_bias"]; used = f.id.isin(set(inputs()["llama"])); seen = set(f.prompt[used]); rows = []
    for x in f[~used].itertuples():
        if x.prompt not in seen: seen.add(x.prompt); rows.append(dict(set="cl_collider", key=x.id, qtype="collider_bias", prompt=x.prompt, label=x.label, story=x.story_id))
    C = A.colliders(100, 117004, old | {x["prompt"] for x in A.colliders(80, 117)}); rows += [dict(set="syn_causes" if x["value"] > 0 else "syn_not", key=f"col{i}", qtype="collider_bias", prompt=x["prompt"], label=x["label"], story="") for i, x in enumerate(C)]; rows.sort(key=lambda r: r["set"])
    print("collider file", collections.Counter((r["set"], r["label"]) for r in rows), "stories", len({r["story"] for r in rows if r["story"]})); save(rows, f"{D}/collider_r117.jsonl")
