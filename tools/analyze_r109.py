"""Round 109: free-text loss split into writer (graph changed) and reader. usage: python3 tools/analyze_r109.py [ANNOTATION_JSON]"""
import json, re, sys
from collections import Counter
import numpy as np
sys.path.insert(0, ".")
from hgcd.e4a_slice import pairs as slice_pairs
from hgcd.pairs import parse_backadj
from hgcd.specread import answer_of

P = slice_pairs()[:120]
ANN = {x["n"]: x for x in json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/reader/r109/annotation_claude.json"))}
KEY = [k for k in json.load(open("results/reader/r109/key.json")) if k["n"] in ANN]
K = "results/kaggle_out_R10"
R = {}
for m, a in (("Qwen3-8B", "q3"), ("Llama-3.1-8B", "llama")):
    for arm, d in (("aug2", f"{K}6_a/results/synaug_sa_{a}_aug2"), ("noaug", f"{K}5_{'a' if a == 'q3' else 'b'}/results/synaug_sa_{a}_noaug")):
        s = json.load(open(d + "/summary.json"))["sets"]["free_L"]
        R[m, arm] = (s["pair_ok"], s["raw"])
    ok, raw = [None] * 120, [None] * 240
    for sh in (0, 1):
        d = f"{K}2_a/results/rewrite_rw{sh}/"
        meta, rd = json.load(open(d + "meta.json")), json.load(open(d + f"read_{'q8' if a == 'q3' else 'llama'}_L.json"))
        for i in range(60):
            j = 2 * i + sh
            assert meta[i]["id"] == P[j]["id"], (i, sh)
            ok[j] = rd[i]["answer"] == meta[i]["label_a"] and rd[60 + i]["answer"] == meta[i]["label_b"]
            raw[j], raw[120 + j] = rd[i]["raw"], rd[60 + i]["raw"]
    R[m, "prompted"] = (ok, raw)


def edges(t):
    g = re.search(r"^edges: (.*)\n", t, re.M)
    return None if not g else {tuple(x.strip().lower() for x in e.split("->")) for e in g.group(1).split(",") if e.count("->") == 1}


def boot(v, cl, B=4000):
    v, cl = np.array(v, float), np.array(cl); u = np.unique(cl); r = np.random.default_rng(0); ix = {c: np.where(cl == c)[0] for c in u}
    s = [v[np.concatenate([ix[c] for c in r.choice(u, len(u))])].mean() for _ in range(B)]
    return f"{100 * v.mean():.1f} [{100 * np.quantile(s, .025):.1f}, {100 * np.quantile(s, .975):.1f}]"


gold, rows = {}, {}
for k in KEY:
    d = parse_backadj(P[k["pair"]]["prompt_" + k["side"]]); x = ANN[k["n"]]
    e, g = {tuple(z) for z in x["edges"]}, {tuple(z) for z in d["edges"]}
    rows[k["pair"], k["side"]] = dict(n=k["n"], ann=e, gold=g, amb=x.get("ambiguous", False), faithful=e == g, lost=len(g - e), added=len(e - g), keeps=answer_of(dict(x=d["x"], y=d["y"], edges=sorted(e), z1=d["z1"], z2=d["z2"])) == P[k["pair"]]["label_" + k["side"]])
T = list(rows.values())
prs = sorted({p for p, _ in rows if (p, "a") in rows and (p, "b") in rows})
F = [p for p in prs if rows[p, "a"]["faithful"] and rows[p, "b"]["faithful"]]
C = [p for p in prs if rows[p, "a"]["keeps"] and rows[p, "b"]["keeps"]]
print(f"texts {len(T)}: faithful {sum(t['faithful'] for t in T)}; texts that lose an edge {sum(t['lost'] > 0 for t in T)}, gain an edge {sum(t['added'] > 0 for t in T)}; rule on the annotated edges gives the gold answer {sum(t['keeps'] for t in T)}; ambiguous {sum(t['amb'] for t in T)}")
print(f"pairs {len(prs)}: both texts faithful {len(F)}; annotated graph still answers both {len(C)}; ambiguous text among the faithful pairs {sum(rows[p, s]['amb'] for p in F for s in 'ab')}")
st = lambda q: [P[p]["story_id"] for p in q]
out = dict(texts=len(T), faithful_texts=sum(t["faithful"] for t in T), pairs=len(prs), faithful_pairs=F, readers={})
for (m, arm), (ok, raw) in R.items():
    un = [p for p in prs if p not in F]
    agree = [edges(raw[p + (120 if s == "b" else 0)]) == r["ann"] for (p, s), r in rows.items() if r["ann"]]
    f_ed = [edges(raw[p + (120 if s == "b" else 0)]) == r["ann"] for (p, s), r in rows.items() if r["faithful"]]
    out["readers"][f"{m} {arm}"] = dict(all=boot([ok[p] for p in prs], st(prs)), faithful=boot([ok[p] for p in F], st(F)), unfaithful=boot([ok[p] for p in un], st(un)))
    cut = [edges(raw[p + (120 if s == "b" else 0)]) is None for (p, s), r in rows.items()]
    whole = [edges(raw[p + (120 if s == "b" else 0)]) == r["ann"] for (p, s), r in rows.items() if r["faithful"] and edges(raw[p + (120 if s == "b" else 0)]) is not None]
    print(f"   edge line cut in the saved output: {sum(cut)} of {len(cut)}; edge set equals the annotation on faithful texts with a complete line {100 * np.mean(whole):.1f} (n={len(whole)})")
    print(f"{m:13s} {arm:9s} pair accuracy: all {boot([ok[p] for p in prs], st(prs))} | faithful {boot([ok[p] for p in F], st(F))} ({sum(ok[p] for p in F)}/{len(F)}) | changed {boot([ok[p] for p in un], st(un))} | edge set equals the annotation: all non-empty texts {100 * np.mean(agree):.1f}, faithful texts {100 * np.mean(f_ed):.1f}")
json.dump(out, open("results/reader/r109/result.json", "w"), indent=1)
if "-v" in sys.argv:
    for (p, s), r in sorted(rows.items(), key=lambda z: z[1]["n"]):
        if not r["faithful"]:
            print(f"  #{r['n']} pair {p}{s}{' ?' if r['amb'] else ''} missing {sorted(r['gold'] - r['ann'])} extra {sorted(r['ann'] - r['gold'])}")
