"""Round 102 aggregation (CPU): reader pair accuracy on LLM-rewritten E4a pairs, with the judge-based faithfulness filter.

usage: python tools/analyze_r102.py results/kaggle_out_R102_a/rw0 results/kaggle_out_R102_a/rw1 [--out results/reader/r102.json]
Writers: L (Llama-3.1-8B), Q (Qwen3-14B). Judges: the other family (L judged by Qwen3-14B, Q by Llama). Readers: llama (Llama-3.1-8B), q8 (Qwen3-8B).
Cells with the writer in the reader's family are marked (same family). Cluster bootstrap over stories.
"""
import json, sys, os, numpy as np

JUDGE_OF = {"L": "judge_q14_on_L", "Q": "judge_llama_on_Q"}
JUDGE_ORIG = {"L": "judge_q14_on_orig", "Q": "judge_llama_on_orig"}
SAME = {("L", "llama"), ("Q", "q8")}


def load(d, name):
    return json.load(open(os.path.join(d, name + ".json")))


def boot(vals, cl, B=4000, seed=0):
    vals = np.asarray(vals, float); cl = np.asarray(cl); u = np.unique(cl); rng = np.random.default_rng(seed)
    idx = {c: np.where(cl == c)[0] for c in u}
    st = [vals[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(B)]
    return float(vals.mean()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def main():
    args = sys.argv[1:]; out = "results/reader/r102.json"
    if "--out" in args:
        k = args.index("--out"); out = args[k + 1]; args = args[:k] + args[k + 2:]
    dirs = args
    recs = []
    for d in dirs:
        meta = load(d, "meta"); n = len(meta); q = load(d, "queries")
        tx = {"L": load(d, "texts_L"), "Q": load(d, "texts_Q")}
        jd = {w: load(d, JUDGE_OF[w]) for w in "LQ"}; jo = {w: load(d, JUDGE_ORIG[w]) for w in "LQ"}
        rd = {(r, w): load(d, f"read_{r}_{w}") for r in ("llama", "q8") for w in ("L", "Q", "orig")}
        exp = [[e for _, _, e in qs] for qs in q]
        names = [set(x for a, b, _ in qs for x in (a, b)) for qs in q]
        for i in range(n):
            r = dict(story=meta[i]["story_id"], graph=meta[i]["graph_id"], kind=meta[i]["kind"])
            for w in "LQ":
                r[f"faith_{w}"] = all(jd[w][k] == exp[k] for k in (i, n + i))
                r[f"judge_orig_{w}"] = all(jo[w][k] == exp[k] for k in (i, n + i))
                r[f"judge_q_orig_{w}"] = float(np.mean([a == b for k in (i, n + i) for a, b in zip(jo[w][k], exp[k])]))
                r[f"names_{w}"] = all(nm.lower() in tx[w][k].lower() for k in (i, n + i) for nm in names[k])
                r[f"judge_q_rw_{w}"] = float(np.mean([a == b for k in (i, n + i) for a, b in zip(jd[w][k], exp[k])]))
            for (rr, w), v in rd.items():
                r[f"ok_{rr}_{w}"] = v[i]["answer"] == meta[i]["label_a"] and v[n + i]["answer"] == meta[i]["label_b"]
            recs.append(r)
    N = len(recs); cl = [r["story"] for r in recs]; get = lambda k: np.array([r[k] for r in recs], float)
    res = dict(n_pairs=N, cells={}, judge_orig={}, faithful_rate={}, names_rate={})
    for w in "LQ":
        res["judge_orig"][w] = dict(pair_all_correct=float(get(f"judge_orig_{w}").mean()), query_acc=float(get(f"judge_q_orig_{w}").mean()))
        res["faithful_rate"][w] = float(get(f"faith_{w}").mean()); res["names_rate"][w] = float(get(f"names_{w}").mean())
    for w in "LQ":
        for rr in ("llama", "q8"):
            ok, o = get(f"ok_{rr}_{w}"), get(f"ok_{rr}_orig")
            c = dict(same_family=(w, rr) in SAME, orig=boot(o, cl), rewritten_all=boot(ok, cl), loss_all=boot(o - ok, cl))
            for nm, m in (("faithful", get(f"faith_{w}") > 0), ("names_kept", get(f"names_{w}") > 0), ("faithful_and_names", (get(f"faith_{w}") > 0) & (get(f"names_{w}") > 0))):
                if m.sum() >= 10:
                    c[nm] = dict(n=int(m.sum()), rewritten=boot(ok[m], list(np.array(cl)[m])), orig_same_pairs=boot(o[m], list(np.array(cl)[m])), loss=boot((o - ok)[m], list(np.array(cl)[m])))
            res["cells"][f"writer_{w}__reader_{rr}"] = c
    json.dump(res, open(out, "w"), indent=1)
    f = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    print(f"pairs {N}; judge accuracy on the original texts (all queries of a pair right): {res['judge_orig']}; faithful rate {res['faithful_rate']}; names kept {res['names_rate']}")
    for k, c in res["cells"].items():
        print(f"{k:28s}{' (same family)' if c['same_family'] else '              '} orig {f(c['orig'])} | rewritten all {f(c['rewritten_all'])} | loss {f(c['loss_all'])}", end="")
        if "faithful" in c:
            print(f" | faithful n={c['faithful']['n']} rewritten {f(c['faithful']['rewritten'])} loss {f(c['faithful']['loss'])}", end="")
        print()


if __name__ == "__main__":
    main()
