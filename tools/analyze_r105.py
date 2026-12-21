"""Round 105 aggregation (CPU): QLoRA reader trained with (aug) and without (noaug) syntactic renderings; paired bootstrap over pairs.
usage: python tools/analyze_r105.py results/kaggle_out_R105_a/results results/kaggle_out_R105_b/results [--out results/reader/r105.json]"""
import json, sys, numpy as np

SETS = ["orig", "chain", "changes", "passive", "depends", "free_L", "free_Q"]
PROMPTED = {"q3": dict(orig=100.0, chain=94.2, changes=95.8, passive=89.2, depends=89.2, free_L=65.8, free_Q=90.0),
            "llama": dict(orig=100.0, chain=95.0, changes=96.7, passive=73.3, depends=71.7, free_L=74.2, free_Q=90.8)}

def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); n = len(x)
    st = [x[rng.integers(0, n, n)].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]

def main():
    args = sys.argv[1:]; out = "results/reader/r105.json"
    if "--out" in args:
        k = args.index("--out"); out = args[k + 1]; args = args[:k] + args[k + 2:]
    res = {}; f = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
    for root, model in zip(args, ("q3", "llama")):
        S = {arm: json.load(open(f"{root}/synaug_sa_{model}_{arm}/summary.json")) for arm in ("aug", "noaug")}
        res[model] = {"train": {a: S[a]["train"] for a in S}}
        print("==", model, {a: round(S[a]["train"]["final_loss"], 4) for a in S})
        for s in SETS:
            a = np.array(S["aug"]["sets"][s]["pair_ok"], float); b = np.array(S["noaug"]["sets"][s]["pair_ok"], float)
            c = dict(aug=boot(a), noaug=boot(b), aug_minus_noaug=boot(a - b), aug_edges=S["aug"]["sets"][s]["edges_exact"], noaug_edges=S["noaug"]["sets"][s]["edges_exact"], prompted=PROMPTED[model][s])
            res[model][s] = c
            print(f"{s:8s} aug {f(c['aug'])} | noaug {f(c['noaug'])} | aug-noaug {f(c['aug_minus_noaug'])} | prompted {c['prompted']:.1f} | edge-set exact aug {100*c['aug_edges']:.0f} noaug {100*c['noaug_edges']:.0f}")
    json.dump(res, open(out, "w"), indent=1)

main()
