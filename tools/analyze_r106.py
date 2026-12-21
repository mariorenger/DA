"""Round 106 aggregation (CPU): aug2 (mix with passive, two epochs) against noaug and aug of Round 105, paired bootstrap over pairs.
usage: python tools/analyze_r106.py [--out results/reader/r106.json]"""
import json, sys, numpy as np

SETS = ["orig", "chain", "changes", "passive", "depends", "free_L", "free_Q"]
ROOT = {"q3": ("results/kaggle_out_R105_a/results", "results/kaggle_out_R106_a/results"), "llama": ("results/kaggle_out_R105_b/results", "results/kaggle_out_R106_a/results")}
PROMPTED = {"q3": dict(orig=100.0, chain=94.2, changes=95.8, passive=89.2, depends=89.2, free_L=65.8, free_Q=90.0),
            "llama": dict(orig=100.0, chain=95.0, changes=96.7, passive=73.3, depends=71.7, free_L=74.2, free_Q=90.8)}

def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); n = len(x)
    st = [x[rng.integers(0, n, n)].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]

def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "results/reader/r106.json"
    f = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"; res = {}
    for model, (r5, r6) in ROOT.items():
        L = lambda root, arm: json.load(open(f"{root}/synaug_sa_{model}_{arm}/summary.json"))
        A2, NA, AU = L(r6, "aug2"), L(r5, "noaug"), L(r5, "aug")
        res[model] = {"train_aug2": A2["train"], "model": A2["model"]}
        print("==", model, A2["model"], "final loss", round(A2["train"]["final_loss"], 5))
        for s in SETS:
            g = lambda S: np.array(S["sets"][s]["pair_ok"], float)
            a2, na, au = g(A2), g(NA), g(AU)
            c = dict(aug2=boot(a2), noaug=boot(na), aug=boot(au), aug2_minus_noaug=boot(a2 - na), aug2_minus_aug=boot(a2 - au), prompted=PROMPTED[model][s])
            res[model][s] = c
            print(f"{s:8s} aug2 {f(c['aug2'])} | noaug {100*c['noaug'][0]:.1f} aug {100*c['aug'][0]:.1f} prompted {c['prompted']:.1f} | aug2-noaug {f(c['aug2_minus_noaug'])} | aug2-aug {f(c['aug2_minus_aug'])}")
    json.dump(res, open(out, "w"), indent=1)

main()
