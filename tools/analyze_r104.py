"""Round 104 aggregation (CPU): pair accuracy by syntax and demonstration arm, paired bootstrap over pairs; split by foldable mediator.
usage: python tools/analyze_r104.py results/kaggle_out_R104_a/unz [--out results/reader/r104.json]"""
import json, sys, numpy as np

def boot(x, B=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed); n = len(x)
    st = [x[rng.integers(0, n, n)].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]

def main():
    args = sys.argv[1:]; out = "results/reader/r104.json"
    if "--out" in args:
        k = args.index("--out"); out = args[k + 1]; args = args[:k] + args[k + 2:]
    root = args[0]; res = {}
    for model in ("q3", "llama"):
        S = json.load(open(f"{root}/syntax_syn_{model}/summary.json")); res[model] = {}
        for v in ("orig", "passive", "chain", "depends", "changes"):
            b, d = np.array(S[f"{v}__base"]["pair_ok"], float), np.array(S[f"{v}__div"]["pair_ok"], float)
            ch = np.array(S[f"{v}__base"]["has_chain"], bool)
            res[model][v] = dict(base=boot(b), div=boot(d), div_minus_base=boot(d - b), base_chain=boot(b[ch]), base_nochain=boot(b[~ch]), n_chain=int(ch.sum()), n=len(b))
    json.dump(res, open(out, "w"), indent=1)
    f = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
    for m, r in res.items():
        print("==", m)
        for v, c in r.items():
            print(f"{v:8s} base {f(c['base'])} | div {f(c['div'])} | div-base {f(c['div_minus_base'])} | base chain-pairs {f(c['base_chain'])} (n={c['n_chain']}) vs others {f(c['base_nochain'])}")

main()
