"""Round 128 on the registered rules, written before any output: the corrected adapters of Round 126 on CLADDER 660, on the hard pairs and `agree` questions of Round 117, and with the formula written in advance.
usage: python3 tools/analyze_r128.py [results/r128]"""
import glob, sys; sys.path[:0] = ["tools", "."]
import numpy as np, pandas as pd
import master_table as M
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r128"; RUNS = dict(local=(0, 1, 2), direct3=(0, 1)); OTHER = dict(yes="no", no="yes"); V = {}
T = lambda b: f"{b[0]:.1f} [{b[1]:.1f}, {b[2]:.1f}]"
def get(tag, m, a, s, name): g = glob.glob(f"{ROOT}/alltrace_{tag}128_{m}_{a}_s{s}/items_{name}.csv.gz"); return g[0] if g else None
for m in ("q3", "llama"):
    print("==", m); C = {}
    for a, S in RUNS.items():
        for s in S:
            o = []
            for n in ("hard", "agree"):
                f = get("s", m, a, s, n)
                if f: x = pd.read_csv(f); x["ok"] = x.pred == x.gold; o.append(f"{n} {T(M.boot(*M.unit(x, n)))}")
            f = get("c", m, a, s, "cladder")
            if f:
                x = M.load(dict(file=f, method=a, dataset="cl660")); C[a, s] = x; k = (x.qtype == "backadj").to_numpy(); c = x.qtype == "collider_bias"; o.append(f"CLADDER {T(M.boot(x.ok.to_numpy(float), pd.factorize(x.story)[0]))}, choice of variable {100 * x.ok[k].mean():.1f} (n {k.sum()}), rest {100 * x.ok[~k].mean():.1f}, collider {int(x.ok[c].sum())} of {int(c.sum())}")
            print(f"  {a} seed {s}: " + ("; ".join(o) or "missing"))
    if len(C) == 5:
        K = [list(x.key) for x in C.values()]; assert all(k == K[0] for k in K); x = C["local", 0]; mean = lambda a: np.mean([C[a, s].ok.to_numpy(float) for s in RUNS[a]], 0); L, D = mean("local"), mean("direct3"); b = (x.qtype == "backadj").to_numpy()
        for n, k in (("all 660", b | ~b), ("107 on the choice of a variable", b), ("553 others", ~b)):
            c = pd.factorize(x.story[k])[0]; r = M.boot((L - D)[k], c); one = [100 * (C["local", i].ok[k].mean() - C["direct3", j].ok[k].mean()) for i in RUNS["local"] for j in RUNS["direct3"]]; print(f"  {n}: local {T(M.boot(L[k], c))}, direct3 {T(M.boot(D[k], c))}, difference {T(r)}, single comparisons {min(one):.1f} to {max(one):.1f}")
            if n.startswith("107"): V["a", m] = r[1] > 0
    for a in RUNS:
        F = {(k, s): get("f", m, a, 0, f"{k}_{s}") for k in ("own", "swap") for s in ("main", "hard")}
        if all(F.values()):
            o, w = (pd.concat([pd.read_csv(F[k, s]).assign(set=s) for s in ("main", "hard")], ignore_index=True) for k in ("own", "swap")); assert list(o.key) == list(w.key); c = pd.factorize(o.set + o.key.str[:-1])[0]; fol = (w.pred == w.gold.map(OTHER)).to_numpy(float); V["b", m, a] = bool(fol.mean() >= .9); print(f"  {a} seed 0, formula written in advance ({len(o)}): own right {T(M.boot((o.pred == o.gold).to_numpy(float), c))}, twin's formula followed {T(M.boot(fol, c))}")
print("H-128a", {m: V.get(("a", m)) for m in ("q3", "llama")}, "| H-128b", {k[1:]: v for k, v in V.items() if k[0] == "b"})
