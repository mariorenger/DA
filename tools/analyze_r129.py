"""Round 129 on the registered rules, written before any trained run. mix = the causal questions of `local` plus conversations the model wrote itself, 1:1.
usage: python3 tools/analyze_r129.py [results/r129]"""
import glob, gzip, json, os, pickle, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import score_math500 as M, analyze_r126 as R
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r129"; R.ROOT = "results/r126"; rng = np.random.default_rng(129); m5 = "results/math500/math500_"
BEFORE = dict(q3=[m5 + "q3_before.json.gz", m5 + "q3_before_2.json.gz"], llama=[m5 + "llama_before.json.gz"]); LOCAL = dict(q3=[m5 + "q3_after.json.gz", m5 + "q3_after_2.json.gz"], llama=[m5 + "llama_after.json.gz", m5 + "llama_after_2a.json.gz", m5 + "llama_after_2b.json.gz"])
def boot(v): b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
def mixed(m, s): g = glob.glob(f"{ROOT}/alltrace_t129_{m}_mix_s{s}/summary.json"); t = json.load(open(g[0]))["train"] if g else None; return bool(t) and t["steps"] == t["planned"]
def look(F):          # how the outputs are written: opening of the training form, cut at the limit, mean length
    D = [json.load(gzip.open(f, "rt")) for f in F]; X = [x for d in D for x in d["items"]]; B = D[0]["args"]["budget"]
    return f"opens with 'Let X' {100 * np.mean([bool(re.match(r'\s*Let [A-Z]\b', x['raw'])) for x in X]):.0f}%, cut {100 * np.mean([x['tokens'] >= B - 1 for x in X]):.1f}%, {np.mean([x['tokens'] for x in X]):.0f} tokens"
if __name__ == "__main__":
    for m in ("q3", "llama"):
        V = {}; F = {s: f"{ROOT}/math500_m129_{m}_mix_s{s}/items.json.gz" for s in (0, 1)}; S = [s for s in F if os.path.exists(F[s]) and mixed(m, s)]
        if not S: print(m, "no finished run"); continue
        L = [f for f in LOCAL[m] if os.path.exists(f)]; D = {n: M.load(",".join(f))[0] for n, f in {"before": BEFORE[m], "local": L, **{s: [F[s]] for s in S}}.items()}; print(f"{m} before: {look(BEFORE[m])}; local: {look(L)}; " + "; ".join(f"mix {s}: {look([F[s]])}" for s in S))
        def diff(a, b): I = sorted(set.intersection(*(set(D[x]) for x in a + b))); v = lambda X: np.mean([[float(D[x][i][0]) for i in I] for x in X], 0); return boot(v(a) - v(b)), len(I), 100 * v(a).mean(), 100 * v(b).mean()
        for s in S: r, n, x, y = diff([s], ["local"]); V["b", s] = n >= 400 and r[1] > 0; print(f"  MATH-500, mix {s} minus local on {n}: {x:.1f} against {y:.1f}, {R.T(r)}"); r, n, x, y = diff([s], ["before"]); print(f"  MATH-500, mix {s} minus before on {n}: {x:.1f} against {y:.1f}, {R.T(r)}")
        print(f"  stage 1: {'undecided, the answers of local are not complete' if len(D['local']) < 400 else 'go on to seed 1' if V.get(('b', 0)) else 'STOP'}")
        P = {}
        for s in S:
            for n in ("main", "hard"):
                g = glob.glob(f"{ROOT}/alltrace_s129_{m}_mix_s{s}*/items_{n}.csv.gz")
                if g: x = pd.read_csv(g[0]); assert [k[:-1] for k in x.key[: len(x) // 2]] == [p["id"] for p in R.P if p["set"] == n]; P["mix", n, s] = R.pairs(x); print(f"  {n}, mix {s}: {R.T(boot(P['mix', n, s]))}")
        for a, K in R.RUNS.items():
            for s in K:
                for n in ("main", "hard"):
                    x = R.read(m, a, s, n)
                    if x is not None and R.steps(m, a, s): P[a, n, s] = R.pairs(x)
        if len(S) == 2:
            r, n, x, y = diff(S, ["before"]); V["a"] = n >= 400 and r[1] > -5; print(f"  (a) mean mix minus before on {n}: {x:.1f} against {y:.1f}, {R.T(r)} -> {V['a']}" + ("" if V["a"] else ", a loss remains" if r[2] < 0 else ", undecided: no loss shown, a loss of 5 points not ruled out")); V["b"] = V["b", 0] and V["b", 1]; avg = lambda a, n: np.mean([P[a, n, s] for s in (S if a == "mix" else R.RUNS[a])], 0)
            try:
                c = {n: boot(avg("mix", n) - avg("direct3", n)) for n in ("main", "hard")}; V["c"] = all(r[1] > 0 for r in c.values()); d = boot(np.concatenate([avg("mix", n) - avg("local", n) for n in ("main", "hard")])); V["d"] = d[1] > -10
                print("  (c) mean mix minus mean direct3: " + ", ".join(f"{n} {R.T(r)}" for n, r in c.items()) + f" -> {V['c']}\n  (d) mean mix minus mean local on 200 pairs {R.T(d)} -> {V['d']}")
            except KeyError as e: print("  (c), (d): a run is missing", e)
            print(f"{m}:", {f"H-129{h}": V.get(h) for h in "abcd"})
