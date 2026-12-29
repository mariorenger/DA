"""Round 127 on the registered rules, written before any run. `branch` against `length`, two seeds, and against the three `local` runs of Round 126, on the 200 main and hard pairs of Round 126.
usage: python3 tools/analyze_r127.py [results/r127 [results/r126]]      --start only checks the condition to start on the `local` runs of Round 126"""
import glob, gzip, json, re, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np, pandas as pd
import r127_first_fault as F
from r126_artifact import extra
from r127_branches import lines
A = [a for a in sys.argv[1:] if not a.startswith("--")]; ROOT, R126 = (A + ["results/r127", "results/r126"][len(A):])[:2]; rng = np.random.default_rng(127); OC, DE = "down: collider open, chain free", "set: is a descendant of X"
def items(root, tag, m, a, s):
    o = []
    for n in ("main", "hard"):
        g = sorted(glob.glob(f"{root}/alltrace_{tag}_{m}_{a}_s{s}*/items_{n}.csv.gz"))
        if not g: return None
        x = pd.read_csv(g[0]); x["set"] = n; o.append(x)
    x = pd.concat(o, ignore_index=True); x["ok"] = x.pred == x.gold; x["id"] = x.key.str[:-1]; x["br"] = [lines(re.sub(r"[ \t]+$", "", str(t), flags=re.M)) for t in x.raw]; return x
def finished(m, a, s):
    g = glob.glob(f"{ROOT}/alltrace_t127_{m}_{a}_s{s}/summary.json"); t = json.load(open(g[0]))["train"] if g else {}; return bool(g) and t["steps"] == t["planned"]
def counts(x, b): return x.groupby(["set", "id"], sort=True).br.apply(lambda v: pd.Series([sum(r for l in v for k, r in l if k == b), sum(k == b for l in v for k, _ in l)], index=["r", "n"])).unstack()      # per pair: right, all
def share(L, b):                  # share of the steps of kind b that are right, resampled over pairs; L is a list of runs on the same pairs
    c = [counts(x, b).to_numpy(float) for x in L]; i = rng.integers(0, len(c[0]), (4000, len(c[0]))); p = np.mean([v[:, 0].sum() / max(v[:, 1].sum(), 1) for v in c]); return p, np.mean([v[i, 0].sum(1) / np.maximum(v[i, 1].sum(1), 1) for v in c], 0), [int(v[:, 1].sum()) for v in c]
def diff(L, K, b):                # the same resampled pairs for both arms
    c, d = [counts(x, b).to_numpy(float) for x in L], [counts(x, b).to_numpy(float) for x in K]; i = rng.integers(0, len(c[0]), (4000, len(c[0]))); f = lambda C, i: np.mean([v[i, 0].sum(-1) / np.maximum(v[i, 1].sum(-1), 1) for v in C], 0); a = np.arange(len(c[0])); w = f(c, i) - f(d, i); return 100 * (f(c, a) - f(d, a)), 100 * np.quantile(w, .025), 100 * np.quantile(w, .975)
def pairs(x): return x.groupby(["set", "id"], sort=True).ok.all().to_numpy(float)
def ci(v): b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
if __name__ == "__main__":
    go, V = {}, {}
    for m in ("q3", "llama"):
        loc = [items(R126, "s126", m, "local", s) for s in (0, 1, 2)]; loc = loc if all(x is not None for x in loc) else None
        if loc:
            p, _, n = share(loc, DE); go[m] = p <= .5; print(f"{m} local of Round 126: true descendants recognised {100 * p:.1f}% (n {n}), opened collider {100 * share(loc, OC)[0]:.1f}%, 200 pairs {T(ci(np.mean([pairs(x) for x in loc], 0)))}")
        if "--start" in sys.argv: continue
        R = {(a, s): items(ROOT, "s127", m, a, s) for a in ("branch", "length") for s in (0, 1) if finished(m, a, s)}; R = {k: v for k, v in R.items() if v is not None}
        for (a, s), x in R.items(): print(f"{m} {a} seed {s}: main {T(ci(pairs(x[x.set == 'main'])))}, hard {T(ci(pairs(x[x.set == 'hard'])))}, extra text {100 * extra(x.raw).mean():.1f}%; right steps: " + "; ".join(f"{b} {100 * share([x], b)[0]:.1f}% (n {share([x], b)[2][0]})" for b in (DE, OC, "neighbours: 3", "neighbours: 4")))
        S = [s for s in (0, 1) if ("branch", s) in R and ("length", s) in R]
        if not S: print(m, "no finished pair of runs, no verdict"); continue
        B, L = [R["branch", s] for s in S], [R["length", s] for s in S]; p, d = share(B, DE)[0], diff(B, L, OC); V[m, "a"] = bool(p >= .7 and d[0] >= 20 and d[1] > 0); print(f"{m} H-127a on seeds {S}: descendants recognised {100 * p:.1f}% (needs 70), length {100 * share(L, DE)[0]:.1f}%; opened collider branch minus length {T(d)} (needs 20, lower bound above 0) -> {V[m, 'a']}")
        r = np.mean([pairs(x) for x in B], 0) - np.mean([pairs(x) for x in L], 0); r = ci(r); above = lambda X, Y: min(pairs(x).mean() for x in X) > max(pairs(y).mean() for y in Y); V[m, "b"] = bool(r[0] >= 5 and r[1] > 0 and above(B, L)) if len(S) == 2 else None; print(f"{m} H-127b branch minus length, 200 pairs {T(r)} (needs 5, lower bound above 0, every branch run above every length run: {above(B, L)}) -> {V[m, 'b'] if len(S) == 2 else 'after stage 2'}")
        if loc: r = ci(np.mean([pairs(x) for x in B], 0) - np.mean([pairs(x) for x in loc], 0)); V[m, "c"] = bool(r[1] > 0 and above(B, loc)) if len(S) == 2 else None; print(f"{m} H-127c branch minus local {T(r)} -> {V[m, 'c'] if len(S) == 2 else 'after stage 2'}; length minus local {T(ci(np.mean([pairs(x) for x in L], 0) - np.mean([pairs(x) for x in loc], 0)))}")
    print("condition to start:", "undecided" if len(go) < 2 else "met" if all(go.values()) else "NOT met, the round is dropped", go); print(V)
