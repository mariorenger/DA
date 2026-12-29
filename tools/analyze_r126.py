"""Round 126 on the registered rules, written before any run. Runs trained with the corrected opening-only targets.
usage: python3 tools/analyze_r126.py [results/r126]"""
import glob, gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from r126_artifact import extra, renamed      # counter corrected after stage A of Qwen3-8B, before any stage B run (REVIEW.md); the first version is printed beside it
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r126"; RUNS = dict(local=(0, 1, 2), direct3=(0, 1)); rng = np.random.default_rng(126)
P = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r126.jsonl.gz", "rt")]; BEFORE = dict(q3=dict(main=56.3, hard=49.8), llama=dict(main=56.3, hard=56.5))      # mean local minus mean direct3 of the uncorrected runs, Rounds 117 and 123, other pairs
def ci(v): v = np.asarray(v, float); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
def steps(m, a, s):
    g = glob.glob(f"{ROOT}/alltrace_at126_{m}_{a}_s{s}/summary.json")
    if not g: return None
    t = json.load(open(g[0]))["train"]; return t["steps"] == t["planned"]
def read(m, a, s, name, tag="s126"):
    g = sorted(glob.glob(f"{ROOT}/alltrace_{tag}_{m}_{a}_s{s}*/items_{name}.csv.gz")); return pd.read_csv(g[0]) if g else None
def pairs(x): ok = (x.pred == x.gold).to_numpy(); n = len(ok) // 2; assert [k[:-1] for k in x.key[:n]] == [k[:-1] for k in x.key[n:]]; return (ok[:n] & ok[n:]).astype(float)
if __name__ == "__main__":
    for m in ("q3", "llama"):          # stage A: extra text on the development pairs of local seeds 0 and 1, more than 5% stops the model
        g = [glob.glob(f"{ROOT}/alltrace_at126_{m}_local_s{s}/items_big.csv*") for s in (0, 1)]
        if all(g): e = pd.concat([pd.read_csv(x[0]) for x in g]); w = renamed(e.raw.astype(str)); e = extra(e.raw.astype(str)); print(f"stage A {m}: extra text in {100 * e.mean():.1f}% ({100 * (e | w).mean():.1f}% by the first counter) of {len(e)} development outputs -> {'STOP' if e.mean() > .05 else 'go on'}")
    V = {}; REF = json.load(open("results/synth/r126_refs.json"))
    for m in ("q3", "llama"):
        D, share = {}, {}
        for a, S in RUNS.items():
            for s in S:
                if not steps(m, a, s): print(m, a, s, "training missing or stopped early: no verdict for this model"); continue
                o = []
                for n in ("main", "hard"):
                    x = read(m, a, s, n)
                    if x is None: continue
                    assert [k[:-1] for k in x.key[: len(x) // 2]] == [p["id"] for p in P if p["set"] == n]; D[n, a, s] = pairs(x); share[n, a, s] = 100 * float(extra(x.raw).mean()); o.append(f"{n} {T(ci(D[n, a, s]))}, extra text {share[n, a, s]:.1f}% ({100 * float((extra(x.raw) | renamed(x.raw)).mean()):.1f}% by the first counter)")
                x = read(m, a, s, "agree"); o += [f"agree {100 * (x.pred == x.gold).mean():.1f}"] if x is not None else []; x = read(m, a, s, "main", "o126"); o += [f"Round 117 main pairs {T(ci(pairs(x)))}"] if x is not None else []; print(m, a, f"seed {s}:", "; ".join(o))
        for n, h in (("main", "a"), ("hard", "b")):
            if sum((n, a, s) in D for a, S in RUNS.items() for s in S) < 5: V[m, h] = None; continue
            r = ci(np.mean([D[n, "local", s] for s in RUNS["local"]], 0) - np.mean([D[n, "direct3", s] for s in RUNS["direct3"]], 0)); V[m, h] = (r[0] >= 10 or n == "hard") and r[1] > 0
            each = [ci(D[n, "local", s] - D[n, "direct3", t]) for s in RUNS["local"] for t in RUNS["direct3"]]
            print(f"{m} {n}: mean local minus mean direct3 {T(r)} -> {V[m, h]}; before the correction {BEFORE[m][n]}, {'less than half of it' if r[0] < BEFORE[m][n] / 2 else 'at least half of it'}; smallest of the six single comparisons {T(min(each))}; local runs span {100 * np.ptp([D[n, 'local', s].mean() for s in RUNS['local']]):.0f} points")
        for n in ("main", "hard"):          # reading (5): references saved before any output, tools/r126_refs.py
            if any((n, "local", s) not in D for s in RUNS["local"]): V[m, "chooser"] = None; continue
            L = np.mean([D[n, "local", s] for s in RUNS["local"]], 0); q = np.array([REF[n][p["id"]] for p in P if p["set"] == n]); c = ci(L - q[:, 0]); print(f"{m} {n}: mean local minus learned chooser ({100 * q[:, 0].mean():.1f}) {T(c)}" + (f", minus the best one-look rule ({100 * q[:, 1].mean():.1f}) {T(ci(L - q[:, 1]))}" if n == "main" else ""))
            if n == "hard": V[m, "chooser"] = c[1] > 0
        # reading (3) on the same questions: the opened Round 117 main pairs, uncorrected runs against corrected runs
        o = {(a, s): read(m, a, s, "main", "o126") for a, S in RUNS.items() for s in S}
        if all(x is not None for x in o.values()):
            r = ci(np.mean([pairs(o["local", s]) for s in RUNS["local"]], 0) - np.mean([pairs(o["direct3", s]) for s in RUNS["direct3"]], 0)); print(f"{m} Round 117 main pairs, the same questions as before the correction: mean local minus mean direct3 {T(r)}, before {BEFORE[m]['main']} -> {'at least half of the reported gain came with the error' if r[0] < BEFORE[m]['main'] / 2 else 'more than half of the gain remains'}")
        V[m, "c"] = max(share.values()) <= 2 if len(share) == 10 else None
    print({f"H-126{h}": {m: V.get((m, h)) for m in ("q3", "llama")} for h in "abc"})
    c = [V.get((m, "chooser")) for m in ("q3", "llama")]; print("reading (5):", "undecided" if None in c else "counts on the graph do not explain the result" if all(c) else "the present sentence stays: a chooser with counts is not ruled out", c)
