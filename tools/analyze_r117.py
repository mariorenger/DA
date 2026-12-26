"""Round 117 on the registered thresholds, written before any output was seen. Usage: python3 tools/analyze_r117.py [results/r117]"""
import gzip, json, os, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import twin_shortcuts as S
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r117"; rng = np.random.default_rng(117)
FIRST = "X without parents: raw; else first variable in the text"; BEST = "X without parents: raw; else a parent of Y, not a descendant of X"
def boot(v, cl=None):
    v = np.asarray(v, float); _, c = np.unique(np.arange(len(v)) if cl is None else cl, return_inverse=True); s, m = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); b = s[i].sum(1) / m[i].sum(1)
    return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; P = {s: [p for p in R if p["set"] == s] for s in ("main", "hard")}; C = [json.loads(l) for l in gzip.open("results/synth/collider_r117.jsonl.gz", "rt")]
rule = {s: {k: np.mean([[all(S.answers(p[a])[k] == p[a]["label"] for a in "ab") for p in P[s]] for _ in range(20)], 0) for k in (FIRST, BEST)} for s in P}; H = {k: [] for k in "abc"}
rd = lambda d, n: pd.read_csv(f"{ROOT}/alltrace_{d}/items_{n}.csv.gz"); pair = lambda x: (lambda ok, n: ok[:n] & ok[n:])((x.pred == x.gold).to_numpy(), len(x) // 2)
for M in ("q3", "llama"):
    print(f"\n== {M}"); D = {}; tr = {a: json.load(open(f"{ROOT}/alltrace_at_{M}_{a}/summary.json"))["train"] for a in ("direct3", "localbal")}; print("training", {a: (t["steps"], t["planned"], t["n_examples"], round(t["minutes"])) for a, t in tr.items()}); valid = {a: t["steps"] == t["planned"] for a, t in tr.items()}
    for f in ("local", "direct", "direct3"):
        d = f"s117_{M}_{f}"; c = rd(d, "check"); print(f"{f}: development check right {100 * c.ok.mean():.1f}")
        for s in P:
            x = rd(d, s); assert list(x.key) == [p["id"] + a for a in "ab" for p in P[s]] and list(x.gold) == [p[a]["label"] for a in "ab" for p in P[s]]; D[s, f] = pair(x); print(f"  {s} pair {T(boot(D[s, f]))} question {100 * x.ok.mean():.1f} answered {100 * x.pred.notna().mean():.1f} continued {int(x.continued.sum())}")
        x = rd(d, "agree"); D["agree", f] = (x.pred == x.gold).to_numpy(); print(f"  agree {T(boot(D['agree', f]))} n {len(x)}")
    df = lambda s, a, b: boot(D[s, a].astype(float) - D[s, b]); a, b = df("main", "local", "direct3"), df("hard", "local", "direct3")
    H["a"].append((a[0] >= 10 and a[1] > 0 and D["agree", "local"].mean() >= .7) if valid["direct3"] else None); H["b"].append(b[1] > 0 if valid["direct3"] else None); print("local minus direct3: main", T(a), "| hard", T(b), "| agree", T(df("agree", "local", "direct3")))
    print("direct3 minus direct: main", T(df("main", "direct3", "direct")), "| hard", T(df("hard", "direct3", "direct"))); gap = df("main", "local", "direct")[0]; got = df("main", "direct3", "direct")[0]; print(f"share of the 1x gap closed on main: {got / gap:.2f} ->", "needs less data" if got >= gap / 2 else "three times the questions do not replace the written search")
    for s in P:
        for k in rule[s]: print(f"  {s}, rule {100 * rule[s][k].mean():.1f} | local minus rule {T(boot(D[s, 'local'] - rule[s][k]))} | direct3 minus rule {T(boot(D[s, 'direct3'] - rule[s][k]))} | {k}")
    for n in ("big", "small"): print(f"development {n}, direct3 pair {T(boot(pair(rd(f'at_{M}_direct3', n))))}, localbal pair (first 50) {T(boot(pair(rd(f'at_{M}_localbal', n))))}")
    ok = []
    for s in ("cl_collider", "syn_causes", "syn_not"):
        r = [c for c in C if c["set"] == s]; y, x = rd(f"at_{M}_localbal", s), rd(f"s117_{M}_local", s); assert list(x.key.astype(str)) == list(y.key.astype(str)) == [str(c["key"]) for c in r]; cl = [c["story"] or c["key"] for c in r]; m = 100 * y.ok.mean(); ok.append(m >= 80); print(f"collider {s}: balanced {T(boot(y.ok, cl))} old {T(boot(x.ok, cl))} n {len(r)} | balanced by answer", y.groupby("gold").ok.mean().round(3).to_dict())
    H["c"].append(all(ok) if valid["localbal"] else None); old = pd.read_csv(f"results/alltrace_r115/alltrace_at_{M}_local/items_cladder.csv.gz").set_index("key")
    for f in (f"at_{M}_localbal", f"s117_{M}_direct3"): x = rd(f, "cladder"); print(f"CLADDER 440 {f}: {100 * x.ok.mean():.1f}, minus the saved local {T(boot(x.ok.to_numpy().astype(float) - old.loc[x.key, 'ok'].to_numpy()))}", x.groupby("qtype").ok.mean().round(2).to_dict())
print("\nMet (Qwen3-8B, Llama); None means that training stopped early:", {f"H-117{k}": v for k, v in H.items()})
