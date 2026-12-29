"""Round 123 on the registered thresholds, written before any output was seen. Usage: python3 tools/analyze_r123.py [results/r123]"""
import gzip, json, os, sys
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r123"; rng = np.random.default_rng(123)
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; P = {s: [p for p in R if p["set"] == s] for s in ("main", "hard")}
OLD = {("local", 0): "s117_{}_local", ("direct3", 0): "s117_{}_direct3"}; RUNS = [("local", 0), ("local", 1), ("local", 2), ("direct3", 0), ("direct3", 1)]


def boot(v):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)


T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"


def read(m, arm, sd, name):
    c = [f"results/r117/alltrace_{OLD[arm, sd].format(m)}"] if (arm, sd) in OLD else [f"{ROOT}/alltrace_s123_{m}_{arm}_s{sd}{x}" for x in ("", "a", "b")]
    for d in c:
        f = f"{d}/items_{name}.csv.gz"
        if os.path.exists(f): return pd.read_csv(f)


def valid(m, arm, sd):
    if sd == 0 or (m, arm, sd) == ("q3", "local", 1): return True        # trained in Rounds 115 and 117, all planned steps
    f = f"{ROOT}/alltrace_at_{m}_{arm}_s{sd}/summary.json"
    if not os.path.exists(f): return False
    t = json.load(open(f))["train"]; return t["steps"] == t["planned"]


H = {"a": {}, "b": {}}
for m in ("q3", "llama"):
    print(f"\n== {m}"); D = {}
    for arm, sd in RUNS:
        line = [f"{arm} s{sd}", "all steps" if valid(m, arm, sd) else "NOT VALID OR MISSING"]
        for s in P:
            x = read(m, arm, sd, s)
            if x is None: continue
            assert list(x.key) == [p["id"] + a for a in "ab" for p in P[s]] and list(x.gold) == [p[a]["label"] for a in "ab" for p in P[s]]
            ok = (x.pred == x.gold).to_numpy(); n = len(ok) // 2; D[s, arm, sd] = ok[:n] & ok[n:]; line.append(f"{s} {T(boot(D[s, arm, sd]))}")
        x = read(m, arm, sd, "agree"); line += [f"agree {100 * (x.pred == x.gold).mean():.1f}"] if x is not None else []
        print(" | ".join(line))
    for s, h in (("main", "a"), ("hard", "b")):
        for arm in ("local", "direct3"):
            v = [100 * D[s, a, i].mean() for a, i in RUNS if a == arm and (s, a, i) in D]
            if v: print(f"{s} {arm}: runs {len(v)}, min {min(v):.1f}, max {max(v):.1f}, mean {np.mean(v):.1f}")
        for i in (1, 2):
            if (s, "local", i) in D and (s, "direct3", 1) in D:
                r = boot(D[s, "local", i].astype(float) - D[s, "direct3", 1]); good = valid(m, "local", i) and valid(m, "direct3", 1); H[h][m, i] = ((r[0] >= 10 if h == "a" else True) and r[1] > 0) if good else None
                print(f"{s}: local s{i} minus direct3 s1 {T(r)} -> {H[h][m, i]}")
    c = {(arm, i): x for arm, i in RUNS[1:3] + RUNS[4:] if (x := read(m, arm, i, "cladder")) is not None}
    for k, x in c.items(): print(f"CLADDER 660 {k[0]} s{k[1]}: {100 * x.ok.mean():.1f}, backadj {100 * x[x.qtype == 'backadj'].ok.mean():.1f}")
    if ("direct3", 1) in c:
        d = c["direct3", 1].set_index("key")
        for i in (1, 2):
            if ("local", i) in c: x = c["local", i]; v = x.ok.to_numpy().astype(float) - d.loc[x.key, "ok"].to_numpy(); b = (x.qtype == "backadj").to_numpy(); print(f"  local s{i} minus direct3 s1 {100 * v.mean():+.1f}, backadj {100 * v[b].mean():+.1f}, other {100 * v[~b].mean():+.1f} (use cl660_types.py for intervals by story)")
print("\nH-123a", H["a"], "\nH-123b", H["b"], "\nmet:", {k: (len(v) == 4 and all(x is not None and bool(x) for x in v.values())) for k, v in H.items()})
