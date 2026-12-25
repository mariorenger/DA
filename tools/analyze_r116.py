"""Round 116 on the registered thresholds, written before any output was seen. Usage: python3 tools/analyze_r116.py [results/sealed_r116]"""
import gzip, json, os, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import twin_shortcuts as S
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/sealed_r116"; rng = np.random.default_rng(116); FIRST = "X without parents: raw; else first variable in the text"; BEST = "X without parents: raw; else a parent of Y, not a descendant of X"
def boot(v, cl=None):
    v = np.asarray(v, float); _, c = np.unique(np.arange(len(v)) if cl is None else cl, return_inverse=True); s, m = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); b = s[i].sum(1) / m[i].sum(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r116.jsonl.gz", "rt")]; P = {s: [p for p in R if p["set"] == s] for s in ("main", "hard")}
rule = {s: {k: np.mean([[all(S.answers(p[a])[k] == p[a]["label"] for a in "ab") for p in P[s]] for _ in range(20)], 0) for k in (FIRST, BEST)} for s in P}; H = {k: [] for k in "abcd"}
for M in ("q3", "llama"):
    print(f"\n== {M}"); D = {}
    for f in ("local", "direct"):
        d = f"{ROOT}/sealed_{M}_{f}"; c = pd.read_csv(f"{d}/items_check.csv.gz"); print(f, "development check: right", round(100 * c.ok.mean(), 1))
        for s in ("main", "hard"):
            x = pd.read_csv(f"{d}/items_{s}.csv.gz"); assert list(x.key) == [p["id"] + a for a in "ab" for p in P[s]] and list(x.gold) == [p[a]["label"] for a in "ab" for p in P[s]]; n = len(P[s]); ok = (x.pred == x.gold).to_numpy(); o1 = (x.pred_first == x.gold).to_numpy(); D[s, f], D[s, f, 1] = ok[:n] & ok[n:], o1[:n] & o1[n:]
            print(f"  {s} {f} pair {T(boot(D[s, f]))} question {100 * ok.mean():.1f} answered {100 * x.pred.notna().mean():.1f} | without continuation {T(boot(D[s, f, 1]))}, continued {int(x.continued.sum())} | outputs with a formula line {100 * x.raw.astype(str).str.contains(r'(?m)^Use ', regex=True).mean():.1f}")
        x = pd.read_csv(f"{d}/items_agree.csv.gz"); D["agree", f] = (x.pred == x.gold).to_numpy(); print(f"  agree {f} {T(boot(D['agree', f]))} n {len(x)}")
    df = lambda s, k=(): boot(D[(s, "local") + k].astype(float) - D[(s, "direct") + k])
    a, b = df("main"), df("hard"); H["a"].append(a[0] >= 10 and a[1] > 0 and D["agree", "local"].mean() >= .7); H["b"].append(b[1] > 0); print("local minus direct: main", T(a), "| hard", T(b), "| without continuation", T(df("main", (1,))), T(df("hard", (1,))))
    for s in P:
        for k in rule[s]: print(f"local minus rule on {s}: {T(boot(D[s, 'local'] - rule[s][k]))} | rule {100 * rule[s][k].mean():.1f} | {k}")
    H["c"].append(boot(D["hard", "local"] - rule["hard"][FIRST])[1] > 0)
    f = f"{ROOT}/cl660_{M}_local/items_cladder.csv.gz"
    if os.path.exists(f):
        x = pd.read_csv(f); x["id"] = x.key.astype(str); e = pd.read_csv(f"results/cladder4/confirm_{'llama' if M == 'llama' else 'q3-8b'}/items.csv").drop_duplicates("id"); e["id"] = e["id"].astype(str); x = x.merge(e.drop(columns=[c for c in ("ok", "gold", "pred", "raw", "key", "qtype") if c in e]), on="id"); assert len(x) == 660
        d = boot(x.ok.astype(float) - x.ret1_ok, x.story_id); H["d"].append(d[0] >= 5 and d[1] > 0 if M == "llama" else d[1] > -5); w = x.qtype != "backadj"
        print("CLADDER 660: local", T(boot(x.ok, x.story_id)), "engine", round(100 * x.ret1_ok.mean(), 1), "untrained", round(100 * x.plain_nothink_ok.mean(), 1), "| local minus engine", T(d), "| without backadj", T(boot((x.ok.astype(float) - x.ret1_ok)[w], x.story_id[w])), "| local minus untrained", T(boot(x.ok.astype(float) - x.plain_nothink_ok, x.story_id))); print(x.groupby("qtype")[["ok", "ret1_ok", "plain_nothink_ok"]].mean().mul(100).round(1).assign(n=x.groupby("qtype").size()).T.to_string())
print("\nMet (Qwen3-8B, Llama):", {f"H-116{k}": v for k, v in H.items()})
