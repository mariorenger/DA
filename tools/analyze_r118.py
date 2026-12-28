"""Round 118 on the registered thresholds, written before any output was seen. Usage: python3 tools/analyze_r118.py [results/r118]"""
import glob, os, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import r116_fair_engine as E, boxed
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r118"; rng = np.random.default_rng(118)
def boot(v): v = np.asarray(v, float); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
pair = lambda ok: (lambda o, n: (o[:n] & o[n:]).astype(float))(np.asarray(ok, bool), len(ok) // 2)
def tool(q, t, strict=False):
    m = t.find("Let X"); t = t[max(m, 0):]
    try: return E.solve(q, t, strict)
    except Exception: return None
H = {}
for M in ("q3", "llama"):
    D, O = {}, {}; print(f"\n== {M}")
    for arm in ("cot", "hint", "read", "icl_direct", "icl_local", "think"):
        for s in ("dev", "main", "hard", "agree"):
            f = glob.glob(f"{ROOT}/**/*s118_{M}*/items_{arm}_{s}.csv.gz", recursive=True)
            if not f: continue
            x = pd.read_csv(f[0]); x["raw"] = x.raw.fillna("").astype(str)
            if arm != "read": x = boxed.fill(x)
            if arm == "read":
                x["pred"] = [tool(q, t, True) for q, t in zip(x.qtype, x.raw)]; o = (x.pred == x.gold).to_numpy(); print(f"read, strict reader {s}: {T(boot(o.astype(float) if s == 'agree' else pair(o)))} answered {100 * x.pred.notna().mean():.1f}")
                x["pred"] = [tool(q, t) for q, t in zip(x.qtype, x.raw)]
            ok = (x.pred == x.gold).to_numpy(); D[arm, s] = ok.astype(float) if s == "agree" else pair(ok); O[arm, s] = x
            print(f"{arm:11s}{s:6s} {'question' if s == 'agree' else 'pair'} {T(boot(D[arm, s]))} | question {100 * ok.mean():.1f} answered {100 * x.pred.notna().mean():.1f} tokens {x.tokens.mean():.0f} | same answer to both twins {'' if s == 'agree' else round(100 * np.mean(x.pred.to_numpy()[:len(x) // 2] == x.pred.to_numpy()[len(x) // 2:]), 1)}")
    for f in ("local", "direct3"):
        for s in ("main", "hard", "agree"):
            x = pd.read_csv(f"results/r117/alltrace_s117_{M}_{f}/items_{s}.csv.gz"); ref = next((O[a, s] for a in ("cot", "read", "icl_local") if (a, s) in O), None)
            if ref is not None: assert list(x.key) == list(ref.key)
            ok = (x.pred == x.gold).to_numpy(); D[f, s] = ok.astype(float) if s == "agree" else pair(ok); print(f"trained {f:8s}{s:6s} {T(boot(D[f, s]))}")
    def df(a, b, s): return boot(D[a, s] - D[b, s]) if (a, s) in D and (b, s) in D else None
    for a, b in (("hint", "cot"), ("read", "cot"), ("local", "cot"), ("icl_local", "icl_direct"), ("local", "icl_local"), ("local", "read"), ("direct3", "icl_direct")):
        print(f"{a} minus {b}:", " | ".join(f"{s} {T(d)}" for s in ("main", "hard", "agree") if (d := df(a, b, s))))
    for s in ("main", "hard"):
        if ("read", s) in D and ("cot", s) in D: c, r, l = (100 * D[k, s].mean() for k in ("cot", "read", "local")); print(f"share of the distance from cot to read+tool closed by local, {s}: {(l - c) / (r - c):.2f}")
    m = lambda a: 100 * D[a, "main"].mean() if (a, "main") in D else None; d = df("hint", "cot", "main"); e = df("local", "icl_local", "main")
    H[M] = dict(a=None if m("cot") is None else m("cot") <= 25, b=None if d is None else m("hint") >= 80 and d[1] > 0, c=None if m("read") is None else m("read") >= 90, d=None if e is None else e[1] > 0)
print("\nMet:", H)
