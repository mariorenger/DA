"""Round 120 on the registered measures, written before any output was read. Usage: python3 tools/analyze_r120.py [results/r120]
Programs of pot and pot_demo are run once (stdlib only, isolated, 10 s) and the answers are stored next to the outputs as pred_{arm}_{set}.csv."""
import concurrent.futures as cf, glob, os, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, boxed
ROOT = next((a for a in sys.argv[1:] if not a.startswith("-")), "results/r120"); MODELS = ("q3", "llama", "q14", "q32")
def boot(v, seed=120): v = np.asarray(v, float); b = v[np.random.default_rng(seed).integers(0, len(v), (4000, len(v)))].mean(1); return 100 * v.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
T = lambda r: f"{r[0]:.1f} [{r[1]:.1f}, {r[2]:.1f}]"
def programs(f):
    out = f.replace("items_", "pred_").replace(".csv.gz", ".csv")
    if not os.path.exists(out):
        from hgcd.potcl import run_code
        x = pd.read_csv(f)
        with cf.ThreadPoolExecutor(4) as ex: r = list(ex.map(run_code, x.raw.fillna("").astype(str)))
        pd.DataFrame(dict(key=x.key, pred=[a for a, _ in r], status=[s for _, s in r])).to_csv(out, index=False)
    return pd.read_csv(out)
def get(m, arm, s):
    f = glob.glob(f"{ROOT}/**/*s120_{m}/items_{arm}_{s}.csv.gz", recursive=True) or (glob.glob(f"results/r118/**/*s118_{m}/items_{arm}_{s}.csv.gz", recursive=True))
    if not f: return None
    x = pd.read_csv(f[0]); x["raw"] = x.raw.fillna("").astype(str)
    if arm in ("cot", "own", "swap", "end_own", "end_swap"): x = boxed.fill(x)
    if arm.startswith("pot"): x["pred"] = programs(f[0]).pred.where(lambda p: p.notna(), None)
    if arm == "read":
        import r116_fair_engine as E
        def tool(q, t):
            try: return E.solve(q, t[max(t.find("Let X"), 0):])
            except Exception: return None
        x["pred"] = [tool(q, t) for q, t in zip(x.qtype, x.raw)]
    x["ok"] = x.pred == x.gold; return x
pair = lambda v: (lambda a, n: np.stack([a[:n], a[n:]], 1))(np.asarray(v), len(v) // 2)      # one row per pair
both = lambda x: pair(x.ok).all(1).astype(float)
def main():
    for m in MODELS:
        print(f"\n== {m}")
        for arm in ("cot", "read", "pot", "pot_demo", "own"):
            for s in ("main", "hard", "agree"):
                x = get(m, arm, s)
                if x is None: continue
                a = x.pred.notna(); v = x.ok.astype(float) if s == "agree" else both(x); w = "" if s == "agree" else (lambda g: f" | pairs with both answers given {int(g.sum())}: {100 * v[g].mean() if g.any() else float('nan'):.1f}")(pair(a).all(1))
                print(f"{arm:9s}{s:6s} {'question' if s == 'agree' else 'pair'} {T(boot(v))} | question {100 * x.ok.mean():.1f} answered {100 * a.mean():.1f} tokens {x.tokens.mean():.0f}{w}{'  NOT READ: under 90% answered' if arm == 'cot' and a.mean() < .9 else ''}")
        O = {(k, s): get(m, k, s) for k in ("own", "swap") for s in ("main", "hard")}; S = [s for s in ("main", "hard") if O["own", s] is not None and O["swap", s] is not None]
        if S:
            own, sw = (pd.concat([O[k, s].assign(p=[f"{s}{j[:-1]}" for j in O[k, s].key], set=s) for s in S], ignore_index=True) for k in ("own", "swap")); assert list(own.key) == list(sw.key)
            other = sw.gold.map(dict(yes="no", no="yes")); fol = sw.pred == other; turn = own.ok & fol; own["turn"] = turn; own["fol"] = fol; own["ret"] = sw.pred == sw.gold
            cl = lambda col, d=own: boot(d.groupby("p")[col].mean().to_numpy())
            print(f"own right {T(cl('ok'))} | answer turns with the formula (own right and swap gives the twin answer) {T(cl('turn'))}\nswap: follow {T(cl('fol'))}, return {T(cl('ret'))}, unanswered {100 * sw.pred.isna().mean():.1f}")
            other_rule = pd.concat([pd.Series(np.concatenate([(lambda r, n: np.concatenate([r[n:], r[:n]]))(O["swap", s].rule.to_numpy(), len(O["swap", s]) // 2)])) for s in S], ignore_index=True)
            for r, g in own.groupby(other_rule == "none"): print(f"   forced formula {'raw difference' if r else 'adjustment'}: follow {100 * g.fol.mean():.1f} (n = {len(g)})")
        for a, b, w in (("end_own", "end_swap", "stated result, the formula right"),):
            S = [s for s in ("main", "hard") if get(m, a, s) is not None and get(m, b, s) is not None]
            if S:
                o, e = (pd.concat([get(m, k, s).assign(p=lambda d: s + d.key.str[:-1]) for s in S], ignore_index=True) for k in (a, b)); assert list(o.key) == list(e.key)
                f = e.pred == e.gold.map(dict(yes="no", no="yes")); g = lambda v: T(boot(pd.Series(np.asarray(v, float)).groupby(o.p).mean().to_numpy())); print(f"{w}: right result, answer right {g(o.ok)} | answer turns with the stated result {g(o.ok & f)} | wrong result: follow {g(f)}, return {g(e.ok)}, unanswered {100 * e.pred.isna().mean():.1f}")
                w = pd.concat([get(m, "own", s) for s in S], ignore_index=True) if all(get(m, "own", s) is not None for s in S) else None
                if w is not None: k = w.ok.to_numpy(); print(f"   only questions the model computes correctly from the formula (n = {int(k.sum())}): follow {100 * f[k].mean():.1f}, return {100 * e.ok[k].mean():.1f}")
        t, a, b = get(m, "read", "main"), get(m, "pot", "main"), get(m, "pot_demo", "main")
        if t is not None and a is not None and b is not None: c = max((a, b), key=lambda x: both(x).mean()); print(f"H-120c reader plus program minus the better program arm, main: {T(boot(both(t) - both(c)))}")
if __name__ == "__main__": main()
