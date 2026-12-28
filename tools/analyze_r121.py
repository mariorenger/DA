"""Round 121, written before any output was read: trained models continue from a correct start that ends with the formula of the question (own) or of its twin (swap).
Usage: python3 tools/analyze_r121.py [results/r121]"""
import glob, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from analyze_r120 import T, boot
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r121"; OTHER = dict(yes="no", no="yes")
for m in ("q3", "llama"):
    for a in ("local", "direct3"):
        F = {(k, s): glob.glob(f"{ROOT}/**/*s121_{m}_{a}/items_{k}_{s}.csv.gz", recursive=True) for k in ("own", "swap") for s in ("main", "hard")}; S = [s for s in ("main", "hard") if F["own", s] and F["swap", s]]
        if not S: continue
        o, w = (pd.concat([pd.read_csv(F[k, s][0]).assign(set=s) for s in S], ignore_index=True) for k in ("own", "swap")); assert list(o.key) == list(w.key)
        c = o.set + o.key.str[:-1]; ok, fol, ret = o.pred == o.gold, w.pred == w.gold.map(OTHER), w.pred == w.gold; g = lambda v: T(boot(pd.Series(np.asarray(v, float)).groupby(c).mean().to_numpy(), 121))
        back = w.raw.fillna("").str.contains("Adjusting for|Use ")          # writes a search or a formula again after the forced line
        print(f"{m} {a} ({len(o)} questions of {c.nunique()} pairs): own right {g(ok)} | answer turns with the formula {g(ok & fol)} | swap: follow {g(fol)}, return {g(ret)}, unanswered {100 * w.pred.isna().mean():.1f}, states a formula or search again {100 * back.mean():.1f}")
        for s in S: k = o.set == s; print(f"   {s}: own {100 * ok[k].mean():.1f}, follow {100 * fol[k].mean():.1f}, return {100 * ret[k].mean():.1f}")
        print(f"   H-121: own at least 90 {'yes' if ok.mean() >= .9 else 'NO'}" + ("" if a == "local" else f"; follow at least 70 {'yes' if fol.mean() >= .7 else 'NO'}"))
