"""Post hoc on Round 124: the list-of-paths arm against the formula-only control on the same 100 + 100 opened pairs of Round 117, against the learned chooser, and the extra text by set."""
import glob, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from r126_artifact import extra
rng = np.random.default_rng(1240)
def ok(f): x = pd.read_csv(f); k = len(x) // 2; o = (x.pred == x.gold).to_numpy(); return (o[:k] & o[k:]).astype(float), list(x.key[:k]), 100 * extra(x.raw).mean()
def ci(v): b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return f"{100*v.mean():+.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
for m in ("q3", "llama"):
    for s in ("main", "hard"):
        p, k, e = ok(f"results/r124/alltrace_s124_{m}_paths/items_{s}.csv.gz"); print(m, s, "paths", ci(p), f"extra {e:.1f}%")
        for n, g in (("direct3 s0", f"results/r117/alltrace_s117_{m}_direct3/items_{s}.csv.gz"), ("direct3 s1", f"results/r123/alltrace_s123_{m}_direct3_s1*/items_{s}.csv.gz")):
            d, k2, e2 = ok(sorted(glob.glob(g))[0]); assert k == k2; print("   minus", n, f"({100*d.mean():.0f})", ci(p - d))
        L = [ok(sorted(glob.glob(g))[0])[0] for g in (f"results/r117/alltrace_s117_{m}_local/items_{s}.csv.gz", f"results/r123/alltrace_s123_{m}_local_s1*/items_{s}.csv.gz", f"results/r123/alltrace_s123_{m}_local_s2*/items_{s}.csv.gz")]
        print("   minus mean of three state runs", f"({100*np.mean(L):.1f})", ci(p - np.mean(L, 0)))
