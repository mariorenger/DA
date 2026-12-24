"""Round 110: local against line derivations, story-cluster bootstrap, first wrong line, accuracy by graph. Usage: python3 tools/analyze_r110.py DIR_LOCAL DIR_LINE [E4A_OFFSET]"""
import sys, json, collections
import numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, ".")
from hgcd.localtrace import spec_of, big_pairs, n_paths
from hgcd.pairs import get_e4a
A, B = sys.argv[1:3]; off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rng = np.random.default_rng(110)
def ci(v, cl):
    v = np.asarray(v, float); u = {c: np.flatnonzero(cl == c) for c in set(cl)}; k = sorted(u); r = []
    for _ in range(4000):
        i = np.concatenate([u[k[j]] for j in rng.integers(0, len(k), len(k))]); r.append(v[i].mean())
    return f"{100 * v.mean():.1f} [{100 * np.quantile(r, .025):.1f}, {100 * np.quantile(r, .975):.1f}]"
def rd(d, s): return pd.read_csv(f"{d}/items_{s}.csv.gz")
sets = {"e4a": None, "big": None}
for s in sets:
    a, b = rd(A, s), rd(B, s); n = len(a) // 2; assert (a.key == b.key).all()
    P = get_e4a()[off:off + n] if s == "e4a" else big_pairs(n, 9001); assert [p["id"] + "a" for p in P] == list(a.key[:n])
    cl = np.array([p["story_id"] for p in P]); pr = {k: (d.ok[:n].to_numpy() & d.ok[n:].to_numpy()) for k, d in (("local", a), ("line", b))}
    print(f"== {s}, {n} pairs")
    for k, d in (("local", a), ("line", b)):
        print(f"  {k:5s} pair {ci(pr[k], cl)} | original {100 * d.ok[:n].mean():.1f} edited {100 * d.ok[n:].mean():.1f} | derivation without a wrong line {100 * (d.error == 'none').mean():.1f} | right answer with a wrong line {100 * ((d.error != 'none') & d.ok).mean():.1f} | answered {100 * d.pred.notna().mean():.1f}")
        print("        first wrong line:", dict(collections.Counter(d.error)))
    print(f"  local minus line {ci(pr['local'].astype(float) - pr['line'], cl)}")
    q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]; nb = np.array([min(n_paths(x), 4) for x in q])
    for k, d in (("local", a), ("line", b)): print(f"  {k:5s} accuracy by number of back-door paths", {int(v): (round(100 * d.ok[nb == v].mean()), int((nb == v).sum())) for v in sorted(set(nb))})
    if s == "e4a":
        tri = np.array([len(spec_of(x)["names"]) == 3 and spec_of(x)["edges"] == [("V1", "X"), ("V1", "Y"), ("X", "Y")] for x in q])
        print("  graph V1->X, V1->Y, X->Y:", {k: f"{100 * d.ok[tri].mean():.0f}% (n={tri.sum()})" for k, d in (("local", a), ("line", b))})
for k, D in (("local", A), ("line", B)):
    d = rd(D, "cladder"); print(f"== CLADDER backadj {k}: {100 * d.ok.mean():.1f} (n={len(d)}), derivation without a wrong line {100 * (d.error == 'none').mean():.1f}", dict(collections.Counter(d.error)))
    print("   ", {x: v for x, v in json.load(open(f"{D}/summary.json"))["train"].items() if x in ("steps", "planned", "minutes", "final_lm_loss")})
