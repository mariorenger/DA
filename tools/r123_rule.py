"""Local runs of Rounds 117 and 123 minus the best simple rule on the main pairs (the rule always fails on the hard pairs). Post hoc for the repeat runs. Usage: python3 tools/r123_rule.py"""
import gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, twin_shortcuts as S
BEST = "X without parents: raw; else a parent of Y, not a descendant of X"
P = [p for p in map(json.loads, gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")) if p["set"] == "main"]
rule = np.mean([[all(S.answers(p[a])[BEST] == p[a]["label"] for a in "ab") for p in P] for _ in range(200)], 0); rng = np.random.default_rng(2812); print(f"rule {100 * rule.mean():.1f}")
for m in ("q3", "llama"):
    for s in (0, 1, 2):
        f = f"results/r117/alltrace_s117_{m}_local/items_main.csv.gz" if not s else f"results/r123/alltrace_s123_{m}_local_s{s}a/items_main.csv.gz"
        x = pd.read_csv(f); assert list(x.key) == [p["id"] + a for a in "ab" for p in P]; ok = (x.pred == x.gold).to_numpy(); d = (ok[:100] & ok[100:]) - rule; b = d[rng.integers(0, 100, (4000, 100))].mean(1); print(m, s, f"{100 * d.mean():+.1f} [{100 * np.quantile(b, .025):.1f}, {100 * np.quantile(b, .975):.1f}]")
