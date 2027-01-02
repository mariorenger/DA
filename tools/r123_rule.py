"""Local runs of Rounds 117 and 123 minus the best simple rule on the main pairs (the rule always fails on the hard pairs). Post hoc for the repeat runs. Usage: python3 tools/r123_rule.py"""
import gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, twin_shortcuts as S, stage3_runs as S3
BEST = "X without parents: raw; else a parent of Y, not a descendant of X"
rng = np.random.default_rng(2812)
for tag, name in [("r117", "main")] + [("r126", "sealed_main")] * (S3.which() == "new"):
    P = [p for p in map(json.loads, gzip.open(f"results/synth/twin_sealed_{tag}.jsonl.gz", "rt")) if p["set"] == "main"]
    rule = np.mean([[all(S.answers(p[a])[BEST] == p[a]["label"] for a in "ab") for p in P] for _ in range(200)], 0); print(f"{name}, {S3.which()} runs: rule {100 * rule.mean():.1f}")
    for m in ("q3", "llama"):
        D = []
        for s in S3.RUNS["local"]:
            x = pd.read_csv(S3.path(m, "local", s, name)); assert list(x.key) == [p["id"] + a for a in "ab" for p in P]; ok = (x.pred == x.gold).to_numpy(); D.append((ok[:100] & ok[100:]) - rule)
        for s, d in [*enumerate(D), ("mean", np.mean(D, 0))]: b = d[rng.integers(0, 100, (4000, 100))].mean(1); print(m, s, f"{100 * d.mean():+.1f} [{100 * np.quantile(b, .025):.1f}, {100 * np.quantile(b, .975):.1f}]")
