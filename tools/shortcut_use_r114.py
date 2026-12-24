"""Exploratory, saved outputs of Rounds 112 to 114: accuracy where the one-look rule "X has a parent: adjust, else do not" gives the right label and where it gives the wrong one.
Usage: python3 tools/shortcut_use_r114.py"""
import sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
from pair_shortcuts_r110 import big_pairs, get_e4a, graph
R = {"derivation, Qwen seed 0": "r112/localtrace_lt_q3_read", "derivation, Qwen seed 1": "r112/localtrace_lt_q3_read_s1", "derivation, Llama": "r112/localtrace_lt_llama_read", "answer only, Qwen seed 0": "r114/localtrace_lt_q3_ans8_s0", "answer only, Qwen seed 1": "r114/localtrace_lt_q3_ans8_s1", "answer only, Llama": "r114/localtrace_lt_llama_ans8_s0"}
rng = np.random.default_rng(0)
def rule(p):
    q = p.split("more correct")[-1]; g, s, _ = graph(p); e = 1 if s["z"][0] is None else 2; first = 1 if q.find("Method 1") < q.find("Method 2") else 2; pick = 3 - e if g.in_degree("X") > 0 else e; return "yes" if pick == first else "no"
for name, P in (("larger pairs", big_pairs(150, 9103)), ("E4a", get_e4a()[:150])):
    r = np.array([rule(p["prompt_" + c]) == p["label_" + c] for c in "ab" for p in P]); n = len(P); both = r[:n] & r[n:]; print(f"{name}: rule right on {100 * r.mean():.1f} of questions, {100 * both.mean():.1f} of pairs ({both.sum()} pairs, {n - both.sum()} not)")
    keep = {}
    for k, f in R.items():
        x = pd.read_csv(f"results/localtrace_{f}/items_{'big' if name[0] == 'l' else 'e4a'}.csv.gz"); assert list(x.key) == [p["id"] + a for a in "ab" for p in P]; ok = x.ok.to_numpy(bool); pr = ok[:n] & ok[n:]
        keep[k] = pr.astype(float)
        b = [np.quantile([pr[m][rng.integers(0, m.sum(), m.sum())].mean() for _ in range(2000)], [.025, .975]) * 100 for m in (both, ~both)]
        print(f"  {k:26s} question: rule right {100 * ok[r].mean():5.1f}, rule wrong {100 * ok[~r].mean():5.1f} (n {(~r).sum()}) | pair: rule solves {100 * pr[both].mean():5.1f} [{b[0][0]:.0f}, {b[0][1]:.0f}], rule fails {100 * pr[~both].mean():5.1f} [{b[1][0]:.0f}, {b[1][1]:.0f}]")
    for m, t in ((both, "rule solves"), (~both, "rule fails")):
        for a, b in (("derivation, Qwen seed", "answer only, Qwen seed"), ("derivation, Llama", "answer only, Llama")):
            d = (np.mean([v for k, v in keep.items() if k.startswith(a)], 0) - np.mean([v for k, v in keep.items() if k.startswith(b)], 0))[m]; q = np.quantile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)], [.025, .975]) * 100
            print(f"  {t}: {a.split(',')[1].split()[0]} derivation minus answer only, mean of seeds {100 * d.mean():+.1f} [{q[0]:.1f}, {q[1]:.1f}]")
