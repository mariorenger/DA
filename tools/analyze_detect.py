"""Round 50 analysis: detection of the intervened step by a yes/no question (AUROC, TPR, FPR) and the cue wording effect.

    python tools/analyze_detect.py results/gsmprop_detect/*/gsmprop.csv
"""
import sys
import numpy as np
import pandas as pd


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg[:2000]]))


for path in sys.argv[1:]:
    d = pd.read_csv(path)
    print("==", path.split("/")[-2])
    c = d[d.arm == "check"]
    if len(c):
        iv, it = c[c.cond == "intervened"].score.values, c[c.cond == "intact"].score.values
        tpr, fpr = float((iv > 0).mean()), float((it > 0).mean())
        print(f" check: n={len(iv)} AUROC {auroc(iv, it):.3f}  verdict 'no' (score>0): TPR {100*tpr:.1f}%  FPR {100*fpr:.1f}%")
    for arm in ["base", "base_cue", "base_recompute"]:
        g = d[(d.arm == arm) & (d.cond == "intervened")]
        if len(g):
            print(f" {arm:15s} n={len(g)} propagate {100*(g.cls=='propagate').mean():5.1f} repair {100*(g.cls=='repair').mean():5.1f} other {100*(g.cls=='other').mean():5.1f}")
