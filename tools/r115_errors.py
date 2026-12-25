"""Round 115, descriptive, saved outputs only: where the written search goes wrong, and accuracy where the best one-look rule fails. The first wrong part follows the order of the text and is not the cause of a wrong answer; for causes see r115_stages.py. Usage: python3 tools/r115_errors.py [ROOT] [q3 or llama]"""
import os, re, sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
from collections import Counter
import numpy as np, pandas as pd
from hgcd.alltrace import EVAL, twins
import twin_shortcuts as S
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/alltrace_r115"; M = sys.argv[2] if len(sys.argv) > 2 else "q3"; DIR = f"{ROOT}/alltrace_at_{M}_direct"; DIR += "_c" if os.path.exists(DIR + "_c") else ""; rng = np.random.default_rng(1)
def ci(v): v = np.asarray(v, float); i = rng.integers(0, len(v), (4000, len(v))); b = v[i].mean(1); return f"{100*v.mean():.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}] n {len(v)}"
def cut(t):
    L = str(t).split("\n"); at = lambda p: next((i for i, l in enumerate(L) if re.match(p, l)), len(L)); st, ask, dsc, use = at("States:"), at("Asked:"), at("Descendants of X"), at("Use ")
    par = at("Parents:"); return dict(graph="\n".join(sorted(L[:st])), numbers="\n".join(L[st:ask + 1]), tables="\n".join(L[ask + 1:dsc + 1]), search="\n".join(L[dsc + 1:use]), formula="\n".join(L[use:use + 1]), arithmetic="\n".join(L[use + 1:]))
for s in ("big", "small"):
    P = twins(*EVAL[s]); n = len(P); x = pd.read_csv(f"{ROOT}/alltrace_at_{M}_local/items_{s}.csv.gz"); d = pd.read_csv(f"{DIR}/items_{s}.csv.gz")
    it = [p[a] for a in "ab" for p in P]; ok = x.ok.to_numpy(bool); dk = d.ok.to_numpy(bool); first = []; same_graph = []
    for r, q in zip(x.raw, it):
        a, b = cut(r), cut(q["local"] + q["ans"]); w = [k for k in b if a[k].strip() != b[k].strip()]; first.append(w[0] if w else "none"); same_graph.append("graph" not in w)
    first = np.array(first); sg = np.array(same_graph)
    print(f"\n{s}: first wrong part, all {2*n} questions", dict(Counter(first)), "| wrong answers only", dict(Counter(first[~ok])))
    print("  no wrong line", round(100 * (first == "none").mean(), 1), "| graph read right", round(100 * sg.mean(), 1), "| pair accuracy, both graphs right", ci((ok[:n] & ok[n:])[sg[:n] & sg[n:]]), "| otherwise", ci((ok[:n] & ok[n:])[~(sg[:n] & sg[n:])]))
    k = "X without parents: raw; else a parent of Y, not a descendant of X"; R = np.zeros(n); A = [(S.answers, 0)]
    for _ in range(20): R += [all(S.answers(p[a])[k] == p[a]["label"] for a in "ab") for p in P]
    R /= 20; pl, pd_ = (ok[:n] & ok[n:]).astype(float), (dk[:n] & dk[n:]).astype(float)
    print("  best simple rule", round(100 * R.mean(), 1), "local minus rule", ci(pl - R))
    for nm, m in (("rule always solves", R > .95), ("rule depends on a random choice", (R > .05) & (R <= .95)), ("rule never solves", R <= .05)): print("  ", nm, "| local", ci(pl[m]), "| direct", ci(pd_[m]))
