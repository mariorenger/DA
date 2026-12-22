"""Round 107, exploratory (after the verdict): which checks carry the gain. Usage: python3 tools/case_study/r107_ablate.py CRB_DIR"""
import collections as Co, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r107_select import *  # noqa

STAT = {"rct_unbalanced", "iv_weak", "rdd_cutoff_outside", "rdd_no_jump", "did_no_panel", "did_absorbed", "treatment_constant"}
KEEP = {"full": lambda n: True, "static": lambda n: n not in STAT, "stat": lambda n: n in STAT, "no_rct": lambda n: n != "rct_unbalanced", "columns": lambda n: n.endswith("missing") or n.endswith("fields")}
for m in MODELS:
    cand = candidates(m); keys = sorted(cand, key=int); cl = np.array([cluster(k) for k in keys]); Y = Co.defaultdict(list); flips = []; names = Co.Counter(); S = {}
    for k in keys:
        gold = json.load(open(CRB / Q[k]["identification_spec"])); cs = cand[k]; viol = [p["viol"] for p in json.load(open(CACHE / f"{k}.json"))[m]]
        order = sorted(range(len(cs)), key=lambda i: (cs[i]["_arm"] != "B1_pot_init", i)); cs = [cs[i] for i in order]; viol = [viol[i] for i in order]
        y = [float(ev.evaluate_identification(gold, c)["identification_spec_correct"]) for c in cs]
        for v in viol: names.update(v[0] + v[1])
        v0 = select(cs, how="V"); Y["V"].append(y[v0] if cs else 0); S.setdefault("strat", []).append(gold["strategy"])
        for n, f in KEEP.items():
            i = select(cs, [([x for x in a if f(x)], [x for x in b if f(x)]) for a, b in viol], "D") if cs else None
            Y[n].append(y[i] if cs else 0)
            if n == "full" and cs and y[i] != y[v0]: flips.append((k, cluster(k).split("/")[-1], gold["strategy"], f"{y[v0]:.0f}->{y[i]:.0f}", viol[v0][0] + viol[v0][1]))
    Y = {a: np.array(b) for a, b in Y.items()}; st = np.array(S["strat"])
    print("==", m, dict(names.most_common()))
    for n in Y: print(f"  {n:8s} {100 * Y[n].mean():5.1f}", "" if n == "V" else [float(x) for x in boot(Y[n] - Y["V"], cl)], {s[:12]: f"{Y[n][st == s].sum():.0f}/{(st == s).sum()}" for s in sorted(set(st))})
    print("  full-static", [float(x) for x in boot(Y["full"] - Y["static"], cl)])
    for f in flips: print("   ", *f)
