"""Round 54 gate (CPU): does the general causal engine reproduce the CLadder values from the gold parse.

    python tools/cladder_gate.py
"""
import re
import sys
from collections import Counter

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, ".")
from hgcd.causalengine import answer, parse_gold

NUMERIC = ["marginal", "correlation", "ate", "ett", "nde", "nie", "exp_away", "collider_bias"]
d = pd.read_csv(hf_hub_download("causal-nlp/CLadder", "data/full_v1.5_default.csv", repo_type="dataset"))
d = d[d.query_type.isin(NUMERIC)]
ok, tot, fails, amb, cov = Counter(), Counter(), Counter(), Counter(), Counter()
ex = {}
for _, r in d.iterrows():
    edges, latent, table, gv = parse_gold(r.reasoning)
    cv = None
    m = re.search(r"\|\s*X\s*=\s*1\s*,\s*([A-Z][0-9]*)\s*=", str(r.formal_form))
    if m:
        cv = m.group(1)
    try:
        v = answer(edges, latent, r.query_type, "X", "Y", table, cv)
    except Exception as e:
        v = None
        fails[(r.query_type, r.graph_id, type(e).__name__)] += 1
    k = (r.query_type, r.graph_id)
    tot[k] += 1
    last = r.reasoning.strip().split("\n")[-1]
    if gv is None or abs(gv) < 0.02 or (" > " not in last and " < " not in last):
        if not (gv == 0 and v == 0):
            amb[k] += 1
            continue
    good = v is not None and (((v > 0) == (" > " in last)) or (gv == 0 and v == 0))
    cov[k] += v is not None
    ok[k] += good
    if not good and k not in ex:
        ex[k] = (v, gv, r.reasoning)
n_ok, n, n_cov = sum(ok.values()), sum(tot.values()) - sum(amb.values()), sum(cov.values())
print(f"agreement {n_ok}/{n} = {100 * n_ok / n:.1f}% of unambiguous items; coverage {n_cov}/{n}; "
      f"precision when the engine answers {100 * n_ok / max(1, n_cov):.1f}%; ambiguous (|gold| < 0.02) skipped {sum(amb.values())}")
for k in sorted(tot):
    print(f"{k[0]:14s} {k[1]:12s} ok {ok[k]:4d} answered {cov[k]:4d} of {tot[k] - amb[k]:4d}")
print("exceptions", dict(fails))
for k, (v, gv, rs) in list(ex.items())[:6]:
    print("== FAIL", k, "engine", v, "gold", gv)
    print(rs)
