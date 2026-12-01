"""Round 56 analysis (no GPU): Round 55 JSON of Qwen3-8B + classified query type and direction -> engine; plain of Round 55 as
fallback and as baseline. python tools/analyze_r56.py results/cladder/q3-8b_cls/cls.csv"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from hgcd.cladder import demo_json, engine_answer, extract_json, load

cls = pd.read_csv(sys.argv[1])
r55 = pd.read_csv("results/cladder/q3-8b_v2/cladder.csv")
ev = load("test-anticommonsense-v1.5.csv").sample(frac=1.0, random_state=0).head(len(cls)).reset_index(drop=True)
assert list(ev.id) == list(cls.id) == list(r55.id[:len(cls)])
out = {}
for tag in ["nothink", "think"]:
    rows = []
    for i, r in ev.iterrows():
        j = extract_json(str(r55.trans[i]))
        qt, dr = cls[f"qtype_{tag}"][i], cls[f"dir_{tag}"][i]
        e = None
        if j is not None and isinstance(qt, str) and isinstance(dr, str):
            j = dict(j, query=qt, yes_if=dr, threshold=0.5 if qt == "marginal" else 0.0)
            e = engine_answer(j)
        g = demo_json(r) if r.query_type not in ("backadj", "det-counterfactual") else None
        plain = r55.plain[i]
        fin = e if e is not None else plain
        rows.append(dict(qt=r.query_type, label=r.label, q_ok=qt == r.query_type, d_ok=(g is not None and dr == g["yes_if"]) if g else None,
                         answered=e is not None, eng_ok=(e == r.label) if e is not None else None, fin_ok=fin == r.label, plain_ok=plain == r.label))
    d = pd.DataFrame(rows)
    a, b = d.fin_ok.values.astype(float), d.plain_ok.values.astype(float)
    rs = np.random.RandomState(0)
    idx = rs.randint(0, len(d), (2000, len(d)))
    diff = (a[idx] - b[idx]).mean(1)
    num = d[d.d_ok.notna()]
    out[tag] = dict(qtype_acc=float(d.q_ok.mean()), dir_acc_numeric=float(num.d_ok.astype(float).mean()), answered=float(d.answered.mean()),
                    eng_acc_answered=float(d.eng_ok.dropna().astype(float).mean()) if d.answered.any() else None,
                    acc_final=float(a.mean()), acc_plain=float(b.mean()), diff=float((a - b).mean()),
                    ci=[float(np.quantile(diff, .025)), float(np.quantile(diff, .975))])
    print(tag, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[tag].items()}))
json.dump(out, open(sys.argv[1].replace("cls.csv", "r56_summary.json"), "w"), indent=1)
