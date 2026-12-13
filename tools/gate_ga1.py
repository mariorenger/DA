"""Gate G-A1 of Round 70: among stored translations (Round 65, 0, 1 and 2 demonstrations) that the engine answers, how often is the query type read correctly,
and among those it refuses?  python3 tools/gate_ga1.py"""
import json, pandas as pd
d = pd.read_csv("results/cladder4/dev_q3-8b_s2_demos/items.csv")
for k in ("ret_d0", "ret_d1", "ret_d2"):
    q0 = d[k + "_info"].map(lambda s: json.loads(s).get("q0"))
    ans = d[k + "_raw"].notna(); ok = (q0 == d.query_type)
    print(f"{k}: n={len(d)} engine answered {ans.mean()*100:.1f}%; type correct among answered {ok[ans].mean()*100:.1f}%, among refused {ok[~ans].mean()*100:.1f}%; answer accuracy among answered {(d[k+'_raw'][ans]==d.label[ans]).mean()*100:.1f}%")
