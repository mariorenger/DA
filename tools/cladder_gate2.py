"""Round 57 CPU gate for hgcd/causalengine2.py: backdoor adjustment questions and deterministic counterfactuals from the
gold annotation of all CLadder v1.5 items of these two types (no model). Prints precision and coverage per graph, the label
against (valid Method 1, valid Method 2) table for backadj, and the combined coverage with the numeric gate.

    python tools/cladder_gate2.py
"""
import json
import sys
from collections import Counter

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, ".")
from hgcd.causalengine2 import backadj_answer, backdoor_valid, detcf_answer, equations_consistent, gold_backadj, parse_gold_detcf

d = pd.read_csv(hf_hub_download("causal-nlp/CLadder", "data/full_v1.5_default.csv", repo_type="dataset"))
res = {}

# deterministic counterfactuals
ok, cov, tot, incons, ok_cons = Counter(), Counter(), Counter(), Counter(), Counter()
for _, r in d[d.query_type == "det-counterfactual"].iterrows():
    g = parse_gold_detcf(r.reasoning)
    tot[r.graph_id] += 1
    if g is None:
        continue
    a = detcf_answer(g["equations"], g["do"], g["evidence"], g["outcome"], g["target"])
    cov[r.graph_id] += a is not None
    ok[r.graph_id] += a is not None and a == r.label
    if not equations_consistent(g["edges"], g["equations"]):   # gold text names a non-parent in an equation
        incons[r.graph_id] += 1
    else:
        ok_cons[r.graph_id] += a is not None and a == r.label
print("det-counterfactual (label = gold truth value):")
for k in sorted(tot):
    print(f"  {k:12s} right {ok[k]:4d} answered {cov[k]:4d} of {tot[k]:4d}; gold equations inconsistent with the graph {incons[k]}, "
          f"right among consistent {ok_cons[k]} of {tot[k] - incons[k]}")
res["detcf"] = dict(n=sum(tot.values()), answered=sum(cov.values()), right=sum(ok.values()), inconsistent=sum(incons.values()),
                    right_consistent=sum(ok_cons.values()))
print("  total", res["detcf"], f"precision {100 * res['detcf']['right'] / max(1, res['detcf']['answered']):.1f}%")

# backdoor adjustment
ok, cov, tot, unparsed, strict = Counter(), Counter(), Counter(), Counter(), Counter()
table = Counter()
asks12 = 0
for (sid, gid), grp in d.groupby(["story_id", "graph_id"]):
    sib = grp[grp.reasoning.notna()]
    for _, r in grp[grp.query_type == "backadj"].iterrows():
        tot[gid] += 1
        asks12 += "more correct to use the Method 1 than Method 2" in r.prompt
        g = gold_backadj(r, sib)
        if g is None:
            unparsed[gid] += 1
            continue
        v1 = backdoor_valid(g["edges"], "X", "Y", g["set1"])
        v2 = backdoor_valid(g["edges"], "X", "Y", g["set2"])
        table[(v1, v2, r.label)] += 1
        a = backadj_answer(g["edges"], "X", "Y", g["set1"], g["set2"])
        cov[gid] += a is not None
        ok[gid] += a == r.label
        strict[gid] += backadj_answer(g["edges"], "X", "Y", g["set1"], g["set2"], prefer_smaller=False) == r.label
print("backadj:")
for k in sorted(tot):
    print(f"  {k:12s} right {ok[k]:4d} (strict rule {strict[k]:4d}) answered {cov[k]:4d} of {tot[k]:4d} (gold parse failed {unparsed[k]})")
print(f"  prompts asking Method 1 than Method 2: {asks12} of {sum(tot.values())}")
print("  label by (valid M1, valid M2):", {f"{k[0]},{k[1]},{k[2]}": v for k, v in sorted(table.items())})
res["backadj"] = dict(n=sum(tot.values()), answered=sum(cov.values()), right=sum(ok.values()), right_strict=sum(strict.values()), gold_parse_failed=sum(unparsed.values()),
                      table={f"{k[0]},{k[1]},{k[2]}": v for k, v in sorted(table.items())})
print("  total", {k: v for k, v in res["backadj"].items() if k != "table"},
      f"precision {100 * res['backadj']['right'] / max(1, res['backadj']['answered']):.1f}%")
json.dump(res, open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else None
