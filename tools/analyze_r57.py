"""Round 57 analysis (no GPU): merge the plain_think job and the pipeline job of one model (they run on different GPUs)
and compute the registered quantities with hgcd.cladder3.summarize. The pipeline falls back to the thinking plain answer.

    python tools/analyze_r57.py results/cladder3/cl3_q3-14b_plain/cladder3.csv results/cladder3/cl3_q3-14b_pipe/cladder3.csv out.json
    Qwen3-8B with the Round 56 classifications (thinking) and the Round 55 JSON, against the Round 57 thinking plain answer:
    python tools/analyze_r57.py --r56 results/cladder/q3-8b_cls/cls.csv results/cladder3/cl3_q3-8b_plain/cladder3.csv out.json
"""
import json
import sys

import pandas as pd

sys.path.insert(0, ".")
from hgcd.cladder3 import summarize

if sys.argv[1] == "--r56":
    from hgcd.cladder import demo_json, extract_json, load
    from hgcd.cladder3 import NONNUM, engine3
    cls, plain = pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3])
    r55 = pd.read_csv("results/cladder/q3-8b_v2/cladder.csv")
    split = load("test-anticommonsense-v1.5.csv")
    ev = split.sample(frac=1.0, random_state=0).head(len(cls)).reset_index(drop=True)
    assert list(ev.id) == list(cls.id) == list(plain.id) == list(r55.id[:len(cls)])
    rows = []
    for i, r in ev.iterrows():
        j, qt, dr = extract_json(str(r55.trans[i])), cls.qtype_think[i], cls.dir_think[i]
        qt = qt if isinstance(qt, str) else None
        e = None
        if j is not None and qt is not None and (qt in NONNUM or isinstance(dr, str)):
            j = dict(j, query=qt) if qt in NONNUM else dict(j, query=qt, yes_if=dr, threshold=0.5 if qt == "marginal" else 0.0)
            e = engine3(j)                       # the Round 55 JSON has no backadj or det-counterfactual fields: None there
        g = demo_json(r) if r.query_type not in NONNUM else None
        rows.append(dict(id=r.id, query_type=r.query_type, label=r.label, gold_engine=plain.gold_engine[i],
                         gold_engine_ok=plain.gold_engine_ok[i], q_ok=qt == r.query_type,
                         d_ok=(dr == g["yes_if"]) if g and isinstance(dr, str) else None, engine_raw=e, answered=e is not None,
                         engine_raw_ok=(e == r.label) if e is not None else None, trans=str(r55.trans[i]),
                         plain_think=plain.plain_think[i], plain_think_ok=bool(plain.plain_think_ok[i])))
    s = summarize(pd.DataFrame(rows))
    json.dump(s, open(sys.argv[4], "w"), indent=1, default=str) if len(sys.argv) > 4 else None
    print(json.dumps({k: v for k, v in s.items() if k != "by_type"}, indent=1, default=str))
    sys.exit(0)
plain, pipe = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
assert list(plain.id) == list(pipe.id), "the two jobs evaluated different items"
keep = [c for c in plain.columns if c.startswith("plain_")]
d = pipe.drop(columns=[c for c in keep if c in pipe.columns]).join(plain[keep])
for c in ("answered", "q_ok"):
    d[c] = d[c].astype(bool)
d["engine_raw"] = d.engine_raw.where(d.engine_raw.notna(), None)
s = summarize(d)
for f in (sys.argv[1], sys.argv[2]):
    try:
        s.setdefault("job_stats", []).append(json.load(open(f.replace("cladder3.csv", "summary.json"))).get("stats"))
    except FileNotFoundError:
        pass
json.dump(s, open(sys.argv[3], "w"), indent=1, default=str) if len(sys.argv) > 3 else None
print(json.dumps({k: v for k, v in s.items() if k != "by_type"}, indent=1, default=str))
