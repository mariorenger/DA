"""CPU check of the text answer layer on the gold specifications of the demonstration pool."""
import sys, collections
sys.path.insert(0, '/home/user/DA')
from hgcd import cladder4 as c4
from hgcd.verbalize import explain
full = c4.load("full_v1.5_default.csv")
ev, pool = c4.make_sets(full, "report", None)
n = collections.Counter(); ok = collections.Counter(); shown = {}
for r in pool.itertuples():
    j = c4.demo_json4(r, full)
    if j is None: continue
    n[r.query_type] += 1
    e = explain(j) if j["query"] not in ("collider_bias", "exp_away") else None
    if j["query"] in ("collider_bias", "exp_away"):
        v = c4.run_engine(j)
        e = dict(verdict=v, text=f"(engine verdict only) Answer: {v}.") if v else None
    if e is None: continue
    ok[r.query_type, "answered"] += 1
    ok[r.query_type, "agree_engine"] += (e["verdict"] == c4.run_engine(j))
    ok[r.query_type, "agree_gold"] += (e["verdict"] == r.label)
    shown.setdefault(r.query_type, e["text"])
tot = [0, 0, 0, 0]
for q in sorted(n):
    a, g, e_ = ok[q, "answered"], ok[q, "agree_gold"], ok[q, "agree_engine"]
    print(f"{q:20s} n={n[q]:5d} answered={a:5d} same_as_engine={e_:5d} same_as_gold={g:5d}")
    tot = [tot[0] + n[q], tot[1] + a, tot[2] + e_, tot[3] + g]
print("TOTAL", tot)
for q in ("ate", "nie", "backadj"):
    print("\n--", q); print(shown.get(q))
