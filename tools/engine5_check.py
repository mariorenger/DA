"""CPU check of engine5 on gold specifications of the pool, by query type and mode."""
import sys, collections
sys.path.insert(0, '/home/user/DA')
from hgcd import cladder4 as c4
from hgcd.engine5 import answer5
full = c4.load("full_v1.5_default.csv")
ev, pool = c4.make_sets(full, "report", None)
c = collections.defaultdict(collections.Counter)
for r in pool.itertuples():
    j = c4.demo_json4(r, full)
    a, m = answer5(j)
    c[r.query_type]["n"] += 1
    if a is None: continue
    c[r.query_type][m + "_n"] += 1
    c[r.query_type][m + "_ok"] += (a == r.label)
T = collections.Counter()
for q, v in sorted(c.items()):
    print(q, dict(v)); T.update(v)
print("TOTAL", dict(T), "agree", (T["principled_ok"] + T["convention_ok"]) / T["n"])
