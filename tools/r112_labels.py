"""Round 112: what stands behind the labels names / method reading / edges / table of the read format, with examples."""
import sys, collections; sys.path.insert(0, ".")
import pandas as pd
from hgcd.localtrace import big_pairs, spec_of, derive
from hgcd.cladder import load
from hgcd.pairs import get_e4a
B = big_pairs(150, 9103); q = {p["id"] + s: p["prompt_" + s] for P in (B, get_e4a()[:150]) for p in P for s in "ab"}
f = load("full_v1.5_default.csv"); f["id"] = f["id"].astype(str); f = f.set_index("id")
for k in ("e4a", "cladder", "big"):
    x = pd.read_csv(f"results/localtrace_r112/localtrace_lt_q3_read/items_{k}.csv.gz"); n = collections.Counter()
    for r in x.itertuples():
        if r.error not in ("names", "method reading", "edges", "table", "search") or n[r.error] >= 3: continue
        n[r.error] += 1; T = derive(spec_of(q.get(r.key) or f.loc[str(r.key), "prompt"]), "read")[0].split("\n"); L = str(r.raw).split("\n"); i = next((i for i in range(len(T)) if i >= len(L) or L[i] != T[i]), 0)
        print(f"[{k}] {r.error} ok={r.ok}\n   want {T[i][:230]}\n   got  {(L[i] if i < len(L) else 'CUT')[:230]}")
