"""Direction written in the "Asked" line of the reading step against the direction of the reference, by type of question (post hoc). Usage: python3 tools/read_direction.py"""
import os, re, sys; sys.path[:0] = ["tools", "."]
import pandas as pd, r118_steps as ST
from r118_asked import asked
def ask(t): m = re.search(r"^Asked: (.*)$", t, re.M); return re.sub(r"\s+", " ", m[1]) if m else ""
for m, r in (("q3", "118"), ("llama", "118"), ("q14", "120"), ("q32", "120")):
    D = []
    for s in ("main", "hard"):
        f = f"results/r{r}/threestage_s{r}_{m}/items_read_{s}.csv.gz"
        if os.path.exists(f):
            for u in pd.read_csv(f).itertuples(): a, g = ask(asked(str(u.raw))[0]), ask(ST.Q[u.key]["direct"]); D.append(dict(q=u.qtype, has="above" in a or "below" in a, same=("above" in a) == ("above" in g)))
    if D: d = pd.DataFrame(D); d = d[d.has]; print(m, {q: f"direction right {100 * z.same.mean():.1f} (n {len(z)})" for q, z in d.groupby("q")})
