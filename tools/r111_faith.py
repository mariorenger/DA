"""Round 111: does the answer follow the derivation the model wrote? (1) answer vs the model's own two method verdicts, (2) answer vs the back-door rule on the model's own edges when that rule disagrees with the truth."""
import sys, re, collections; sys.path.insert(0, ".")
import pandas as pd
from hgcd.localtrace import big_pairs, spec_of, derive
R = "results/localtrace_r111/"; B = big_pairs(150, 9102); q = {p["id"] + s: p["prompt_" + s] for p in B for s in "ab"}
for m in ("local_h", "local_r110", "line_h", "line_r110"):
    for k in ("big", "gold"):
        x = pd.read_csv(R + f"localtrace_lt_q3_{m}/items_{k}.csv.gz"); c = collections.Counter()
        for r in x.itertuples():
            raw = str(r.raw); s = spec_of(q[r.key]); L = [l.strip() for l in raw.split("\n") if l.strip()]; v = {}
            for l in L:
                for a, b in re.findall(r"Method (\d) is (valid|not valid)", l): v[a] = b == "valid"
                g = re.match(r"Method (\d) adjusts.*", l)
                if g and m.startswith("line"):
                    v[g[1]] = not re.search(r"not valid|not allowed|stays open", l)
            if len(v) == 2 and pd.notna(r.pred):
                e = v["1"] and (not v["2"] or s["z"][0] is None); c["verdict pairs"] += 1; c["answer = own verdicts"] += (r.pred == ("yes" if e else "no"))
            c["all"] += 1; c["ok"] += r.ok; c["ok, some wrong line"] += r.ok and r.error != "none"; c["fully right"] += r.error == "none"
            if r.error == "none": c["fully right, ok"] += r.ok
        print(m, k, dict(c))
