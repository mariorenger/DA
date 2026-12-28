"""CPU gate for the control that learns from its own right answers: how often is a free solution with the right yes or no also right in the number it computed? Saved free solutions (cot) only."""
import glob, gzip, json, re, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
T = {}
for f in ("results/synth/twin_sealed_r117.jsonl.gz",):
    for l in gzip.open(f, "rt"):
        p = json.loads(l)
        for k in "ab": T[p["id"] + k] = p[k]
NUM = re.compile(r"(?<![\w.])[-−]?\d*\.\d+(?!\w)|(?<![\w.])[-−]?\d+(?:\.\d+)?%")
def numbers(t):
    return [float(x.rstrip("%").replace("−", "-")) / (100 if x.endswith("%") else 1) for x in NUM.findall(t)]
def right_number(t, truth, tol=.012, last=6):
    """The last computed numbers of the solution contain the true effect, sign included; rounding of the inputs allows about one point."""
    n = numbers(t)[-last:]; return any(abs(x - truth) <= tol for x in n)
if __name__ == "__main__":
    for f in sorted(glob.glob("results/r1[12]*/threestage_*/items_cot_*.csv.gz")):
        d = pd.read_csv(f); d = d[d.key.isin(T)]
        if not len(d): print(f, "no key"); continue
        d["num"] = [right_number(str(r), T[k]["truth"]) for r, k in zip(d.raw, d.key)]; o = d[d.ok]
        print(f"{f[8:]}: n {len(d)}, yes/no right {100*d.ok.mean():.1f}, number also right {100*(d.ok & d.num).mean():.1f}, share of right answers with the right number {100*o.num.mean():.1f}, number right when wrong {100*d[~d.ok].num.mean():.1f}, tokens {d.tokens.mean():.0f}")
        print("   ", {q: (len(g), round(100*g.ok.mean()), round(100*(g.ok & g.num).mean())) for q, g in d.groupby("qtype")})
