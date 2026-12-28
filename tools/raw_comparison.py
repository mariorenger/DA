"""Do untrained models answer by comparing the two raw probabilities stated in the question, P(Y | X=1) against P(Y | X=0)? Saved outputs only.
For the twin pairs of Round 117: agreement of each answer with the raw comparison, accuracy where nothing has to be adjusted for (the raw comparison is right) and where a variable has to be (it is wrong by construction), and the share of right answers whose computed number is right too. usage: python3 tools/raw_comparison.py [glob ...]"""
import glob, re, sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
import r125_gate as G
PROD = re.compile(r"\d\s*%?\s*(?:\*|×|\\times|\\cdot)\s*[\(\d\[]")
def raw(t):
    a = re.search(r"P\(Y \| X=0\) = ([\d.]+)", t["local"]); b = re.search(r"P\(Y \| X=1\) = ([\d.]+)", t["local"]); return "yes" if (float(b[1]) > float(a[1])) == ("Asked above 0" in t["local"]) else "no"
def ci(v, by, n=10000):        # the two questions of a pair share their numbers, so pairs are resampled
    v = np.asarray(v, float); u, i = np.unique(by, return_inverse=True); s = np.bincount(i, v); c = np.bincount(i); j = np.random.default_rng(0).integers(0, len(u), (n, len(u))); m = s[j].sum(1) / c[j].sum(1); return f"{100*v.mean():5.1f} [{100*np.quantile(m,.025):.1f}, {100*np.quantile(m,.975):.1f}]"
if __name__ == "__main__":
    F = [f for g in (sys.argv[1:] or ["results/r1[12]*/threestage_*/items_*_main.csv.gz", "results/r1[12]*/threestage_*/items_*_hard.csv.gz", "results/r117/alltrace_s117_*/items_main.csv.gz"]) for f in sorted(glob.glob(g))]
    for f in F:
        d = pd.read_csv(f); d = d[d.key.isin(G.T)]
        if "raw" not in d or not len(d) or re.search("items_(read|pot|end|own|swap|hint)", f): continue
        if "ok" not in d: d["ok"] = d.pred == d.gold
        T = [G.T[k] for k in d.key]; d["rule"] = [t["rule"] for t in T]; d["p"] = d.key.str[:-1]; d["same"] = [p == raw(t) for p, t in zip(d.pred, T)]; d["num"] = [G.right_number(str(r), t["truth"]) for r, t in zip(d.raw, T)]; d["w"] = d.raw.astype(str).str.contains(PROD)
        n, b = d[d.rule == "none"], d[d.rule == "back-door"]
        print(f"{f[8:-7]}: same as raw {ci(d.same, d.p)}; no adjustment needed, right {ci(n.ok, n.p)}; adjustment needed, right {ci(b.ok, b.p)}, weighted sum tried {100*b.w.mean():.0f}, answer and number right {100*(b.ok & b.num).mean():.0f}")
