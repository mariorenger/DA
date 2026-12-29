"""Post hoc, saved outputs of Rounds 117 and 123. For every `local` run on the opened pairs: (1) the program on the reading that the trained model wrote itself; (2) local minus the learned chooser of tools/r117_learned.py, paired. usage: python3 tools/r123_reference.py pairs1.jsonl,pairs2.jsonl"""
import glob, gzip, json, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
import r116_fair_engine as E, r117_learned as C
rng = np.random.default_rng(123)
def boot(v): v = np.asarray(v, float); b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return f"{100*v.mean():+6.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
from sklearn.ensemble import GradientBoostingClassifier
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; A = C.load([json.loads(l) for f in sys.argv[1].split(",") for l in open(f)])
X = np.array([f for p in A for q in p for f in q[0]], float); y = np.array([v for p in A for q in p for v in q[1]]); m = GradientBoostingClassifier(random_state=0, n_estimators=80).fit(X, y); print("fit on", len(A), "pairs"); H = {}
for s in ("main", "hard"):
    for p, t in zip([p for p in R if p["set"] == s], C.load([p for p in R if p["set"] == s])): H[p["id"]] = all(q[2][int(np.argmax(m.predict_proba(np.array(q[0], float))[:, 1]))] for q in t)
    print(s, "chooser", 100 * np.mean([H[p["id"]] for p in R if p["set"] == s]))
for n in ("q3", "llama"):
    for sd in (0, 1, 2):
        for s in ("main", "hard"):
            f = sorted(glob.glob(f"results/r117/alltrace_s117_{n}_local/items_{s}.csv.gz" if sd == 0 else f"results/r123/alltrace_s123_{n}_local_s{sd}*/items_{s}.csv.gz"))[0]; d = pd.read_csv(f); a = []
            for r in d.itertuples():
                try: a.append(E.solve(r.qtype, str(r.raw)))
                except Exception: a.append(None)
            d["prog"] = [x == g for x, g in zip(a, d.gold)]; d["id"] = d.key.str[:-1]; g = d.groupby("id"); lo, pr = g.ok.all(), g.prog.all(); h = np.array([H[i] for i in lo.index])
            print(f"{n:6s} seed {sd} {s}: local {100*lo.mean():5.1f} | program on its reading {boot(pr)} (reading usable {100*np.mean([x is not None for x in a]):.0f}%) | program minus local {boot(pr.astype(float)-lo)} | local minus chooser {boot(lo.astype(float)-h)}")
