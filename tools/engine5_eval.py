"""Re-run the answer layer (engine4 vs engine5) on the SAVED translations of earlier kernels, CPU only (generate once, rank many).
M1 final answer = engine answer on the saved first translation, else the saved plain_nothink (B1) answer; tokens are unchanged.
    python3 tools/engine5_eval.py"""
import sys, json, glob, collections
sys.path.insert(0, '/home/user/DA')
import numpy as np, pandas as pd
from hgcd.engine5 import answer5
from hgcd.cladder4 import run_engine

SETS = {"report_8b": ["q3-8b_s0_partial", "q3-8b_s1", "q3-8b_s2"],
        "dev_8b": ["dev_q3-8b_s0_partial", "dev_q3-8b_s1_partial", "dev_q3-8b_s2_partial"],
        "report_14b": ["q3-14b_s0"]}

def boot(a, b, cl, B=4000, seed=0):
    rng = np.random.default_rng(seed); d = a - b
    u = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in u}
    m = d.mean(); v = []
    for _ in range(B):
        s = rng.choice(u, len(u)); v.append(d[np.concatenate([idx[c] for c in s])].mean())
    return m, np.quantile(v, [.025, .975])

out = {}
for name, dirs in SETS.items():
    d = pd.concat([pd.read_csv(f"results/cladder4/{x}/items.csv") for x in dirs]).drop_duplicates("id").reset_index(drop=True)
    old, new, mode, bad = [], [], [], 0
    for r in d.itertuples():
        try:
            j = json.loads(json.loads(r.ret1_info)["j0"]) if isinstance(r.ret1_info, str) and json.loads(r.ret1_info).get("j0") else None
        except Exception:
            j, bad = None, bad + 1
        a4 = run_engine(j)
        a5, m = answer5(j)
        old.append(a4 if a4 is not None else r.plain_nothink)
        new.append(a5 if a5 is not None else r.plain_nothink)
        mode.append(m or "fallback")
    d["old"], d["new"], d["mode"] = old, new, mode
    d["old_ok"] = (d.old == d.label).astype(float); d["new_ok"] = (d.new == d.label).astype(float)
    chk = ((d.ret1 == d.label).astype(float) - d.old_ok).abs().mean()
    m, ci = boot(d.new_ok.values, d.old_ok.values, d.story_id.values)
    print(f"\n== {name}  n={len(d)}  unparsable translation JSON={bad}  old-vs-saved-ret1 mismatch rate={chk:.4f}")
    print(f"M1 old {d.old_ok.mean()*100:.2f}  new {d.new_ok.mean()*100:.2f}  diff {m*100:+.2f} story-cluster CI [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]")
    print("mode shares", d["mode"].value_counts(normalize=True).round(3).to_dict())
    g = d[d["mode"] == "convention"]
    print("answered by convention:", len(g), "new acc there", round(g.new_ok.mean()*100, 1), "old acc on same items", round(g.old_ok.mean()*100, 1))
    print(d.groupby("query_type")[["old_ok", "new_ok"]].mean().round(3).assign(n=d.groupby("query_type").size()).to_string())
