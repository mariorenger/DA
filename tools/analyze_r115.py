"""Round 115 on the registered thresholds. Usage: python3 tools/analyze_r115.py [results/alltrace_r115]"""
import json, os, re, sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hgcd.alltrace import EVAL, twins
from hgcd.cladder import load
rng = np.random.default_rng(115); ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/alltrace_r115"
def ci(v, cl):
    v = np.asarray(v, float); _, c = np.unique(cl, return_inverse=True); s = np.bincount(c, v); m = np.bincount(c); i = rng.integers(0, len(s), (4000, len(s))); r = s[i].sum(1) / m[i].sum(1)
    return f"{100 * v.mean():+.1f} [{100 * np.quantile(r, .025):.1f}, {100 * np.quantile(r, .975):.1f}]"
A = {k: f"{ROOT}/alltrace_at_{'llama' if k.startswith('ll_') else 'q3'}_{k.removeprefix('ll_')}" for k in ("local", "direct", "ans", "ll_local", "ll_direct", "ll_ans")}; A = {k: p for k, p in A.items() if os.path.exists(p)}; E = {**A, **({"direct": A["direct"] + "_c"} if os.path.exists(A.get("direct", "") + "_c") else {})}      # direct_c: the same adapter, evaluated with the continuation rule
uses = lambda t: (re.findall(r"^Use .*$", str(t), re.M) or [""])[-1].strip(); pr = {}
for s, v in EVAL.items():
    if s == "agree": continue
    P = twins(*v); n = len(P); id_ = np.arange(n); q = np.array([p["a"]["qtype"] for p in P]); size = np.array([p["a"]["n"] for p in P])
    for k, p in E.items():
        x = pd.read_csv(f"{p}/items_{s}.csv.gz"); assert list(x.key) == [p_["id"] + a for a in "ab" for p_ in P]; ok = x.ok.to_numpy(bool); pr[s, k] = (ok[:n] & ok[n:]).astype(float)
        print(s, k, "pair", ci(pr[s, k], id_), "question", round(100 * ok.mean(), 1), "answered", round(100 * x.pred.notna().mean(), 1), "ate", round(100 * pr[s, k][q == "ate"].mean(), 1), "ett", round(100 * pr[s, k][q == "ett"].mean(), 1), {int(z): round(100 * pr[s, k][size == z].mean(), 1) for z in sorted(set(size))})
        if "pred_first" in x and "ans" not in k: f1 = (x.pred_first == x.gold).to_numpy(); pr[s, k + " first"] = (f1[:n] & f1[n:]).astype(float); print("    without the continuation: pair", ci(pr[s, k + " first"], id_), "answered", round(100 * x.pred_first.notna().mean(), 1), "continued", int(x.continued.sum()))
        if "ans" not in k:
            ref = [p_[a]["direct"] for a in "ab" for p_ in P]; same = np.array([uses(r) == uses(t) for r, t in zip(x.raw, ref)]); head = np.array([str(r).split("Asked:")[0].strip() == t.split("Asked:")[0].strip() for r, t in zip(x.raw, ref)]); print("    right formula", round(100 * same.mean(), 1), "head copied exactly", round(100 * head.mean(), 1), "right given right formula", round(100 * ok[same].mean(), 1), "right given wrong formula", round(100 * ok[~same].mean(), 1) if (~same).any() else None)
    for a, b in (("local", "direct"), ("local first", "direct first"), ("local", "ans"), ("direct", "ans"), ("ll_local", "ll_direct"), ("ll_local", "ll_ans")):
        if (s, a) in pr and (s, b) in pr: print("  ", s, a, "minus", b, ci(pr[s, a] - pr[s, b], id_))
Q = [p[a] for a in "ab" for p in twins(*EVAL["agree"]) if p[a]["rule"] == "back-door"]
for k, p in E.items():
    x = pd.read_csv(f"{p}/items_agree.csv.gz"); assert list(x.gold) == [i["label"] for i in Q]; print("agree (right and raw difference have the same sign; a rule that flips the raw sign gets 0)", k, "question", ci(x.ok, np.arange(len(x))), "" if "ans" in k else f"right formula {100 * np.mean([uses(r) == uses(i['direct']) for r, i in zip(x.raw, Q)]):.1f}")
t = f"{ROOT}/pcot_th_q3_twin/items_big.csv.gz"
if os.path.exists(t) and "local" in A:
    t = pd.read_csv(t); m = len(t); th = t.pair_ok.astype(float).to_numpy(); print("thinking pair", ci(th, np.arange(m)), "local minus thinking on the same", m, ci(pr["big", "local"][:m] - th, np.arange(m)), "finished", round(100 * np.mean([("</think>" in str(r)) for r in list(t.raw_a) + list(t.raw_b)]), 1), "question", round(100 * np.r_[t.ok_a, t.ok_b].mean(), 1))
f = load("full_v1.5_default.csv"); f["id"] = f["id"].astype(str); f = f.drop_duplicates("id").set_index("id")
for k, p in A.items():
    x = pd.read_csv(f"{p}/items_cladder.csv.gz"); x["key"] = x["key"].astype(str); d = pd.read_csv(f"results/cladder4/confirm_{'llama' if k.startswith('ll_') else 'q3-8b'}/items.csv").drop_duplicates("id"); d["id"] = d["id"].astype(str); x = x.merge(d, left_on="key", right_on="id"); x["graph"] = [f.loc[i, "graph_id"] for i in x.key]
    x = x.iloc[:440]; b = max(("plain_nothink_ok", "demo_text_ok"), key=lambda c: x[c].mean()); w = ~((x.qtype == "ett") & (x.graph == "confounding"))
    print("CLADDER", k, len(x), ci(x.ok, x.story_id), "untrained", b, round(100 * x[b].mean(), 1), "difference", ci(x.ok.astype(float) - x[b], x.story_id), "| without ett on confounding", ci(x[w].ok.astype(float) - x[w][b], x[w].story_id), "| ret1 (engine)", round(100 * x.ret1_ok.mean(), 1))
    g = x.groupby("qtype")[["ok", b]].mean() * 100; g["n"] = x.groupby("qtype").size(); print(g.round(1).T.to_string())
