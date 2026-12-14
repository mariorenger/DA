"""Round 53: confidence-weighted voting over sampled chains, label-free (surprisal) against a hidden-state outcome probe.

Round 52: step-level repair does not reach the natural errors of an 8B model (112 of 124 are reasoning errors, a recompute
cue fixes almost none), but at CHAIN level the hidden state separates wrong from right chains (AUROC 0.70 to 0.76 against
0.67 for surprisal, descriptive). Chain-level selection is the lever that reaches reasoning errors. Here, at matched N
samples per problem: majority vote; votes weighted by a calibrated probability of being correct from (a) the mean token
log-probability of the chain (label-free; DeepConf-style confidence), (b) mean and minimum token log-probability,
(c) a linear probe on the hidden state at the end of the chain trained on the model's own sampled GSM8K-train chains with
the label right or wrong (gold answers only, no parser); best-of-N by each score; keep the most confident half then vote.
Prior work: self-consistency (Wang et al. 2023), confidence filtering of traces (DeepConf), probe-based test-time scaling
(ReProbe). Contribution: a controlled comparison above 7B with paired bootstrap intervals, and the per-chain scores saved.

    python -m hgcd.vote --model Qwen/Qwen3-8B --device_map auto --outdir out
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .compress import gen, load_gsm8k, parse_answer, prefix
from .lm import LM
from .probedetect import PLUS_TYPES, feats, load_gsmplus

T0 = time.time()


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def sample_chains(lm, items, args, n):
    outs = gen(lm, [prefix(lm, it["q"], []) for it in items], args, n=n, sample=n > 1, temp=args.temp, max_new=520)
    rows = []
    for i, it in enumerate(items):
        for k in range(n):
            o = outs[i * n + k].strip()
            a = parse_answer(o)
            rows.append(dict(uid=it["uid"], q=it["q"], gold=it["gold"], k=k, text=o, ans=a,
                             ok=bool(a is not None and abs(a - it["gold"]) < 1e-4)))
    return rows


def score_chains(lm, rows, layers, args):
    prompts = [prefix(lm, r["q"], []) + r["text"] + "\n\n" for r in rows]
    X, S, _ = feats(lm, prompts, layers, args.fbs, [r["text"] for r in rows], lens=False)
    return X, S


def vote(answers, weights):
    tot = defaultdict(float)
    first = {}
    for i, (a, w) in enumerate(zip(answers, weights)):
        if a is None:
            continue
        key = round(a, 4)
        tot[key] += w
        first.setdefault(key, i)
    if not tot:
        return None
    return max(tot, key=lambda k: (tot[k], -first[k]))


def boot_diff(a, b, n=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return float((a - b).mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_train_q", type=int, default=300)
    ap.add_argument("--n_train_s", type=int, default=2)
    ap.add_argument("--per_type", type=int, default=134)
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--fbs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    nl = lm.model.config.num_hidden_layers
    layers = sorted(set(int(x) for x in np.linspace(nl // 4, nl, 8)))
    _log(f"loaded {args.model}; layers {layers}")

    train = load_gsm8k("train")
    random.Random(args.seed).shuffle(train)
    ev = load_gsmplus(PLUS_TYPES, args.per_type, args.seed + 7)       # other questions than Round 52 where possible

    tr = sample_chains(lm, train[:args.n_train_q], args, args.n_train_s)
    _log(f"train chains {len(tr)}, correct {np.mean([r['ok'] for r in tr]):.3f}")
    greedy = sample_chains(lm, ev, args, 1)
    _log(f"greedy accuracy {np.mean([r['ok'] for r in greedy]):.3f} on {len(ev)}")
    smp = sample_chains(lm, ev, args, args.N)
    _log(f"sampled {len(smp)} chains, per-chain accuracy {np.mean([r['ok'] for r in smp]):.3f}")
    pd.DataFrame([{k: v for k, v in r.items() if k != "q"} for r in greedy + smp]).assign(
        kind=["greedy"] * len(greedy) + ["sample"] * len(smp)).to_csv(f"{args.outdir}/chains_text.csv", index=False)

    Xtr, Str = score_chains(lm, tr, layers, args)
    Xev, Sev = score_chains(lm, smp, layers, args)
    _log("scored")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    ytr = np.array([r["ok"] for r in tr]).astype(int)
    yev = np.array([r["ok"] for r in smp]).astype(int)
    uq = sorted({r["uid"] for r in tr})
    vq = set(random.Random(args.seed + 1).sample(uq, len(uq) // 4))
    isv = np.array([r["uid"] in vq for r in tr])
    # calibrated probabilities of being correct
    P, info = {}, {}
    for name, cols in [("surprisal", [0]), ("conf", [0, 1])]:
        clf = LogisticRegression(max_iter=300).fit(Str[:, cols], ytr)
        P[name] = clf.predict_proba(Sev[:, cols])[:, 1]
        info[name] = dict(auroc_eval=float(roc_auc_score(yev, P[name])))
    best = None
    for li, l in enumerate(layers):
        sc = StandardScaler().fit(Xtr[~isv, li].astype(np.float32))
        for C in [1e-3, 1e-2, 1e-1]:
            clf = LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(sc.transform(Xtr[~isv, li].astype(np.float32)), ytr[~isv])
            a = roc_auc_score(ytr[isv], clf.decision_function(sc.transform(Xtr[isv, li].astype(np.float32))))
            if best is None or a > best[0]:
                best = (a, l, li, C)
    a, l, li, C = best
    sc = StandardScaler().fit(Xtr[:, li].astype(np.float32))
    clf = LogisticRegression(C=C, max_iter=400, class_weight="balanced").fit(sc.transform(Xtr[:, li].astype(np.float32)), ytr)
    raw = clf.decision_function(sc.transform(Xev[:, li].astype(np.float32)))
    rawtr = clf.decision_function(sc.transform(Xtr[:, li].astype(np.float32)))
    cal = LogisticRegression(max_iter=300).fit(rawtr[isv].reshape(-1, 1), ytr[isv])       # calibration on held-out train questions
    P["probe"] = cal.predict_proba(raw.reshape(-1, 1))[:, 1]
    info["probe"] = dict(layer=l, C=C, val_auroc=float(a), auroc_eval=float(roc_auc_score(yev, P["probe"])))
    _log("chain-level AUROC on eval samples: " + " ".join(f"{k}={v['auroc_eval']:.3f}" for k, v in info.items()))

    d = pd.DataFrame([{k: v for k, v in r.items() if k not in ("q", "text")} for r in smp])
    for k, v in P.items():
        d[f"p_{k}"] = v
    d["mean_lp"], d["min_lp"] = Sev[:, 0], Sev[:, 1]
    d.to_csv(f"{args.outdir}/chains_scored.csv", index=False)

    # arms per problem
    res = defaultdict(list)
    g_ok = {r["uid"]: r["ok"] for r in greedy}
    for uid, g in d.groupby("uid", sort=False):
        gold = g.gold.iloc[0]
        ans = list(g.ans.where(g.ans.notna(), None))
        okf = lambda a: a is not None and abs(a - gold) < 1e-4
        res["greedy"].append(g_ok[uid])
        res["majority"].append(okf(vote(ans, [1.0] * len(ans))))
        res["oracle_any"].append(bool(g.ok.any()))
        for k in P:
            w = list(g[f"p_{k}"])
            res[f"wvote_{k}"].append(okf(vote(ans, w)))
            res[f"best_{k}"].append(okf(ans[int(np.argmax(w))]))
            keep = np.argsort(w)[::-1][:max(1, len(w) // 2)]
            res[f"top50_{k}"].append(okf(vote([ans[i] for i in keep], [1.0] * len(keep))))
    summ = dict(n_problems=len(res["majority"]), info=info, acc={}, vs_majority={}, vs_greedy={})
    for arm, v in res.items():
        summ["acc"][arm] = float(np.mean(v))
        summ["vs_majority"][arm] = boot_diff(v, res["majority"])
        summ["vs_greedy"][arm] = boot_diff(v, res["greedy"])
    for k in ["probe"]:
        summ[f"probe_vs_surprisal_wvote"] = boot_diff(res["wvote_probe"], res["wvote_surprisal"])
    json.dump(summ, open(f"{args.outdir}/summary.json", "w"), indent=1)
    pd.DataFrame(res).to_csv(f"{args.outdir}/per_problem.csv", index=False)
    for arm in res:
        m, lo, hi = summ["vs_majority"][arm]
        _log(f"{arm:16s} acc {100 * summ['acc'][arm]:5.1f}  vs majority {100 * m:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    _log("done")


if __name__ == "__main__":
    main()
