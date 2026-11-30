"""Round 52: a hidden-state detector of a wrong reasoning step, trained on do-interventions and used to trigger a recompute.

Thesis result so far: a model executes the step it has written, right or wrong (propagate 62-79%), and a yes/no question about
the step is not a reliable detector. Question here: does the hidden state at the end of a step already separate a corrupted step
from the true one, even though the output does not act on it, and can that signal be turned into an accuracy gain?
Differences from probe-based step scorers in the literature (labels from an LLM judge, evaluation on the same distribution):
  1. EXACT labels from do-interventions (the written result is replaced; the true value is known), two kinds:
     result-only (the equation no longer holds) and operand (the equation holds, only its provenance is wrong).
  2. Training on GSM8K-train interventions; every evaluation on GSM8K-test: held-out interventions, transfer result->operand,
     and the model's OWN natural errors (first step with an inconsistent equation, used for evaluation labels only).
  3. Controls: shuffled labels, layer-0 (token identity) probe, a surface baseline (size and digits of the written number).
  4. Use: when the probe fires on a step of the model's own chain, a recompute cue is inserted there and decoding continues.
     Baselines: no cue, cue before the final answer, cue at the same NUMBER of random steps, cue at the true error (oracle).
Decoding is greedy, so a problem whose steps never fire is identical to the base chain and is not regenerated.

    python -m hgcd.probedetect --model Qwen/Qwen2.5-14B-Instruct --load_in_4bit --device_map auto --outdir out
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from .compress import gen, load_gsm8k, make_chains, parse_answer, prefix, split_body, is_correct
from .gsmprop import CUE2, EQ, evaluate_expr, jobs_for_chain, tof
from .lm import LM

T0 = time.time()


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ----------------------------------------------------------------------------- features

@torch.no_grad()
def feats(lm: LM, prompts: List[str], layers: List[int], bs: int) -> np.ndarray:
    """Hidden state of the last token of each prompt at the given layers: array (n, len(layers), d), float16."""
    out = []
    i = 0
    while i < len(prompts):
        try:
            enc = lm._enc(prompts[i:i + bs])
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
            o = lm.model(**enc, position_ids=pos, output_hidden_states=True, use_cache=False)
            out.append(torch.stack([o.hidden_states[l][:, -1, :].float().cpu() for l in layers], 1).half())
            i += bs
            del o
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
    return torch.cat(out).numpy()


def surface(step: str, frac: float) -> List[float]:
    """Cheap features of the last equation of a step: size and digits of the written result (what a shallow cue would use)."""
    ms = list(EQ.finditer(step))
    if not ms:
        return [0, 0, 0, 0, frac]
    r = tof(ms[-1].group("rhs"))
    v = evaluate_expr(ms[-1].group("lhs"))
    big = float(v is not None and r > 1.5 * abs(v) + 1)
    return [np.log10(abs(r) + 1), len(ms[-1].group("rhs")), float(abs(r - round(r)) > 1e-9), big, frac]


# ----------------------------------------------------------------------------- data

def build_rows(lm: LM, chains: List[Dict], mode: str, rng: random.Random, layers, args, tag: str) -> Dict:
    """Intervened (label 1) and intact (label 0) prefixes at the intervened position of every executable chain."""
    jobs = []
    for c in chains:
        jobs += jobs_for_chain(c, rng, mode)
    prompts, labels, uids, surf = [], [], [], []
    for jb in jobs:
        for lab, steps in [(1, jb["steps"]), (0, jb["intact"])]:
            prompts.append(prefix(lm, jb["c"]["q"], steps))
            labels.append(lab)
            uids.append(jb["c"]["uid"])
            surf.append(surface(steps[-1], len(steps) / max(1, len(jb["c"]["body"]))))
    _log(f"[{tag}/{mode}] {len(jobs)} jobs, {len(prompts)} prefixes")
    X = feats(lm, prompts, layers, args.fbs)
    return dict(X=X, y=np.array(labels), uid=np.array(uids), S=np.array(surf, dtype=np.float64))


def step_slip(steps: List[str]) -> Optional[int]:
    """Index of the first step with an inconsistent equation (evaluation label only), None if all hold."""
    for si, st in enumerate(steps):
        for m in EQ.finditer(st):
            v = evaluate_expr(m.group("lhs"))
            if v is None or abs(v - tof(m.group("rhs"))) > 0.011:
                return si
    return None


# ----------------------------------------------------------------------------- probes

def auroc(pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg])) if len(pos) and len(neg) else float("nan")


def fit_probe(X, y, Xv, yv, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    sc = StandardScaler().fit(X.astype(np.float32))
    best = None
    for C in [1e-3, 1e-2, 1e-1]:
        clf = LogisticRegression(C=C, max_iter=400, random_state=seed).fit(sc.transform(X.astype(np.float32)), y)
        a = roc_auc_score(yv, clf.decision_function(sc.transform(Xv.astype(np.float32))))
        if best is None or a > best[0]:
            best = (a, clf)
    sc_fn = lambda Z, clf=best[1], sc=sc: clf.decision_function(sc.transform(Z.astype(np.float32)))
    return best[0], sc_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_train_q", type=int, default=450)
    ap.add_argument("--n_pool", type=int, default=500)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--fbs", type=int, default=4)
    ap.add_argument("--max_cont", type=int, default=400)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_hours", type=float, default=9.0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    rng = random.Random(args.seed)
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    nl = lm.model.config.num_hidden_layers
    layers = sorted({0} | set(int(x) for x in np.linspace(nl // 4, nl, 10)))
    _log(f"loaded {args.model}; layers {layers}")

    train = load_gsm8k("train")
    random.Random(args.seed).shuffle(train)
    test = load_gsm8k("test")
    random.Random(args.seed + 1).shuffle(test)

    # ---- chains: correct train chains for the interventions; all test chains (right and wrong) for natural errors
    tr_chains = make_chains(lm, train[:args.n_train_q], args, min_steps=2, max_steps=12)
    pool = test[:args.n_pool]
    outs = gen(lm, [prefix(lm, it["q"], []) for it in pool], args, max_new=520)
    nat = []
    for it, o in zip(pool, outs):
        body = split_body(o)
        if body is None or len(body) > 14:
            continue
        nat.append(dict(it, raw=o, body=body, ok=is_correct(o, it["gold"]), slip=step_slip(body)))
    te_chains = [dict(c) for c in nat if c["ok"] and 2 <= len(c["body"]) <= 12]
    base_acc = float(np.mean([c["ok"] for c in nat]))
    _log(f"natural chains {len(nat)}, base accuracy {100 * base_acc:.1f}%, wrong {sum(not c['ok'] for c in nat)}, "
         f"wrong with an arithmetic slip {sum((not c['ok']) and c['slip'] is not None for c in nat)}")
    json.dump(dict(n_train_chains=len(tr_chains), n_nat=len(nat), base_acc=base_acc,
                   n_wrong=sum(not c["ok"] for c in nat), n_wrong_slip=sum((not c["ok"]) and c["slip"] is not None for c in nat)),
              open(f"{args.outdir}/info.json", "w"))

    # ---- features
    TR = build_rows(lm, tr_chains, "result", rng, layers, args, "train")
    TE = {m: build_rows(lm, te_chains, m, random.Random(args.seed + 5), layers, args, "test") for m in ["result", "operand"]}

    # natural step prefixes: every step of every natural chain (the last step may carry the answer line; it is kept out)
    nat_prompts, nat_meta = [], []
    for ci, c in enumerate(nat):
        n = len(c["body"])
        for t in range(n):
            if re.search(r"answer is", c["body"][t], re.I):
                continue
            nat_prompts.append(prefix(lm, c["q"], c["body"][:t + 1]))
            nat_meta.append((ci, t, float(c["slip"] == t and not c["ok"]), t / max(1, n)))
    NX = feats(lm, nat_prompts, layers, args.fbs)
    nat_meta = np.array(nat_meta)
    _log(f"natural step prefixes {len(nat_prompts)}")

    # ---- probes per layer
    uids = np.array(sorted(set(TR["uid"])))
    rr = random.Random(args.seed + 9)
    val_q = set(rr.sample(list(uids), max(1, len(uids) // 4)))
    isv = np.array([u in val_q for u in TR["uid"]])
    res, scorers = [], {}
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    slip_rows = nat_meta[:, 2] == 1
    ok_chain = np.array([nat[int(ci)]["ok"] for ci in nat_meta[:, 0]])
    neg_rows = (nat_meta[:, 2] == 0) & (ok_chain | True)   # all other steps (correct chains and pre-slip steps)
    for li, l in enumerate(layers):
        for shuffled in [False, True]:
            y = TR["y"].copy()
            if shuffled:
                y = np.random.RandomState(1).permutation(y)
            a_val, sc = fit_probe(TR["X"][~isv, li], y[~isv], TR["X"][isv, li], y[isv])
            row = dict(layer=l, shuffled=shuffled, val=a_val)
            for m in ["result", "operand"]:
                s = sc(TE[m]["X"][:, li])
                row[f"test_{m}"] = auroc(s[TE[m]["y"] == 1], s[TE[m]["y"] == 0])
            s = sc(NX[:, li])
            row["nat_slip"] = auroc(s[slip_rows], s[neg_rows]) if slip_rows.any() else float("nan")
            res.append(row)
            if not shuffled:
                scorers[l] = sc
        _log(f"layer {l}: " + " ".join(f"{k}={v:.3f}" for k, v in res[-2].items() if k not in ("layer", "shuffled")) +
             f" | shuffled test_result={res[-1]['test_result']:.3f}")
    # surface baseline
    clf = LogisticRegression(max_iter=300).fit(TR["S"][~isv], TR["y"][~isv])
    base = dict(layer=-1, shuffled=False, val=roc_auc_score(TR["y"][isv], clf.decision_function(TR["S"][isv])))
    for m in ["result", "operand"]:
        s = clf.decision_function(TE[m]["S"])
        base[f"test_{m}"] = auroc(s[TE[m]["y"] == 1], s[TE[m]["y"] == 0])
    ns = np.array([surface(nat[int(ci)]["body"][int(t)], fr) for ci, t, _, fr in nat_meta])
    s = clf.decision_function(ns)
    base["nat_slip"] = auroc(s[slip_rows], s[neg_rows]) if slip_rows.any() else float("nan")
    res.append(base)
    pd.DataFrame(res).to_csv(f"{args.outdir}/probe_auroc.csv", index=False)
    _log("surface baseline: " + " ".join(f"{k}={v:.3f}" for k, v in base.items() if k not in ("layer", "shuffled")))

    # ---- chain-level readout of the natural chains: max step score vs chain wrong
    d = pd.DataFrame(res)
    dd = d[(~d.shuffled) & (d.layer > 0)]
    best_l = int(dd.loc[dd.val.idxmax(), "layer"])
    li = layers.index(best_l)
    sc = scorers[best_l]
    nscore = sc(NX[:, li])
    _log(f"selected layer {best_l} (best validation AUROC {dd.val.max():.3f})")
    # threshold: false-positive rate args.fpr on the intact validation prefixes
    inv = isv & (TR["y"] == 0)
    tau = float(np.quantile(sc(TR["X"][inv, li]), 1 - args.fpr))
    trig = {}
    for (ci, t, _, _), s in zip(nat_meta, nscore):
        if s > tau and int(ci) not in trig:
            trig[int(ci)] = int(t)
    chain_max = {}
    for (ci, t, _, _), s in zip(nat_meta, nscore):
        chain_max[int(ci)] = max(chain_max.get(int(ci), -1e9), float(s))
    cm = [(nat[c]["ok"], v) for c, v in chain_max.items()]
    chain_auc = auroc([v for ok, v in cm if not ok], [v for ok, v in cm if ok])
    json.dump(dict(best_layer=best_l, tau=tau, chain_level_auroc_wrong_vs_right=chain_auc, n_triggered=len(trig),
                   n_triggered_wrong=sum(not nat[c]["ok"] for c in trig)), open(f"{args.outdir}/selected.json", "w"))
    _log(f"tau {tau:.3f}; chain-level AUROC {chain_auc:.3f}; triggered {len(trig)} chains "
         f"({sum(not nat[c]['ok'] for c in trig)} of them wrong)")

    # ---- use: cue at the fired step; only the fired problems are regenerated (greedy decoding = identical otherwise)
    def regenerate(cases, tag):
        """cases: list of (chain index, step index after which the cue is inserted); returns list of correct flags."""
        if (time.time() - T0) / 3600 > args.max_hours:
            _log(f"[{tag}] skipped: time limit")
            return None
        ps = [prefix(lm, nat[ci]["q"], nat[ci]["body"][:t + 1]) + CUE2 + "\n\n" for ci, t in cases]
        os_ = gen(lm, ps, args, max_new=args.max_cont)
        return [is_correct(o, nat[ci]["gold"]) if False else (lambda a, g: a is not None and abs(a - g) < 1e-4)(parse_answer(o), nat[ci]["gold"])
                for (ci, t), o in zip(cases, os_)]

    rows = []
    arms = {}
    arms["probe_cue"] = [(ci, t) for ci, t in trig.items()]
    rr = random.Random(args.seed + 3)
    arms["rand_cue"] = [(ci, rr.randint(0, max(0, len(nat[ci]["body"]) - 2))) for ci, _ in trig.items()]
    arms["oracle_cue"] = [(ci, c["slip"]) for ci, c in enumerate(nat) if (not c["ok"]) and c["slip"] is not None]
    arms["cue_last"] = [(ci, len(c["body"]) - 2) for ci, c in enumerate(nat) if len(c["body"]) >= 2]
    for arm, cases in arms.items():
        if not cases:
            continue
        flags = regenerate(cases, arm)
        if flags is None:
            continue
        for (ci, t), f in zip(cases, flags):
            rows.append(dict(arm=arm, ci=ci, uid=nat[ci]["uid"], step=t, base_ok=nat[ci]["ok"], new_ok=bool(f)))
        pd.DataFrame(rows).to_csv(f"{args.outdir}/e2e.csv", index=False)
        d = pd.DataFrame(rows)
        g = d[d.arm == arm]
        _log(f"[{arm}] regenerated {len(g)}: wrong->right {int(((~g.base_ok) & g.new_ok).sum())}, "
             f"right->wrong {int((g.base_ok & ~g.new_ok).sum())}")
    _log("done")


if __name__ == "__main__":
    main()
