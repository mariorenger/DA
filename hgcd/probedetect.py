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
Amendments after the advisor review (REVIEW.md): evaluation on GSM-Plus numeric variants (headroom), a surprisal baseline
(teacher-forced log-probability of the step, the cheap off-policy detector), and a second probe trained on OUTCOME labels of the
model's own chains (on-policy, needs only gold answers); the interventions are then the exact causal test of that probe.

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
def feats(lm: LM, prompts: List[str], layers: List[int], bs: int, lasts: Optional[List[str]] = None, lens: bool = True):
    """Hidden state of the last token at the given layers (n, len(layers), d) float16, and the surprisal of the last step:
    teacher-forced [mean, min, sum] log-probability of its tokens (n, 3), from the same forward pass."""
    tok = lm.tok
    n_tail = len(tok("a\n\n", add_special_tokens=False).input_ids) - len(tok("a", add_special_tokens=False).input_ids)
    spans = [len(tok(t, add_special_tokens=False).input_ids) if t else 0 for t in (lasts or [""] * len(prompts))]
    X, S, LS = [], [], []
    base = lm.model.model if hasattr(lm.model, "model") else None
    norm, head = (getattr(base, "norm", None), getattr(lm.model, "lm_head", None))
    i = 0
    while i < len(prompts):
        try:
            enc = lm._enc(prompts[i:i + bs])
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
            sp = spans[i:i + bs]
            keep = max(sp) + n_tail + 1
            try:
                o = lm.model(**enc, position_ids=pos, output_hidden_states=True, use_cache=False, logits_to_keep=keep)
            except TypeError:
                o = lm.model(**enc, position_ids=pos, output_hidden_states=True, use_cache=False)
            X.append(torch.stack([o.hidden_states[l][:, -1, :].float().cpu() for l in layers], 1).half())
            L, K = enc.input_ids.shape[1], o.logits.shape[1]
            for b, n in enumerate(sp):
                if n < 1:
                    S.append([0.0, 0.0, 0.0])
                    LS.append(np.zeros((len(layers), 2)))
                    continue
                a, e = L - n_tail - n, L - n_tail                     # absolute token range of the last step
                lg = o.logits[b, a - 1 - (L - K): e - 1 - (L - K)].float().log_softmax(-1)
                ids = enc.input_ids[b, a:e]
                lp = lg.gather(1, ids.unsqueeze(1).to(lg.device)).squeeze(1)
                S.append([float(lp.mean()), float(lp.min()), float(lp.sum())])
                # logit lens: the next-token distribution read from each layer; mean log-prob of the written tokens and
                # top-1 agreement with the final layer (no training, no labels)
                ls = np.zeros((len(layers), 2))
                if lens and norm is not None and head is not None:
                    top = lg.argmax(-1)
                    for k, l in enumerate(layers):
                        if l == 0:
                            continue
                        h = o.hidden_states[l][b, a - 1: e - 1].to(head.weight.device)
                        z = head(norm.to(h.device)(h) if norm.weight.device != h.device else norm(h)).float().log_softmax(-1)
                        ls[k, 0] = float(z.gather(1, ids.unsqueeze(1).to(z.device)).mean())
                        ls[k, 1] = float((z.argmax(-1).to(top.device) == top).float().mean())
                LS.append(ls)
            i += bs
            del o
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
    return torch.cat(X).numpy(), np.array(S), np.array(LS)


def surface(step: str, frac: float) -> List[float]:
    """Cheap features of the last equation of a step: size and digits of the written result (what a shallow cue would use)."""
    ms = list(EQ.finditer(step))
    if not ms:
        return [0, 0, 0, frac]
    r = tof(ms[-1].group("rhs"))
    return [np.log10(abs(r) + 1), len(ms[-1].group("rhs")), float(abs(r - round(r)) > 1e-9), frac]


# ----------------------------------------------------------------------------- data

PLUS_TYPES = ["digit expansion", "numerical substitution", "adding operation"]


def load_gsmplus(types, per_type: int, seed: int) -> List[Dict]:
    """Numeric variants of GSM8K test questions (Li et al. 2024): larger numbers and more steps, so a 8B to 14B model errs."""
    from huggingface_hub import hf_hub_download
    d = pd.read_json(hf_hub_download("qintongli/GSM-Plus", "data/test-00000-of-00001.jsonl", repo_type="dataset"), lines=True)
    out = []
    for t in types:
        g = d[d.perturbation_type == t]
        rows = []
        for i, r in g.iterrows():
            try:
                rows.append(dict(uid=f"plus-{t[:3]}-{i}", q=r["question"], gold=float(str(r["answer"]).replace(",", ""))))
            except ValueError:
                continue
        random.Random(seed).shuffle(rows)
        out += rows[:per_type]
    random.Random(seed + 1).shuffle(out)
    return out


def build_rows(lm: LM, chains: List[Dict], mode: str, rng: random.Random, layers, args, tag: str) -> Dict:
    """Intervened (label 1) and intact (label 0) prefixes at the intervened position of every executable chain."""
    jobs = []
    for c in chains:
        jobs += jobs_for_chain(c, rng, mode)
    prompts, labels, uids, surf, lasts = [], [], [], [], []
    for jb in jobs:
        for lab, steps in [(1, jb["steps"]), (0, jb["intact"])]:
            prompts.append(prefix(lm, jb["c"]["q"], steps))
            labels.append(lab)
            uids.append(jb["c"]["uid"])
            surf.append(surface(steps[-1], len(steps) / max(1, len(jb["c"]["body"]))))
            lasts.append(steps[-1])
    _log(f"[{tag}/{mode}] {len(jobs)} jobs, {len(prompts)} prefixes")
    X, SP, LS = feats(lm, prompts, layers, args.fbs, lasts)
    return dict(X=X, y=np.array(labels), uid=np.array(uids), S=np.array(surf, dtype=np.float64), SP=SP, LS=LS)


def step_slip(steps: List[str]) -> Optional[int]:
    """Index of the first step with an inconsistent equation (evaluation label only), None if all hold."""
    for si, st in enumerate(steps):
        for m in EQ.finditer(st):
            v = evaluate_expr(m.group("lhs"))
            if v is not None and abs(v - tof(m.group("rhs"))) > 0.011:   # unparsable equations (units, percents) are skipped
                return si
    return None


# ----------------------------------------------------------------------------- probes

def auroc(pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg])) if len(pos) and len(neg) else float("nan")


def fit_probe(X, y, Xv, yv, seed=0, balanced=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    sc = StandardScaler().fit(X.astype(np.float32))
    best = None
    for C in [1e-3, 1e-2, 1e-1]:
        clf = LogisticRegression(C=C, max_iter=400, random_state=seed,
                                 class_weight="balanced" if balanced else None).fit(sc.transform(X.astype(np.float32)), y)
        a = roc_auc_score(yv, clf.decision_function(sc.transform(Xv.astype(np.float32))))
        if best is None or a > best[0]:
            best = (a, clf)
    return best[0], (lambda Z, clf=best[1], sc=sc: clf.decision_function(sc.transform(Z.astype(np.float32))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_train_q", type=int, default=500)
    ap.add_argument("--eval_set", choices=["gsmplus", "gsm8k"], default="gsmplus")
    ap.add_argument("--per_type", type=int, default=200)
    ap.add_argument("--n_pool", type=int, default=500, help="size of the GSM8K-test pool when --eval_set gsm8k")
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
    pool = load_gsmplus(PLUS_TYPES, args.per_type, args.seed) if args.eval_set == "gsmplus" else \
        (lambda t: (random.Random(args.seed + 1).shuffle(t), t[:args.n_pool])[1])(load_gsm8k("test"))

    def chains_of(items):
        outs = gen(lm, [prefix(lm, it["q"], []) for it in items], args, max_new=520)
        res = []
        for it, o in zip(items, outs):
            body = split_body(o)
            if body is None or len(body) > 14:
                continue
            res.append(dict(it, raw=o, body=body, ok=is_correct(o, it["gold"]), slip=step_slip(body)))
        return res

    tr_all = chains_of(train[:args.n_train_q])
    tr_chains = [c for c in tr_all if c["ok"] and 2 <= len(c["body"]) <= 12]
    _log(f"train chains {len(tr_all)}, correct {sum(c['ok'] for c in tr_all)}, executable-length {len(tr_chains)}")
    nat = chains_of(pool)
    te_chains = [dict(c) for c in nat if c["ok"] and 2 <= len(c["body"]) <= 12]
    n_wrong = sum(not c["ok"] for c in nat)
    n_slip = sum((not c["ok"]) and c["slip"] is not None for c in nat)
    base_acc = float(np.mean([c["ok"] for c in nat]))
    _log(f"eval chains {len(nat)}, base accuracy {100 * base_acc:.1f}%, wrong {n_wrong}, wrong with an arithmetic slip {n_slip}")
    info = dict(n_train_chains=len(tr_chains), n_nat=len(nat), base_acc=base_acc, n_wrong=n_wrong, n_wrong_slip=n_slip,
                powered_h3=n_slip >= 40, powered_h4=n_wrong >= 60)
    json.dump(info, open(f"{args.outdir}/info.json", "w"))

    # ---- features
    TR = build_rows(lm, tr_chains, "result", rng, layers, args, "train")
    TE = {m: build_rows(lm, te_chains, m, random.Random(args.seed + 5), layers, args, "test") for m in ["result", "operand"]}

    def step_rows(chains, sub_correct=None, rr=None):
        pr, meta, lasts = [], [], []
        for ci, c in enumerate(chains):
            n = len(c["body"])
            ts = [t for t in range(n) if not re.search(r"answer is", c["body"][t], re.I)]
            if sub_correct is not None and c["ok"]:
                ts = rr.sample(ts, min(sub_correct, len(ts)))
            for t in ts:
                pr.append(prefix(lm, c["q"], c["body"][:t + 1]))
                lasts.append(c["body"][t])
                meta.append((ci, t, float((not c["ok"]) and c["slip"] == t), t / max(1, n), float(not c["ok"]), c["slip"] if c["slip"] is not None else -1))
        return pr, np.array(meta), lasts

    pr, nat_meta, lasts = step_rows(nat)
    NX, NSP, NLS = feats(lm, pr, layers, args.fbs, lasts)
    _log(f"natural step prefixes {len(pr)}")
    pr, out_meta, lasts = step_rows(tr_all, 2, random.Random(args.seed + 4))
    OX, OSP, _ = feats(lm, pr, layers, args.fbs, lasts)
    out_y = out_meta[:, 4].astype(int)
    out_uid = np.array([tr_all[int(ci)]["uid"] for ci in out_meta[:, 0]])
    _log(f"outcome-probe rows {len(out_y)} ({int(out_y.sum())} from wrong chains)")

    # ---- evaluation sets on the natural chains
    ci_arr = nat_meta[:, 0].astype(int)
    t_arr = nat_meta[:, 1].astype(int)
    slip_rows = nat_meta[:, 2] == 1
    ok_chain = np.array([nat[c]["ok"] for c in ci_arr])
    slip_idx = nat_meta[:, 5].astype(int)
    neg_rows = ok_chain | ((~ok_chain) & (slip_idx >= 0) & (t_arr < slip_idx))     # correct chains and pre-slip steps

    def nat_eval(sc_n):
        row = dict(nat_slip=auroc(sc_n[slip_rows], sc_n[neg_rows]) if slip_rows.any() else float("nan"))
        mx = {}
        for c, v in zip(ci_arr, sc_n):
            mx[c] = max(mx.get(c, -1e9), float(v))
        row["nat_chain"] = auroc([v for c, v in mx.items() if not nat[c]["ok"]], [v for c, v in mx.items() if nat[c]["ok"]])
        return row

    def split_val(uids, seed):
        u = sorted(set(uids))
        v = set(random.Random(seed).sample(u, max(1, len(u) // 4)))
        return np.array([x in v for x in uids])

    isv = split_val(TR["uid"], args.seed + 9)
    isv_o = split_val(out_uid, args.seed + 10)
    res, scorers = [], {}
    for li, l in enumerate(layers):
        for fam, (X, y, v, bal) in {"interv": (TR["X"], TR["y"], isv, False), "outcome": (OX, out_y, isv_o, True)}.items():
            for shuffled in [False, True]:
                yy = np.random.RandomState(1).permutation(y) if shuffled else y
                a_val, sc = fit_probe(X[~v, li], yy[~v], X[v, li], yy[v], balanced=bal)
                row = dict(family=fam, layer=l, shuffled=shuffled, val=a_val)
                for m in ["result", "operand"]:
                    z = sc(TE[m]["X"][:, li])
                    row[f"test_{m}"] = auroc(z[TE[m]["y"] == 1], z[TE[m]["y"] == 0])
                row.update(nat_eval(sc(NX[:, li])))
                res.append(row)
                if not shuffled:
                    scorers[(fam, l)] = sc
            r0 = res[-2]
            _log(f"layer {l} {fam}: " + " ".join(f"{k}={r0[k]:.3f}" for k in ["val", "test_result", "test_operand", "nat_slip", "nat_chain"])
                 + f" | shuffled test_result={res[-1]['test_result']:.3f}")
    # label-free arms (no training): logit-lens surprisal and disagreement with the final layer, per layer
    for li, l in enumerate(layers):
        if l == 0:
            continue
        for name, f in [("lens_lp", lambda A, li=li: -A[:, li, 0]), ("lens_agree", lambda A, li=li: 1 - A[:, li, 1])]:
            z = f(TR["LS"])
            row = dict(family=name, layer=l, shuffled=False, val=auroc(z[isv & (TR["y"] == 1)], z[isv & (TR["y"] == 0)]))
            for m in ["result", "operand"]:
                zz = f(TE[m]["LS"])
                row[f"test_{m}"] = auroc(zz[TE[m]["y"] == 1], zz[TE[m]["y"] == 0])
            row.update(nat_eval(f(NLS)))
            res.append(row)
            scorers[(name, l)] = f
        _log(f"layer {l} lens: " + " ".join(f"{r['family']}: val={r['val']:.3f} slip={r['nat_slip']:.3f}" for r in res[-2:]))
    # baselines that need no hidden state: surface features and surprisal of the step (off-policy detector), same training data
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    ns = np.array([surface(nat[c]["body"][t], fr) for c, t, fr in zip(ci_arr, t_arr, nat_meta[:, 3])])
    for name, ftr, fte, fnat in [("surface", TR["S"], {m: TE[m]["S"] for m in TE}, ns),
                                 ("surprisal", np.c_[TR["SP"], TR["S"][:, -1]], {m: np.c_[TE[m]["SP"], TE[m]["S"][:, -1]] for m in TE},
                                  np.c_[NSP, nat_meta[:, 3]])]:
        clf = LogisticRegression(max_iter=300).fit(ftr[~isv], TR["y"][~isv])
        row = dict(family=name, layer=-1, shuffled=False, val=roc_auc_score(TR["y"][isv], clf.decision_function(ftr[isv])))
        for m in ["result", "operand"]:
            z = clf.decision_function(fte[m])
            row[f"test_{m}"] = auroc(z[TE[m]["y"] == 1], z[TE[m]["y"] == 0])
        row.update(nat_eval(clf.decision_function(fnat)))
        res.append(row)
        _log(f"baseline {name}: " + " ".join(f"{k}={row[k]:.3f}" for k in ["val", "test_result", "test_operand", "nat_slip", "nat_chain"]))
    D = pd.DataFrame(res)
    D.to_csv(f"{args.outdir}/probe_auroc.csv", index=False)

    # ---- thresholds and triggers per family (selected on validation only)
    sel, trig = {}, {}
    for fam in ["interv", "outcome", "lens_lp"]:
        dd = D[(D.family == fam) & (~D.shuffled) & (D.layer > 0)]
        bl = int(dd.loc[dd.val.idxmax(), "layer"])
        li = layers.index(bl)
        sc = scorers[(fam, bl)]
        if fam == "interv":
            neg = sc(TR["X"][isv & (TR["y"] == 0), li])
        elif fam == "outcome":
            neg = sc(OX[isv_o & (out_y == 0), li])
        else:
            neg = sc(TR["LS"][isv & (TR["y"] == 0)])
        tau = float(np.quantile(neg, 1 - args.fpr))
        z = sc(NX[:, li]) if fam != "lens_lp" else sc(NLS)
        first = {}
        for c, t, v in zip(ci_arr, t_arr, z):
            if v > tau and int(c) not in first:
                first[int(c)] = int(t)
        trig[fam] = first
        sel[fam] = dict(layer=bl, tau=tau, val=float(dd.val.max()), n_triggered=len(first),
                        n_triggered_wrong=sum(not nat[c]["ok"] for c in first))
        _log(f"[{fam}] layer {bl}, tau {tau:.3f}, triggered {len(first)} chains ({sel[fam]['n_triggered_wrong']} wrong)")
    json.dump(dict(info, selected=sel), open(f"{args.outdir}/selected.json", "w"), indent=1)

    # ---- use: cue at the fired step; only the fired problems are regenerated (greedy decoding = identical otherwise)
    def regenerate(cases, tag):
        if (time.time() - T0) / 3600 > args.max_hours:
            _log(f"[{tag}] skipped: time limit")
            return None
        ps = [prefix(lm, nat[ci]["q"], nat[ci]["body"][:t + 1]) + CUE2 + "\n\n" for ci, t in cases]
        outs = gen(lm, ps, args, max_new=args.max_cont)
        flags = []
        for (ci, t), o in zip(cases, outs):
            a = parse_answer(o)
            flags.append(a is not None and abs(a - nat[ci]["gold"]) < 1e-4)
        return flags

    rr = random.Random(args.seed + 3)
    arms = {"probe_cue": list(trig["interv"].items()), "probe_cue_out": list(trig["outcome"].items()),
            "lens_cue": list(trig["lens_lp"].items())}
    arms["rand_cue"] = [(ci, rr.randint(0, max(0, len(nat[ci]["body"]) - 2))) for ci, _ in arms["probe_cue"]]
    arms["rand_cue_out"] = [(ci, rr.randint(0, max(0, len(nat[ci]["body"]) - 2))) for ci, _ in arms["probe_cue_out"]]
    arms["rand_cue_lens"] = [(ci, rr.randint(0, max(0, len(nat[ci]["body"]) - 2))) for ci, _ in arms["lens_cue"]]
    arms["oracle_cue"] = [(ci, c["slip"]) for ci, c in enumerate(nat) if (not c["ok"]) and c["slip"] is not None]
    arms["cue_last"] = [(ci, len(c["body"]) - 1) for ci, c in enumerate(nat)]      # after the last body step, before the answer line
    rows = []
    for arm, cases in arms.items():
        if not cases:
            continue
        flags = regenerate(cases, arm)
        if flags is None:
            continue
        for (ci, t), f in zip(cases, flags):
            rows.append(dict(arm=arm, ci=ci, uid=nat[ci]["uid"], step=t, base_ok=nat[ci]["ok"], new_ok=bool(f)))
        d = pd.DataFrame(rows)
        d.to_csv(f"{args.outdir}/e2e.csv", index=False)
        g = d[d.arm == arm]
        _log(f"[{arm}] regenerated {len(g)}: wrong->right {int(((~g.base_ok) & g.new_ok).sum())}, "
             f"right->wrong {int((g.base_ok & ~g.new_ok).sum())}")
    _log("done")


if __name__ == "__main__":
    main()
