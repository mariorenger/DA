"""Round 60b: a MATCHED intervention benchmark. Does an edit the model would write itself propagate like an off-policy edit,
and can a detector tell it from the intact step once surprisal cannot?

Every intervention of Rounds 44-60a writes a value (result +-1..3) that the model would almost never write: in Round 52 the
surprisal of the edited step separated intervened from intact prefixes with AUROC 1.000, so the intervention test measured
off-policy against on-policy text. Here, at every result position of an executable chain (gsmprop.parse_program), the
model's own distribution over the written value is queried:
  candidates  true +-1..10, true*10, true/10 (when integral), and n_samp values sampled at T=1 from the partial prefix
              that ends just before the written result;
  score       log p(value + the character that follows it in the step) under the partial prefix (lm.score, KV cached);
  matched     a candidate != true whose implied answer is exact (gsmprop.propagate) and whose log-probability is at least
              the MINIMUM token log-probability of the intact step itself, so the edited step keeps the min-logp of the
              intact step and its mean moves little (the statistic the surprisal baseline uses); the highest-scoring one.
  unmatched   at the SAME equation, a result +-1..3 edit as in gsmprop (mode result), its log-probability recorded.
Positions without a matched candidate also get an unmatched edit (up to --n_other of them) to measure the selection effect
(a position with a probable wrong value is a harder position).

Behaviour: the instruct model continues each prefix (intact, matched, unmatched); classes as in gsmprop (propagate = answer
equals the implied answer, repair = answer equals gold, other). Detection: hidden states at --layers and surprisal features
(probedetect.feats) of the intact and both edited prefixes; AUROC within pairs (intervened against intact of the same
position), a cross-fitted probe (two folds by question, layer and C chosen on a quarter of the training fold), a probe
fitted on unmatched pairs evaluated on matched pairs (transfer of a Round-52-style detector), and a control with the labels
swapped within pairs (must stay near 0.5).

    python -m hgcd.matched --model Qwen/Qwen3-8B --device_map auto --outdir out
Outputs: positions.csv (every scored position, yield), jobs.json (for hgcd.patchread), cont.csv (continuations),
det.json (AUROCs), info.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from .compress import STOP, gen, load_gsm8k, make_chains, msgs, parse_answer, prefix
from .gsmprop import CUES, fmt, intervene_step, parse_program, propagate
from .lm import LM

T0 = time.time()
LEAD = re.compile(r"\s*\$?(\d[\d,]*)")


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def _hours() -> float:
    return (time.time() - T0) / 3600


# ----------------------------------------------------------------------------- candidates

def partial_prefix(lm: LM, c: Dict, eq: Dict) -> str:
    """Chat prompt + earlier steps + the text of the step up to (not including) the written result of eq."""
    a, _ = eq["rhs_span"]
    return lm.prompt(msgs(c["q"]), "".join(s + "\n\n" for s in c["body"][:eq["step"]]) + c["body"][eq["step"]][:a])


TAIL = re.compile(r"\s*[^\s\w]*\w*")


def next_word(text: str) -> str:
    """The text right after a number up to the end of the next word (e.g. ' pencils', '.', ' *'): it terminates the number
    and is tokenized as in the full text (a lone space token after a number would be improbable)."""
    m = TAIL.match(text)
    return m.group(0) if m and m.group(0) else ""


def tail_of(c: Dict, eq: Dict) -> str:
    st = c["body"][eq["step"]]
    _, b = eq["rhs_span"]
    return (next_word(st[b:]) or "\n\n") if b < len(st) else "\n\n"


def step_token_lp(lm: LM, c: Dict, si: int) -> np.ndarray:
    """Teacher-forced log-probabilities of the tokens of step si of the intact chain."""
    head = prefix(lm, c["q"], c["body"][:si])
    full = head + c["body"][si]             # the step without its trailing blank line (as probedetect.feats)
    h = lm.tok(head, add_special_tokens=False).input_ids
    f = lm.tok(full, add_special_tokens=False).input_ids
    n0 = len(h) if f[:len(h)] == h else len(h) - 1
    x = torch.tensor([f], device=lm.device)
    with torch.no_grad():
        lg = lm.model(input_ids=x).logits[0].float().log_softmax(-1)
    ids = torch.tensor(f[n0:], device=lg.device)
    return lg[n0 - 1:len(f) - 1].gather(1, ids.unsqueeze(1)).squeeze(1).cpu().numpy()


def eligible(eqs: List[Dict], j: int, v: float, gold: float) -> Optional[float]:
    if v < 0 or abs(v - eqs[j]["rhs"]) < 1e-9 or abs(v - round(v)) > 1e-9:
        return None
    imp = propagate(eqs, j, v)
    if imp is None or abs(imp - gold) < 1e-9 or imp < 0:
        return None
    return imp


def score_positions(lm: LM, cs: List[Dict], rng: random.Random, args) -> List[Dict]:
    """For every eligible result position: candidate values, their log-probabilities, the matched and the unmatched edit."""
    pos = []
    for c in cs:
        eqs = parse_program(c["body"], c["gold"])
        if eqs is None:
            continue
        for j in range(len(eqs) - 1):
            e = eqs[j]
            if abs(e["rhs"] - round(e["rhs"])) > 1e-9:
                continue
            if any(eligible(eqs, j, e["rhs"] + d, c["gold"]) is not None for d in (-3, -2, -1, 1, 2, 3)):
                pos.append(dict(c=c, eqs=eqs, j=j))
    _log(f"{len(pos)} eligible result positions in {len({p['c']['uid'] for p in pos})} chains")
    # sampled values (on-policy): n_samp short samples at T=1 from the partial prefix
    pps = [partial_prefix(lm, p["c"], p["eqs"][p["j"]]) for p in pos]
    samp = []
    for s in range(0, len(pps), args.bs):
        samp += lm.generate(pps[s:s + args.bs], max_new_tokens=8, do_sample=True, temperature=1.0, n=args.n_samp,
                            batch_size=args.bs, stop=STOP)
    fb0 = lm.n_boundary_fallback
    step_cache: Dict = {}
    for pi, p in enumerate(pos):
        c, eqs, j = p["c"], p["eqs"], p["j"]
        e = eqs[j]
        true = e["rhs"]
        sampled = []
        for t in samp[pi * args.n_samp:(pi + 1) * args.n_samp]:
            m = LEAD.match(t)
            if m:
                try:
                    sampled.append(float(m.group(1).replace(",", "")))
                except ValueError:
                    pass
        cand = {true + d for d in range(-10, 11) if d}
        cand |= {true * 10} | ({true / 10} if true % 10 == 0 else set()) | set(sampled)
        cand = sorted(v for v in cand if eligible(eqs, j, v, c["gold"]) is not None)
        tail = tail_of(c, e)
        vals = [true] + cand
        lp = lm.score(pps[pi], [fmt(v) + tail for v in vals])
        key = (c["uid"], e["step"])
        if key not in step_cache:
            step_cache[key] = step_token_lp(lm, c, e["step"])
        st_lp = step_cache[key]
        thr = float(st_lp.min()) - args.match_slack
        lpd = {v: float(x) for v, x in zip(vals, lp)}
        ok = [v for v in cand if lpd[v] >= thr]
        best = max(ok, key=lambda v: lpd[v]) if ok else None
        um = None
        for _ in range(40):
            v = true + rng.choice([-3, -2, -1, 1, 2, 3])
            if eligible(eqs, j, v, c["gold"]) is not None:
                um = v
                break
        p.update(true=true, lp_true=lpd[true], step_min=float(st_lp.min()), step_mean=float(st_lp.mean()), n_cand=len(cand),
                 n_sampled_distinct=len(set(sampled) - {true}), frac_sampled_true=float(np.mean([v == true for v in sampled])) if sampled else float("nan"),
                 best_alt=max(cand, key=lambda v: lpd[v]) if cand else None,
                 lp_best_alt=max(lpd[v] for v in cand) if cand else float("nan"),
                 matched=best, lp_matched=lpd[best] if best is not None else float("nan"),
                 imp_matched=eligible(eqs, j, best, c["gold"]) if best is not None else None,
                 unmatched=um, imp_unmatched=eligible(eqs, j, um, c["gold"]) if um is not None else None,
                 lp_unmatched=float(lm.score(pps[pi], [fmt(um) + tail])[0]) if um is not None else float("nan"),
                 same_len=best is not None and len(fmt(best)) == len(fmt(true)))
    p_fb = lm.n_boundary_fallback - fb0
    _log(f"candidate scoring: {sum(p['n_cand'] for p in pos)} candidates, boundary fallbacks {p_fb}")
    return pos


# ----------------------------------------------------------------------------- jobs

def make_jobs(pos: List[Dict], rng: random.Random, args) -> List[Dict]:
    jobs = []
    m_pos = [p for p in pos if p["matched"] is not None and p["unmatched"] is not None]
    o_pos = [p for p in pos if p["matched"] is None and p["unmatched"] is not None]
    rng.shuffle(o_pos)
    for kind, ps in [("mpos", m_pos), ("opos", o_pos[:args.n_other])]:
        for p in ps:
            c, eqs, j = p["c"], p["eqs"], p["j"]
            e = eqs[j]
            si = e["step"]
            jb = dict(uid=c["uid"], q=c["q"], gold=c["gold"], body=c["body"], j=j, si=si, n_eq=len(eqs),
                      rel=j / max(1, len(eqs) - 2), kind=kind, true=p["true"], intact=c["body"][:si + 1],
                      eqs=[dict(step=x["step"], lhs=x["lhs"], rhs=x["rhs"], rhs_span=list(x["rhs_span"]),
                                lhs_span=list(x["lhs_span"])) for x in eqs],
                      lp_true=p["lp_true"], step_min=p["step_min"])
            jb["edits"] = {}
            for name in (["matched", "unmatched"] if kind == "mpos" else ["unmatched"]):
                v = p[name]
                jb["edits"][name] = dict(new=v, implied=p[f"imp_{name}"], lp=p[f"lp_{name}"],
                                         steps=c["body"][:si] + [intervene_step(c["body"][si], e, v)])
            jobs.append(jb)
    return jobs


def classify(a: Optional[float], imp: float, true: float) -> str:
    if a is not None and abs(a - imp) < 1e-4:
        return "propagate"
    if a is not None and abs(a - true) < 1e-4:
        return "repair"
    return "other"


def run_cont(lm: LM, jobs: List[Dict], arm: str, args, out_csv: str) -> List[Dict]:
    """Continuations of the intact and the edited prefixes; written incrementally; stops at --max_hours."""
    units = []
    for jb in jobs:
        units.append((jb, "intact", jb["intact"]))
        for name, ed in jb["edits"].items():
            units.append((jb, name, ed["steps"]))
    cue = CUES.get(arm)
    rows = []
    chunk = max(args.bs * 8, 32)
    for s in range(0, len(units), chunk):
        if _hours() > args.max_hours:
            _log(f"[{arm}] max_hours reached after {s} of {len(units)} continuations")
            break
        sub = units[s:s + chunk]
        ps = [prefix(lm, jb["q"], st) + ((cue + "\n\n") if cue else "") for jb, _, st in sub]
        outs = gen(lm, ps, args, max_new=args.max_cont, bs=args.bs)
        for (jb, name, _), o in zip(sub, outs):
            a = parse_answer(o)
            if name == "intact":
                cls = "right" if (a is not None and abs(a - jb["gold"]) < 1e-4) else "wrong"
                ed = dict(new=jb["true"], implied=jb["gold"], lp=jb["lp_true"])
            else:
                ed = jb["edits"][name]
                cls = classify(a, ed["implied"], jb["gold"])
            rows.append(dict(arm=arm, cond=name, kind=jb["kind"], uid=jb["uid"], j=jb["j"], si=jb["si"], n_eq=jb["n_eq"],
                             rel=jb["rel"], true_val=jb["true"], new=ed["new"], implied=ed["implied"], gold=jb["gold"],
                             lp_edit=ed["lp"], lp_true=jb["lp_true"], step_min=jb["step_min"], ans=a, cls=cls))
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    d = pd.DataFrame(rows)
    if len(d):
        for (cond, kind), g in d.groupby(["cond", "kind"]):
            _log(f"[{arm} {kind} {cond}] n={len(g)} " + " ".join(f"{k}={100 * v:.1f}" for k, v in g.cls.value_counts(normalize=True).items()))
    return rows


# ----------------------------------------------------------------------------- detection

def pair_auroc(s_int: np.ndarray, s_ok: np.ndarray) -> float:
    """Within-pair AUROC: share of positions where the edited prefix scores above its own intact prefix (ties 0.5)."""
    if len(s_int) == 0:
        return float("nan")
    return float(np.mean((s_int > s_ok) + 0.5 * (s_int == s_ok)))


def boot_ci(s_int, s_ok, groups, B=2000, seed=0):
    """95% interval of the within-pair AUROC, resampling questions."""
    r = np.random.default_rng(seed)
    g = np.asarray(groups)
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    v = []
    for _ in range(B):
        ii = np.concatenate([idx[u] for u in r.choice(ug, len(ug))])
        v.append(pair_auroc(s_int[ii], s_ok[ii]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def detection(lm: LM, jobs: List[Dict], args) -> Dict:
    from .probedetect import auroc, feats, fit_probe
    nl = lm.model.config.num_hidden_layers
    layers = sorted({int(round(f * nl)) for f in args.layers})
    mj = [jb for jb in jobs if "matched" in jb["edits"]]
    out: Dict = dict(layers=layers, n_pairs=len(mj))
    if len(mj) < 8:
        _log(f"[det] only {len(mj)} matched pairs, detection skipped")
        return out
    P, lasts = [], []
    for jb in mj:
        for st in (jb["intact"], jb["edits"]["matched"]["steps"], jb["edits"]["unmatched"]["steps"]):
            P.append(prefix(lm, jb["q"], st))
            lasts.append(st[-1])
    X, SP, _ = feats(lm, P, layers, args.fbs, lasts, lens=False)
    X = X.reshape(len(mj), 3, len(layers), -1)
    SP = SP.reshape(len(mj), 3, 3)
    groups = np.array([jb["uid"] for jb in mj])
    # surprisal features: higher surprisal = more suspicious (negated mean, min and sum log-probability of the last step)
    for k, nm in enumerate(["mean", "min", "sum"]):
        for e, en in [(1, "matched"), (2, "unmatched")]:
            si, so = -SP[:, e, k], -SP[:, 0, k]
            out[f"surp_{nm}_{en}"] = pair_auroc(si, so)
            out[f"surp_{nm}_{en}_ci"] = boot_ci(si, so, groups)
            out[f"surp_{nm}_{en}_pooled"] = auroc(si, so)
    # cross-fitted probes (two folds by question)
    uq = np.unique(groups)
    rr = np.random.default_rng(args.seed)
    fold_of = {u: int(rr.integers(2)) for u in uq}
    fold = np.array([fold_of[u] for u in groups])

    swap_mask = np.random.default_rng(args.seed + 7).random(len(mj)) < 0.5

    def xy(idx, e, li, swap=False):
        Xi = np.concatenate([X[idx, 0, li], X[idx, e, li]])
        sw = swap_mask[idx] if swap else np.zeros(len(idx), bool)
        yi = np.r_[sw.astype(float), (~sw).astype(float)]   # swap: labels exchanged within the pair
        return Xi, yi

    def crossfit(train_e, test_e, swap=False):
        s_int, s_ok = np.zeros(len(mj)), np.zeros(len(mj))
        chosen = []
        for f in (0, 1):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            tq = np.unique(groups[tr])
            vq = set(rr.choice(tq, max(1, len(tq) // 4), replace=False))
            v_idx = np.array([i for i in tr if groups[i] in vq])
            t_idx = np.array([i for i in tr if groups[i] not in vq])
            if len(t_idx) < 4 or len(v_idx) < 2:
                return float("nan"), [], None
            best = None
            for li in range(len(layers)):
                Xt, yt = xy(t_idx, train_e, li, swap)   # swap: a control that must give about 0.5 on the true labels
                Xv, yv = xy(v_idx, train_e, li, swap)
                a, fn = fit_probe(Xt, yt, Xv, yv, seed=args.seed)
                if best is None or a > best[0]:
                    best = (a, li, fn)
            chosen.append(layers[best[1]])
            s_int[te] = best[2](X[te, test_e, best[1]])
            s_ok[te] = best[2](X[te, 0, best[1]])
        return pair_auroc(s_int, s_ok), chosen, (s_int, s_ok)

    for name, tr_e, te_e, sw in [("probe_matched", 1, 1, False), ("probe_unmatched", 2, 2, False),
                                 ("probe_unmatched_to_matched", 2, 1, False), ("probe_matched_swapped", 1, 1, True)]:
        a, ch, sc = crossfit(tr_e, te_e, sw)
        out[name] = a
        out[name + "_layers"] = ch
        if sc is not None:
            out[name + "_ci"] = boot_ci(sc[0], sc[1], groups)
    _log("[det] " + " ".join(f"{k}={v:.3f}" for k, v in out.items() if isinstance(v, float)))
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_pool", type=int, default=500)
    ap.add_argument("--n_samp", type=int, default=8)
    ap.add_argument("--n_other", type=int, default=150, help="unmatched edits at positions with no matched candidate")
    ap.add_argument("--arms", nargs="+", default=["base"])
    ap.add_argument("--layers", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    help="layers as fractions of the depth")
    ap.add_argument("--max_cont", type=int, default=300)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--fbs", type=int, default=2)
    ap.add_argument("--max_hours", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--no_det", action="store_true")
    ap.add_argument("--match_slack", type=float, default=0.0,
                    help="nats below the intact step min-logp still counted as matched (0 = registered rule; >0 only for code checks)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model}")
    test = load_gsm8k("test")
    random.Random(args.seed + 1).shuffle(test)   # the same question order as gsmprop with the same seed
    cs = make_chains(lm, test[:args.n_pool], args, min_steps=2, max_steps=12)
    pos = score_positions(lm, cs, rng, args)
    pd.DataFrame([{k: v for k, v in p.items() if k not in ("c", "eqs")} | dict(uid=p["c"]["uid"]) for p in pos]).to_csv(
        f"{args.outdir}/positions.csv", index=False)
    jobs = make_jobs(pos, rng, args)
    n_m = sum("matched" in jb["edits"] for jb in jobs)
    info = dict(n_chains=len(cs), n_positions=len(pos), n_matched=n_m, n_other=len(jobs) - n_m,
                n_matched_questions=len({jb["uid"] for jb in jobs if "matched" in jb["edits"]}),
                n_boundary_fallback=lm.n_boundary_fallback)
    _log(f"yield: {info}")
    json.dump(info, open(f"{args.outdir}/info.json", "w"), indent=1)
    json.dump(jobs, open(f"{args.outdir}/jobs.json", "w"))
    rows = []
    for arm in args.arms:
        rows += run_cont(lm, jobs, arm, args, f"{args.outdir}/cont_{arm}.csv")
    pd.DataFrame(rows).to_csv(f"{args.outdir}/cont.csv", index=False)
    if not args.no_det and _hours() < args.max_hours + 0.5:
        det = detection(lm, jobs, args)
        json.dump(det, open(f"{args.outdir}/det.json", "w"), indent=1)
    _log("done")


if __name__ == "__main__":
    main()
