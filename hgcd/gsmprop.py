"""Round 44: does a natural-language chain on GSM8K act as a causal mediator of the answer? Exact implied answers.

Round 43 showed on synthetic tasks that a model fine-tuned on a written chain executes it: do(state_i = v') reaches the
answer in 91-100% of the cases. Here the same test on real arithmetic word problems. A chain written by the model itself is
turned into a small program: every step that states an equation "a + b * c = d" is parsed and checked (the left side
evaluates to the right side), and the last equation must give the gold answer. do(result_j = c') then has an EXACT implied
answer: later equations are re-evaluated with the intervened value substituted wherever it is used as an operand and with the
changed results substituted in turn. Items where the intervention does not reach the final equation, or where the implied
answer equals the true one, are skipped.
  propagate  the final answer equals the implied answer      repair  it equals the original gold answer      other  anything else
Arms:  base      the instruct model continues the chain with the intervened step
       base_cue  the same with the sentence "Wait, let me double-check the calculation." after the intervened step
       sft       LoRA on the model's own correct chains of 1000 training questions (uniform loss), then as base
Positions: the first, a middle and the last equation before the final one (as available). An intact control (the same prefix,
no intervention) gives the accuracy of the continuation.

    python -m hgcd.gsmprop --model Qwen/Qwen2.5-3B-Instruct --outdir out
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .compress import _fmt_gold, gen, load_gsm8k, make_chains, parse_answer, prefix
from .lm import LM

T0 = time.time()
CUE = "Wait, let me double-check the calculation."
CUE2 = "Let me recompute each step of the calculation from the start."
CUES = {"base_cue": CUE, "base_recompute": CUE2}
CHECK = "Is the calculation in the last step above correct? Answer yes or no:"
NUM = r"\d[\d,]*\.?\d*"
EQ = re.compile(r"(?P<lhs>(?:\(?\s*\$?" + NUM + r"\s*\)?\s*[\+\-\*/x×]\s*)+\(?\s*\$?" + NUM + r"\s*\)?)\s*=\s*\$?(?P<rhs>-?" + NUM + r")")
TOK = re.compile(NUM)


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def tof(s: str) -> float:
    return float(s.replace(",", "").rstrip("."))


def evaluate_expr(lhs: str) -> Optional[float]:
    e = lhs.replace("$", "").replace(",", "").replace("x", "*").replace("×", "*")
    if not re.fullmatch(r"[\d\.\+\-\*/\(\)\s]+", e):
        return None
    try:
        return float(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return None


def fmt(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:g}"


def parse_program(steps: List[str], gold: float) -> Optional[List[Dict]]:
    """Equations of the chain in order; None if one of them does not hold or the last one is not the gold answer."""
    eqs = []
    for si, st in enumerate(steps):
        for m in EQ.finditer(st):
            v = evaluate_expr(m.group("lhs"))
            r = tof(m.group("rhs"))
            if v is None or abs(v - r) > 0.011:
                return None
            eqs.append(dict(step=si, lhs=m.group("lhs"), rhs=r, rhs_span=m.span("rhs"), lhs_span=m.span("lhs")))
    if len(eqs) < 3 or abs(eqs[-1]["rhs"] - gold) > 1e-6:
        return None
    return eqs


def propagate(eqs: List[Dict], j: int, new: float) -> Optional[float]:
    """Final result after do(result of equation j = new), or None if it does not reach the last equation."""
    changed = {eqs[j]["rhs"]: new}
    last_changed = False
    for k in range(j + 1, len(eqs)):
        e = eqs[k]
        used = False

        def sub(m):
            nonlocal used
            x = tof(m.group(0))
            for old, nw in changed.items():
                if abs(x - old) < 1e-9:
                    used = True
                    return fmt(nw)
            return m.group(0)

        lhs2 = TOK.sub(sub, e["lhs"].replace("$", "").replace(",", ""))
        if used:
            v = evaluate_expr(lhs2)
            if v is None:
                return None
            changed[e["rhs"]] = v
            last_changed = k == len(eqs) - 1
    return changed.get(eqs[-1]["rhs"]) if last_changed else None


def intervene_step(step: str, eq: Dict, new: float) -> str:
    a, b = eq["rhs_span"]
    old = step[a:b]
    out = step[:a] + fmt(new) + step[b:]
    return out


def operand_edit(step: str, eq: Dict, rng: random.Random):
    """Consistent intervention: change the first integer operand of the equation by 1..3 and write the result the new
    equation gives, so both sides of the equation agree (it now contradicts the earlier text instead). Returns
    (new step text, new result) or None."""
    a, b = eq["lhs_span"]
    lhs = step[a:b]
    for m in TOK.finditer(lhs):
        x = tof(m.group(0))
        if abs(x - round(x)) > 1e-9:
            continue
        for _ in range(10):
            nx = x + rng.choice([-3, -2, -1, 1, 2, 3])
            if nx < 0:
                continue
            lhs2 = lhs[:m.start()] + fmt(nx) + lhs[m.end():]
            v = evaluate_expr(lhs2)
            if v is None or abs(v - round(v)) > 1e-9 or v < 0 or abs(v - eq["rhs"]) < 1e-9:
                continue
            ra, rb = eq["rhs_span"]
            new_step = step[:a] + lhs2 + step[b:ra] + fmt(v) + step[rb:]
            return new_step, v
        return None
    return None


def jobs_for_chain(c: Dict, rng: random.Random, mode: str = "result") -> List[Dict]:
    eqs = parse_program(c["body"], c["gold"])
    if eqs is None:
        return []
    elig = []
    for j in range(len(eqs) - 1):
        e = eqs[j]
        if abs(e["rhs"] - round(e["rhs"])) > 1e-9:
            continue
        new = None
        if mode == "operand":
            for _ in range(5):
                ed = operand_edit(c["body"][e["step"]], e, rng)
                if ed is None:
                    break
                new_step, v = ed
                imp = propagate(eqs, j, v)
                if imp is not None and abs(imp - c["gold"]) > 1e-9 and imp >= 0:
                    new = (v, imp, new_step)
                    break
        else:
            for _ in range(20):
                cand = e["rhs"] + rng.choice([-3, -2, -1, 1, 2, 3])
                if cand >= 0 and cand != e["rhs"]:
                    imp = propagate(eqs, j, cand)
                    if imp is not None and abs(imp - c["gold"]) > 1e-9 and imp >= 0:
                        new = (cand, imp, None)
                        break
        if new is not None:
            elig.append((j, new))
    if not elig:
        return []
    picks = {"early": elig[0], "late": elig[-1]}
    if len(elig) >= 3:
        picks["mid"] = elig[len(elig) // 2]
    out = []
    seen = set()
    for pos, (j, (cand, imp, new_step)) in picks.items():
        if j in seen:
            continue
        seen.add(j)
        e = eqs[j]
        steps = c["body"][:e["step"]] + [new_step if new_step is not None else intervene_step(c["body"][e["step"]], e, cand)]
        intact = c["body"][:e["step"] + 1]
        out.append(dict(c=c, pos=pos, j=j, n_eq=len(eqs), new=cand, implied=imp, steps=steps, intact=intact))
    return out


def run_arm(lm: LM, arm: str, jobs: List[Dict], args) -> List[Dict]:
    rows = []
    for cond in ["intervened", "intact"]:
        cue = CUES.get(arm)
        ps = [prefix(lm, jb["c"]["q"], jb["steps"] if cond == "intervened" else jb["intact"]) + ((cue + "\n\n") if cue else "")
              for jb in jobs]
        outs = gen(lm, ps, args, max_new=args.max_cont, bs=args.bs)
        for jb, o in zip(jobs, outs):
            a = parse_answer(o)
            true, imp = jb["c"]["gold"], jb["implied"]
            if cond == "intervened":
                cls = "propagate" if (a is not None and abs(a - imp) < 1e-4) else (
                    "repair" if (a is not None and abs(a - true) < 1e-4) else "other")
            else:
                cls = "right" if (a is not None and abs(a - true) < 1e-4) else "wrong"
            rows.append(dict(arm=arm, cond=cond, uid=jb["c"]["uid"], pos=jb["pos"], j=jb["j"], n_eq=jb["n_eq"],
                             new=jb["new"], implied=imp, true=true, ans=a, cls=cls))
    d = pd.DataFrame(rows)
    for cond, g in d.groupby("cond"):
        _log(f"[{arm} {cond}] n={len(g)} " + " ".join(f"{k}={100 * v:.1f}" for k, v in g.cls.value_counts(normalize=True).items()))
    return rows


def run_check(lm: LM, jobs: List[Dict], args) -> List[Dict]:
    """Detection test (Round 50): after the (intervened or intact) prefix the model is asked whether the calculation of the
    last step is correct; the score is log p(" no") - log p(" yes") of the next token. No text is generated."""
    rows = []
    for cond in ["intervened", "intact"]:
        for jb in jobs:
            ps = prefix(lm, jb["c"]["q"], jb["steps"] if cond == "intervened" else jb["intact"]) + CHECK
            lp = lm.score(ps, [" yes", " no"])
            rows.append(dict(arm="check", cond=cond, uid=jb["c"]["uid"], pos=jb["pos"], j=jb["j"], score=float(lp[1] - lp[0]),
                             p_yes=float(np.exp(lp[0])), p_no=float(np.exp(lp[1]))))
    d = pd.DataFrame(rows)
    _log("[check] mean score intervened %.2f intact %.2f" % (d[d.cond == "intervened"].score.mean(), d[d.cond == "intact"].score.mean()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arms", nargs="+", default=["base", "base_cue", "sft"])
    ap.add_argument("--n_pool", type=int, default=600)
    ap.add_argument("--mode", choices=["result", "operand"], default="result",
                    help="result: change the written result only (the equation no longer holds); operand: change an operand and the result together (Round 45)")
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--max_cont", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model}")
    train = load_gsm8k("train")
    random.Random(args.seed).shuffle(train)
    test = load_gsm8k("test")
    random.Random(args.seed + 1).shuffle(test)
    cs = make_chains(lm, test[:args.n_pool], args, min_steps=2, max_steps=12)
    jobs = []
    for c in cs:
        jobs += jobs_for_chain(c, rng, args.mode)
    _log(f"{len(cs)} correct chains, {len({jb['c']['uid'] for jb in jobs})} executable, {len(jobs)} interventions "
         f"({pd.Series([jb['pos'] for jb in jobs]).value_counts().to_dict()})")
    json.dump(dict(n_chains=len(cs), n_jobs=len(jobs)), open(f"{args.outdir}/info.json", "w"))
    train_cs = None
    rows = []
    for arm in args.arms:
        if arm == "sft":
            del lm
            gc.collect()
            torch.cuda.empty_cache()
            lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
            if train_cs is None:
                train_cs = make_chains(lm, train[:args.n_train], args, min_steps=1, max_steps=12)
            from .cftrain import train_sft
            data = [(prefix(lm, c["q"], []), "\n\n".join(c["body"]) + f"\n\nThe answer is {_fmt_gold(c['gold'])}.")
                    for c in train_cs]
            _log(f"[sft] {train_sft(lm, data, args)}")
        rows += run_check(lm, jobs, args) if arm == "check" else run_arm(lm, arm, jobs, args)
        pd.DataFrame(rows).to_csv(f"{args.outdir}/gsmprop.csv", index=False)
    _log("done")


if __name__ == "__main__":
    main()
