"""Round 54: the LLM reads the causal problem, a general causal engine reasons (CLadder, anticommonsense split).

The thesis result so far: the model executes what it writes and does not verify; the CLadder paper reports that the weak
step of LLMs is the causal estimand, not reading the graph or arithmetic. Here the model only TRANSLATES the problem into a
structured form (graph, latent variables, query type, treatment, outcome, stated probabilities, decision direction); the
identification and the computation are done by hgcd.causalengine (y0 identification, adjustment by the backdoor criterion,
mediation and ETT formulas, a probability oracle with d-separation). Nothing in the engine is specific to CLadder stories
or graphs; when it cannot answer (a query it does not cover, a malformed translation) the plain chain-of-thought answer is
used. Arms: plain (chain of thought, yes or no), engine (translation + engine, fallback plain), gold_engine (the gold parse
+ the engine: the ceiling of the engine, no model involved). Error decomposition of the translation against the gold parse.

    python -m hgcd.cladder --model Qwen/Qwen3-8B --device_map auto --outdir out
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from .causalengine import answer, parse_gold
from .lm import LM

T0 = time.time()
QTYPES = ["marginal", "correlation", "ate", "ett", "nde", "nie", "exp_away", "collider_bias", "backadj", "det-counterfactual"]


def _log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def load(name):
    from huggingface_hub import hf_hub_download
    return pd.read_csv(hf_hub_download("causal-nlp/CLadder", f"data/{name}", repo_type="dataset"))


def gold_names(reasoning: str) -> Dict[str, str]:
    first = str(reasoning).strip().split("\n")[0]
    return {k: v.strip() for k, v in re.findall(r"([A-Z][0-9]*)\s*=\s*([^;]+?)(?:;|\.$|$)", first)}


def threshold(qtype):
    return 0.5 if qtype == "marginal" else 0.0


def demo_json(r) -> Optional[dict]:
    edges, latent, table, gv = parse_gold(r.reasoning)
    if gv is None:
        return None
    probs = [dict(event=dict(ev), given=dict(co), p=v) for (ev, co), v in table.items()]
    thr = threshold(r.query_type)
    m = re.search(r"\|\s*X\s*=\s*1\s*,\s*([A-Z][0-9]*)\s*=", str(r.formal_form))
    yes_if = "greater" if (r.label == "yes") == (gv > thr) else "less"
    return dict(variables=gold_names(r.reasoning), edges=[list(e) for e in edges], unobserved=sorted(latent),
                query=r.query_type, treatment="X", outcome="Y", condition=m.group(1) if m else None,
                probabilities=probs, threshold=thr, yes_if=yes_if)


INSTR = ("Translate the causal question into JSON. Name the treatment X, the outcome Y and the other variables V1, V2, V3. "
         "Fields: variables (letter to description), edges (direct effects as [cause, effect]), unobserved (letters of "
         "unobserved variables), query (one of " + ", ".join(QTYPES) + "), treatment, outcome, condition (the variable "
         "the question conditions on, or null), probabilities (every stated probability as event, given, p; value 1 means "
         "the first described state of the variable as in the variables field), threshold (0.5 for questions about a "
         "single variable being more likely than not, else 0), yes_if (greater if the answer is yes when the quantity "
         "asked about exceeds the threshold, else less). Output only the JSON.")


def translate_prompt(lm, demos, q):
    msgs = []
    for dq, dj in demos:
        msgs += [{"role": "user", "content": INSTR + "\n\n" + dq}, {"role": "assistant", "content": json.dumps(dj)}]
    msgs.append({"role": "user", "content": INSTR + "\n\n" + q})
    return lm.prompt(msgs)


def plain_prompt(lm, q):
    return lm.prompt([{"role": "user", "content": q + "\nThink step by step, then end with Answer: yes or Answer: no."}])


def parse_yes(text) -> Optional[str]:
    m = re.findall(r"answer\s*[:is]*\s*\**\s*(yes|no)", text, re.I)
    return m[-1].lower() if m else None


def to_table(probs):
    tab = {}
    for p in probs or []:
        try:
            ev = {str(k): int(v) for k, v in (p.get("event") or {}).items()}
            co = {str(k): int(v) for k, v in (p.get("given") or {}).items()}
            tab[(frozenset(ev.items()), frozenset(co.items()))] = float(p["p"])
        except Exception:
            continue
    return tab


def engine_answer(j) -> Optional[str]:
    try:
        edges = [tuple(e) for e in j["edges"] if len(e) == 2]
        v = answer(edges, set(j.get("unobserved") or []), j["query"], j.get("treatment", "X"), j.get("outcome", "Y"),
                   to_table(j.get("probabilities")), j.get("condition"))
    except Exception:
        return None
    if v is None:
        return None
    thr = float(j.get("threshold", threshold(j["query"])))
    big = v > thr
    return "yes" if big == (j.get("yes_if", "greater") == "greater") else "no"


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def gen(lm, prompts, bs, max_new):
    out = []
    for s in range(0, len(prompts), bs):
        out += lm.generate(prompts[s:s + bs], max_new_tokens=max_new, batch_size=bs, stop="<|im_end|>")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--split", default="test-anticommonsense-v1.5.csv")
    ap.add_argument("--n_eval", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    ev = load(args.split).sample(frac=1.0, random_state=args.seed).head(args.n_eval).reset_index(drop=True)
    full = load("full_v1.5_default.csv")
    pool = full[~full.story_id.isin(set(ev.story_id))]
    demos = []
    for qt, g in [("nde", "mediation"), ("marginal", "confounding")]:
        for _, r in pool[(pool.query_type == qt) & (pool.graph_id == g)].iterrows():
            dj = demo_json(r)
            if dj is not None:
                demos.append((r.prompt, dj))
                break
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model}; {len(ev)} eval items, {len(demos)} demos")
    plain = gen(lm, [plain_prompt(lm, q) for q in ev.prompt], args.bs, 700)
    _log("plain done")
    trans = gen(lm, [translate_prompt(lm, demos, q) for q in ev.prompt], args.bs, 700)
    _log("translations done")
    rows = []
    for i, r in ev.iterrows():
        p = parse_yes(plain[i])
        j = extract_json(trans[i])
        e = engine_answer(j) if j else None
        ge = None
        if r.query_type not in ("backadj", "det-counterfactual"):
            dj = demo_json(r)
            ge = engine_answer(dj) if dj else None
        names_g = {v.lower() for v in gold_names(r.reasoning).values()}
        names_j = {str(v).lower() for v in ((j or {}).get("variables") or {}).values()}
        rows.append(dict(id=r.id, query_type=r.query_type, graph=r.graph_id, rung=r.rung, label=r.label,
                         plain=p, plain_ok=p == r.label, json_ok=j is not None, query_ok=bool(j) and j.get("query") == r.query_type,
                         names_overlap=len(names_g & names_j) / max(1, len(names_g)),
                         engine_raw=e, engine=e if e is not None else p, engine_ok=(e if e is not None else p) == r.label,
                         engine_answered=e is not None, gold_engine=ge, gold_engine_ok=ge == r.label if ge else None,
                         trans=trans[i][:2000]))
    d = pd.DataFrame(rows)
    d.to_csv(f"{args.outdir}/cladder.csv", index=False)
    rs = np.random.RandomState(0)
    a, b = d.engine_ok.values.astype(float), d.plain_ok.values.astype(float)
    idx = rs.randint(0, len(d), (2000, len(d)))
    diff = (a[idx] - b[idx]).mean(1)
    num = d[~d.query_type.isin(["backadj", "det-counterfactual"])]
    summ = dict(n=len(d), acc_plain=float(b.mean()), acc_engine=float(a.mean()),
                diff=float((a - b).mean()), ci=[float(np.quantile(diff, .025)), float(np.quantile(diff, .975))],
                numeric=dict(n=len(num), plain=float(num.plain_ok.mean()), engine=float(num.engine_ok.mean())),
                answered=float(d.engine_answered.mean()), json_ok=float(d.json_ok.mean()), query_ok=float(d.query_ok.mean()),
                gold_engine_acc=float(num.gold_engine_ok.dropna().mean()) if num.gold_engine_ok.notna().any() else None,
                engine_acc_when_answered=float(d[d.engine_answered].apply(lambda r: r.engine_raw == r.label, axis=1).mean())
                if d.engine_answered.any() else None,
                by_type=d.groupby("query_type")[["plain_ok", "engine_ok", "engine_answered", "query_ok"]].mean().round(3).to_dict())
    json.dump(summ, open(f"{args.outdir}/summary.json", "w"), indent=1)
    _log(f"plain {100 * summ['acc_plain']:.1f}  engine {100 * summ['acc_engine']:.1f}  diff {100 * summ['diff']:+.1f} "
         f"[{100 * summ['ci'][0]:+.1f}, {100 * summ['ci'][1]:+.1f}]; answered {100 * summ['answered']:.1f}%, json {100 * summ['json_ok']:.1f}%, "
         f"query type right {100 * summ['query_ok']:.1f}%")
    _log("done")


if __name__ == "__main__":
    main()
