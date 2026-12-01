"""Round 56: the two failing translation steps of Round 55 as separate short classifications (query type, decision direction),
without and with Qwen3 thinking. No label is given to the model. The engine is applied offline to the Round 55 JSON of the
same model with the classified query type and direction (tools/analyze_r56.py).

    python -m hgcd.cladder_cls --model Qwen/Qwen3-8B --device_map auto --outdir out
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import pandas as pd

from .cladder import QDEF, load, parse_qtype
from .lm import LM
from .r55_translations import DATA

T0 = time.time()

DIRDEF = ("Below is a causal question and a structured translation of it: variables and stated probabilities, where value 1 of "
          "a variable is the state whose probability is listed in the translation. The answer will be computed from one quantity: "
          "for marginal, P(Y=1); for correlation, P(Y=1|X=1) minus P(Y=1|X=0); for ate, ett, nde, nie, the corresponding causal "
          "effect of X=1 against X=0 on Y=1; for exp_away and collider_bias, the change in P(Y=1) given the selected group when X=1. "
          "The threshold is 0.5 for marginal and 0 otherwise. Decide whether the correct answer to the question is yes when the "
          "quantity is greater than the threshold (answer greater) or when it is less (answer less). Mind the wording: increase, "
          "decrease, more likely, less likely, smaller, larger, and which state of each variable the question names. "
          "Answer with greater or less only.")


def _log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def after_think(t):
    return t.split("</think>")[-1] if "</think>" in t else t


def parse_dir(t):
    m = re.search(r"\b(greater|less)\b", t.strip().lower())
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--think_tokens", type=int, default=1200)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    ev = load("test-anticommonsense-v1.5.csv").sample(frac=1.0, random_state=args.seed).head(args.n_eval).reset_index(drop=True)
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model}; {len(ev)} items")
    out = {"id": list(ev.id)}
    for think in [False, True]:
        tag = "think" if think else "nothink"
        mx = args.think_tokens if think else 16
        qp = [lm.prompt([{"role": "user", "content": QDEF + "\n\nQuestion:\n" + q}], thinking=think) for q in ev.prompt]
        dp = []
        for _, r in ev.iterrows():
            tr = DATA.get(str(r.id), {})
            dp.append(lm.prompt([{"role": "user", "content": DIRDEF + "\n\nQuestion:\n" + r.prompt + "\n\nTranslation:\n" + json.dumps(tr)}],
                                thinking=think))
        res = {}
        for name, ps in [("q", qp), ("d", dp)]:
            o = []
            for s in range(0, len(ps), args.bs):
                o += lm.generate(ps[s:s + args.bs], max_new_tokens=mx, batch_size=args.bs, stop="<|im_end|>")
            res[name] = o
        out[f"qtype_{tag}"] = [parse_qtype(after_think(t)) for t in res["q"]]
        out[f"dir_{tag}"] = [parse_dir(after_think(t)) for t in res["d"]]
        out[f"qraw_{tag}"] = [t[-300:] for t in res["q"]]
        acc = sum(a == b for a, b in zip(out[f"qtype_{tag}"], ev.query_type)) / len(ev)
        _log(f"[{tag}] query type right {100 * acc:.1f}%; direction parsed {sum(x is not None for x in out[f'dir_{tag}'])}")
        pd.DataFrame(out).to_csv(f"{args.outdir}/cls.csv", index=False)
    _log("done")


if __name__ == "__main__":
    main()
