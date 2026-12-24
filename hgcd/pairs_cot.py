"""Round 88: plain chain-of-thought (no engine, no fine-tuning) on the E4a edge-swap pairs, the baseline of the pair metric.
usage: python -m hgcd.pairs_cot --model Qwen/Qwen3-8B --load_in_4bit --pair_offset 500 --n_pairs 300 --outdir out"""
from __future__ import annotations

import argparse, json, os, time

import numpy as np
import pandas as pd

from .cladder import parse_yes
from .cladder4 import ANS
from .lm import LM
from .pairs import get_e4a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--outdir", required=True); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--pair_offset", type=int, default=500); ap.add_argument("--n_pairs", type=int, default=300)
    ap.add_argument("--big_n", type=int, default=0, help="pairs on graphs of 7 to 10 variables instead of E4a"); ap.add_argument("--big_seed", type=int, default=9103)
    ap.add_argument("--thinking", action="store_true"); ap.add_argument("--max_new", type=int, default=520); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--device_map", default="auto")
    ap.add_argument("--twin", action="store_true", help="with --big_n: the pairs with equal numbers of Round 115 instead of the back-door choice pairs")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    t0 = time.time(); lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    if a.twin:
        from .alltrace import EVAL, twins
        pairs = [dict(id=p["id"], graph_id=f"n{p['a']['n']}", story_id=p["id"], kind=p["a"]["qtype"], prompt_a=p["a"]["prompt"], label_a=p["a"]["label"], prompt_b=p["b"]["prompt"], label_b=p["b"]["label"]) for p in twins(*EVAL["big"], True)[:a.big_n]]
    elif a.big_n:
        from .localtrace import big_pairs
        pairs = big_pairs(150, a.big_seed)[:a.big_n]
    else: pairs = get_e4a()[a.pair_offset:a.pair_offset + a.n_pairs]
    n = len(pairs)
    prompts = [lm.prompt([{"role": "user", "content": q + ANS}], thinking=a.thinking) for q in [p["prompt_a"] for p in pairs] + [p["prompt_b"] for p in pairs]]
    outs = []
    for s in range(0, len(prompts), a.bs):
        outs += lm.generate(prompts[s:s + a.bs], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
        if s % (a.bs * 10) == 0:
            print(f"[{(time.time() - t0) / 60:.1f} min] {s}/{len(prompts)}", flush=True)
    pr = [parse_yes(o) for o in outs]
    oka = [pr[i] == pairs[i]["label_a"] for i in range(n)]; okb = [pr[n + i] == pairs[i]["label_b"] for i in range(n)]
    d = pd.DataFrame(dict(id=[p["id"] for p in pairs], graph_id=[p["graph_id"] for p in pairs], story_id=[p["story_id"] for p in pairs], kind=[p["kind"] for p in pairs],
                          ok_a=oka, ok_b=okb, pair_ok=[x and y for x, y in zip(oka, okb)], raw_a=outs[:n], raw_b=outs[n:]))
    d.to_csv(f"{a.outdir}/items_{'big' if a.big_n else 'e4a'}.csv.gz", index=False)
    res = dict(mean_gen_tokens=float(np.mean([len(lm.tok(o, add_special_tokens=False).input_ids) for o in outs])), model=a.model, n=n, pair_acc=float(d.pair_ok.mean()), orig_acc=float(np.mean(oka)), pert_acc=float(np.mean(okb)), finished=float(np.mean(["</think>" in o for o in outs])) if a.thinking else None, answered=float(np.mean([x is not None for x in pr])),
               by_graph=d.groupby("graph_id").pair_ok.mean().round(3).to_dict(), by_kind=d.groupby("kind").pair_ok.mean().round(3).to_dict(), minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{a.outdir}/summary.json", "w"), indent=1); print(json.dumps(res)[:1500])


if __name__ == "__main__":
    main()
