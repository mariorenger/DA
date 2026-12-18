"""Round 91: CaLM BAS-C (backdoor adjustment set, choice selection) as an independent benchmark of a different task format.
Questions: "Which is the maximal | minimal | (any) set of variables that satisfies the back-door criterion relative to the ordered pair (X, Y)?" with a causal
graph written "A causes D, ..." (5 to 20 vertices) and three candidate sets. Gold: CaLM Lite `gt_answer` (100 items per subtask).
Arms: cot (the CaLM prompt plus a request to think step by step) and reader (the model writes the structure from three demonstrations, the engine rule chooses).
The rule (backdoor criterion, sets containing X or Y invalid, largest or smallest valid option) agrees with the CaLM Lite gold on 98, 98 and 97 of 100 items.
  python -m hgcd.calm --model Qwen/Qwen3-8B --load_in_4bit --outdir out
  CPU check of the rule with a perfect reader: python -m hgcd.calm --oracle --outdir /tmp/c"""
from __future__ import annotations

import argparse, gzip, json, os, re, time, urllib.request

import numpy as np
import pandas as pd

from .synth import backdoor_valid

RAW = "https://raw.githubusercontent.com/OpenCausaLab/CaLM/main/%s/intervention/backdoor_adjustment_set/BAS-C_%s_EN.json"
SUB = ["max-BAS", "min-BAS", "mix-BAS"]
Q = {"max-BAS": "maximal set of variables that satisfies", "min-BAS": "minimal set of variables that satisfies", "mix-BAS": "set of variables that satisfies"}
ASK = {"max-BAS": "maximal", "min-BAS": "minimal", "mix-BAS": "any"}


def load_sub(folder, sub, cache="/tmp/calm_cache"):
    os.makedirs(cache, exist_ok=True); p = f"{cache}/{folder}_{sub}.json"
    if not os.path.exists(p):
        local = f"/home/user/opencausalab/calm/{folder}/intervention/backdoor_adjustment_set/BAS-C_{sub}_EN.json"
        if os.path.exists(local):
            open(p, "w").write(open(local).read())
        else:
            urllib.request.urlretrieve(RAW % (folder, sub), p)
    return [json.loads(l) for l in open(p) if l.strip()]


def prompt_of(d, sub):
    return (f"You will be presented with a causal graph in the following form: {d['edges']}.\nQuestion: Which is the {Q[sub]} the back-door criterion relative to an ordered pair of variables "
            f"({d['treatment']}, {d['outcome']}) in the above causal graph?\nOption 1: {d['option1']}\nOption 2: {d['option2']}\nOption 3: {d['option3']}\nAnswer (Option 1 or Option 2 or Option 3 ?):")


def parse_edges(s):
    return [tuple(x.strip() for x in p.strip().replace("and ", "", 1).split(" causes ")) for p in s.split(",") if "causes" in p]


def sets_of(d):
    return [set(x.strip() for x in str(d[f"option{i}"]).split(",") if x.strip() and x.strip().lower() != "none") for i in (1, 2, 3)]


def solve(edges, x, y, options, ask):
    if x == y:
        return None
    ren = {x: "X", y: "Y"}; E = [(ren.get(a, a), ren.get(b, b)) for a, b in edges]; O = [{ren.get(v, v) for v in s} for s in options]
    try:
        cand = [i for i, s in enumerate(O) if not (s & {"X", "Y"}) and backdoor_valid(E, "X", "Y", s)]
    except Exception:       # a cyclic or malformed graph written by the reader: no answer
        return None
    if not cand:
        return None
    size = [len(s) for s in O]
    return (min if ask == "minimal" else max)(cand, key=lambda i: size[i]) + 1


def spec_text(d, sub):
    f = lambda i: str(d[f"option{i}"]).strip() or "none"
    return (f"treatment: {d['treatment']}\noutcome: {d['outcome']}\nedges: " + ", ".join(f"{a}->{b}" for a, b in parse_edges(d["edges"])) +
            f"\noption 1: {f(1)}\noption 2: {f(2)}\noption 3: {f(3)}\nask: {ASK[sub]}")


FMT = ("Read the question and write only its structure, in this format:\ntreatment: <variable>\noutcome: <variable>\nedges: <cause>-><effect>, ...\n"
       "option 1: <variables separated by commas, or none>\noption 2: ...\noption 3: ...\nask: <maximal | minimal | any>")


def parse_spec(t):
    try:
        g = lambda k: re.search(rf"^{k}: (.*)$", t, re.M).group(1).strip()
        edges = [tuple(x.strip() for x in p.split("->")) for p in g("edges").split(",") if "->" in p]
        opts = [set(x.strip() for x in g(f"option {i}").split(",") if x.strip() and x.strip().lower() != "none") for i in (1, 2, 3)]
        return dict(x=g("treatment"), y=g("outcome"), edges=edges, opts=opts, ask=g("ask").lower())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=""); ap.add_argument("--outdir", required=True); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--n_per", type=int, default=100); ap.add_argument("--max_new_cot", type=int, default=1800); ap.add_argument("--max_new_reader", type=int, default=260)
    ap.add_argument("--bs", type=int, default=12); ap.add_argument("--arms", nargs="+", default=["reader", "cot"]); ap.add_argument("--device_map", default="auto")
    ap.add_argument("--oracle", action="store_true"); a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    items = []
    for sub in SUB:
        for d in load_sub("calm_lite_dataset", sub)[:a.n_per]:
            items.append(dict(sub=sub, d=d, nv=len(d["vertices"]), gold=d["gt_answer"]))
    if a.oracle:
        for sub in SUB:
            r = [solve(parse_edges(i["d"]["edges"]), i["d"]["treatment"], i["d"]["outcome"], sets_of(i["d"]), ASK[sub]) == i["gold"] for i in items if i["sub"] == sub]
            print(sub, sum(r), "/", len(r))
        return
    from .lm import LM
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit); t0 = time.time()
    lite_edges = {i["d"]["edges"] for i in items}; demos = []
    for sub in SUB:   # three demonstrations from the full dataset (not in Lite), one per subtask
        for d in load_sub("calm_dataset", sub)[5:60]:
            if d["edges"] not in lite_edges and len(d["edges"]) < 160 and d["treatment"] != d["outcome"]:
                demos.append((sub, d)); break
    res = {}
    for arm in a.arms:
        if arm == "reader":
            turns = []
            for sub, d in demos:
                turns += [{"role": "user", "content": f"{FMT}\n\nQuestion: {prompt_of(d, sub)}"}, {"role": "assistant", "content": spec_text(d, sub)}]
            prompts = [lm.prompt(turns + [{"role": "user", "content": f"{FMT}\n\nQuestion: {prompt_of(i['d'], i['sub'])}"}]) for i in items]; mx = a.max_new_reader
        else:
            prompts = [lm.prompt([{"role": "user", "content": prompt_of(i["d"], i["sub"]) + "\nThink step by step, then end with 'Answer: Option N'."}]) for i in items]; mx = a.max_new_cot
        outs = []
        for s in range(0, len(prompts), a.bs):
            outs += lm.generate(prompts[s:s + a.bs], max_new_tokens=mx, batch_size=a.bs, stop=lm.tok.eos_token)
            if s % (a.bs * 5) == 0:
                print(f"[{(time.time() - t0) / 60:.1f} min] {arm} {s}/{len(prompts)}", flush=True)
        json.dump(outs, open(f"{a.outdir}/raw_{arm}.json", "w"))
        pred = []
        for i, o in zip(items, outs):
            if arm == "reader":
                sp = parse_spec(o); pred.append(solve(sp["edges"], sp["x"], sp["y"], sp["opts"], sp["ask"]) if sp else None)
            else:
                m = re.findall(r"Option\s*([123])", o); pred.append(int(m[-1]) if m else None)
        d = pd.DataFrame(dict(sub=[i["sub"] for i in items], nv=[i["nv"] for i in items], gold=[i["gold"] for i in items], pred=pred, raw=[o[-400:] for o in outs]))
        d["ok"] = d.pred == d.gold; d.to_csv(f"{a.outdir}/items_{arm}.csv", index=False)
        d["nvb"] = pd.cut(d.nv, [0, 8, 14, 99], labels=["<=8", "9-14", ">=15"])
        res[arm] = dict(acc=float(d.ok.mean()), answered=float(d.pred.notna().mean()), by_sub=d.groupby("sub").ok.mean().round(3).to_dict(), by_size=d.groupby("nvb", observed=True).ok.mean().round(3).to_dict())
        print(arm, json.dumps(res[arm]), flush=True)
    json.dump(res, open(f"{a.outdir}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
