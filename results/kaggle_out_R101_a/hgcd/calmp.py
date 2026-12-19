"""CaLM probability-calculation tasks (ATE-P, ETT-P, NDE-P, NIE-P; basic and hard) read into the CLADDER engine (hgcd/causalengine.answer).
Item fields: Background.graph "A->C, ...", Background.real_world_meaning "A represents ..., B represents ...", Background.data_info_math "P(C=0|A=0)=0.8445; ...",
Instruction "Consider the ... effect ... of <X name> on <Y name>.", Question, gt_answer (a float, the effect). The sign of the gold is the effect on the event asked in the
question (x == y in the question: +E[Y|do 1]-E[Y|do 0]); the engine returns the effect on Y = 1, so the comparison is on the value and on its sign."""
from __future__ import annotations

import json, os, re
from typing import Dict, List, Optional, Tuple

from .causalengine import answer as engine_value

FILES = {"ate-basic": ("intervention/average_treatment_effect", "ATE-P_ATE-basic", "ate"), "ate-hard": ("intervention/average_treatment_effect", "ATE-P_ATE-hard", "ate"),
         "ett-basic": ("counterfactual/effect_of_the_treatment_on_the_treated", "ETT-P_ETT-basic", "ett"), "ett-hard": ("counterfactual/effect_of_the_treatment_on_the_treated", "ETT-P_ETT-hard", "ett"),
         "nde-basic": ("counterfactual/natural_direct_effect", "NDE-P_NDE-basic", "nde"), "nde-hard": ("counterfactual/natural_direct_effect", "NDE-P_NDE-hard", "nde"),
         "nie-basic": ("counterfactual/natural_indirect_effect", "NIE-P_NIE-basic", "nie"), "nie-hard": ("counterfactual/natural_indirect_effect", "NIE-P_NIE-hard", "nie")}


def load(sub, folder="calm_lite_dataset", root="/home/user/opencausalab/calm"):
    d, n, q = FILES[sub]
    path = f"{root}/{folder}/{d}/{n}_EN.json"
    if not os.path.exists(path):          # in a kernel the repository is not on disk: one download per process
        import urllib.request
        cache = f"/tmp/calmp_cache_{os.getpid()}"; os.makedirs(cache, exist_ok=True); path = f"{cache}/{folder}_{n}.json"
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/OpenCausaLab/CaLM/main/{folder}/{d}/{n}_EN.json", path)
    return [json.loads(l) for l in open(path) if l.strip()]


def parse_graph(s: str) -> List[Tuple[str, str]]:
    return re.findall(r"([A-Z])->([A-Z])", s)


def parse_meaning(s: str) -> Dict[str, str]:
    body = s.split("defined as follows:", 1)[1].strip().rstrip(".")
    parts = re.split(r",\s*(?=[A-Z] represents)|\s+and\s+(?=[A-Z] represents)", body)
    out = {}
    for p in parts:
        m = re.match(r"([A-Z]) represents (.+)$", p.strip())
        if m:
            out[m.group(2).strip().lower()] = m.group(1)
    return out


def parse_prob(s: str) -> List[dict]:
    out = []
    for m in re.finditer(r"P\(([A-Z])=(\d)(?:\|([^)]*))?\)=([\d.]+)", s):
        given = {}
        if m.group(3):
            for g in m.group(3).split(","):
                v, val = g.strip().split("=")
                given[v.strip()] = int(val)
        out.append(dict(event={m.group(1): int(m.group(2))}, given=given, p=float(m.group(4))))
    return out


def table_of(probs):
    tab = {}
    for p in probs:
        tab[(frozenset(p["event"].items()), frozenset(p["given"].items()))] = p["p"]
    for p in probs:                      # P(V = 0 | .) = q states P(V = 1 | .) = 1 - q; the engine's table is written on the events V = 1
        (v, val), = p["event"].items()
        if val == 0:
            tab.setdefault((frozenset({(v, 1)}), frozenset(p["given"].items())), 1.0 - p["p"])
    return tab


def spec_of(d) -> Optional[dict]:
    try:
        B = d["Background"]; names = parse_meaning(B["real_world_meaning"])
        m = re.search(r"\)? of (?!treatment on the treated)(.+?) on (.+?)\.?$", d["Instruction"].strip())
        x, y = names[m.group(1).strip().lower()], names[m.group(2).strip().lower()]
        return dict(edges=parse_graph(B["graph"]), X=x, Y=y, probs=parse_prob(B["data_info_math"]))
    except Exception:
        return None


def sign_of(d) -> int:
    """+1 when the question asks about the same level of X and Y (both low or both high), else -1 (hard items name no level: +1)."""
    q = d["Question"].lower()
    mx = re.search(r"(?:changed to be|had been|is changed to be)\s+(low|high|\w+)", q)
    return 1


def value(spec, qtype) -> Optional[float]:
    try:
        return engine_value(spec["edges"], set(), qtype, spec["X"], spec["Y"], table_of(spec["probs"]), None)
    except Exception:
        return None


if __name__ == "__main__" and "--outdir" not in __import__("sys").argv:
    import sys
    for sub in FILES:
        D = load(sub); q = FILES[sub][2]; n = ok = okabs = none = 0
        for d in D:
            sp = spec_of(d)
            if sp is None:
                none += 1; continue
            v = value(sp, q)
            if v is None:
                none += 1; continue
            n += 1; g = float(d["gt_answer"])
            okabs += abs(abs(v) - abs(g)) < 6e-4; ok += (abs(v - g) < 6e-4 or abs(-v - g) < 6e-4)
        print(sub, "items", len(D), "answered", n, "none", none, "abs-match", okabs, "match up to sign", ok)


# ------------------------------------------------------------------ Round 97 runner: reader plus engine, CoT and program-of-thought on the CaLM P tasks
import argparse, os, subprocess, sys, tempfile, time

HINT = "Level 1 is the high, positive or abundant level of a variable, level 0 the low, negative or limited level."
FMT = ("Read the question and write only its structure, in this format:\nnodes: A=<name>; B=<name>; ...\nedges: <cause>-><effect>, ...\ntreatment: <letter>\noutcome: <letter>\n"
       "query: <ate | ett | nde | nie>\nprobs: P(<letter>=<0|1>|<letter>=<0|1>,...)=<number>; ...\n" + HINT)


def prompt_of(d, sub):
    return ("Input Info: %s\n%s\nInstruction: %s\nQuestion: %s\nProvide the calculation result to four decimal places and a final \"yes\" or \"no\" answer in JSON format, like "
            "{\"ANSWER\": \"Yes\", \"PROB\": \"0.1234\"}:" % (d["given_info"], d["Background"]["data_info"], d["Instruction"], d["Question"]))


def spec_text(d, sub):
    sp = spec_of(d); B = d["Background"]; names = parse_meaning(B["real_world_meaning"])
    if sp is None:
        return ""
    inv = {v: k for k, v in names.items()}
    probs = "; ".join(f"P({list(p['event'])[0]}={list(p['event'].values())[0]}" + ("|" + ",".join(f"{k}={v}" for k, v in p["given"].items()) if p["given"] else "") + f")={p['p']}" for p in sp["probs"])
    return ("nodes: " + "; ".join(f"{l}={n}" for n, l in sorted(names.items(), key=lambda t: t[1])) + "\nedges: " + ", ".join(f"{a}->{b}" for a, b in sp["edges"]) +
            f"\ntreatment: {sp['X']}\noutcome: {sp['Y']}\nquery: {FILES[sub][2]}\nprobs: {probs}")


def parse_spec_text(t):
    try:
        g = lambda k: re.search(rf"^{k}: (.*)$", t, re.M).group(1).strip()
        return dict(edges=parse_graph(g("edges")), X=g("treatment"), Y=g("outcome"), q=g("query").lower(), probs=parse_prob(g("probs")))
    except Exception:
        return None


def pot_run(code: str, tmo: float = 6.0) -> Optional[float]:
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    src = m.group(1) if m else code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src); path = f.name
    try:
        out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=tmo).stdout
        nums = re.findall(r"-?\d+\.\d+|-?\d+", out)
        return float(nums[-1]) if nums else None
    except Exception:
        return None
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=""); ap.add_argument("--outdir", required=True); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--subs", nargs="+", default=["ate-basic", "ate-hard", "nde-basic", "nde-hard"]); ap.add_argument("--n_per", type=int, default=100)
    ap.add_argument("--arms", nargs="+", default=["reader", "cot", "pot"]); ap.add_argument("--n_demos", type=int, default=2)
    ap.add_argument("--max_new_reader", type=int, default=700); ap.add_argument("--max_new_cot", type=int, default=1800); ap.add_argument("--max_new_pot", type=int, default=800)
    ap.add_argument("--bs", type=int, default=12); ap.add_argument("--device_map", default="auto"); ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    items = [dict(sub=s, d=d, gold=abs(float(d["gt_answer"]))) for s in a.subs for d in load(s)[:a.n_per]]
    if a.oracle:
        for s in a.subs:
            r = []
            for i in (x for x in items if x["sub"] == s):
                sp = parse_spec_text(spec_text(i["d"], s)); v = value(sp, sp["q"]) if sp else None
                sp2 = None if sp is None else dict(edges=sp["edges"], X=sp["X"], Y=sp["Y"], probs=sp["probs"])
                r.append(v is not None and abs(abs(v) - i["gold"]) < 1e-3)
            print(s, sum(r), "/", len(r))
        return
    from .lm import LM
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit); t0 = time.time()
    lite = {i["d"]["given_info"] for i in items}
    demos = {}
    for q in sorted({FILES[s][2] for s in a.subs}):
        sb = [s for s in FILES if FILES[s][2] == q and s.endswith("basic")][0]
        cand = [d for d in load(sb, folder="calm_dataset")[:300] if d["given_info"] not in lite and spec_of(d) is not None and len(d["Background"]["data_info_math"]) < 200]
        demos[q] = [(sb, d) for d in cand[:a.n_demos]]
    res = {}
    for arm in a.arms:
        if arm == "reader":
            prompts = []
            for i in items:
                turns = []
                for sb, d in demos[FILES[i["sub"]][2]]:
                    turns += [{"role": "user", "content": f"{FMT}\n\nQuestion: {prompt_of(d, sb)}"}, {"role": "assistant", "content": spec_text(d, sb)}]
                prompts.append(lm.prompt(turns + [{"role": "user", "content": f"{FMT}\n\nQuestion: {prompt_of(i['d'], i['sub'])}"}]))
            mx = a.max_new_reader
        elif arm == "cot":
            prompts = [lm.prompt([{"role": "user", "content": prompt_of(i["d"], i["sub"]) + "\nThink step by step, then end with the JSON."}]) for i in items]; mx = a.max_new_cot
        else:
            prompts = [lm.prompt([{"role": "user", "content": prompt_of(i["d"], i["sub"]).split("Provide the calculation")[0] +
                                   "Write a Python program that computes the effect from the given probabilities with the formula that the causal graph requires and prints the result to four decimal places. Output only one Python code block."}]) for i in items]; mx = a.max_new_pot
        outs = []
        for s in range(0, len(prompts), a.bs):
            outs += lm.generate(prompts[s:s + a.bs], max_new_tokens=mx, batch_size=a.bs, stop=lm.tok.eos_token)
            if s % (a.bs * 5) == 0:
                print(f"[{(time.time() - t0) / 60:.1f} min] {arm} {s}/{len(prompts)}", flush=True)
        json.dump(outs, open(f"{a.outdir}/raw_{arm}.json", "w"))
        pred = []
        for i, o in zip(items, outs):
            if arm == "reader":
                sp = parse_spec_text(o); v = value(sp, sp["q"]) if sp else None; pred.append(abs(v) if v is not None else None)
            elif arm == "cot":
                m = re.findall(r"\"PROB\"\s*:\s*\"?(-?\d+\.?\d*)", o); pred.append(abs(float(m[-1])) if m else None)
            else:
                v = pot_run(o); pred.append(abs(v) if v is not None else None)
        import pandas as pd
        d = pd.DataFrame(dict(sub=[i["sub"] for i in items], gold=[i["gold"] for i in items], pred=pred, raw=[o[-300:] for o in outs]))
        d["ok"] = (d.pred - d.gold).abs() < 1e-3; d["ok4"] = (d.pred - d.gold).abs() < 1.5e-4
        d.to_csv(f"{a.outdir}/items_{arm}.csv", index=False)
        res[arm] = dict(acc=float(d.ok.mean()), acc4=float(d.ok4.mean()), answered=float(d.pred.notna().mean()), by_sub=d.groupby("sub").ok.mean().round(3).to_dict())
        print(arm, json.dumps(res[arm]), flush=True)
    json.dump(res, open(f"{a.outdir}/summary.json", "w"), indent=1)


if __name__ == "__main__" and len(sys.argv) > 1 and "--outdir" in sys.argv:
    main()
