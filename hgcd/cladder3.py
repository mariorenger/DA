"""Round 57: LLM translation plus a general causal engine, against a plain baseline that also thinks (CLadder v1.5).

Changes against Rounds 55 and 56, all general (no story or graph specific code):
  * the strong control: the same model answers with its own chain of thought in thinking mode (Qwen3: enable_thinking;
    other chat models: a step-by-step instruction), with a forced final answer when the chain is cut;
  * the pipeline: (1) query type classified in thinking mode from the Round 55 definitions (hgcd.cladder.QDEF);
    (2) translation into JSON, non-thinking, with the classified type given, six demonstrations from stories outside the
    evaluation set (the four of Round 55 plus one backdoor adjustment and one deterministic counterfactual question);
    (3) decision direction classified in thinking mode from the Round 56 definition (hgcd.cladder_cls.DIRDEF) on the model's
    OWN translation; (4) the engine: hgcd.causalengine for the numeric types, hgcd.causalengine2 for backadj (backdoor
    criterion on the translated graph and the two translated sets) and det-counterfactual (boolean structural equations
    under do). When the engine does not answer, the thinking plain answer of the same model is used (never a non-thinking
    answer, so engine minus plain does not contain the effect of thinking);
  * gold_engine: the gold annotation through the same engine (ceiling; no model).

    python -m hgcd.cladder3 --model Qwen/Qwen3-14B --load_in_4bit --device_map auto --outdir out
    smoke (code check only, numbers meaningless):
    HF_HUB_OFFLINE=1 python -m hgcd.cladder3 --model Qwen/Qwen2.5-0.5B-Instruct --outdir /tmp/x --n_eval 4 --bs 2 \
        --plain_tokens 48 --think_tokens 32 --trans_tokens 64 --check_ids none
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd

from .causalengine import parse_gold
from .causalengine2 import _names, backadj_answer, detcf_answer, gold_backadj, parse_gold_detcf
from .cladder import (INSTR, QDEF, QTYPES, demo_json, engine_answer, extract_json, load, parse_yes, plain_prompt,
                      threshold)
from .cladder_cls import DIRDEF, parse_dir
from .lm import LM

T0 = time.time()
NONNUM = ("backadj", "det-counterfactual")
R55_IDS_SHA1 = "01387192e39f4766f3b9d6f210a7edd4be756fa0"     # the 300 anticommonsense items of Rounds 54 to 56 (seed 0)

INSTR3 = INSTR + (" For a backadj question also give adjust1 and adjust2: the letters of the variables that Method 1 and "
                  "Method 2 look at case by case (an empty list for a method that looks at the relation in general). For a "
                  "det-counterfactual question also give equations (each variable that the story determines, as a boolean "
                  "expression of its direct causes with and, or, not), evidence (observed values of variables without an "
                  "equation), do_value (the value of X in the question's hypothetical, 1 or 0) and target (the value of Y "
                  "that the question asks about, 1 or 0); probabilities is then an empty list.")


def _log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def has_thinking(lm) -> bool:
    return "enable_thinking" in (getattr(lm.tok, "chat_template", None) or "")


def think_prompt(lm, content: str, final_hint: str) -> str:
    """Thinking mode: Qwen3 enable_thinking; other chat models get an explicit step-by-step instruction instead."""
    if has_thinking(lm):
        return lm.prompt([{"role": "user", "content": content}], thinking=True)
    return lm.prompt([{"role": "user", "content": content + "\n\nThink step by step first. " + final_hint}])


def after_think(t: str) -> str:
    return t.split("</think>")[-1] if "</think>" in t else t


def last_qtype(t: str) -> Optional[str]:
    """Query type in a reasoned answer: the text after </think>, else the last whole-word type name in the text."""
    from .cladder import QRE
    if "</think>" in t:
        m = QRE.search(after_think(t).strip().lower())
        if m:
            return m.group(1)
    ms = QRE.findall(t.strip().lower())
    return ms[-1] if ms else None


def last_dir(t: str) -> Optional[str]:
    if "</think>" in t:
        d = parse_dir(after_think(t))
        if d:
            return d
    ms = re.findall(r"\b(greater|less)\b", t.lower())
    return ms[-1] if ms else None


DEADLINE = {"min": None, "skipped": 0}       # past the deadline no batch is started (Kaggle discards a session at 12 h)


def gen(lm, prompts, bs, max_new):
    out = []
    for s in range(0, len(prompts), bs):
        if DEADLINE["min"] is not None and (time.time() - T0) / 60 > DEADLINE["min"]:
            k = len(prompts[s:s + bs])
            out += [""] * k
            DEADLINE["skipped"] += k
            continue
        out += lm.generate(prompts[s:s + bs], max_new_tokens=max_new, batch_size=bs, stop="<|im_end|>")
        if s == 0:
            _log(f"  first batch of {len(prompts)} prompts done (cap {max_new} tokens)")
    return out


def gen_forced(lm, prompts, outs, bs, parse, closer):
    """Where a reasoned output gives no parsable answer: close the thinking block if it is open, then force 'Answer:'."""
    miss = [i for i, o in enumerate(outs) if parse(o) is None]
    trunc = [i for i in miss if has_thinking(lm) and "</think>" not in outs[i]]
    if miss:
        fp = [prompts[i] + outs[i].rstrip() + (("\n</think>\n\n" if i in trunc else "\n\n") + closer) for i in miss]
        fo = gen(lm, fp, bs, 6)
        for i, o in zip(miss, fo):
            outs[i] = outs[i] + ("\n</think>\n\n" if i in trunc else "\n\n") + closer + o
    return outs, len(miss), len(trunc)


# ----------------------------------------------------------------------------- demonstrations and gold annotation

def demo_json3(r, split_df) -> Optional[dict]:
    """Gold JSON of one item (demonstrations and the gold_engine ceiling)."""
    if r.query_type == "backadj":
        sib = split_df[(split_df.story_id == r.story_id) & (split_df.graph_id == r.graph_id) &
                       (split_df.query_type != "backadj")]
        g = gold_backadj(r, sib)
        if g is None:
            return None
        return dict(variables=g["names"], edges=[list(e) for e in g["edges"]], unobserved=[], query="backadj",
                    treatment="X", outcome="Y", condition=None, probabilities=[], adjust1=g["set1"], adjust2=g["set2"])
    if r.query_type == "det-counterfactual":
        g = parse_gold_detcf(r.reasoning)
        if g is None:
            return None
        (X, x), = g["do"].items()
        return dict(variables=_names(r.reasoning), edges=[list(e) for e in g["edges"]], unobserved=[],
                    query="det-counterfactual", treatment=X, outcome=g["outcome"], condition=None, probabilities=[],
                    equations=g["equations"], evidence=g["evidence"], do_value=x, target=g["target"])
    return demo_json(r)


def engine3(j: Optional[dict]) -> Optional[str]:
    """Dispatch a translation (with its query and, for numeric types, yes_if already set) to the engine."""
    if not j:
        return None
    try:
        q = j.get("query")
        X, Y = str(j.get("treatment", "X")), str(j.get("outcome", "Y"))
        if q == "backadj":
            if "adjust1" not in j or "adjust2" not in j:        # a translation without the two sets is not answered
                return None
            edges = [tuple(map(str, e)) for e in j["edges"] if len(e) == 2]
            return backadj_answer(edges, X, Y, [str(v) for v in j.get("adjust1") or []], [str(v) for v in j.get("adjust2") or []])
        if q == "det-counterfactual":
            eqs = {str(k): str(v) for k, v in (j.get("equations") or {}).items()}
            ev = {str(k): int(v) for k, v in (j.get("evidence") or {}).items()}
            return detcf_answer(eqs, {X: int(j["do_value"])}, ev, Y, int(j["target"]))
        return engine_answer(j)
    except Exception:
        return None


def translate_prompt3(lm, demos, q, qtype):
    msgs = []
    for dq, dj in demos:
        msgs += [{"role": "user", "content": INSTR3 + "\n\n" + dq + f"\nThe query type is {dj['query']}."},
                 {"role": "assistant", "content": json.dumps(dj)}]
    msgs.append({"role": "user", "content": INSTR3 + "\n\n" + q + ("" if qtype is None else f"\nThe query type is {qtype}.")})
    return lm.prompt(msgs)


def boot(a, b, seed=0, B=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return None, [None, None]
    idx = np.random.RandomState(seed).randint(0, len(a), (B, len(a)))
    diff = (a[idx] - b[idx]).mean(1)
    return float((a - b).mean()), [float(np.quantile(diff, .025)), float(np.quantile(diff, .975))]


def summarize(d: pd.DataFrame) -> dict:
    """All registered quantities from one merged table (used by main and by tools/analyze_r57.py)."""
    summ = dict(gold_engine_answered=float(d.gold_engine.notna().mean()),
                gold_backadj_strict_acc=float((d.gold_engine_strict.dropna() == d.label[d.gold_engine_strict.notna()]).mean())
                if "gold_engine_strict" in d and d.gold_engine_strict.notna().any() else None,
                gold_engine_acc=float(d.gold_engine_ok.dropna().astype(float).mean()) if d.gold_engine_ok.notna().any() else None)
    for k in ("plain_nothink", "plain_think"):
        if k + "_ok" in d:
            summ["acc_" + k] = float(d[k + "_ok"].mean())
            summ[k + "_parsed"] = float(d[k].notna().mean())
            summ[k + "_yes_rate"] = float((d[k] == "yes").mean())
    if "engine_raw" not in d:
        return summ
    num, non = d[~d.query_type.isin(NONNUM)], d[d.query_type.isin(NONNUM)]
    ans = d[d.answered.astype(bool)]
    summ.update(answered=float(d.answered.mean()), qtype_acc=float(d.q_ok.mean()),
                qtype_acc_numeric=float(num.q_ok.mean()) if len(num) else None,
                qtype_acc_nonnumeric=float(non.q_ok.mean()) if len(non) else None,
                dir_acc_numeric=float(num.d_ok.dropna().astype(float).mean()) if num.d_ok.notna().any() else None,
                dir_coverage_numeric=float(num.d_ok.notna().mean()) if len(num) else None,
                json_ok=float(np.mean([extract_json(str(t)) is not None for t in d.trans])),
                engine_acc_when_answered=float(ans.engine_raw_ok.astype(float).mean()) if len(ans) else None,
                nonnumeric_answered=float(non.answered.mean()) if len(non) else None)
    if "plain_think_ok" not in d:
        return summ
    fin = d.engine_raw.where(d.engine_raw.notna(), d.plain_think)          # fallback: the thinking plain answer
    d = d.assign(engine=fin, engine_ok=fin == d.label)
    num, non, ans = d[~d.query_type.isin(NONNUM)], d[d.query_type.isin(NONNUM)], d[d.answered.astype(bool)]
    summ["acc_engine"] = float(d.engine_ok.mean())
    summ["diff"], summ["ci"] = boot(d.engine_ok, d.plain_think_ok)
    for name, sub in (("numeric", num), ("nonnumeric", non)):
        summ[name] = dict(n=len(sub), plain_think=float(sub.plain_think_ok.mean()) if len(sub) else None,
                          engine=float(sub.engine_ok.mean()) if len(sub) else None)
        summ[name]["diff"], summ[name]["ci"] = boot(sub.engine_ok, sub.plain_think_ok)
    summ["answered_only"] = dict(n=len(ans), engine=float(ans.engine_raw_ok.astype(float).mean()) if len(ans) else None,
                                 plain_think=float(ans.plain_think_ok.mean()) if len(ans) else None)
    summ["answered_only"]["diff"], summ["answered_only"]["ci"] = boot(ans.engine_raw_ok.astype(float), ans.plain_think_ok)
    if "engine_strict" in d:                                           # backadj with the strict rule (no tie-break)
        ba = d[(d.query_type == "backadj") & d.engine_strict.notna()]
        summ["backadj_strict_engine_acc"] = float((ba.engine_strict == ba.label).mean()) if len(ba) else None
        summ["backadj_tiebreak_engine_acc"] = float((ba.engine_raw == ba.label).mean()) if len(ba) else None
    summ["by_type"] = d.groupby("query_type")[["plain_think_ok", "engine_ok", "answered", "q_ok"]].mean().round(3).to_dict()
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--split", default="test-anticommonsense-v1.5.csv")
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--plain_tokens", type=int, default=2048, help="thinking plain chain")
    ap.add_argument("--think_tokens", type=int, default=1200, help="each thinking classification")
    ap.add_argument("--trans_tokens", type=int, default=700)
    ap.add_argument("--arms", nargs="+", default=["plain_think", "pipeline"], choices=["plain_think", "plain_nothink", "pipeline"])
    ap.add_argument("--deadline_min", type=float, default=None,
                    help="start no generation batch after this many minutes; skipped prompts are counted (validity condition)")
    ap.add_argument("--subset", default=None,
                    help="Round 61: keep only rows of --split whose question_property equals this (use with full_v1.5_default.csv; "
                         "the test-*.csv files lack the question sentence and their ids do not match the full file)")
    ap.add_argument("--demo_split", default=None, help="Round 61: demonstrations from rows of the full file with this question_property")
    ap.add_argument("--check_ids", default="r55", choices=["r55", "none"],
                    help="r55: assert the evaluation items are the Round 54 to 56 items (anticommonsense, seed 0, 300)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    DEADLINE["min"] = args.deadline_min
    split_df = load(args.split)
    if args.subset:
        split_df = split_df[split_df.question_property == args.subset].reset_index(drop=True)
        assert all("?" in q for q in split_df.prompt)
    ev = split_df.sample(frac=1.0, random_state=args.seed).head(args.n_eval).reset_index(drop=True)
    if args.check_ids == "r55":
        assert hashlib.sha1(",".join(map(str, ev.id)).encode()).hexdigest() == R55_IDS_SHA1, "items differ from Round 55"
    full = load("full_v1.5_default.csv")
    pool = full[~full.story_id.isin(set(ev.story_id))]                # demonstrations: stories outside the evaluation set (as Round 55)
    if args.demo_split:
        pool = pool[pool.question_property == args.demo_split]
    demos = []
    for qt, g in [("nde", "mediation"), ("marginal", "confounding"), ("ate", "frontdoor"), ("correlation", "fork"),
                  ("backadj", "confounding"), ("det-counterfactual", "mediation")]:
        for _, r in pool[(pool.query_type == qt) & (pool.graph_id == g)].iterrows():
            dj = demo_json3(r, full)
            if dj is not None:
                demos.append((r.prompt, dj))
                break
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model} (native thinking {has_thinking(lm)}); {len(ev)} items, {len(demos)} demos")
    n = len(ev)
    res = {"id": list(ev.id)}
    stats = {}

    if "plain_nothink" in args.arms:
        pps = [plain_prompt(lm, q) for q in ev.prompt]
        o = gen(lm, pps, args.bs, args.plain_tokens)
        o, nf, _ = gen_forced(lm, pps, o, args.bs, parse_yes, "Answer:")
        res["plain_nothink"] = [parse_yes(x) for x in o]
        stats["nothink_forced"] = nf
        _log(f"plain non-thinking done (forced {nf})")

    if "plain_think" in args.arms:                                      # the pipeline falls back to it (here or in tools/analyze_r57.py)
        # exactly the Round 55 plain prompt (question + step by step + Answer line), with thinking switched on
        pps = [lm.prompt([{"role": "user", "content": q + "\nThink step by step, then end with Answer: yes or Answer: no."}],
                         thinking=has_thinking(lm)) for q in ev.prompt]
        o = gen(lm, pps, args.bs, args.plain_tokens)
        pa = lambda t: parse_yes(after_think(t)) if "</think>" in t or not has_thinking(lm) else None
        o, nf, nt = gen_forced(lm, pps, o, args.bs, pa, "Answer:")
        res["plain_think"] = [parse_yes(after_think(x)) for x in o]
        res["plain_think_raw"] = [x[-400:] for x in o]
        stats.update(think_forced=nf, think_truncated=nt, think_forced_rate=nf / n, think_truncated_rate=nt / n)
        _log(f"plain thinking done (forced {nf}, of which thinking cut at the cap {nt})")

    if "pipeline" in args.arms:
        qps = [think_prompt(lm, QDEF + "\n\nQuestion:\n" + q, "End with the query type name on the last line.") for q in ev.prompt]
        qo = gen(lm, qps, args.bs, args.think_tokens)
        qo, nfq, ntq = gen_forced(lm, qps, qo, args.bs, lambda t: last_qtype(t) if "</think>" in t or not has_thinking(lm) else None,
                                  "Query type:")
        qpred = [last_qtype(x) for x in qo]
        stats.update(qtype_forced=nfq, qtype_truncated=ntq)
        _log(f"query type: {100 * np.mean([a == b for a, b in zip(qpred, ev.query_type)]):.1f}% right (forced {nfq})")
        trans = gen(lm, [translate_prompt3(lm, demos, q, qt) for q, qt in zip(ev.prompt, qpred)], args.bs, args.trans_tokens)
        js = [extract_json(t) for t in trans]
        _log(f"translations done, valid JSON {sum(j is not None for j in js)}")
        need = [i for i in range(n) if js[i] is not None and qpred[i] is not None and qpred[i] not in NONNUM]
        dps = []
        for i in need:
            tr = {k: js[i].get(k) for k in ("variables", "probabilities")}
            dps.append(think_prompt(lm, DIRDEF + "\n\nQuestion:\n" + ev.prompt[i] + "\n\nTranslation:\n" + json.dumps(tr),
                                    "End with greater or less on the last line."))
        do = gen(lm, dps, args.bs, args.think_tokens) if dps else []
        if dps:
            do, nfd, ntd = gen_forced(lm, dps, do, args.bs, lambda t: last_dir(t) if "</think>" in t or not has_thinking(lm) else None,
                                      "Answer:")
            stats.update(dir_forced=nfd, dir_truncated=ntd, n_dir=len(dps))
        dpred = [None] * n
        for i, t in zip(need, do):
            dpred[i] = last_dir(t)
        eng = []
        for i in range(n):
            j = js[i]
            if j is not None and qpred[i] is not None:
                j = dict(j, query=qpred[i])
                if qpred[i] not in NONNUM:
                    j.update(threshold=threshold(qpred[i]), yes_if=dpred[i])
                    if dpred[i] is None:
                        j = None
            eng.append(engine3(j) if j is not None and qpred[i] is not None else None)
        res.update(qpred=qpred, dpred=dpred, engine_raw=eng, json=js, trans=[t[:2000] for t in trans], qraw=[x[-300:] for x in qo])
        _log("pipeline done")

    rows = []
    for i, r in ev.iterrows():
        gj = demo_json3(r, split_df)
        ge = engine3(gj) if gj is not None else None
        row = dict(id=r.id, query_type=r.query_type, graph=r.graph_id, label=r.label, gold_engine=ge,
                   gold_engine_ok=(ge == r.label) if ge is not None else None, gold_yes_if=(gj or {}).get("yes_if"))
        for k in ("plain_nothink", "plain_think"):
            if k in res:
                row[k] = res[k][i]
                row[k + "_ok"] = res[k][i] == r.label
        if gj is not None and r.query_type == "backadj":                   # audit of the post-hoc tie-break rule
            row["gold_engine_strict"] = backadj_answer([tuple(x) for x in gj["edges"]], "X", "Y", gj["adjust1"], gj["adjust2"],
                                                       prefer_smaller=False)
        if "engine_raw" in res:
            e = res["engine_raw"][i]
            fin = e if e is not None else row.get("plain_think")          # None when plain_think runs in another job
            if res["qpred"][i] == "backadj" and e is not None:
                j = dict(res["json"][i] or {})
                try:
                    row["engine_strict"] = backadj_answer([tuple(map(str, x)) for x in j["edges"] if len(x) == 2], str(j.get("treatment", "X")),
                                                          str(j.get("outcome", "Y")), j["adjust1"], j["adjust2"], prefer_smaller=False)
                except Exception:
                    row["engine_strict"] = None
            row.update(qpred=res["qpred"][i], q_ok=res["qpred"][i] == r.query_type, dpred=res["dpred"][i],
                       d_ok=(res["dpred"][i] == row["gold_yes_if"]) if row["gold_yes_if"] and res["dpred"][i] else None,
                       engine_raw=e, answered=e is not None, engine_raw_ok=(e == r.label) if e is not None else None,
                       engine=fin, engine_ok=fin == r.label, trans=res["trans"][i])
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(f"{args.outdir}/cladder3.csv", index=False)
    summ = dict(n=n, model=args.model, split=args.split, native_thinking=has_thinking(lm), stats=stats, **summarize(d))
    summ["stats"]["deadline_skipped"] = DEADLINE["skipped"]
    json.dump(summ, open(f"{args.outdir}/summary.json", "w"), indent=1, default=str)
    _log(json.dumps({k: v for k, v in summ.items() if k != "by_type"}, default=str)[:1500])
    _log("done")


if __name__ == "__main__":
    main()
