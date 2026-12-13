"""Round 70 (registered in REVIEW.md): demonstrations written by the model itself, filtered by the engine, in place of the external store.

Arms (Qwen3-8B, one seed):
  s2    translator with two fixed seed demonstrations only
  sg_u  two seeds plus the four demonstrations the model wrote for this item, unfiltered
  sg_f  two seeds plus at most two of the model's own demonstrations that the engine can answer and that agree with the model's own answer
  r2    two seeds plus two random demonstrations of the half-A store (control for the number of demonstrations)
  sg_x  two seeds plus the filtered own demonstrations of another item of the same story (shuffle control)
Generation (the four own demonstrations) is done once and saved verbatim (gen.jsonl.gz); the filter, the variants of the filter and all
statistics run on CPU from the saved files. The model sees only the evaluation question text, never a label or a gold specification.
usage: python -m hgcd.selfgen --model Qwen/Qwen3-8B --set pilot --outdir out --backend vllm --arms s2 sg_u sg_f r2 sg_x --with_baselines
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time

import numpy as np
import pandas as pd

from . import cladder4 as c4
from .cladder import extract_json, load

GEN_INSTR = ("Below are two examples of a causal question with its JSON specification and its answer. Write ONE new question of the same kind as the "
             "final question (same query type and the same kind of graph, but a different story, different variable names and different probabilities), "
             "then give the JSON specification of your new question in the same schema as the examples, and its answer. Reply with a single JSON object "
             "with the keys \"question\" (the full text of your new question), \"spec\" (the specification) and \"answer\" (\"yes\" or \"no\").")


def seed_demos(ret: c4.Retriever, seed: int):
    """Two fixed seed demonstrations from the store: one of rung 2 and one of rung 3, drawn once; they do not depend on the evaluation item."""
    rng = np.random.default_rng(seed)
    out, ids = [], []
    for rung in (2, 3):
        idx = np.where(ret.pool.rung.values == rung)[0]
        i = int(rng.choice(idx))
        out.append((ret.pool.prompt[i], ret.js[i], ret.pool.reasoning[i], ret.pool.label[i]))
        ids.append(int(ret.pool.id[i]))
    return out, ids


def gen_prompt(g, seeds, q: str) -> str:
    ex = "\n\n".join(f"Example {k + 1}\nQuestion: {dq}\nSpecification: {json.dumps(dj)}\nAnswer: {lab}" for k, (dq, dj, _, lab) in enumerate(seeds))
    return g.prompt([{"role": "user", "content": f"{GEN_INSTR}\n\n{ex}\n\nFinal question: {q}"}])


def parse_gen(text: str, q: str):
    """(question, spec, answer) of one generated demonstration, or None. The question must differ from the evaluation question."""
    o = extract_json(text)
    if not isinstance(o, dict):
        return None
    dq, sp, an = o.get("question"), o.get("spec"), str(o.get("answer", "")).strip().lower()
    if not isinstance(dq, str) or len(dq) < 60 or not isinstance(sp, dict) or an not in ("yes", "no") or "query" not in sp:
        return None
    if dq.strip() == q.strip():
        return None
    return dq, sp, an


def engine_ok(sp, an) -> bool:
    try:
        return c4.run_engine(sp) == an
    except Exception:
        return False


def select_filtered(gens, keep: int = 2):
    """gens: list of (question, spec, answer) or None; keep those the engine answers and that agree with the model's own answer."""
    out = [x for x in gens if x is not None and engine_ok(x[1], x[2])]
    return out[:keep]


def as_demo(x):
    return (x[0], x[1], "", x[2])


def translate(g, ev, demos, max_new):
    prompts = [g.prompt(c4.translate_msgs(d, q)) for d, q in zip(demos, ev.prompt)]
    outs = g.generate(prompts, max_new, n=1, temperature=0.0)
    eng, toks, info = [], [], []
    for o in outs:
        t, nt = o[0]
        j = extract_json(t)
        e = c4.run_engine(j)
        eng.append(e)
        toks.append(nt)
        info.append(dict(n_json=int(isinstance(j, dict)), q0=(j or {}).get("query") if isinstance(j, dict) else None, j0=json.dumps(j)[:1500] if j else None))
    return eng, toks, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--set", default="pilot", choices=["pilot", "dev"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--arms", nargs="+", default=["s2", "sg_u", "sg_f", "r2", "sg_x"], choices=["s2", "sg_u", "sg_f", "r2", "sg_x"])
    ap.add_argument("--with_baselines", action="store_true", help="also run B1 (plain CoT) and M1 (retrieved demonstrations) on this set (the pilot has none stored)")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=14336)
    ap.add_argument("--seed", type=int, default=70)
    ap.add_argument("--n_gen", type=int, default=4)
    ap.add_argument("--gen_temp", type=float, default=0.7)
    ap.add_argument("--gen_tokens", type=int, default=1000)
    ap.add_argument("--gen_chunk", type=int, default=100, help="items per generate call of the self-generation step (the watchdog limit is per call)")
    ap.add_argument("--trans_tokens", type=int, default=700)
    ap.add_argument("--nothink_tokens", type=int, default=1500)
    ap.add_argument("--gen_timeout_min", type=float, default=60)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)

    full = load("full_v1.5_default.csv")
    gold, pool = c4.make_sets(full, a.set, a.n)
    gold = gold.iloc[a.shard::a.n_shards].reset_index(drop=True)
    ev = gold[c4.EVAL_COLS].copy()
    assert list(ev.columns) == c4.EVAL_COLS
    ret = c4.Retriever(pool, full)
    st_all = sorted(full.story_id.unique())
    np.random.default_rng(0).shuffle(st_all)
    half_a = set(st_all[:len(st_all) // 2])             # the same half A as in make_sets: the store of the dev set, and disjoint from the pilot stories
    ret_a = ret if a.set == "dev" else c4.Retriever(full[full.story_id.isin(half_a)].reset_index(drop=True), full)
    assert not set(gold.story_id) & set(ret_a.pool.story_id)
    seeds, seed_ids = seed_demos(ret_a, a.seed)
    assert not ({int(x) for x in seed_ids} & set(gold.id))
    c4._log(f"{a.set}: {len(ev)} items, {ev.story_id.nunique()} stories; pool {len(ret.pool)}; seed demonstrations {seed_ids}")
    g = c4.Gen(a.model, a.backend, a.device_map, a.load_in_4bit, a.max_len, a.bs)
    c4.GEN_TIMEOUT_S = int(a.gen_timeout_min * 60)
    res, stats = {}, dict(seed_ids=seed_ids)

    def save():
        d = gold[["id", "story_id", "graph_id", "query_type", "rung", "label"]].copy()
        for k, v in res.items():
            d[k] = v
        d.to_csv(f"{a.outdir}/items.csv", index=False)
        json.dump(stats, open(f"{a.outdir}/stats.json", "w"), indent=1, default=str)
    c4.HANG_HOOK["fn"] = save

    if a.with_baselines:
        ans, tk, nf, _ = c4.reasoned(g, [g.prompt([{"role": "user", "content": q + c4.ANS}]) for q in ev.prompt], a.nothink_tokens, thinking=False)
        res.update(plain_nothink=[x[0] for x in ans], tok_plain_nothink=tk)
        c4._log("B1 done")
        save()
        eng, tk2, info = c4.pipeline(g, ret, ev, 1, 0.0, a.trans_tokens)
        res.update(m1_raw=eng, m1=[e if e is not None else p for e, p in zip(eng, res["plain_nothink"])], tok_m1=[x + y for x, y in zip(tk2, tk)])
        c4._log("M1 done")
        save()

    need_gen = any(x in a.arms for x in ("sg_u", "sg_f", "sg_x"))
    gens = None
    if need_gen:
        prompts = [gen_prompt(g, seeds, q) for q in ev.prompt]
        raw, gens, toks = [], [], []
        gz = f"{a.outdir}/gen.jsonl.gz"
        if os.path.exists(gz):
            os.remove(gz)
        for st in range(0, len(prompts), a.gen_chunk):
            outs = g.generate(prompts[st:st + a.gen_chunk], a.gen_tokens, n=a.n_gen, temperature=a.gen_temp)
            with gzip.open(gz, "at") as f:
                for i, o in zip(gold.id[st:st + a.gen_chunk], outs):
                    f.write(json.dumps(dict(id=int(i), raw=[t for t, _ in o])) + "\n")
            raw += [[t for t, _ in o] for o in outs]
            toks += [sum(nt for _, nt in o) for o in outs]
            c4._log(f"own demonstrations: {min(st + a.gen_chunk, len(prompts))} of {len(prompts)} items written")
        gens = [[parse_gen(t, q) for t in r] for r, q in zip(raw, ev.prompt)]
        res["tok_gen"] = toks
        stats["gen_parsed"] = float(np.mean([x is not None for gg in gens for x in gg]))
        stats["gen_engine_ok"] = float(np.mean([x is not None and engine_ok(x[1], x[2]) for gg in gens for x in gg]))
        stats["gen_type_match"] = float(np.mean([x is not None and x[1].get("query") == t for gg, t in zip(gens, gold.query_type) for x in gg]))
        c4._log(f"own demonstrations written: parsed {100 * stats['gen_parsed']:.1f}%, engine agrees {100 * stats['gen_engine_ok']:.1f}%, type match {100 * stats['gen_type_match']:.1f}%")
        save()

    rng = np.random.default_rng(a.seed + 1)
    n = len(ev)
    sel = [select_filtered(gg) for gg in gens] if gens is not None else None
    if sel is not None:
        res["n_filtered"] = [len(s) for s in sel]
    demos = {}
    demos["s2"] = [list(seeds) for _ in range(n)]
    if gens is not None:
        demos["sg_u"] = [list(seeds) + [as_demo(x) for x in gg if x is not None] for gg in gens]
        demos["sg_f"] = [list(seeds) + [as_demo(x) for x in s] for s in sel]
        story = gold.story_id.values
        other = []
        for i in range(n):
            cand = [k for k in range(n) if k != i and story[k] == story[i] and sel[k]]
            k = int(rng.choice(cand)) if cand else None
            other.append(list(seeds) + ([as_demo(x) for x in sel[k]] if k is not None else []))
        demos["sg_x"] = other
    rand = []
    for i in range(n):
        idx = rng.choice(len(ret_a.pool), 2, replace=False)
        rand.append(list(seeds) + [(ret_a.pool.prompt[int(j)], ret_a.js[int(j)], ret_a.pool.reasoning[int(j)], ret_a.pool.label[int(j)]) for j in idx])
    demos["r2"] = rand
    fb = res.get("plain_nothink")
    for arm in a.arms:
        eng, tk, info = translate(g, ev, demos[arm], a.trans_tokens)
        res[arm + "_raw"] = eng
        res["tok_" + arm] = tk
        res[arm + "_info"] = [json.dumps(x) for x in info]
        if fb is not None:
            res[arm] = [e if e is not None else p for e, p in zip(eng, fb)]
        stats[arm + "_answered"] = float(np.mean([e is not None for e in eng]))
        stats[arm + "_qtype_ok"] = float(np.mean([x["q0"] == t for x, t in zip(info, gold.query_type)]))
        c4._log(f"{arm} done: engine answered {100 * stats[arm + '_answered']:.1f}%, query type read {100 * stats[arm + '_qtype_ok']:.1f}%")
        save()
    c4._log("done")


if __name__ == "__main__":
    main()
