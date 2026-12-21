"""Round 102: free-text rewording of the E4a edge-swap pairs by another LLM, then the prompted structure reader on the rewritten texts.

Why. The reader of Rounds 85 to 101 saw questions in the CLADDER wording or in three wordings written by rules of our own (Round 90). The reviewer's objection is
that the reader copies a surface template. Here a language model rewrites each question freely (another style, another sentence order, another sentence structure);
the rewriting is checked against the known edge list by a judge of the other family (yes/no per edge, scored on the original text first, so the judge's own error is
known); then the reader answers on the rewritten text with the same four demonstrations as before. Gold labels do not change: the structure is unchanged by construction,
and the faithfulness flag marks the pairs where the rewriting is judged to have kept every relation.

Stages, one process per GPU on a shard of the pairs (models are loaded one after the other, 4-bit):
  1 Llama-3.1-8B writes the texts "L"                          2 Qwen3-14B writes the texts "Q", judges "L" and the originals
  3 Llama-3.1-8B judges "Q" and the originals, reads "L", "Q" and the originals      4 Qwen3-8B reads "L", "Q" and the originals
Everything raw is saved (texts, judge answers, reader outputs); tools/analyze_r102.py aggregates on the CPU.
  smoke (CPU): python -m hgcd.rewrite --outdir /tmp/rw --n_pairs 2 --model_llama Qwen/Qwen2.5-0.5B-Instruct --model_q14 Qwen/Qwen2.5-0.5B-Instruct --model_q8 Qwen/Qwen2.5-0.5B-Instruct --no_4bit
"""
from __future__ import annotations

import argparse, gc, json, os, re, time

import torch

from .lm import LM
from .pairs import parse_backadj
from .specread import FMT, answer_of, parse_spec, spec_text

T0 = time.time()
STYLES = ["a short news report", "a formal research report", "an informal message between two colleagues"]
WRITE = ("Rewrite the question below in your own words. Use the tone of {style} and change the sentence structure and the order of the statements as much as you like. "
         "Keep every factor name exactly as written in the question. State exactly the same direct cause-effect relationships between the factors, no more and no fewer, "
         "each with the same direction. Keep the same two methods (Method 1 and Method 2) and the same final question about whether Method 1 is more correct than Method 2. "
         "Do not add commentary. Output only the rewritten question.\n\nQuestion: {q}")
JUDGE = "Text: {t}\n\nAccording to this text alone, does {a} have a direct effect on {b}? Answer with one word, yes or no."


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def _free(lm):
    del lm.model; del lm; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load(name, a):
    return LM(name, device_map=a.device_map, load_in_4bit=not a.no_4bit)


def phrase(d, k, d2=None):
    for dd in (d, d2):
        if dd is None:
            continue
        if k in dd["phrase_t"]:
            return dd["phrase_t"][k]
        if k in dd["phrase_s"]:
            return dd["phrase_s"][k][0].lower() + dd["phrase_s"][k][1:]
    return k


def judge_queries(d, own_edges, other_edges):
    """(a, b, expected) triples for one text: every own edge (yes), its reverse (no), and every edge of the partner text that this text lacks (no)."""
    own = set(own_edges); q = []
    for a, b in dict.fromkeys(own_edges):
        q.append((a, b, "yes"))
    for a, b in dict.fromkeys(own_edges):
        if (b, a) not in own:
            q.append((b, a, "no"))
    for a, b in dict.fromkeys(other_edges):
        if (a, b) not in own and (a, b, "no") not in q:
            q.append((a, b, "no"))
    return q


def write_texts(lm, prompts, a):
    ins = [lm.prompt([{"role": "user", "content": WRITE.format(style=STYLES[i % 3], q=q)}]) for i, q in enumerate(prompts)]
    outs = []
    for s in range(0, len(ins), a.bs):
        outs += lm.generate(ins[s:s + a.bs], max_new_tokens=a.max_write, batch_size=a.bs, stop=lm.tok.eos_token)
        if s % (a.bs * 5) == 0:
            _log(f"  write {s}/{len(ins)}")
    clean = lambda t: re.sub(r"^\s*(rewritten question|question)\s*:\s*", "", t.strip(), flags=re.I).strip()
    return [clean(t) for t in outs]


def run_judge(lm, texts, queries, a):
    """texts[i] with queries[i] = [(A, B, expected phrase pair)...]; returns, per text, the list of the judge's raw answers."""
    flat = [(i, j) for i, qs in enumerate(queries) for j in range(len(qs))]
    prompts = [lm.prompt([{"role": "user", "content": JUDGE.format(t=texts[i], a=queries[i][j][0], b=queries[i][j][1])}]) for i, j in flat]
    outs = []
    for s in range(0, len(prompts), a.jbs):
        outs += lm.generate(prompts[s:s + a.jbs], max_new_tokens=3, batch_size=a.jbs, stop=lm.tok.eos_token)
        if s % (a.jbs * 20) == 0:
            _log(f"  judge {s}/{len(prompts)}")
    res = [[None] * len(qs) for qs in queries]
    for (i, j), o in zip(flat, outs):
        res[i][j] = "yes" if o.strip().lower().startswith("yes") else "no"
    return res


def reader_build(lm, a):
    from .e4a_slice import DEMOS
    user = lambda q: f"{FMT}\n\nQuestion: {q}"
    turns = []
    for p in DEMOS:
        turns += [{"role": "user", "content": user(p)}, {"role": "assistant", "content": spec_text(parse_backadj(p))}]
    return lambda q: lm.prompt(turns + [{"role": "user", "content": user(q)}])


def read_texts(lm, texts, a):
    build = reader_build(lm, a); outs = []
    for s in range(0, len(texts), a.bs):
        outs += lm.generate([build(q) for q in texts[s:s + a.bs]], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
        if s % (a.bs * 10) == 0:
            _log(f"  read {s}/{len(texts)}")
    return [dict(answer=answer_of(parse_spec(o)), raw=o[:300]) for o in outs]


def save(a, name, obj):
    json.dump(obj, open(f"{a.outdir}/{name}.json", "w"), indent=0)


def run(a):
    if a.pair_offset == 500 and a.n_pairs <= 120 and not a.full_e4a:
        from .e4a_slice import pairs as _slice
        pairs = _slice()[:a.n_pairs]                  # the 120 dev pairs shipped inside the notebook (no data files there)
    else:
        from .pairs import get_e4a
        pairs = get_e4a()[a.pair_offset:a.pair_offset + a.n_pairs]
    pairs = pairs[a.shard::a.n_shards]
    n = len(pairs); _log(f"shard {a.shard}/{a.n_shards}: {n} pairs")
    orig = [p["prompt_a"] for p in pairs] + [p["prompt_b"] for p in pairs]      # first n are the a-texts, last n the b-texts
    meta = [dict(id=p["id"], graph_id=p["graph_id"], story_id=p["story_id"], kind=p["kind"], label_a=p["label_a"], label_b=p["label_b"]) for p in pairs]
    save(a, "meta", meta)
    # the judge queries of every text come from its own edge list and its partner's (the pair differs by one edge)
    ds = [parse_backadj(q) for q in orig]
    own = [d["edges"] for d in ds]; other = own[n:] + own[:n]
    dsp = ds[n:] + ds[:n]
    queries = [[(phrase(d, x, dp), phrase(d, y, dp), e) for x, y, e in judge_queries(d, oe, pe)] for d, dp, oe, pe in zip(ds, dsp, own, other)]
    # stage 1: Llama writes L
    lm = _load(a.model_llama, a); _log("stage 1: Llama writes")
    L = write_texts(lm, orig, a); save(a, "texts_L", L); _free(lm)
    # stage 2: Qwen3-14B writes Q, judges L and the originals
    lm = _load(a.model_q14, a); _log("stage 2: Qwen3-14B writes and judges")
    Q = write_texts(lm, orig, a); save(a, "texts_Q", Q)
    save(a, "judge_q14_on_L", run_judge(lm, L, queries, a))
    save(a, "judge_q14_on_orig", run_judge(lm, orig, queries, a)); _free(lm)
    save(a, "queries", queries)
    # stage 3: Llama judges Q and the originals, reads L, Q and the originals
    lm = _load(a.model_llama, a); _log("stage 3: Llama judges and reads")
    save(a, "judge_llama_on_Q", run_judge(lm, Q, queries, a))
    save(a, "judge_llama_on_orig", run_judge(lm, orig, queries, a))
    for nm, tx in (("L", L), ("Q", Q), ("orig", orig)):
        save(a, f"read_llama_{nm}", read_texts(lm, tx, a))
    _free(lm)
    # stage 4: Qwen3-8B reads L, Q and the originals
    lm = _load(a.model_q8, a); _log("stage 4: Qwen3-8B reads")
    for nm, tx in (("L", L), ("Q", Q), ("orig", orig)):
        save(a, f"read_q8_{nm}", read_texts(lm, tx, a))
    _free(lm); _log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")   # unused, the notebook driver always passes one
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model_llama", default="NousResearch/Meta-Llama-3.1-8B-Instruct"); ap.add_argument("--model_q14", default="Qwen/Qwen3-14B"); ap.add_argument("--model_q8", default="Qwen/Qwen3-8B")
    ap.add_argument("--n_pairs", type=int, default=120); ap.add_argument("--pair_offset", type=int, default=500); ap.add_argument("--n_shards", type=int, default=1); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--jbs", type=int, default=16); ap.add_argument("--max_write", type=int, default=420); ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--no_4bit", action="store_true"); ap.add_argument("--full_e4a", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1); run(a)


if __name__ == "__main__":
    main()
