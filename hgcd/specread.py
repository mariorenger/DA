"""Round 85, pilot C (direction 1b): a structure-only reader. The model writes the structure of a back-door question (treatment, outcome, edges, the
variable each method adjusts for); the engine (the back-door rule) computes the answer. Arms: ft (LoRA on generator-v3 questions, zero-shot prompt) and
prompted (base model, four generator-v3 demonstrations as chat turns, the baseline that replaces the Round 74 retrieved demonstrations).
Metrics on CLADDER backadj questions (no CLADDER text in training): exact structure, exact edge set, engine answer correct; and on E4a edge-swap pairs.
  smoke (CPU, random init): python -m hgcd.specread --tiny --arm ft --n_train 6 --max_steps 2 --accum 2 --n_eval 4 --outdir /tmp/sr
"""
from __future__ import annotations

import argparse, gzip, json, math, os, random, re, time

import numpy as np
import pandas as pd
import torch

from .cladder import load
from .pairs import _strip, label_of, parse_backadj

T0 = time.time()
FMT = ("Read the question and write only its structure, in this format:\ntreatment: <variable>\noutcome: <variable>\nedges: <cause>-><effect>, ...\n"
       "method 1: <adjust for VARIABLE | no adjustment>\nmethod 2: <adjust for VARIABLE | no adjustment>")


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def spec_text(d):
    e = ", ".join(f"{a}->{b}" for a, b in dict.fromkeys(d["edges"]))
    m = lambda z: "no adjustment" if z is None else f"adjust for {z}"
    return f"treatment: {d['x']}\noutcome: {d['y']}\nedges: {e}\nmethod 1: {m(d['z1'])}\nmethod 2: {m(d['z2'])}"


def parse_spec(t):
    try:
        g = lambda k: re.search(rf"^{k}: (.*)$", t, re.M).group(1).strip().lower()
        edges = []
        for p in g("edges").split(","):
            if "->" in p:
                a, b = p.split("->"); edges.append((_strip(a), _strip(b)))
        z = lambda s: None if s.startswith("no adjustment") else _strip(s.replace("adjust for", "", 1))
        return dict(x=_strip(g("treatment")), y=_strip(g("outcome")), edges=edges, z1=z(g("method 1")), z2=z(g("method 2")))
    except Exception:
        return None


def answer_of(sp):
    if sp is None or sp["x"] == sp["y"]:
        return None
    try:
        return label_of(sp["edges"], sp["x"], sp["y"], sp["z1"], sp["z2"])
    except Exception:
        return None


def same(sp, d):
    return sp is not None and sp["x"] == d["x"] and sp["y"] == d["y"] and set(sp["edges"]) == set(d["edges"]) and sp["z1"] == d["z1"] and sp["z2"] == d["z2"]


def run(a):
    from peft import LoraConfig, get_peft_model
    from .lm import LM
    from .selftrain import LORA_TARGETS, _pad, _tok
    from . import synth
    if a.tiny:
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
        lm = LM.__new__(LM); lm.tok = tok; lm.model = Qwen2ForCausalLM(cfg); lm.device = torch.device("cpu")
        lm.prompt = lambda m, assistant_prefix="", thinking=False: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + assistant_prefix
        lm.generate = lambda prompts, max_new_tokens=8, batch_size=4, stop=None, **k: ["treatment: a\noutcome: b\nedges: a->b\nmethod 1: no adjustment\nmethod 2: no adjustment"] * len(prompts)
    else:
        lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    tok, dev = lm.tok, lm.device
    synth.COMPOUND = True
    items = synth.generate(a.n_train + 8, 500 + a.data_seed, types=["backadj"])
    demos, items = items[:4], items[4:][:a.n_train]
    par = lambda it: parse_backadj(it["prompt"])
    user = lambda q: f"{FMT}\n\nQuestion: {q}"
    info = {}
    if a.arm == "ft":
        pm = None
        data = []
        for it in items:
            d = par(it)
            if d is None:
                continue
            pt = lm.prompt([{"role": "user", "content": user(it["prompt"])}])
            data.append(_tok(tok, pt, spec_text(d), a.max_len))
        model = lm.model; model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
        pm = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        params = [p for p in pm.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        rng = random.Random(a.seed); order = list(range(len(data))); rng.shuffle(order)
        n_steps = math.ceil(len(order) / a.accum)
        if a.max_steps:
            n_steps = min(n_steps, a.max_steps); order = order[:n_steps * a.accum]
        warm = max(1, int(0.05 * n_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
        cuda = torch.cuda.is_available() and not a.tiny
        scaler = torch.amp.GradScaler("cuda", enabled=cuda); inner = pm.get_base_model(); pm.train(); log, step, t0 = [], 0, time.time()
        for k, i in enumerate(order):
            ids, lab, att = _pad([data[i]], tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
                tgt = lab[:, 1:]; sel = tgt[0] != -100; logits = inner.lm_head(h[0, :-1][sel])
            loss = torch.nn.functional.cross_entropy(logits.float(), tgt[0][sel]); log.append(float(loss.item())); scaler.scale(loss / a.accum).backward()
            if (k + 1) % a.accum == 0 or k + 1 == len(order):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                if step % 10 == 0 or step == n_steps:
                    _log(f"  step {step}/{n_steps} loss {np.mean(log[-10 * a.accum:]):.4f} ({(time.time() - t0) / 60:.1f} min)")
            if (time.time() - T0) / 3600 > a.train_hours:
                _log("STOP at train_hours"); break
        pm.eval(); pm.base_model.model.gradient_checkpointing_disable(); pm.config.use_cache = True; lm.model = pm
        info = dict(steps=step, planned=n_steps, minutes=(time.time() - t0) / 60, final_loss=float(np.mean(log[-20:])))
        build = lambda q: lm.prompt([{"role": "user", "content": user(q)}])
    else:
        turns = []
        for it in demos:
            turns += [{"role": "user", "content": user(it["prompt"])}, {"role": "assistant", "content": spec_text(par(it))}]
        build = lambda q: lm.prompt(turns + [{"role": "user", "content": user(q)}])
    # evaluation
    full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str)
    b = full[full.query_type == "backadj"].sample(frac=1.0, random_state=0).head(a.n_eval or None)
    gold = [par(dict(prompt=r.prompt)) for r in b.itertuples()]
    outs = []
    for s in range(0, len(b), a.bs):
        outs += lm.generate([build(r.prompt) for r in b.iloc[s:s + a.bs].itertuples()], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
    sp = [parse_spec(o) for o in outs]; ans = [answer_of(x) for x in sp]
    d = pd.DataFrame(dict(id=b.id.values, graph_id=b.graph_id.values, story_id=b.story_id.values, label=b.label.values, answer=ans,
                          spec_ok=[same(x, g) for x, g in zip(sp, gold)], edges_ok=[x is not None and set(x["edges"]) == set(g["edges"]) for x, g in zip(sp, gold)],
                          parsed=[x is not None for x in sp], raw=[o[:300] for o in outs]))
    d["ok"] = d.answer == d.label; d.to_csv(f"{a.outdir}/items_cladder.csv", index=False)
    res = dict(arm=a.arm, train=info, n=len(d), parsed=float(d.parsed.mean()), spec_exact=float(d.spec_ok.mean()), edges_exact=float(d.edges_ok.mean()), engine_answer_acc=float(d.ok.mean()),
               by_graph_edges=d.groupby("graph_id").edges_ok.mean().round(3).to_dict(), by_graph_acc=d.groupby("graph_id").ok.mean().round(3).to_dict())
    if not a.tiny and a.e4a_n:
        from .pairs import get_e4a, get_e4p; pairs = (get_e4p() if a.e4p else get_e4a(a.e4a))[a.pair_offset:a.pair_offset + a.e4a_n]
        pr = [p["prompt_a"] for p in pairs] + [p["prompt_b"] for p in pairs]
        po = []
        for s in range(0, len(pr), a.bs):
            po += lm.generate([build(q) for q in pr[s:s + a.bs]], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
        pa = [answer_of(parse_spec(o)) for o in po]; n = len(pairs)
        okp = [(pa[i] == pairs[i]["label_a"]) and (pa[n + i] == pairs[i]["label_b"]) for i in range(n)]
        res.update(e4a_n=n, e4a_pair_acc=float(np.mean(okp)), e4a_orig_acc=float(np.mean([pa[i] == pairs[i]["label_a"] for i in range(n)])), e4a_pert_acc=float(np.mean([pa[n + i] == pairs[i]["label_b"] for i in range(n)])))
        pd.DataFrame(dict(id=[p["id"] for p in pairs], graph_id=[p["graph_id"] for p in pairs], story_id=[p["story_id"] for p in pairs], variant=[p.get("variant", -1) for p in pairs], pair_ok=okp)).to_csv(f"{a.outdir}/items_e4a.csv", index=False)
    json.dump(res, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str); _log(json.dumps(res, default=str)[:2500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--outdir", required=True); ap.add_argument("--arm", choices=["ft", "prompted"], required=True)
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16); ap.add_argument("--max_len", type=int, default=1024); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_hours", type=float, default=2.0); ap.add_argument("--n_eval", type=int, default=600); ap.add_argument("--e4a_n", type=int, default=300)
    ap.add_argument("--e4a", default="results/synth/e4a_pairs.jsonl.gz"); ap.add_argument("--max_new", type=int, default=140); ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair_offset", type=int, default=0); ap.add_argument("--e4p", action="store_true"); ap.add_argument("--data_seed", type=int, default=0); ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1); run(a)


if __name__ == "__main__":
    main()
