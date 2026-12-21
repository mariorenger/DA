"""Round 105: a structure reader trained with guaranteed-faithful syntactic renderings (augmentation) against the same training on the original wording only.

The prompted reader loses 23 to 28 points (Llama) on effect-first statements ("B is directly affected by A and C", Round 104) and 9 to 34 points on free rewritings
(Round 102). Here the reader is a LoRA model (QLoRA, zero-shot format prompt, target = the structure text) trained on 1200 generator-v3 back-door questions.
Arm aug: every training question is rendered in one syntax drawn from {original, chain, changes}; arm noaug: all in the original wording (same items, same steps).
Held out (never rendered in training): passive ("is directly affected by") and depends ("is causally driven by"). Evaluation: E4a pairs 500 to 619 in the five syntaxes
(pair accuracy; the rule applied to the written structure), and the free rewritings of Round 102 (Llama-written "L", Qwen3-14B-written "Q"; never seen in training).
  smoke (CPU): python -m hgcd.synaug --tiny --arm aug --n_train 8 --max_steps 2 --accum 2 --n_pairs 2 --outdir /tmp/sa
"""
from __future__ import annotations

import argparse, json, math, os, random, time

import numpy as np
import torch

from .pairs import parse_backadj
from .syntax import VARIANTS, render_variant, has_chain
from .specread import FMT, answer_of, parse_spec, spec_text

T0 = time.time()
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEEN = ["orig", "chain", "changes"]; HELD = ["passive", "depends"]   # arm aug2 moves passive into the training mix, depends stays held out


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def _tok(tok, p, t, max_len):
    pi = tok(p, add_special_tokens=False).input_ids; ti = tok(t.strip() + tok.eos_token, add_special_tokens=False).input_ids
    return (pi + ti)[:max_len], ([-100] * len(pi) + ti)[:max_len]


def _pad(batch, pad_id, dev):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long); lab = torch.full((len(batch), L), -100, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def render(prompt, syn):
    d = parse_backadj(prompt)
    return prompt if syn == "orig" else render_variant(d, d["edges"], syn)


def run(a):
    from peft import LoraConfig, get_peft_model
    from .lm import LM
    from .e4a_slice import pairs as slice_pairs
    from .synaug_data import data
    D = data(); pairs = slice_pairs()[:a.n_pairs]; n = len(pairs)
    if a.tiny:
        from transformers import AutoTokenizer
        lm = LM("Qwen/Qwen2.5-0.5B-Instruct", device_map="cpu")
    else:
        lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    tok, dev = lm.tok, lm.device
    user = lambda q: f"{FMT}\n\nQuestion: {q}"
    rng = random.Random(a.seed); data_tr = []
    for p in D["train"][:a.n_train]:
        syn = rng.choice(SEEN) if a.arm == "aug" else rng.choice(SEEN + ["passive"]) if a.arm == "aug2" else "orig"
        data_tr.append(_tok(tok, lm.prompt([{"role": "user", "content": user(render(p, syn))}]), spec_text(parse_backadj(p)), a.max_len))
    model = lm.model; model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    order = []
    for ep in range(a.epochs):
        o = list(range(len(data_tr))); random.Random(a.seed + 1 + ep).shuffle(o); order += o
    n_steps = math.ceil(len(order) / a.accum)
    if a.max_steps:
        n_steps = min(n_steps, a.max_steps); order = order[:n_steps * a.accum]
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    cuda = torch.cuda.is_available() and not a.tiny
    scaler = torch.amp.GradScaler("cuda", enabled=cuda); inner = pm.get_base_model(); pm.train(); log, step, t0 = [], 0, time.time()
    for k, i in enumerate(order):
        ids, lab, att = _pad([data_tr[i]], tok.pad_token_id, dev)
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
    _log(f"trained: {info}")
    # evaluation
    sets = {}
    for syn in SEEN + HELD:
        sets[syn] = [(p["prompt_a"] if syn == "orig" else render(p["prompt_a"], syn)) for p in pairs] + [(p["prompt_b"] if syn == "orig" else render(p["prompt_b"], syn)) for p in pairs]
    sets["free_L"] = D["L_a"][:n] + D["L_b"][:n]; sets["free_Q"] = D["Q_a"][:n] + D["Q_b"][:n]
    res = dict(arm=a.arm, model=a.model, train=info, n_pairs=n, sets={})
    chain_flag = [has_chain(parse_backadj(p["prompt_a"])) and has_chain(parse_backadj(p["prompt_b"])) for p in pairs]
    for nm, texts in sets.items():
        outs = []
        for s in range(0, len(texts), a.bs):
            outs += lm.generate([lm.prompt([{"role": "user", "content": user(q)}]) for q in texts[s:s + a.bs]], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
        ans = [answer_of(parse_spec(o)) for o in outs]
        ok = [bool(ans[i] == pairs[i]["label_a"] and ans[n + i] == pairs[i]["label_b"]) for i in range(n)]
        gold_e = [set(parse_backadj(p["prompt_a"])["edges"]) for p in pairs] + [set(parse_backadj(p["prompt_b"])["edges"]) for p in pairs]
        edges_ok = [(lambda sp: sp is not None and set(sp["edges"]) == g)(parse_spec(o)) for o, g in zip(outs, gold_e)]
        res["sets"][nm] = dict(pair_ok=ok, has_chain=chain_flag, edges_exact=float(np.mean(edges_ok)), raw=[o[:260] for o in outs])
        _log(f"{nm:8s} pair acc {100 * np.mean(ok):.1f}  edge-set exact {100 * np.mean(edges_ok):.1f}")
        json.dump(res, open(f"{a.outdir}/summary.json", "w"))
    _log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--outdir", required=True); ap.add_argument("--arm", choices=["aug", "aug2", "noaug"], required=True)
    ap.add_argument("--n_train", type=int, default=1200); ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--train_hours", type=float, default=2.2)
    ap.add_argument("--n_pairs", type=int, default=120); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--max_new", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1); run(a)


if __name__ == "__main__":
    main()
