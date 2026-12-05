"""Round 61 stage 2 (conditional, see REVIEW.md Round 61 and docs/survey/phase2/EVAL_1.md 2.3): a QLoRA-trained translator
from causal questions to the engine's formal JSON, against end-to-end SFT on the gold reasoning with the same items.

  data   training items: the Round 61 demonstration pool (stories outside half A, any question_property), optionally
         without the held-out graphs; evaluation: the Round 61 report set R (anticommonsense, half A), so train and test
         share no story. Held-out graphs are reported separately (in-distribution versus unseen graph).
  arms   trans: prompt = INSTR3 + question, target = gold JSON (hgcd.cladder4.demo_json4), test = greedy JSON -> engine4;
         e2e:   prompt = question + step-by-step instruction, target = gold reasoning + "Answer: yes|no", test = greedy answer.
  Both arms: same items, same LoRA rank, same steps and learning rate.

    python -m hgcd.cltrain --model Qwen/Qwen3-8B --load_in_4bit --arm trans --outdir out
    smoke (CPU, code check only): python -m hgcd.cltrain --model Qwen/Qwen2.5-0.5B-Instruct --device_map cpu --arm trans \
        --n_train 8 --max_steps 2 --accum 2 --n_eval 4 --max_new 48 --outdir /tmp/clt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from .cladder import extract_json, load, parse_yes, threshold
from .cladder3 import INSTR3
from .cladder4 import ANS, EVAL_COLS, demo_json4, make_sets, run_engine
from .lm import LM
from .selftrain import LORA_TARGETS, _pad, _seq_logp, _tok

T0 = time.time()


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def build_train(full, pool, arm, n, heldout, seed=0):
    p = pool[~pool.graph_id.isin(heldout)] if heldout else pool
    p = p.sample(frac=1.0, random_state=seed)
    rows = []
    for r in p.itertuples():
        j = demo_json4(r, full)
        if j is None:
            continue
        if arm == "trans":
            rows.append((INSTR3 + "\n\n" + r.prompt, json.dumps(j)))
        else:
            rows.append((r.prompt + ANS, str(r.reasoning).strip() + f"\nAnswer: {r.label}"))
        if len(rows) >= n:
            break
    return rows


def train(lm: LM, rows, a):
    from peft import LoraConfig, get_peft_model
    tok, model, dev = lm.tok, lm.model, lm.device
    cuda = torch.cuda.is_available()
    enc = [_tok(tok, lm.prompt([{"role": "user", "content": q}]), t, a.max_len) for q, t in rows]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                                          target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    order = []
    rng = random.Random(a.seed)
    for _ in range(math.ceil(a.epochs)):
        o = list(range(len(enc)))
        rng.shuffle(o)
        order += o
    order = order[:int(round(len(enc) * a.epochs))]
    n_steps = math.ceil(len(order) / a.accum)
    if a.max_steps:
        n_steps = min(n_steps, a.max_steps)
        order = order[:n_steps * a.accum]
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pm.train()
    log, step, t0 = [], 0, time.time()
    for k, i in enumerate(order):
        ids, lab, att = _pad([enc[i]], tok.pad_token_id, dev)
        s, c = _seq_logp(pm, ids, lab, att, cuda)
        loss = -s[0] / c[0]
        log.append(float(loss.item()))
        scaler.scale(loss / a.accum).backward()
        if (k + 1) % a.accum == 0 or k + 1 == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 10 == 0 or step == n_steps:
                _log(f"  step {step}/{n_steps} loss {np.mean(log[-10 * a.accum:]):.4f} ({(time.time() - t0) / 60:.1f} min)")
            if (time.time() - T0) / 3600 > a.train_hours:
                _log(f"STOP at train_hours after {step} of {n_steps} steps")
                break
    pm.eval()
    pm.save_pretrained(f"{a.outdir}/adapter")
    pm.base_model.model.gradient_checkpointing_disable()
    pm.config.use_cache = True
    lm.model = pm
    pd.Series(log).to_csv(f"{a.outdir}/train_log.csv", index=False)
    return dict(steps=step, planned=n_steps, n_examples=len(enc), minutes=(time.time() - t0) / 60,
                final_loss=float(np.mean(log[-20:])) if log else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arm", choices=["trans", "e2e"], required=True)
    ap.add_argument("--heldout", nargs="*", default=["IV", "frontdoor", "diamondcut"])
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_hours", type=float, default=4.0)
    ap.add_argument("--n_eval", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=700)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--adapter", default=None, help="evaluate an existing adapter (skip training)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    full = load("full_v1.5_default.csv")
    gold, pool = make_sets(full, "report", a.n_eval)
    ev = gold[EVAL_COLS].copy()
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    info = {}
    if a.adapter:
        from peft import PeftModel
        lm.model = PeftModel.from_pretrained(lm.model, a.adapter)
        lm.model.eval()
    else:
        rows = build_train(full, pool, a.arm, a.n_train, a.heldout, a.seed)
        _log(f"{a.arm}: {len(rows)} training items (held-out graphs {a.heldout})")
        info = train(lm, rows, a)
        _log(f"trained: {info}")
    if a.arm == "trans":
        prompts = [lm.prompt([{"role": "user", "content": INSTR3 + "\n\n" + q}]) for q in ev.prompt]
    else:
        prompts = [lm.prompt([{"role": "user", "content": q + ANS}]) for q in ev.prompt]
    outs = []
    for s in range(0, len(prompts), a.bs):
        outs += lm.generate(prompts[s:s + a.bs], max_new_tokens=a.max_new, batch_size=a.bs, stop="<|im_end|>")
        if s == 0:
            _log("first eval batch done")
    if a.arm == "trans":
        pred = [run_engine(extract_json(o)) for o in outs]
    else:
        pred = [parse_yes(o) for o in outs]
    d = gold[["id", "story_id", "graph_id", "query_type", "rung", "label"]].copy()
    d["pred"], d["raw"] = pred, [o[:1500] for o in outs]
    d["ok"] = d.pred == d.label
    d["heldout_graph"] = d.graph_id.isin(a.heldout)
    d.to_csv(f"{a.outdir}/items.csv", index=False)
    summ = dict(arm=a.arm, n=len(d), train=info, answered=float(d.pred.notna().mean()), acc=float(d.ok.mean()),
                acc_in_graph=float(d.ok[~d.heldout_graph].mean()) if (~d.heldout_graph).any() else None,
                acc_heldout_graph=float(d.ok[d.heldout_graph].mean()) if d.heldout_graph.any() else None,
                acc_when_answered=float(d.ok[d.pred.notna()].mean()) if d.pred.notna().any() else None,
                by_type=d.groupby("query_type").ok.mean().round(3).to_dict())
    json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str)
    _log(json.dumps(summ, default=str)[:2000])


if __name__ == "__main__":
    main()
