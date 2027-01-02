"""Round 82: moving the identification engine into the weights. QLoRA on engine-generated derivations of random causal graphs
(hgcd/synth.py, none isomorphic to a CLADDER graph), evaluated on CLADDER, where every graph is unseen, with no engine and no JSON.

Arms (same synthetic items, same LoRA, same steps and learning rate):
  ans        target = "Answer: yes|no"                         (control: answer supervision, the Round 63 failure mode)
  trace      target = engine derivation + "Answer: yes|no"     (algorithm distillation with an identification step)
  trace_aux  trace plus an auxiliary linear head on the layer-L hidden state at the last prompt token that predicts structural
             facts of the graph (path X to Y, open back-door path, adjustment set is a descendant of X, valid back-door set,
             adjustment needed); loss = LM + lambda * BCE. The head adds hidden*5 parameters and is trained jointly with LoRA.
  python -m hgcd.distill --model Qwen/Qwen3-8B --load_in_4bit --arm trace --outdir out
  smoke (CPU): python -m hgcd.distill --model Qwen/Qwen2.5-0.5B-Instruct --device_map cpu --arm trace_aux --n_train 8 --max_steps 2 --accum 2 --n_eval 4 --max_new 40 --outdir /tmp/d82
"""
from __future__ import annotations

import argparse, gzip, json, math, os, random, time

import numpy as np
import pandas as pd
import torch

from .cladder import load, parse_yes
from .cladder4 import ANS
from .lm import LM
from .selftrain import LORA_TARGETS, _pad, _tok

T0 = time.time()


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


_CACHE = {}
TYPES = None   # restrict the training types (e.g. ['backadj']); set by --backadj_train
V3 = False     # generator v3 wording (compound edge sentences, 4 to 6 nodes); set by --v3


def read_synth(name):
    """The synthetic items are regenerated (seeded, about 10 seconds) so that the notebook carries no data file; results/synth holds the
    copy the Round 82 numbers were produced from, and the md5 of the regenerated set is logged for comparison."""
    if name not in _CACHE:
        from . import synth
        import hashlib
        synth.COMPOUND = V3
        items = synth.generate(*{"train": (4000, 100), "val": (400, 200)}[name], types=TYPES)
        _CACHE[name] = items
        _log(f"synthetic {name}: {len(items)} items, md5 {hashlib.md5(''.join(i['prompt'] for i in items).encode()).hexdigest()[:12]}")
    return _CACHE[name]


def target_of(it, arm):
    if it.get("free"): return it["trace"]            # Round 129: a general conversation, the answer as the model wrote it
    if it.get("open"): return it["trace"]            # a target cut before the reasoning: no answer line, and train() removes the end token
    return f"Answer: {it['label']}" if arm == "ans" else it["trace"].strip() + f"\nAnswer: {it['label']}"


def encode(tok, prompt, it, arm, max_len):
    """Token ids, labels, prompt length and structural facts of one training question. An opening-only target (`open`) stops in the middle of a solution: it keeps its final newline and gets no end token.
    Until 29/12/2026 _tok stripped that newline, so the last trained token was "." where a full solution has ".\\n" (REVIEW.md, the cut token; every run from Round 111 to Round 124)."""
    pt = prompt([{"role": "user", "content": it["prompt"] + ("" if it.get("free") else ANS)}]); n = len(tok(pt, add_special_tokens=False).input_ids)
    if it.get("open"):
        pi, ti = tok(pt, add_special_tokens=False).input_ids, tok(it["trace"].strip() + "\n", add_special_tokens=False).input_ids; ids, lab = (pi + ti)[:max_len], ([-100] * len(pi) + ti)[:max_len]
    else: ids, lab = _tok(tok, pt, target_of(it, arm), max_len)
    return ids, lab, n, it["aux"]


def train(lm: LM, items, a):
    from peft import LoraConfig, get_peft_model
    tok, model, dev = lm.tok, lm.model, lm.device
    cuda = torch.cuda.is_available()
    enc = [encode(tok, lm.prompt, it, a.arm, a.max_len) for it in items]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = model if hasattr(model, "peft_config") else get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    head = None
    if a.arm == "trace_aux":
        hid = pm.get_base_model().config.hidden_size
        head = torch.nn.Linear(hid, 5).to(dev).float()
        params += list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    rng = random.Random(a.seed)
    order = []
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
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pm.train()
    log, alog, step, t0 = [], [], 0, time.time()
    inner = pm.get_base_model()
    L = a.aux_layer if a.aux_layer >= 0 else inner.config.num_hidden_layers // 2
    for k, i in enumerate(order):
        ids, lab, att = _pad([(enc[i][0], enc[i][1])], tok.pad_token_id, dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out = inner.model(input_ids=ids, attention_mask=att, output_hidden_states=head is not None)
            h = out.last_hidden_state
        tgt = lab[:, 1:]
        sel = tgt[0] != -100
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            logits = inner.lm_head(h[0, :-1][sel])
        lm_loss = torch.nn.functional.cross_entropy(logits.float(), tgt[0][sel])
        loss = lm_loss
        if head is not None:
            ax = torch.tensor(enc[i][3], dtype=torch.float32, device=dev)
            m = ax >= 0
            if m.any():
                z = head(out.hidden_states[L][0, enc[i][2] - 1].float())
                aloss = torch.nn.functional.binary_cross_entropy_with_logits(z[m], ax[m])
                loss = lm_loss + a.aux_lambda * aloss
                alog.append(float(aloss.item()))
        log.append(float(lm_loss.item()))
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
                _log(f"  step {step}/{n_steps} lm loss {np.mean(log[-10 * a.accum:]):.4f}" + (f" aux {np.mean(alog[-10 * a.accum:]):.4f}" if alog else "") + f" ({(time.time() - t0) / 60:.1f} min)")
            if (time.time() - T0) / 3600 > a.train_hours:
                _log(f"STOP at train_hours after {step} of {n_steps} steps")
                break
    pm.eval()
    pm.save_pretrained(f"{a.outdir}/adapter")
    if head is not None:
        torch.save(head.state_dict(), f"{a.outdir}/aux_head.pt")
    pm.base_model.model.gradient_checkpointing_disable()
    pm.config.use_cache = True
    lm.model = pm
    pd.Series(log).to_csv(f"{a.outdir}/train_log.csv", index=False)
    return dict(steps=step, planned=n_steps, n_examples=len(enc), minutes=(time.time() - t0) / 60, final_lm_loss=float(np.mean(log[-20:])) if log else None,
                final_aux_loss=float(np.mean(alog[-50:])) if alog else None)


def generate_eval(lm, prompts, a):
    outs = []
    for s in range(0, len(prompts), a.bs):
        outs += lm.generate(prompts[s:s + a.bs], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
        if s == 0:
            _log("first eval batch done")
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arm", choices=["ans", "trace", "trace_aux", "base"], required=True)
    ap.add_argument("--n_train", type=int, default=3000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--aux_lambda", type=float, default=0.3)
    ap.add_argument("--aux_layer", type=int, default=-1)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_hours", type=float, default=4.5)
    ap.add_argument("--n_eval", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=420)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v3", action="store_true"); ap.add_argument("--backadj_train", action="store_true"); ap.add_argument("--only_backadj", action="store_true"); ap.add_argument("--e4a_n", type=int, default=0)
    ap.add_argument("--e4a", default="results/synth/e4a_pairs.jsonl.gz")
    a = ap.parse_args()
    global V3, TYPES
    V3 = a.v3
    TYPES = ["backadj"] if a.backadj_train else None
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    info = {}
    if a.adapter:
        from peft import PeftModel
        lm.model = PeftModel.from_pretrained(lm.model, a.adapter)
        lm.model.eval()
    elif a.arm != "base":
        items = read_synth("train")[:a.n_train]
        _log(f"{a.arm}: {len(items)} synthetic training items")
        info = train(lm, items, a)
        _log(f"trained: {info}")
    max_new = 24 if a.arm == "ans" else a.max_new
    # evaluation 1: CLADDER (all ten graphs unseen), the 1100 items of the Round 74 to 81 set; no engine, no JSON
    from .reader import inputs
    rec = inputs()["llama"]
    full = load("full_v1.5_default.csv")
    full["id"] = full["id"].astype(str)
    q = full.set_index("id").prompt.to_dict()
    meta = full.set_index("id")[["graph_id", "query_type", "story_id", "question_property"]]
    ids = list(rec)
    if a.only_backadj:
        ids = [i for i in ids if meta.loc[i, "query_type"] == "backadj"]
    ids = ids[: a.n_eval or None]
    outs = generate_eval(lm, [lm.prompt([{"role": "user", "content": q[i] + ANS}]) for i in ids], argparse.Namespace(bs=a.bs, max_new=max_new))
    d = pd.DataFrame(dict(id=ids, label=[rec[i][2] for i in ids], pred=[parse_yes(o) for o in outs], raw=[o[:1200] for o in outs])).join(meta, on="id")
    d["ok"] = d.pred == d.label
    d.to_csv(f"{a.outdir}/items_cladder.csv", index=False)
    if a.e4a_n:       # evaluation 1b: edge-swap pairs (E4a), generation with the arm's own format
        from .pairs import get_e4a; pairs = get_e4a(a.e4a)[: a.e4a_n]
        pp = [x["prompt_a"] for x in pairs] + [x["prompt_b"] for x in pairs]
        po = generate_eval(lm, [lm.prompt([{"role": "user", "content": q + ANS}]) for q in pp], argparse.Namespace(bs=a.bs, max_new=max_new))
        pr = [parse_yes(o) for o in po]; n = len(pairs)
        oka = [pr[i] == pairs[i]["label_a"] for i in range(n)]; okb = [pr[n + i] == pairs[i]["label_b"] for i in range(n)]
        pd.DataFrame(dict(id=[x["id"] for x in pairs], graph_id=[x["graph_id"] for x in pairs], story_id=[x["story_id"] for x in pairs], ok_a=oka, ok_b=okb,
                          pair_ok=[x and y for x, y in zip(oka, okb)])).to_csv(f"{a.outdir}/items_e4a.csv", index=False)
        info["e4a"] = dict(n=n, pair_acc=float(np.mean([x and y for x, y in zip(oka, okb)])), orig_acc=float(np.mean(oka)), pert_acc=float(np.mean(okb)))
    # evaluation 2: held-out synthetic items (graphs absent from training)
    val = read_synth("val")
    seen = {i["graph"] for i in read_synth("train")[:a.n_train]}
    val = [v for v in val if v["graph"] not in seen][: a.n_eval or None] if not a.n_eval else val[:a.n_eval]
    vo = generate_eval(lm, [lm.prompt([{"role": "user", "content": v["prompt"] + ANS}]) for v in val], argparse.Namespace(bs=a.bs, max_new=max_new))
    dv = pd.DataFrame(dict(qtype=[v["qtype"] for v in val], label=[v["label"] for v in val], pred=[parse_yes(o) for o in vo], raw=[o[:800] for o in vo]))
    dv["ok"] = dv.pred == dv.label
    dv.to_csv(f"{a.outdir}/items_synth_val.csv", index=False)
    summ = dict(arm=a.arm, train=info, e4a=info.get("e4a"), n_cladder=len(d), cladder_acc=float(d.ok.mean()), cladder_answered=float(d.pred.notna().mean()),
                cladder_by_type=d.groupby("query_type").ok.mean().round(3).to_dict(), cladder_by_graph=d.groupby("graph_id").ok.mean().round(3).to_dict(),
                n_synth_val=len(dv), synth_val_acc=float(dv.ok.mean()), synth_val_by_type=dv.groupby("qtype").ok.mean().round(3).to_dict())
    json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str)
    _log(json.dumps(summ, default=str)[:2500])


if __name__ == "__main__":
    main()
