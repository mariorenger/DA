"""Round 58 (direction B): train a model above 7B on its OWN sampled chains, then measure accuracy and the exact
causal role of the chain after training.

Labels come from gold final answers only. No parser, verifier or teacher enters training; the GSM8K equation parser of
hgcd/gsmprop.py is used only in the evaluation (exact implied answers of do-interventions).

Arms (one LoRA adapter each on the same 4-bit base; the adapter is never merged into the NF4 weights):
  base   the instruct model, adapter absent
  rft    rejection-sampling SFT: NLL on the distinct correct own chains of the questions the model solves SOMETIMES
  dpo    DPO + NLL on chosen (Iterative RPO style) on pairs (correct own chain, wrong own chain with a parsed answer)
         of the same questions; reference log-probs computed once before the adapter is attached
Evaluation:
  eval   greedy accuracy on GSM-Plus numeric variants (hgcd.probedetect.load_gsmplus, seed --eval_seed)
  prop   continuation of the SAME intervened and intact prefixes of the BASE model's GSM8K-test chains
         (gsmprop.jobs_for_chain / gsmprop.run_arm), so propagate / repair / other are paired across arms

Stages (several per process, in order): sample, propjobs, train, eval, prop, analyze. Shards split items as items[shard::n];
every eval or prop of every arm must use the same --n_shards and --bs so that greedy batches are identical.

    python -m hgcd.selftrain --model Qwen/Qwen3-8B --load_in_4bit --outdir out --stages sample propjobs eval prop --tag base
    python -m hgcd.selftrain --model Qwen/Qwen3-8B --load_in_4bit --outdir out_dpo --stages train --arm dpo \
        --train_glob "/kaggle/input/**/train_chains.jsonl"
    python -m hgcd.selftrain --stages analyze --outdir ana --analyze_glob "results/selftrain/**"
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .compress import gen, load_gsm8k, make_chains, parse_answer, prefix
from .gsmprop import jobs_for_chain, run_arm
from .lm import LM
from .probedetect import PLUS_TYPES, load_gsmplus

T0 = time.time()
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def _hours() -> float:
    return (time.time() - T0) / 3600


def _ok(a, gold) -> bool:
    return a is not None and abs(a - gold) < 1e-4


def _shard(items: List, args) -> List:
    return items[args.shard::args.n_shards]


def _files(pattern: str) -> List[str]:
    return sorted(set(glob.glob(pattern, recursive=True)))


# ----------------------------------------------------------------------------- model

def load_lm(args, adapter: Optional[str] = None) -> LM:
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    assert lm.tok.eos_token == "<|im_end|>", f"chat end token expected as eos, got {lm.tok.eos_token!r}"
    if adapter:
        from peft import PeftModel
        lm.model = PeftModel.from_pretrained(lm.model, adapter)
        lm.model.eval()
        _log(f"adapter loaded from {adapter}")
    return lm


# ----------------------------------------------------------------------------- stage: sample (training data)

def _sample(lm, items, args, n) -> List[Dict]:
    outs = gen(lm, [prefix(lm, it["q"], []) for it in items], args, n=n, sample=True, temp=args.temp, max_new=args.max_new)
    rows = []
    for i, it in enumerate(items):
        for k in range(n):
            o = outs[i * n + k].strip()
            a = parse_answer(o)
            rows.append(dict(uid=it["uid"], q=it["q"], gold=it["gold"], text=o, ans=a, ok=_ok(a, it["gold"]),
                             n_tok=len(lm.tok(o, add_special_tokens=False).input_ids)))
    return rows


def stage_sample(lm, args):
    """K1 samples per training question; questions with at least one wrong (or unparsed) sample get K2 more, which is
    where the mixed questions (some right, some wrong) are found. Written chunk by chunk; stops at --max_hours."""
    train = load_gsm8k("train")
    random.Random(args.seed).shuffle(train)
    items = _shard(train[:args.n_train_q], args)
    path = f"{args.outdir}/train_chains.jsonl"
    done = set()
    if os.path.exists(path):                       # resume
        done = {json.loads(l)["uid"] for l in open(path)}
    items = [it for it in items if it["uid"] not in done]
    t_start, n_ch = time.time(), 0
    with open(path, "a") as f:
        for s in range(0, len(items), args.chunk):
            if _hours() > args.max_hours:
                _log(f"[sample] STOP at max_hours after {s} new questions of {len(items)}")
                break
            ch = items[s:s + args.chunk]
            r1 = _sample(lm, ch, args, args.K1)
            for r in r1:
                r["round"] = 1
            hard = [it for it in ch if not all(r["ok"] for r in r1 if r["uid"] == it["uid"])]
            r2 = _sample(lm, hard, args, args.K2) if (hard and args.K2 > 0) else []
            for r in r2:
                r["round"] = 2
            for r in r1 + r2:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n_ch += len(r1) + len(r2)
            rate = n_ch / max(1e-9, (time.time() - t_start) / 60)
            _log(f"[sample] {s + len(ch)}/{len(items)} questions, {n_ch} chains, {rate:.1f} chains/min, "
                 f"{len(hard)} of {len(ch)} hard in this chunk")
    rows = [json.loads(l) for l in open(path)]
    summarize_pool(rows, args, f"{args.outdir}/sample_info.json")


def summarize_pool(rows, args, out):
    g = defaultdict(list)
    for r in rows:
        g[r["uid"]].append(r)
    mixed = [u for u, rs in g.items() if any(r["ok"] for r in rs) and any((not r["ok"]) and r["ans"] is not None for r in rs)]
    info = dict(n_questions=len(g), n_chains=len(rows), sample_acc=float(np.mean([r["ok"] for r in rows])) if rows else 0.0,
                n_mixed=len(mixed), n_all_wrong=sum(not any(r["ok"] for r in rs) for rs in g.values()),
                parse_rate=float(np.mean([r["ans"] is not None for r in rows])) if rows else 0.0)
    json.dump(info, open(out, "w"), indent=1)
    _log(f"[pool] {info}")
    return info


# ----------------------------------------------------------------------------- stage: propjobs (base chains, interventions)

def stage_propjobs(lm, args):
    test = load_gsm8k("test")
    random.Random(args.seed + 1).shuffle(test)
    items = _shard(test[:args.n_pool], args)
    cs = make_chains(lm, items, args, min_steps=2, max_steps=12)
    rng = random.Random(1000 * args.seed + args.shard)
    jobs = []
    for c in cs:
        jobs += jobs_for_chain(c, rng, args.prop_mode)
    for jb in jobs:
        jb["key"] = f"{jb['c']['uid']}|{jb['pos']}|{jb['j']}"
    json.dump(jobs, open(f"{args.outdir}/jobs_shard{args.shard}.json", "w"))
    json.dump(dict(n_items=len(items), n_chains=len(cs), n_jobs=len(jobs), shard=args.shard),
              open(f"{args.outdir}/propjobs_info_shard{args.shard}.json", "w"))
    _log(f"[propjobs] shard {args.shard}: {len(cs)} correct chains, {len(jobs)} interventions")


def load_jobs(args) -> List[Dict]:
    pat = args.jobs_glob.format(shard=args.shard) if args.jobs_glob else f"{args.outdir}/jobs_shard{args.shard}.json"
    fs = _files(pat)
    if not fs:
        raise FileNotFoundError(f"no jobs file matches {pat}")
    if len(fs) > 1:
        _log(f"[prop] WARNING {len(fs)} jobs files match {pat}; using {fs[0]}")
    return json.load(open(fs[0]))


# ----------------------------------------------------------------------------- stage: train

def build_data(rows: List[Dict], args) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str]], Dict]:
    """(dpo pairs as (question, chosen, rejected), rft examples as (question, chain), info). Only mixed questions."""
    g = defaultdict(list)
    seen = set()
    for r in rows:
        key = (r["uid"], r["text"].strip())
        if key in seen:
            continue
        seen.add(key)
        g[r["uid"]].append(r)
    rng = random.Random(args.seed + 11)
    pairs, sft = [], []
    n_mixed = 0
    for uid in sorted(g):
        rs = g[uid]
        right = [r for r in rs if r["ok"]]
        wrong = [r for r in rs if (not r["ok"]) and r["ans"] is not None]      # unparsed (truncated) chains excluded
        if not right or not wrong:
            continue
        n_mixed += 1
        rng.shuffle(right)
        rng.shuffle(wrong)
        q = rs[0]["q"]
        for i in range(min(args.pairs_per_q, max(len(right), len(wrong)))):
            pairs.append((q, right[i % len(right)]["text"], wrong[i % len(wrong)]["text"]))
        for r in right[:args.rft_per_q]:
            sft.append((q, r["text"]))
    info = dict(n_unique_chains=len(seen), n_mixed=n_mixed, n_pairs=len(pairs), n_rft=len(sft))
    return pairs, sft, info


def _tok(tok, p: str, t: str, max_len: int):
    pi = tok(p, add_special_tokens=False).input_ids
    ti = tok(t.strip() + tok.eos_token, add_special_tokens=False).input_ids
    ids = (pi + ti)[:max_len]
    lab = ([-100] * len(pi) + ti)[:max_len]
    return ids, lab


def _pad(batch, pad_id, dev):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def _seq_logp(model, ids, lab, att, cuda):
    """Sum and count of token log-probs at the labelled positions; the LM head is applied only there (memory)."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
        h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    sums, cnts = [], []
    for i in range(ids.shape[0]):
        sel = tgt[i] != -100
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            logits = inner.lm_head(h[i, :-1][sel])
        lp = torch.log_softmax(logits.float(), -1)
        sums.append(lp.gather(-1, tgt[i][sel].unsqueeze(-1)).squeeze(-1).sum())
        cnts.append(sel.sum().float())
    return torch.stack(sums), torch.stack(cnts)


def train_adapter(lm: LM, arm: str, pairs, sft, args) -> Dict:
    """LoRA on the (possibly NF4) base, fp16 autocast with a grad scaler (T4 has no bf16), LoRA weights in fp32.
    The adapter is saved, never merged."""
    from peft import LoraConfig, get_peft_model
    tok, model = lm.tok, lm.model
    cuda = torch.cuda.is_available()
    dev = lm.device
    P = lambda q: prefix(lm, q, [])
    if arm == "dpo":
        enc = [(_tok(tok, P(q), c, args.max_len), _tok(tok, P(q), r, args.max_len)) for q, c, r in pairs]
        ref = []
        model.eval()
        with torch.no_grad():                      # reference log-probs once, before the adapter exists
            for e in enc:
                s, _ = _seq_logp(model, *_pad([e[0], e[1]], tok.pad_token_id, dev), cuda)
                ref.append(s.float().cpu())
        _log(f"[train dpo] reference log-probs for {len(enc)} pairs")
    else:
        enc = [_tok(tok, P(q), t, args.max_len) for q, t in sft]
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                          target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    lr = args.dpo_lr if arm == "dpo" else args.rft_lr
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(args.seed + 3)
    order = []
    for _ in range(math.ceil(args.epochs)):
        o = list(range(len(enc)))
        rng.shuffle(o)
        order += o
    order = order[:int(round(len(enc) * args.epochs))]
    n_steps = math.ceil(len(order) / args.accum)
    if args.max_steps:
        n_steps = min(n_steps, args.max_steps)
        order = order[:n_steps * args.accum]
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pm.train()
    log, step, t_start, stopped = [], 0, time.time(), False
    for n, i in enumerate(order):
        if arm == "dpo":
            ids, lab, att = _pad([enc[i][0], enc[i][1]], tok.pad_token_id, dev)
            pol, cnt = _seq_logp(pm, ids, lab, att, cuda)
            r = ref[i].to(pol.device)
            margin = args.beta * ((pol[0] - pol[1]) - (r[0] - r[1]))
            loss = -torch.nn.functional.logsigmoid(margin) + args.nll * (-pol[0] / cnt[0])
            log.append((float(loss.item()), float(margin.item() > 0), float(margin.item()), float((-pol[0] / cnt[0]).item())))
        else:
            ids, lab, att = _pad([enc[i]], tok.pad_token_id, dev)
            s, cnt = _seq_logp(pm, ids, lab, att, cuda)
            loss = -s[0] / cnt[0]
            log.append((float(loss.item()), 0.0, 0.0, float(loss.item())))
        scaler.scale(loss / args.accum).backward()
        if (n + 1) % args.accum == 0 or n + 1 == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 5 == 0 or step == n_steps:
                a = np.array(log[-5 * args.accum:])
                _log(f"  [{arm}] step {step}/{n_steps} loss {a[:, 0].mean():.4f} pref-acc {a[:, 1].mean():.2f} "
                     f"margin {a[:, 2].mean():+.3f} nll {a[:, 3].mean():.4f} ({(time.time() - t_start) / 60:.1f} min)")
            if _hours() > args.max_hours:
                _log(f"[train] STOP at max_hours after {step} of {n_steps} steps")
                stopped = True
                break
    pm.eval()
    pm.save_pretrained(f"{args.outdir}/adapter")
    pm.base_model.model.gradient_checkpointing_disable()     # usable for generation in the same process
    pm.config.use_cache = True
    lm.model = pm
    pd.DataFrame(log, columns=["loss", "pref_acc", "margin", "nll_chosen"]).to_csv(f"{args.outdir}/train_log.csv", index=False)
    return dict(arm=arm, steps=step, planned_steps=n_steps, stopped_early=stopped, n_examples=len(enc),
                minutes=(time.time() - t_start) / 60, final_loss=float(np.mean([x[0] for x in log[-20:]])) if log else None,
                lr=lr, beta=args.beta, nll=args.nll, epochs=args.epochs, lora_r=args.lora_r)


def stage_train(lm, args):
    fs = _files(args.train_glob) if args.train_glob else [f"{args.outdir}/train_chains.jsonl"]
    if not fs:
        raise FileNotFoundError(f"no training chains match {args.train_glob}")
    rows, seen = [], set()
    for f in fs:
        for l in open(f):
            r = json.loads(l)
            k = (r["uid"], r["text"])
            if k not in seen:             # the same shard reached through two paths counts once
                seen.add(k)
                rows.append(r)
    _log(f"[train] {len(rows)} chains from {len(fs)} files")
    pool = summarize_pool(rows, args, f"{args.outdir}/pool_info.json")
    pairs, sft, info = build_data(rows, args)
    info["pool"] = pool
    _log(f"[train] data {info}")
    if (args.arm == "dpo" and not pairs) or (args.arm == "rft" and not sft):
        raise RuntimeError("no training data for this arm (no mixed questions)")
    with open(f"{args.outdir}/train_data.jsonl", "w") as f:
        for x in (pairs if args.arm == "dpo" else sft):
            f.write(json.dumps(dict(zip(["q", "chosen", "rejected"] if args.arm == "dpo" else ["q", "chain"], x))) + "\n")
    info["train"] = train_adapter(lm, args.arm, pairs, sft, args)
    json.dump(info, open(f"{args.outdir}/train_info.json", "w"), indent=1)
    _log(f"[train] {info['train']}")


# ----------------------------------------------------------------------------- stage: eval / prop

def stage_eval(lm, args):
    items = _shard(load_gsmplus(PLUS_TYPES, args.per_type, args.eval_seed), args)
    if args.eval_limit:
        items = items[:args.eval_limit]           # the first batches of the shard, identical to the full run
    assert args.chunk % args.bs == 0, "--chunk must be a multiple of --bs (identical greedy batches across arms)"
    rows = []
    path = f"{args.outdir}/eval_{args.tag}_shard{args.shard}.csv"
    t_start = time.time()
    for s in range(0, len(items), args.chunk):
        if _hours() > min(args.max_hours, args.eval_hours or args.max_hours):
            _log(f"[eval {args.tag}] STOP at max_hours after {s} of {len(items)} items")
            break
        ch = items[s:s + args.chunk]
        outs = gen(lm, [prefix(lm, it["q"], []) for it in ch], args, max_new=args.max_new)
        for it, o in zip(ch, outs):
            a = parse_answer(o)
            rows.append(dict(tag=args.tag, shard=args.shard, uid=it["uid"], gold=it["gold"], ans=a, ok=_ok(a, it["gold"]),
                             n_tok=len(lm.tok(o, add_special_tokens=False).input_ids), text=o))
        pd.DataFrame(rows).to_csv(path, index=False)
        _log(f"[eval {args.tag}] {len(rows)}/{len(items)} ({len(rows) / max(1e-9, (time.time() - t_start) / 60):.1f} items/min)")
    d = pd.DataFrame(rows)
    _log(f"[eval {args.tag}] shard {args.shard}: n={len(d)} acc={d.ok.mean():.3f} parse={d.ans.notna().mean():.3f} "
         f"tokens={d.n_tok.mean():.0f}")


def stage_prop(lm, args):
    jobs = load_jobs(args)
    if not jobs:
        _log("[prop] no jobs")
        return
    rows = []
    for s in range(0, len(jobs), args.chunk):    # chunked so that --max_hours bounds this stage too
        if _hours() > args.max_hours:
            _log(f"[prop {args.tag}] STOP at max_hours after {s} of {len(jobs)} jobs")
            break
        ch = jobs[s:s + args.chunk]
        part = run_arm(lm, "base", ch, args)     # arm "base": free continuation, no cue
        for i, r in enumerate(part):
            r["key"] = ch[i % len(ch)]["key"]
            r["tag"] = args.tag
            r["arm"] = args.tag
            r["shard"] = args.shard
        rows += part
        pd.DataFrame(rows).to_csv(f"{args.outdir}/prop_{args.tag}_shard{args.shard}.csv", index=False)
        _log(f"[prop {args.tag}] {min(s + args.chunk, len(jobs))}/{len(jobs)} jobs")


# ----------------------------------------------------------------------------- stage: analyze (CPU, no model)

def _boot(a, b, cl=None, n=2000, seed=0):
    """Paired difference mean(a - b) with a bootstrap 95% interval; resampling clusters (uids) when cl is given."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rs = np.random.RandomState(seed)
    if cl is None:
        idx = rs.randint(0, len(d), (n, len(d)))
        bs = d[idx].mean(1)
    else:
        cl = np.asarray(cl)
        u, inv = np.unique(cl, return_inverse=True)
        s, c = np.bincount(inv, d), np.bincount(inv)
        pick = rs.randint(0, len(u), (n, len(u)))
        bs = s[pick].sum(1) / c[pick].sum(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def _sign_p(b: int, c: int) -> float:
    """Two-sided exact sign test on the discordant pairs (b wins, c losses)."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def stage_analyze(args):
    ev = [pd.read_csv(f) for f in _files(args.analyze_glob + "/eval_*.csv")]
    pr = [pd.read_csv(f) for f in _files(args.analyze_glob + "/prop_*.csv")]
    out: Dict = dict(eval={}, prop={}, checks={})
    if ev:
        E = pd.concat(ev).drop_duplicates(["tag", "uid"])
        tags = sorted(E.tag.unique())
        piv = E.pivot(index="uid", columns="tag", values="ok")
        main = [t for t in tags if t != "base_recheck"]
        common = piv[main].dropna().index
        out["checks"]["n_eval_common"] = int(len(common))
        for t in main:
            g = E[(E.tag == t) & E.uid.isin(common)]
            out["eval"][t] = dict(acc=float(g.ok.mean()), parse=float(g.ans.notna().mean()), tokens=float(g.n_tok.mean()))
        pairs = [(t, "base") for t in main if t != "base"] + ([("dpo", "rft")] if {"dpo", "rft"} <= set(main) else [])
        for a, b in pairs:
            if a not in piv or b not in piv:
                continue
            x, y = piv.loc[common, a].astype(float), piv.loc[common, b].astype(float)
            w, l = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            out["eval"][f"{a}_minus_{b}"] = dict(diff_ci=_boot(x, y), wins=w, losses=l, sign_p=_sign_p(w, l),
                                                 discordant_rate=float((w + l) / max(1, len(common))))
        if "base_recheck" in piv and "base" in piv:
            r = E[E.tag == "base_recheck"].set_index("uid")
            b = E[E.tag == "base"].set_index("uid")
            cu = r.index.intersection(b.index)
            same = [(pd.isna(r.ans[u]) and pd.isna(b.ans[u])) or (r.ans[u] == b.ans[u]) for u in cu]
            out["checks"]["base_recheck_agreement"] = dict(n=int(len(cu)), agree=float(np.mean(same)) if len(cu) else None)
    if pr:
        Pd = pd.concat(pr)
        iv = Pd[Pd.cond == "intervened"].drop_duplicates(["tag", "key"])
        it = Pd[Pd.cond == "intact"].drop_duplicates(["tag", "key"])
        tags = sorted(iv.tag.unique())
        piv = iv.pivot(index="key", columns="tag", values="cls")
        common = piv.dropna().index
        out["checks"]["n_jobs_common"] = int(len(common))
        uid = pd.Series(common, index=common).str.split("|").str[0]
        pint = it.pivot(index="key", columns="tag", values="cls")
        for t in tags:
            c = piv.loc[common, t]
            out["prop"][t] = dict({k: float((c == k).mean()) for k in ["propagate", "repair", "other"]},
                                  intact_acc=float((pint.loc[pint.index.intersection(common), t] == "right").mean()))
            pos = iv[(iv.tag == t) & iv.key.isin(common)].groupby("pos").cls.apply(lambda s: float((s == "propagate").mean()))
            out["prop"][t]["propagate_by_pos"] = pos.to_dict()
        for t in tags:
            if t == "base" or "base" not in tags:
                continue
            for k in ["propagate", "repair", "other"]:
                out["prop"][f"{t}_minus_base_{k}"] = _boot((piv.loc[common, t] == k).astype(float),
                                                          (piv.loc[common, "base"] == k).astype(float), cl=uid.values)
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(out, open(f"{args.outdir}/analysis.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--stages", nargs="+", required=True,
                    choices=["sample", "propjobs", "train", "eval", "prop", "analyze"])
    ap.add_argument("--tag", default="base", help="name of the evaluated arm in output files (base, rft, dpo, base_recheck)")
    ap.add_argument("--arm", choices=["rft", "dpo"], default="dpo")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory for eval/prop (absent: base model)")
    ap.add_argument("--train_glob", default=None, help="recursive glob of train_chains.jsonl files (stage-1 output)")
    ap.add_argument("--jobs_glob", default=None, help="recursive glob of jobs files; {shard} is replaced by --shard")
    ap.add_argument("--analyze_glob", default="results/selftrain/**")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    # data
    ap.add_argument("--n_train_q", type=int, default=1600)
    ap.add_argument("--K1", type=int, default=2)
    ap.add_argument("--K2", type=int, default=6)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max_new", type=int, default=520)
    ap.add_argument("--n_pool", type=int, default=600, help="GSM8K test questions for the base chains of the causal readout")
    ap.add_argument("--prop_mode", choices=["result", "operand"], default="result")
    ap.add_argument("--max_cont", type=int, default=300)
    ap.add_argument("--per_type", type=int, default=500)
    ap.add_argument("--eval_seed", type=int, default=58)
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--eval_hours", type=float, default=0, help="earlier stop for eval so that prop in the same process keeps time")
    # training (fixed in the pre-registration; no tuning)
    ap.add_argument("--pairs_per_q", type=int, default=4)
    ap.add_argument("--rft_per_q", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll", type=float, default=1.0)
    ap.add_argument("--dpo_lr", type=float, default=2e-5)
    ap.add_argument("--rft_lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=0, help="cap on optimiser steps (smoke test only)")
    # runtime
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_hours", type=float, default=8.5, help="stop sampling/training after this many hours of the process")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args_{'_'.join(args.stages)}_{args.tag}_s{args.shard}.json", "w"), indent=1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.stages == ["analyze"]:
        stage_analyze(args)
        return
    lm = load_lm(args, None if "train" in args.stages else args.adapter)
    _log(f"loaded {args.model} (4bit={args.load_in_4bit}, adapter={args.adapter})")
    for st in args.stages:
        _log(f"=== stage {st}")
        if st == "sample":
            stage_sample(lm, args)
        elif st == "propjobs":
            stage_propjobs(lm, args)
        elif st == "train":
            stage_train(lm, args)
        elif st == "eval":
            stage_eval(lm, args)
        elif st == "prop":
            stage_prop(lm, args)
        elif st == "analyze":
            stage_analyze(args)
    _log("done")


if __name__ == "__main__":
    main()
