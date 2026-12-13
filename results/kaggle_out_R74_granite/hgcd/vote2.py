"""Round 59 (draft): generate once, subsample later. N = 16 sampled chains per problem with label-free scores only.

Round 53 at N = 4 found no detectable gain of confidence-weighted voting over majority (8B +0.7, 14B +1.2) because only
14 to 15% of the problems have both right and wrong samples; the within-question AUROC of the mean log-probability is
0.596 (8B) and 0.672 (14B). Here every problem gets N = 16 samples once; all arms at N = 4, 8, 16 are computed offline
by `tools/analyze_vote2.py` from random subsets of the same pool. Nothing in this module uses the gold answer except the
`ok` column written for the offline analysis.

Stored per chain (one teacher-forced forward pass over prompt + chain + a P(True) question):
  per-token log-probability of the written token, per-token DeepConf confidence (minus the mean log-probability of the
  top-k tokens), per-token entropy, and the P(True) logit (log P(Yes) minus log P(No) after a generic verification
  question). Mean, minimum, tail-window and sliding-window scores are derived offline with windows fixed in the
  pre-registration (docs/prereg/R59_C.md).

Problems: GSM-Plus numeric variants (digit expansion, numerical substitution, adding operation), excluding every
question of the Round 52 and Round 53 evaluation pools, balanced over the three types, in a fixed order (seed 59); the
problem list is split into shards by index modulo n_shards so a shard stopped by --max_hours is still a random subset.

    python -m hgcd.vote2 --model Qwen/Qwen2.5-14B-Instruct --load_in_4bit --n_problems 680 --shard 0 --n_shards 4 --outdir out
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zlib
from typing import Dict, List

import numpy as np
import torch

from .compress import STOP, msgs, parse_answer, prefix
from .lm import LM
from .probedetect import PLUS_TYPES, load_gsmplus

T0 = time.time()
VERIFY = "Is the reasoning and the final answer above correct? Answer only Yes or No."
MARK = "@@CHAIN_END_MARKER@@"


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ----------------------------------------------------------------------------- problems
def excluded_uids() -> set:
    """Evaluation questions of Round 52 (per_type 200, seed 0) and Round 53 (per_type 134 and 84, seed 7)."""
    ex = set()
    for per_type, seed in [(200, 0), (134, 7), (84, 7)]:
        ex |= {it["uid"] for it in load_gsmplus(PLUS_TYPES, per_type, seed)}
    return ex


def problem_list(n_problems: int, seed: int) -> List[Dict]:
    """All GSM-Plus numeric variants not in the excluded pools; per type shuffled with `seed`, interleaved over types,
    so that every prefix of the list is balanced over types."""
    allp = load_gsmplus(PLUS_TYPES, 10 ** 6, 0)
    ex = excluded_uids()
    by_t = {}
    for it in allp:
        if it["uid"] not in ex:
            by_t.setdefault(it["uid"].split("-")[1], []).append(it)
    for t in sorted(by_t):
        by_t[t].sort(key=lambda x: x["uid"])
        random.Random(seed).shuffle(by_t[t])
    out, i = [], 0
    while len(out) < n_problems and any(i < len(v) for v in by_t.values()):
        for t in sorted(by_t):
            if i < len(by_t[t]) and len(out) < n_problems:
                out.append(by_t[t][i])
        i += 1
    return out


# ----------------------------------------------------------------------------- generation
def sample_n(lm: LM, prompt: str, n: int, chunk: int, temp: float, max_new: int) -> List[str]:
    """n sampled continuations of one prompt, in chunks of num_return_sequences; the chunk halves on OOM."""
    outs: List[str] = []
    while len(outs) < n:
        c = min(chunk, n - len(outs))
        try:
            outs += lm.generate([prompt], max_new_tokens=max_new, do_sample=True, temperature=temp, n=c,
                                batch_size=1, stop=STOP)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            _log(f"OOM, num_return_sequences chunk -> {chunk}")
    return [o.strip() for o in outs], chunk


# ----------------------------------------------------------------------------- scoring
def verify_suffix(lm: LM, q: str) -> str:
    """Text between the end of the chain and the position where the model answers Yes or No, read from the chat
    template itself (generic over model families)."""
    kw = {}
    if "enable_thinking" in (getattr(lm.tok, "chat_template", None) or ""):
        kw["enable_thinking"] = False
    m = msgs(q) + [{"role": "assistant", "content": MARK}, {"role": "user", "content": VERIFY}]
    s = lm.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
    return s[s.rindex(MARK) + len(MARK):]


def yes_no_ids(lm: LM):
    y = lm.tok("Yes", add_special_tokens=False).input_ids[0]
    n = lm.tok("No", add_special_tokens=False).input_ids[0]
    return y, n


@torch.no_grad()
def score_chains(lm: LM, q: str, texts: List[str], fbs: int, topk: int, ptrue: bool):
    """One forward pass per chain over prompt + chain (+ verification suffix). Returns per chain a dict with per-token
    arrays lp (log-prob of the written token), conf (minus mean top-k log-prob), ent (entropy), and ptrue_logit."""
    tok = lm.tok
    pre = prefix(lm, q, [])
    suf = verify_suffix(lm, q) if ptrue else ""
    yid, nid = yes_no_ids(lm)
    n_pre = len(tok(pre, add_special_tokens=False).input_ids)
    jobs = []
    for t in texts:
        ids_pt = tok(pre + t, add_special_tokens=False).input_ids
        ids_full = tok(pre + t + suf, add_special_tokens=False).input_ids
        jobs.append(dict(n_pt=len(ids_pt), L=len(ids_full), boundary_ok=ids_full[:len(ids_pt)] == ids_pt,
                         full=pre + t + suf))
    res = []
    i = 0
    while i < len(jobs):
        sub = jobs[i:i + fbs]
        try:
            enc = lm._enc([j["full"] for j in sub])
            pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
            Lb = enc.input_ids.shape[1]
            keep = max(j["L"] - n_pre for j in sub) + 1
            try:
                o = lm.model(**enc, position_ids=pos, use_cache=False, logits_to_keep=keep)
            except TypeError:
                o = lm.model(**enc, position_ids=pos, use_cache=False)
            K = o.logits.shape[1]
            for b, j in enumerate(sub):
                off = Lb - j["L"]                                  # left padding of row b
                a, e = off + n_pre, off + j["n_pt"]               # absolute range of the chain tokens
                lg = o.logits[b, a - 1 - (Lb - K): e - 1 - (Lb - K)].float().log_softmax(-1)
                ids = enc.input_ids[b, a:e].to(lg.device)
                lp = lg.gather(1, ids.unsqueeze(1)).squeeze(1)
                conf = -lg.topk(topk, -1).values.mean(-1)
                ent = -(lg.exp() * lg).sum(-1)
                pt = float("nan")
                if ptrue:
                    last = o.logits[b, -1].float().log_softmax(-1)
                    pt = float(last[yid] - last[nid])
                res.append(dict(lp=lp.cpu().numpy(), conf=conf.cpu().numpy(), ent=ent.cpu().numpy(),
                                ptrue_logit=pt, n_tok=int(e - a), boundary_ok=bool(j["boundary_ok"])))
            del o
            i += fbs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if fbs == 1:
                raise
            fbs = max(1, fbs // 2)
            _log(f"OOM in scoring, fbs -> {fbs}")
    return res, fbs


# ----------------------------------------------------------------------------- main
def r4(x):
    return [round(float(v), 4) for v in x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_problems", type=int, default=680)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16, help="num_return_sequences per generate call (halves on OOM)")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_new", type=int, default=520)
    ap.add_argument("--fbs", type=int, default=4)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--no_ptrue", action="store_true")
    ap.add_argument("--greedy", action="store_true", help="also one greedy chain per problem (reference only)")
    ap.add_argument("--seed", type=int, default=59)
    ap.add_argument("--max_hours", type=float, default=8.3)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    probs = problem_list(args.n_problems, args.seed)
    mine = [p for i, p in enumerate(probs) if i % args.n_shards == args.shard]
    _log(f"{len(probs)} problems in the list, shard {args.shard}/{args.n_shards}: {len(mine)}")
    f_ch, f_tk = f"{args.outdir}/chains.jsonl", f"{args.outdir}/tokens.jsonl"
    done = set()
    if os.path.exists(f_ch):                                          # resume after a crash
        done = {json.loads(l)["uid"] for l in open(f_ch)}
        _log(f"resuming, {len(done)} problems already written")
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    _log(f"loaded {args.model}")
    chunk, fbs = args.chunk, args.fbs
    t_gen = t_score = 0.0
    n_done = n_ok = n_chains = 0
    with open(f_ch, "a") as fc, open(f_tk, "a") as ft:
        for it in mine:
            if it["uid"] in done:
                continue
            if (time.time() - T0) / 3600 > args.max_hours:
                _log(f"max_hours reached after {n_done} problems of this run; stopping")
                break
            seed = (zlib.crc32(it["uid"].encode()) + 1000003 * args.seed) % 2 ** 31
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            p = prefix(lm, it["q"], [])
            t1 = time.time()
            texts, chunk = sample_n(lm, p, args.N, chunk, args.temp, args.max_new)
            g_text = lm.generate([p], max_new_tokens=args.max_new, do_sample=False, n=1, batch_size=1,
                                 stop=STOP)[0].strip() if args.greedy else None
            t2 = time.time()
            sc, fbs = score_chains(lm, it["q"], texts, fbs, args.topk, not args.no_ptrue)
            t3 = time.time()
            t_gen, t_score = t_gen + t2 - t1, t_score + t3 - t2
            rows = []
            for k, (t, s) in enumerate(zip(texts, sc)):
                a = parse_answer(t)
                ok = bool(a is not None and abs(a - it["gold"]) < 1e-4)
                n_ok += ok
                rows.append(dict(uid=it["uid"], k=k, ans=a, ok=ok, n_tok=s["n_tok"], ptrue_logit=s["ptrue_logit"],
                                 boundary_ok=s["boundary_ok"], text=t))
                ft.write(json.dumps(dict(uid=it["uid"], k=k, lp=r4(s["lp"]), conf=r4(s["conf"]),
                                         ent=r4(s["ent"]))) + "\n")
            ga = parse_answer(g_text) if g_text is not None else None
            fc.write(json.dumps(dict(uid=it["uid"], gold=it["gold"], typ=it["uid"].split("-")[1], chains=rows,
                                     greedy_text=g_text, greedy_ans=ga,
                                     greedy_ok=bool(ga is not None and abs(ga - it["gold"]) < 1e-4) if g_text else None,
                                     t_gen=round(t2 - t1, 2), t_score=round(t3 - t2, 2))) + "\n")
            fc.flush()
            ft.flush()
            n_done += 1
            n_chains += len(rows)
            if n_done % 10 == 0 or n_done <= 3:
                _log(f"{n_done} problems, {n_chains} chains, per-chain accuracy {n_ok / max(1, n_chains):.3f}, "
                     f"gen {t_gen / n_done:.1f} s and score {t_score / n_done:.1f} s per problem")
    json.dump(dict(n_problems_this_run=n_done, n_chains=n_chains, t_gen=t_gen, t_score=t_score,
                   score_over_gen=t_score / max(t_gen, 1e-9), final_chunk=chunk, final_fbs=fbs,
                   minutes=(time.time() - T0) / 60), open(f"{args.outdir}/meta_shard{args.shard}.json", "w"), indent=1)
    _log("done")


if __name__ == "__main__":
    main()
