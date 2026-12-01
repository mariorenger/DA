"""Round 59 offline analysis of hgcd.vote2 output (all arms from the same pool of N = 16 chains per problem).

    python tools/analyze_vote2.py --runs results/vote2/q25-14b_s* --out results/vote2/q25-14b
    python tools/analyze_vote2.py --runs results/vote2/q3-8b_s* --out results/vote2/q3-8b

Scores (higher means more likely right; windows fixed in docs/prereg/R59_C.md, never tuned on Round 59 data):
  mean_lp   mean log-probability of the chain tokens (primary)
  min_lp    minimum token log-probability
  tail_lp   mean log-probability of the last 32 tokens
  low_group lowest mean DeepConf token confidence over sliding windows of 16 tokens
  bottom10  mean of the lowest 10% of those window confidences
  tail_conf mean DeepConf token confidence over the last 32 tokens
  ptrue     log P(Yes) minus log P(No) after a generic verification question
  neg_ent   minus the mean token entropy (descriptive only)
Arms per N in {4, 8, 16}: majority, wvote_<s> (weights exp(z), z the score standardised within the subset, temperature
1), best_<s>, top50_<s> (keep the better half by the score, then majority), oracle. N < 16: average over R random subsets
of the 16 chains of each problem. Ties count as a fraction (one over the number of tied answers). Intervals: paired
bootstrap over problems.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hgcd.vote import boot_diff  # noqa: E402  (reuse of Round 53 helpers)

SCORES = ["mean_lp", "min_lp", "tail_lp", "low_group", "bottom10", "tail_conf", "ptrue", "neg_ent"]
PRIMARY = "mean_lp"
SECONDARY = ["min_lp", "tail_lp", "low_group", "tail_conf", "ptrue"]      # Holm family (registered)
W_TAIL, W_GROUP = 32, 16


def chain_scores(lp, conf, ent, ptrue):
    lp, conf, ent = np.asarray(lp, float), np.asarray(conf, float), np.asarray(ent, float)
    if len(lp) == 0:
        return {s: -1e9 for s in SCORES}
    if len(conf) >= W_GROUP:
        cs = np.convolve(conf, np.ones(W_GROUP) / W_GROUP, mode="valid")
    else:
        cs = np.array([conf.mean()])
    q = max(1, int(np.ceil(0.1 * len(cs))))
    return dict(mean_lp=lp.mean(), min_lp=lp.min(), tail_lp=lp[-W_TAIL:].mean(), low_group=cs.min(),
                bottom10=np.sort(cs)[:q].mean(), tail_conf=conf[-W_TAIL:].mean(),
                ptrue=ptrue if ptrue is not None and np.isfinite(ptrue) else 0.0, neg_ent=-ent.mean())


def load(runs):
    probs, meta = {}, []
    for d in runs:
        tk = {}
        if not os.path.exists(f"{d}/chains.jsonl"):
            continue
        for l in open(f"{d}/tokens.jsonl"):
            r = json.loads(l)
            tk[(r["uid"], r["k"])] = r
        for l in open(f"{d}/chains.jsonl"):
            r = json.loads(l)
            if r["uid"] in probs:
                continue
            ch = []
            for c in r["chains"]:
                t = tk.get((r["uid"], c["k"]))
                if t is None:
                    break
                ch.append(dict(ans=None if c["ans"] is None else round(c["ans"], 4), ok=c["ok"],
                               **chain_scores(t["lp"], t["conf"], t["ent"], c["ptrue_logit"])))
            if len(ch) == len(r["chains"]):
                probs[r["uid"]] = dict(gold=r["gold"], typ=r["typ"], chains=ch, greedy_ok=r.get("greedy_ok"),
                                       t_gen=r["t_gen"], t_score=r["t_score"])
        meta += [json.load(open(f)) for f in glob.glob(f"{d}/meta_shard*.json")]
    return probs, meta


def credit(ans, w, ok_of):
    """Fraction of the vote won by the right answer (ties split uniformly); w weights per chain."""
    tot = {}
    for a, x in zip(ans, w):
        if a is None:
            continue
        tot[a] = tot.get(a, 0.0) + x
    if not tot:
        return 0.0
    mx = max(tot.values())
    win = [a for a, v in tot.items() if v >= mx - 1e-12 * max(1.0, abs(mx))]
    return sum(ok_of[a] for a in win) / len(win)


def arms_for(ch, idx):
    ans = [ch[i]["ans"] for i in idx]
    ok_of = {ch[i]["ans"]: ch[i]["ok"] for i in idx if ch[i]["ans"] is not None}
    out = dict(majority=credit(ans, [1.0] * len(idx), ok_of), oracle=float(any(ch[i]["ok"] for i in idx)),
               mixed=float(any(ch[i]["ok"] for i in idx) and not all(ch[i]["ok"] for i in idx)))
    for s in SCORES:
        v = np.array([ch[i][s] for i in idx], float)
        sd = v.std()
        z = (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)
        out[f"wvote_{s}"] = credit(ans, np.exp(z), ok_of)
        top = np.flatnonzero(v >= v.max() - 1e-12)
        out[f"best_{s}"] = float(np.mean([ch[idx[t]]["ok"] for t in top]))
        order = np.argsort(-v, kind="stable")[:max(1, len(idx) // 2)]
        out[f"top50_{s}"] = credit([ans[t] for t in order], [1.0] * len(order), ok_of)
    return out


def per_problem(probs, N, R, seed):
    rng = np.random.RandomState(seed)
    res = {}
    for uid, p in probs.items():
        ch = p["chains"]
        if N >= len(ch):
            subs = [list(range(len(ch)))]
        else:
            subs = [list(rng.choice(len(ch), N, replace=False)) for _ in range(R)]
        acc = {}
        for idx in subs:
            for k, v in arms_for(ch, idx).items():
                acc[k] = acc.get(k, 0.0) + v / len(subs)
        for k, v in acc.items():
            res.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in res.items()}


def boot_p(a, b, n=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    rs = np.random.RandomState(seed)
    m = d[rs.randint(0, len(d), (n, len(d)))].mean(1)
    return float(min(1.0, 2 * min(np.mean(m <= 0), np.mean(m >= 0))))


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = run
    return out


def within_auroc(probs, s, B=2000, seed=0):
    per = []
    for p in probs.values():
        r = [c[s] for c in p["chains"] if c["ok"]]
        w = [c[s] for c in p["chains"] if not c["ok"]]
        if r and w:
            r, w = np.array(r)[:, None], np.array(w)[None, :]
            per.append(((r > w).sum() + 0.5 * (r == w).sum(), r.size * w.size))
    if not per:
        return None
    per = np.array(per, float)
    rs = np.random.RandomState(seed)
    bs = [per[i, 0].sum() / per[i, 1].sum() for i in rs.randint(0, len(per), (B, len(per)))]
    return [round(per[:, 0].sum() / per[:, 1].sum(), 3), round(float(np.quantile(bs, .025)), 3),
            round(float(np.quantile(bs, .975)), 3), len(per)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()
    probs, meta = load(args.runs)
    os.makedirs(args.out, exist_ok=True)
    S = dict(n_problems=len(probs), n_chains=sum(len(p["chains"]) for p in probs.values()),
             per_chain_acc=float(np.mean([c["ok"] for p in probs.values() for c in p["chains"]])),
             by_type={t: sum(p["typ"] == t for p in probs.values()) for t in sorted({p["typ"] for p in probs.values()})},
             score_over_gen=float(sum(p["t_score"] for p in probs.values()) / max(1e-9, sum(p["t_gen"] for p in probs.values()))),
             acc={}, vs_majority={}, within_auroc_N16={s: within_auroc(probs, s) for s in SCORES})
    PP = {}
    for N in [4, 8, 16]:
        pp = per_problem(probs, N, args.R, seed=N)
        PP[N] = pp
        S["acc"][N] = {k: round(100 * float(v.mean()), 2) for k, v in pp.items()}
        S["vs_majority"][N] = {k: boot_diff(v, pp["majority"], n=args.B) for k, v in pp.items()
                               if k not in ("majority", "mixed")}
    g = [p["greedy_ok"] for p in probs.values()]
    if all(x is not None for x in g):
        S["acc"]["greedy"] = round(100 * float(np.mean(g)), 2)
    # registered tests at N = 16
    pr = PP[16]
    S["primary"] = dict(arm=f"wvote_{PRIMARY}", diff=S["vs_majority"][16][f"wvote_{PRIMARY}"],
                        p=boot_p(pr[f"wvote_{PRIMARY}"], pr["majority"], n=args.B))
    raw = {s: boot_p(pr[f"wvote_{s}"], pr["majority"], n=args.B) for s in SECONDARY}
    S["secondary_holm"] = {s: dict(diff=S["vs_majority"][16][f"wvote_{s}"], p=raw[s], p_holm=v)
                           for s, v in holm(raw).items()}
    # compute-favourable comparison: weighted vote at N = 8 against majority at N = 16
    S["wvote8_vs_majority16"] = boot_diff(PP[8][f"wvote_{PRIMARY}"], PP[16]["majority"], n=args.B)
    S["majority16_vs_majority8"] = boot_diff(PP[16]["majority"], PP[8]["majority"], n=args.B)
    S["meta"] = meta
    json.dump(S, open(f"{args.out}/summary.json", "w"), indent=1, default=float)
    print(f"{S['n_problems']} problems, {S['n_chains']} chains, per-chain accuracy {100 * S['per_chain_acc']:.1f}, "
          f"scoring time over generation time {S['score_over_gen']:.3f}")
    for N in [4, 8, 16]:
        print(f"N = {N}: majority {S['acc'][N]['majority']:.1f}, oracle {S['acc'][N]['oracle']:.1f}, "
              f"mixed {S['acc'][N]['mixed']:.1f}%")
        for k in sorted(S["vs_majority"][N]):
            if k.startswith(("wvote", "best", "top50")):
                m, lo, hi = S["vs_majority"][N][k]
                print(f"   {k:18s} {S['acc'][N][k]:5.1f}  vs majority {100 * m:+5.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    print("within-question AUROC at N = 16:", S["within_auroc_N16"])
    print("primary:", S["primary"])
    print("secondary (Holm):", S["secondary_holm"])


if __name__ == "__main__":
    main()
