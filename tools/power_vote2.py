"""Round 59 power analysis (no GPU): what can label-free selection gain over majority vote at N = 4, 8, 16.

Reads results/vote/{q3-8b,q25-14b}/chains_scored.csv (Round 53) and prints JSON with
  (a) the observed N = 4 arms recomputed from the raw scores (label-free, no calibration),
  (b) beta-binomial fits of per-question sample accuracy and the projected number of mixed problems at N = 4, 8, 16
      (plug-in binomial bootstrap as a lower bound, beta-binomial as the main estimate, both with bootstrap intervals),
  (c) a generative simulator (per-question p from the fit, clustered wrong answers, binormal scores matched to the
      within-question AUROC) validated at N = 4 against the observed arms, then extrapolated to N = 8 and 16,
  (d) discordance rates, minimum detectable effects and the power of the registered decision rule at budget n.

    python tools/power_vote2.py > results/vote/power_r59.json
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"q3-8b": dict(auc=0.596, auc_lo=0.495, auc_hi=0.704),
          "q25-14b": dict(auc=0.672, auc_lo=0.533, auc_hi=0.781)}
NS = [4, 8, 16]
BUDGET_N = [300, 500, 680, 1000, 1200, 1500, 2000, 3000]


# ----------------------------------------------------------------------------- data
def load(m):
    d = pd.read_csv(f"{ROOT}/results/vote/{m}/chains_scored.csv")
    d["typ"] = d.uid.str.split("-").str[1]
    return d


def vote(ans, w, rng):
    tot = {}
    for a, x in zip(ans, w):
        if a is None or (isinstance(a, float) and np.isnan(a)):
            continue
        tot[a] = tot.get(a, 0.0) + x
    if not tot:
        return None
    best = max(tot.values())
    cands = [a for a, v in tot.items() if v >= best - 1e-12]
    return cands[rng.randint(len(cands))]


def boot_diff(a, b, n=4000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(a), (n, len(a)))
    dd = (a[idx] - b[idx]).mean(1)
    return [round(100 * float((a - b).mean()), 2), round(100 * float(np.quantile(dd, .025)), 2),
            round(100 * float(np.quantile(dd, .975)), 2)]


def observed_arms(d, reps=200):
    """Label-free arms at N = 4 from the raw mean log-probability (softmax weight, temperature 1 on the z-score
    within the question), majority with random tie-break averaged over reps."""
    rng = np.random.RandomState(0)
    res = {k: [] for k in ["majority", "oracle", "best_mean_lp", "wvote_mean_lp", "best_min_lp", "wvote_min_lp"]}
    for _, g in d.groupby("uid", sort=False):
        gold = g.gold.iloc[0]
        ans = [None if np.isnan(a) else round(a, 4) for a in g.ans]
        ok = lambda a: a is not None and abs(a - gold) < 1e-4
        res["majority"].append(np.mean([ok(vote(ans, [1.0] * len(ans), rng)) for _ in range(reps)]))
        res["oracle"].append(float(g.ok.any()))
        for s in ["mean_lp", "min_lp"]:
            v = g[s].to_numpy()
            z = (v - v.mean()) / (v.std() + 1e-9)
            res[f"best_{s}"].append(float(ok(ans[int(np.argmax(v))])))
            res[f"wvote_{s}"].append(np.mean([ok(vote(ans, np.exp(z), rng)) for _ in range(20)]))
    out = {k: round(100 * float(np.mean(v)), 2) for k, v in res.items()}
    out["vs_majority"] = {k: boot_diff(v, res["majority"]) for k, v in res.items() if k != "majority"}
    return out


# ----------------------------------------------------------------------------- beta-binomial
def bb_logpmf(k, n, a, b):
    return (special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
            + special.betaln(k + a, n - k + b) - special.betaln(a, b))


def fit_models(k, n=4):
    """Beta-binomial, and a mixture of a point mass at p = 1 with a Beta (mass pi)."""
    def nll_bb(t):
        return -bb_logpmf(k, n, np.exp(t[0]), np.exp(t[1])).sum()
    r1 = optimize.minimize(nll_bb, [0.0, -1.0], method="Nelder-Mead")
    a1, b1 = np.exp(r1.x)

    def nll_mix(t):
        a, b, pi = np.exp(t[0]), np.exp(t[1]), special.expit(t[2])
        lp = np.log((1 - pi) * np.exp(bb_logpmf(k, n, a, b)) + pi * (k == n))
        return -lp.sum()
    r2 = optimize.minimize(nll_mix, [0.0, 0.0, 0.0], method="Nelder-Mead", options=dict(maxiter=4000))
    a2, b2, pi2 = np.exp(r2.x[0]), np.exp(r2.x[1]), special.expit(r2.x[2])
    return dict(bb=dict(a=a1, b=b1, nll=r1.fun), mix=dict(a=a2, b=b2, pi=pi2, nll=r2.fun))


def draw_p(fit, size, rng, kind):
    if kind == "bb":
        return rng.beta(fit["bb"]["a"], fit["bb"]["b"], size)
    f = fit["mix"]
    p = rng.beta(f["a"], f["b"], size)
    p[rng.rand(size) < f["pi"]] = 1.0
    return p


def mixed_frac_model(fit, kind, N, rng, m=400000):
    p = draw_p(fit, m, rng, kind)
    return float(np.mean(1 - p ** N - (1 - p) ** N))


def projections(k, rng, B=300):
    """Expected fraction of mixed problems at N; plug-in (p = k/4) and model based, bootstrap over questions."""
    out = {}
    fit = fit_models(k)
    kinds = ["plugin", "bb", "mix"]
    for N in NS:
        pts = {}
        for kind in kinds:
            if kind == "plugin":
                p = k / 4
                pts[kind] = float(np.mean(1 - p ** N - (1 - p) ** N))
            else:
                pts[kind] = mixed_frac_model(fit, kind, N, rng)
        boots = {kind: [] for kind in kinds}
        for _ in range(B):
            kb = rng.choice(k, len(k), replace=True)
            boots["plugin"].append(float(np.mean(1 - (kb / 4) ** N - (1 - kb / 4) ** N)))
            fb = fit_models(kb)
            for kind in ["bb", "mix"]:
                boots[kind].append(mixed_frac_model(fb, kind, N, rng, m=40000))
        out[N] = {kind: [round(100 * pts[kind], 2), round(100 * np.quantile(boots[kind], .025), 2),
                         round(100 * np.quantile(boots[kind], .975), 2)] for kind in kinds}
    # goodness of fit at N = 4
    cnt = np.bincount(k, minlength=5)
    exp = {}
    for kind in ["bb", "mix"]:
        f = fit[kind]
        pm = np.exp(bb_logpmf(np.arange(5), 4, f["a"], f["b"]))
        if kind == "mix":
            pm = (1 - f["pi"]) * pm + f["pi"] * (np.arange(5) == 4)
        exp[kind] = [round(float(x), 1) for x in pm * len(k)]
    fit_s = {kk: {a: round(float(b), 4) for a, b in v.items()} for kk, v in fit.items()}
    return out, dict(observed=cnt.tolist(), expected=exp, fit=fit_s)


# ----------------------------------------------------------------------------- simulator
def simulate(fit, kind, N, auc, rho, n_q=60000, seed=0, w_temp=1.0, keep_raw=False):
    """Per question: p from the fit; each sample right with prob p; a wrong sample takes the dominant wrong answer with
    prob rho, else a unique answer; score right ~ N(d, 1), wrong ~ N(0, 1), d = sqrt(2) Phi^-1(auc).
    Returns per-question accuracy (expected over the tie-break) of each arm."""
    rng = np.random.RandomState(seed)
    d = np.sqrt(2) * stats.norm.ppf(auc) if auc < 1 else 50.0
    p = draw_p(fit, n_q, rng, kind)
    right = rng.rand(n_q, N) < p[:, None]
    # answer codes: 0 = right, 1 = dominant wrong, 2.. = unique wrong
    dom = rng.rand(n_q, N) < rho
    code = np.where(right, 0, np.where(dom, 1, 2 + np.arange(N)[None, :]))
    s = rng.randn(n_q, N) + d * right
    z = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    arms = {}

    def vote_acc(w):
        # weight per answer code; accuracy = P(code 0 wins), ties split uniformly
        tot = np.zeros((n_q, N + 2))
        for j in range(N):
            np.add.at(tot, (np.arange(n_q), code[:, j]), w[:, j])
        mx = tot.max(1, keepdims=True)
        win = np.isclose(tot, mx) & (tot > 0)
        return win[:, 0] / win.sum(1)

    arms["majority"] = vote_acc(np.ones((n_q, N)))
    arms["oracle"] = right.any(1).astype(float)
    arms["best"] = right[np.arange(n_q), s.argmax(1)].astype(float)
    arms["wvote"] = vote_acc(np.exp(w_temp * z))
    keep = np.argsort(-s, 1)[:, :max(1, N // 2)]
    mask = np.zeros_like(s)
    np.put_along_axis(mask, keep, 1.0, 1)
    arms["top50"] = vote_acc(mask)
    arms["mixed"] = (right.any(1) & ~right.all(1)).astype(float)
    if keep_raw:
        arms["_raw"] = (code, s, right)
    return arms


def simulate_matched(fit, kind, auc, rho, n_q=60000, seed=5):
    """H-C3: weighted vote on the first 8 of 16 samples against majority on all 16 (same question, same samples)."""
    a16 = simulate(fit, kind, 16, auc, rho, n_q=n_q, seed=seed, keep_raw=True)
    code, s, right = a16["_raw"]
    n = len(code)

    def vote_acc(c, w):
        N = c.shape[1]
        tot = np.zeros((n, 18))
        for j in range(N):
            np.add.at(tot, (np.arange(n), c[:, j]), w[:, j])
        mx = tot.max(1, keepdims=True)
        win = np.isclose(tot, mx) & (tot > 0)
        return win[:, 0] / win.sum(1)
    s8 = s[:, :8]
    z = (s8 - s8.mean(1, keepdims=True)) / (s8.std(1, keepdims=True) + 1e-9)
    return dict(majority=vote_acc(code, np.ones_like(s)), wvote=vote_acc(code[:, :8], np.exp(z)))


def summarise(arms):
    out = {k: round(100 * float(v.mean()), 2) for k, v in arms.items()}
    for a in ["best", "wvote", "top50", "oracle"]:
        diff = arms[a] - arms["majority"]
        out[f"gain_{a}"] = round(100 * float(diff.mean()), 2)
        out[f"sd_{a}"] = round(float(diff.std()), 4)           # per-problem sd of the paired difference
        out[f"p_plus_{a}"] = round(100 * float(np.mean(diff > 1e-9)), 2)
        out[f"p_minus_{a}"] = round(100 * float(np.mean(diff < -1e-9)), 2)
    return out


def mde(sd, n, alpha=0.05, power=0.8):
    return 100 * (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * sd / np.sqrt(n)


def rule_power(arms, arm, n, thr, reps=4000, seed=1):
    """P(observed gain >= thr points and lower 95% bound > 0) for a study of n problems, normal approximation of the
    paired bootstrap, resampling problems from the simulated population."""
    rng = np.random.RandomState(seed)
    diff = arms[arm] - arms["majority"]
    idx = rng.randint(0, len(diff), (reps, n))
    x = diff[idx]
    m, se = x.mean(1), x.std(1) / np.sqrt(n)
    return round(float(np.mean((100 * m >= thr) & (m - 1.96 * se > 0))), 3)


def main():
    rng = np.random.RandomState(0)
    report = {}
    for m, cfg in MODELS.items():
        d = load(m)
        g = d.groupby("uid").agg(k=("ok", "sum"), typ=("typ", "first"))
        k = g.k.to_numpy().astype(int)
        agree = []
        for _, x in d[~d.ok].groupby("uid"):
            a = x.ans.fillna(-9e9).round(4).tolist()
            agree += [a[i] == a[j] for i in range(len(a)) for j in range(i + 1, len(a))]
        p_agree = float(np.mean(agree))
        rho = float(np.sqrt(p_agree))
        R = dict(n_problems=len(k), p_two_wrong_agree=round(p_agree, 3), rho=round(rho, 3))
        R["observed_N4"] = observed_arms(d)
        R["mixed_projection"], R["fit"] = projections(k, rng)
        R["mixed_projection_by_type"] = {}
        for t, gt in g.groupby("typ"):
            kt = gt.k.to_numpy().astype(int)
            ft = fit_models(kt)
            R["mixed_projection_by_type"][t] = {N: round(100 * mixed_frac_model(ft, "mix", N, rng), 2) for N in NS}
        fit = fit_models(k)
        kind = "mix" if fit["mix"]["nll"] < fit["bb"]["nll"] - 2 else "bb"
        R["sim_kind"] = kind
        sims = {}
        for lab, auc in [("auc", cfg["auc"]), ("auc_lo", cfg["auc_lo"]), ("auc_hi", cfg["auc_hi"]),
                         ("lit_0.590", 0.590), ("lit_0.623", 0.623), ("perfect", 1.0)]:
            sims[lab] = {}
            for N in NS:
                arms = simulate(fit, kind, N, auc, rho, seed=N)
                S = summarise(arms)
                S["mde80_wvote"] = {n: round(mde(S["sd_wvote"], n), 2) for n in BUDGET_N}
                S["mde80_best"] = {n: round(mde(S["sd_best"], n), 2) for n in BUDGET_N}
                if lab in ("auc", "auc_hi", "lit_0.590", "lit_0.623"):
                    S["rule_power_wvote_thr1"] = {n: rule_power(arms, "wvote", n, 1.0) for n in BUDGET_N}
                    S["rule_power_wvote_thr0"] = {n: rule_power(arms, "wvote", n, 0.0) for n in BUDGET_N}
                sims[lab][N] = S
        R["sim"] = sims
        R["sim_matched_wvote8_vs_majority16"] = {}
        for lab, auc in [("auc", cfg["auc"]), ("lit_0.590", 0.590), ("lit_0.623", 0.623)]:
            mm = simulate_matched(fit, kind, auc, rho)
            R["sim_matched_wvote8_vs_majority16"][lab] = dict(
                gain=round(100 * float((mm["wvote"] - mm["majority"]).mean()), 2),
                rule_power_thr05={n: rule_power(mm, "wvote", n, 0.5) for n in BUDGET_N})
        report[m] = R
    json.dump(report, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
