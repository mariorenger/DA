"""Selecting an identification specification among candidates written by a language model, without gold labels (Round 107).

A candidate is a dict: strategy, causal_quantity, treatments, outcomes, controls, instrument, running_variable, cutoff, time_variable, group_variable.
violations() tests a candidate against the data table; select() picks one by agreement between candidates, by the data checks, or by both. There is no tuned weight.
"""
from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pandas as pd

RCT, CE, IV, RDD, DID = "RCT", "Conditional Exogeneity", "Instrumental Variable", "Regression Discontinuity", "Difference-in-Differences"
SPECIFIC = {IV: ("instrument",), RDD: ("running_variable", "cutoff"), DID: ("group_variable", "time_variable")}


def _low(v):
    return str(v).strip().lower()


def _set(v):
    if v is None:
        return frozenset()
    return frozenset(_low(x) for x in (v if isinstance(v, (list, tuple, set)) else [v]) if str(x).strip())


def specific(s):
    out = []
    for f in SPECIFIC.get(s.get("strategy"), ()):
        v = s.get(f)
        out.append(None if v is None else round(float(v), 6) if f == "cutoff" else _set(v))
    return tuple(out)


def canon(s):
    """Hashable form: two candidates with the same form state the same specification."""
    return (s.get("strategy"), _low(s.get("causal_quantity")), _set(s.get("treatments")), _set(s.get("outcomes")), _set(s.get("controls")), specific(s))


def agreement(a, b):
    """Mean agreement of two candidates over six parts, between 0 and 1."""
    a, b = canon(a), canon(b)
    union = a[4] | b[4]
    ctrl = len(a[4] & b[4]) / len(union) if union else 1.0
    if a[0] != b[0]:
        spec = 0.0
    else:
        spec = float(np.mean([x == y for x, y in zip(a[5], b[5])])) if a[5] else 1.0
    return ((a[0] == b[0]) + (a[1] == b[1]) + (a[2] == b[2]) + (a[3] == b[3]) + ctrl + spec) / 6


# ---------------------------------------------------------------- data checks
def _num(df, c):
    return pd.to_numeric(df[c], errors="coerce")


def _first(v):
    v = v if isinstance(v, (list, tuple)) else [v] if v else []
    return v[0] if v else None


def _demean2(x, g, t, it=12):
    for _ in range(it):
        x = x - x.groupby(g).transform("mean")
        x = x - x.groupby(t).transform("mean")
    return x


def violations(s, df, pool_controls=()):
    """(names of the violated basic checks, names of the violated design checks) of one candidate on the table df."""
    cols, basic, design = set(df.columns), [], []
    T, Y, C = _first(s.get("treatments")), _first(s.get("outcomes")), list(s.get("controls") or [])
    t_ok, y_ok = T in cols, Y in cols
    if not t_ok:
        basic.append("treatment_missing")
    if not y_ok:
        basic.append("outcome_missing")
    if T is not None and T == Y:
        basic.append("treatment_is_outcome")
    if t_ok and df[T].nunique(dropna=True) < 2:
        basic.append("treatment_constant")
    if any(c not in cols for c in C):
        basic.append("control_missing")
    if set(C) & {T, Y}:
        basic.append("control_is_treatment_or_outcome")
    st, d = s.get("strategy"), _num(df, T) if t_ok else None
    if st not in (RCT, CE, IV, RDD, DID):
        design.append("strategy_unknown")
    elif st == CE:
        if not C:
            design.append("ce_without_controls")
    elif st == RCT and d is not None and d.nunique() == 2:
        hi = d == d.max()
        for c in pool_controls:
            if c in cols and c not in (T, Y):
                x = _num(df, c)
                sd = np.sqrt((x[hi].var() + x[~hi & d.notna()].var()) / 2)
                if sd > 0 and abs(x[hi].mean() - x[~hi & d.notna()].mean()) / sd > 0.25:
                    design.append("rct_unbalanced")
                    break
    elif st == IV:
        Z = [z for z in (s.get("instrument") if isinstance(s.get("instrument"), (list, tuple)) else [s.get("instrument")]) if z]
        if not Z or any(z not in cols for z in Z) or T in Z:
            design.append("iv_fields")
        elif d is not None and first_stage_f(df, T, Z, [c for c in C if c in cols and c not in Z + [T, Y]]) < 10:
            design.append("iv_weak")
    elif st == RDD:
        r, c0 = s.get("running_variable"), s.get("cutoff")
        if r not in cols or c0 is None:
            design.append("rdd_fields")
        else:
            z = _num(df, r) - float(c0)
            if (z < 0).sum() < 10 or (z >= 0).sum() < 10:
                design.append("rdd_cutoff_outside")
            elif d is not None and T != r and treatment_jump(z, d) < 0.2:
                design.append("rdd_no_jump")
    elif st == DID:
        g, t = s.get("group_variable"), s.get("time_variable")
        if g not in cols or t not in cols or g == t:
            design.append("did_fields")
        else:
            if df.groupby(g)[t].nunique().max() < 2:
                design.append("did_no_panel")
            elif d is not None:
                w = pd.DataFrame({"d": d, "g": df[g], "t": df[t]}).dropna()
                if len(w) < 10 or w.d.std() == 0 or _demean2(w.d, w.g, w.t).std() < 1e-6 * max(w.d.std(), 1e-12) + 1e-10:
                    design.append("did_absorbed")
    return basic, design


def first_stage_f(df, T, Z, C):
    w = df[list(dict.fromkeys([T] + Z + C))].apply(pd.to_numeric, errors="coerce").dropna()
    if len(w) < 10 + len(Z) + len(C):
        return 0.0
    y, one = w[T].to_numpy(float), np.ones((len(w), 1))
    base = np.hstack([one, w[C].to_numpy(float)]) if C else one
    full = np.hstack([base, w[Z].to_numpy(float)])
    rss = lambda X: float(((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum())
    r1, r0, dof = rss(full), rss(base), len(w) - full.shape[1]
    return float("inf") if r1 <= 1e-12 * max(r0, 1e-300) else (r0 - r1) / len(Z) / (r1 / dof)


def treatment_jump(z, d):
    """Jump of the treatment at the cutoff, in units of its range, within the nearest quarter of the rows (at least 10 on each side)."""
    w = pd.DataFrame({"z": z, "d": d}).dropna()
    rng = w.d.max() - w.d.min()
    if not rng > 0:
        return 0.0
    k = max(10, len(w) // 8)
    left, right = w[w.z < 0].nlargest(k, "z"), w[w.z >= 0].nsmallest(k, "z")
    return abs(right.d.mean() - left.d.mean()) / rng if len(left) and len(right) else 0.0


# ---------------------------------------------------------------- selection
def _consensus(idx, cands):
    """Index of the candidate that agrees most with the others in idx (earliest on ties)."""
    if len(idx) == 1:
        return idx[0]
    return max(idx, key=lambda i: (round(np.mean([agreement(cands[i], cands[j]) for j in idx if j != i]), 9), -i))


def select(cands, viol=None, how="D"):
    """Index of the selected candidate. viol: list of (basic, design) from violations(), needed by D, G and K."""
    n = len(cands)
    if n == 0:
        return None
    allidx = list(range(n))
    if how == "V":
        cnt = Counter(canon(c) for c in cands)
        return max(allidx, key=lambda i: (cnt[canon(cands[i])], -i))
    if how == "C":
        return _consensus(allidx, cands)
    tot = [len(b) + len(d) for b, d in viol]
    if how == "K":
        return min(allidx, key=lambda i: (tot[i], i))
    if how == "G":
        m = min(tot)
        return _consensus([i for i in allidx if tot[i] == m], cands)
    if how == "D":
        votes = Counter(c.get("strategy") for c in cands)
        order = sorted(votes, key=lambda s: (-votes[s], next(i for i in allidx if cands[i].get("strategy") == s)))
        pick = next((s for s in order if any(not viol[i][1] for i in allidx if cands[i].get("strategy") == s)), order[0])
        idx = [i for i in allidx if cands[i].get("strategy") == pick]
        m = min(tot[i] for i in idx)
        return _consensus([i for i in idx if tot[i] == m], cands)
    raise ValueError(how)


def placebo(cands, viol, draws=200, seed=0):
    """Selections of D when the check results are permuted among the candidates of the item."""
    rng, out = random.Random(seed), []
    for _ in range(draws):
        v = list(viol)
        rng.shuffle(v)
        out.append(select(cands, v, "D"))
    return out


# ---------------------------------------------------------------- fixed estimator and floor
def estimate(s, df):
    """(effect, reason) of the standard linear estimator of the stated strategy."""
    import warnings
    import statsmodels.api as sm
    warnings.filterwarnings("ignore")                                                    # rank-deficient designs are resolved by the pseudo-inverse
    T, Y = _first(s.get("treatments")), _first(s.get("outcomes"))
    st, cols = s.get("strategy"), set(df.columns)
    C = [c for c in (s.get("controls") or []) if c in cols and c not in (T, Y)]
    try:
        if Y not in cols or (T not in cols and st != RDD):
            return None, "missing_columns"
        X = design_matrix(df, C)
        y = _num(df, Y).rename("_y")
        if st in (RCT, CE):
            w = pd.concat([y, _num(df, T).rename("_d"), X], axis=1).dropna()
            return float(sm.OLS(w["_y"], sm.add_constant(w.drop(columns="_y").astype(float), has_constant="add")).fit().params["_d"]), None
        if st == IV:
            Z = [z for z in (s["instrument"] if isinstance(s["instrument"], (list, tuple)) else [s["instrument"]]) if z in cols]
            w = pd.concat([y, _num(df, T).rename("_d"), X] + [_num(df, z).rename(f"_z{i}") for i, z in enumerate(Z)], axis=1).dropna()
            W = sm.add_constant(w[list(X.columns)].astype(float), has_constant="add") if len(X.columns) else pd.DataFrame({"const": 1.0}, index=w.index)
            hat = sm.OLS(w["_d"], pd.concat([W, w[[c for c in w if c.startswith("_z")]]], axis=1)).fit().fittedvalues.rename("_dh")
            return float(sm.OLS(w["_y"], pd.concat([W, hat], axis=1)).fit().params["_dh"]), None
        if st == DID:
            g, t = s.get("group_variable"), s.get("time_variable")
            w = pd.concat([y, _num(df, T).rename("_d"), X, df[g].rename("_g"), df[t].rename("_t")], axis=1).dropna()
            z = _demean2(w.drop(columns=["_g", "_t"]).astype(float), w["_g"], w["_t"])
            z = z[["_y", "_d"] + [c for c in X.columns if z[c].std() > 1e-9]]
            if z["_d"].std() < 1e-9:
                return None, "absorbed"
            return float(sm.OLS(z["_y"], z.drop(columns="_y")).fit().params["_d"]), None
        if st == RDD:
            r = _num(df, s["running_variable"]) - float(s["cutoff"])
            w = pd.concat([y, r.rename("_r")], axis=1).dropna()
            h = float(w["_r"].abs().quantile(0.5))
            w = w[w["_r"].abs() <= h]
            w["_a"] = (w["_r"] >= 0).astype(float)
            w["_ar"] = w["_a"] * w["_r"]
            return float(sm.OLS(w["_y"], sm.add_constant(w[["_a", "_r", "_ar"]], has_constant="add")).fit().params["_a"]), None
        return None, "strategy_unknown"
    except Exception as e:                                                               # a specification that cannot be estimated is a miss
        return None, type(e).__name__


def design_matrix(df, C, max_levels=30):
    parts = []
    for c in C:
        x = _num(df, c)
        if x.notna().mean() >= 0.7:
            parts.append(x.rename(c))
        elif 2 <= df[c].nunique() <= max_levels:
            parts.append(pd.get_dummies(df[c].astype(str), prefix=c, drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
    return X[[c for c in X.columns if X[c].nunique() > 1]]


def raw_difference(s, df):
    """Floor: slope of the outcome on the treatment, no strategy and no controls."""
    T, Y = _first(s.get("treatments")), _first(s.get("outcomes"))
    if T not in df.columns or Y not in df.columns:
        return None
    w = pd.DataFrame({"d": _num(df, T), "y": _num(df, Y)}).dropna()
    return float(np.cov(w.d, w.y)[0, 1] / w.d.var()) if len(w) > 2 and w.d.var() > 0 else None
