"""Estimator engine for tabular causal questions: a formal specification (method, treatment, outcome, controls, instrument,
running variable, time variable) goes in, a point effect comes out. Deterministic, CPU only; the language model's job is to produce the
specification from the question and the column descriptions (the same architecture as the CLadder engine)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _clean(df, cols):
    d = df[list(dict.fromkeys(cols))].apply(pd.to_numeric, errors="coerce").dropna()
    return d


def ols(df, T, Y, C):
    d = _clean(df, [T, Y] + C)
    X = sm.add_constant(d[[T] + C], has_constant="add")
    return float(sm.OLS(d[Y], X).fit().params[T])


def iv2sls(df, T, Y, C, Z):
    d = _clean(df, [T, Y, Z] + C)
    W = sm.add_constant(d[C], has_constant="add") if C else pd.DataFrame({"const": np.ones(len(d))}, index=d.index)
    first = sm.OLS(d[T], pd.concat([W, d[[Z]]], axis=1)).fit()
    that = first.fittedvalues.rename("that")
    sec = sm.OLS(d[Y], pd.concat([W, that], axis=1)).fit()
    return float(sec.params["that"])


def did(df, T, Y, C, P):
    d = _clean(df, [T, Y, P] + C)
    d["tp"] = d[T] * d[P]
    X = sm.add_constant(d[[T, P, "tp"] + C], has_constant="add")
    return float(sm.OLS(d[Y], X).fit().params["tp"])


def rdd(df, T, Y, C, R, cutoff=None, bw=None):
    d = _clean(df, [T, Y, R] + C)
    if cutoff is None:
        cutoff = float(d.loc[d[T] > 0.5, R].min())       # sharp design: the smallest running value that is treated
    z = d[R] - cutoff
    if bw is None:
        bw = float(z.abs().quantile(0.5))
    s = d[z.abs() <= bw].copy()
    zz = s[R] - cutoff
    s["z"], s["zt"] = zz, zz * s[T]
    X = sm.add_constant(s[[T, "z", "zt"] + C], has_constant="add")
    return float(sm.OLS(s[Y], X).fit().params[T])


def psm_att(df, T, Y, C, k=1):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import NearestNeighbors
    d = _clean(df, [T, Y] + C)
    Xc = (d[C] - d[C].mean()) / d[C].std().replace(0, 1)
    ps = LogisticRegression(max_iter=1000).fit(Xc, d[T]).predict_proba(Xc)[:, 1]
    t, c = np.where(d[T] > 0.5)[0], np.where(d[T] <= 0.5)[0]
    nn = NearestNeighbors(n_neighbors=k).fit(ps[c].reshape(-1, 1))
    idx = nn.kneighbors(ps[t].reshape(-1, 1))[1]
    yc = d[Y].values[c][idx].mean(1)
    return float((d[Y].values[t] - yc).mean())


def ipw_ate(df, T, Y, C):
    from sklearn.linear_model import LogisticRegression
    d = _clean(df, [T, Y] + C)
    Xc = (d[C] - d[C].mean()) / d[C].std().replace(0, 1)
    ps = np.clip(LogisticRegression(max_iter=1000).fit(Xc, d[T]).predict_proba(Xc)[:, 1], 0.01, 0.99)
    t, y = d[T].values, d[Y].values
    return float((t * y / ps).mean() - ((1 - t) * y / (1 - ps)).mean())


def twfe(df, T, Y, C, unit, time):
    d = _clean(df, [T, Y, unit, time] + [c for c in C])
    cols = [T, Y] + [c for c in C if d[c].groupby(d[unit]).nunique().max() > 1]      # time-invariant controls are absorbed by the unit effect
    z = d[cols].copy()
    for g in (unit, time):
        z = z - z.groupby(d[g]).transform("mean") + z.mean()
    X = sm.add_constant(z.drop(columns=[Y]), has_constant="add")
    return float(sm.OLS(z[Y], X).fit().params[T])


def frontdoor_linear(df, T, Y, C, M):
    """Linear front-door: effect of T on M times effect of M on Y holding T (controls included in both stages)."""
    d = _clean(df, [T, Y, M] + C)
    a = sm.OLS(d[M], sm.add_constant(d[[T] + C], has_constant="add")).fit().params[T]
    b = sm.OLS(d[Y], sm.add_constant(d[[M, T] + C], has_constant="add")).fit().params[M]
    return float(a * b)
