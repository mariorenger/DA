"""Unified Epistemic Causal Audit Module for BayesFalsify+.

Integrates three peer-reviewed statistical/econometric extensions cleanly under the
Factorized Posterior P(phi, c | Q, M, D) WITHOUT any rule-based spec override:

1. Cross-Fitted Orthogonal DML / AIPW Estimator Audit (Chernozhukov et al., 2018,
   The Econometrics Journal, 21(1):C1-C68):
   Strictly conditioned on the LLM's own declared identification spec `phi`, computes
   a cross-fitted orthogonal reference estimate (PLR-DML / AIPW for CE/RCT, FWL-2SLS
   for IV, clustered TWFE for DiD, local linear triangular kernel for RDD) to:
     (a) compute Estimator-Spec Concordance z-score against the LLM's Python script,
     (b) decompose CRB v3 error into Identification Error vs Estimation Coding Error.

2. 2D Epistemic Sensitivity Certificate (Cinelli & Hazlett, 2020, JRSS-B, 82(1):39-67):
   Computes exact closed-form Robustness Values RV_{q=1} and RV_{q=1, alpha=0.05}
   plus partial R^2_{Y ~ D | X}, complementing testable design E-value E_falsify
   (Vovk & Wang, 2021) with untestable unobserved-confounding fragility bounds.

3. Extended Refutation Battery:
   - RDD Boundary Density Manipulation Check (inspired by Cattaneo, Jansson & Ma, 2020, JASA).
   - 80% Subsample Refutation Stability (DoWhy subset refutation; Sharma & Kiciman, 2020).
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Cinelli & Hazlett (2020, JRSS-B) Exact Robustness Value RV_q
# =============================================================================

def compute_cinelli_hazlett_rv(
    estimate: float,
    se: float,
    df_resid: int,
    q: float = 1.0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Exact closed-form partial R^2 and Robustness Values RV_q, RV_{q,alpha}.

    Reference: Cinelli & Hazlett (2020), "Making Sense of Sensitivity: Extending Omitted
    Variable Bias", Journal of the Royal Statistical Society: Series B, 82(1), 39-67.
    """
    if (
        estimate is None
        or se is None
        or not (math.isfinite(estimate) and math.isfinite(se) and se > 0)
        or df_resid < 3
    ):
        return {"ok": False, "reason": "invalid_inputs"}

    t_val = abs(float(estimate)) / float(se)
    df_f = float(df_resid)
    r2_yd_x = (t_val * t_val) / (t_val * t_val + df_f)
    f_yd_x = t_val / math.sqrt(df_f)

    def _rv_from_f(f_val: float) -> float:
        if f_val <= 0.0:
            return 0.0
        f2 = f_val * f_val
        return float(0.5 * (math.sqrt(f2 * f2 + 4.0 * f2) - f2))

    f_q = float(q) * f_yd_x
    rv_q = _rv_from_f(f_q)

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, df_resid - 1)))
    f_crit = t_crit / math.sqrt(max(1.0, df_f - 1.0))
    f_qa = max(0.0, f_q - f_crit)
    rv_qa = _rv_from_f(f_qa)

    return {
        "ok": True,
        "t_stat": round(t_val, 4),
        "df_resid": int(df_resid),
        "partial_r2_yd_x": round(r2_yd_x, 5),
        "f_yd_x": round(f_yd_x, 5),
        "rv_q": round(rv_q, 5),
        "rv_q_alpha": round(rv_qa, 5),
        "q": float(q),
        "alpha": float(alpha),
    }


# =============================================================================
# 2. Cross-Fitted Orthogonal DML / AIPW & Strategy-Consistent Spec Reference
# =============================================================================

def _prepare_numeric_matrix(df: pd.DataFrame, cols: List[str], max_dummies: int = 30) -> pd.DataFrame:
    """Convert control columns to clean numeric matrix (numeric + bounded one-hot for low-card strings)."""
    parts = []
    for c in cols:
        if c not in df.columns:
            continue
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.7:
            parts.append(num.rename(c))
        else:
            nunq = int(s.nunique(dropna=True))
            if 2 <= nunq <= max_dummies:
                dums = pd.get_dummies(s.astype(str), prefix=c, drop_first=True, dtype=float)
                parts.append(dums)
    if not parts:
        return pd.DataFrame(index=df.index)
    X = pd.concat(parts, axis=1)
    # Drop constant columns
    keep = [c for c in X.columns if X[c].nunique(dropna=True) >= 2]
    return X[keep]


def estimate_dml_plr(
    df: pd.DataFrame,
    t_col: str,
    y_col: str,
    ctrl_cols: List[str],
    n_splits: int = 5,
    seed: int = 42,
    use_gbm: bool = True,
) -> Dict[str, Any]:
    """Cross-fitted Robinson Partial-Linear DML (Chernozhukov et al., 2018)."""
    if t_col not in df.columns or y_col not in df.columns:
        return {"ok": False, "reason": "missing_t_or_y"}

    d_num = pd.to_numeric(df[t_col], errors="coerce")
    y_num = pd.to_numeric(df[y_col], errors="coerce")
    X_df = _prepare_numeric_matrix(df, [c for c in ctrl_cols if c not in (t_col, y_col)])

    work = pd.concat([d_num.rename("_d"), y_num.rename("_y"), X_df], axis=1).dropna()
    n = len(work)
    if n < 30 or work["_d"].nunique() < 2 or work["_y"].nunique() < 2:
        return {"ok": False, "reason": "too_few_rows"}
    if n > 25_000:
        work = work.sample(n=25_000, random_state=seed)
        n = len(work)

    d = work["_d"].to_numpy(dtype=float)
    y = work["_y"].to_numpy(dtype=float)
    x_cols = [c for c in work.columns if c not in ("_d", "_y")]

    if not x_cols:
        # No controls: simple difference-in-means / bivariate OLS with HC1 SE
        m = sm.OLS(y, sm.add_constant(d, has_constant="add")).fit(cov_type="HC1")
        est, se = float(m.params[1]), float(m.bse[1])
        return {
            "ok": True,
            "method": "ols_unadjusted",
            "estimate": est,
            "se": se if math.isfinite(se) and se > 0 else None,
            "n": n,
            "n_controls": 0,
            "df_resid": max(1, int(m.df_resid)),
        }

    X = work[x_cols].to_numpy(dtype=float)
    k = min(n_splits, max(2, n // 15))
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    y_hat = np.zeros(n, dtype=float)
    d_hat = np.zeros(n, dtype=float)

    use_nonlinear = bool(use_gbm and n >= 150 and X.shape[1] >= 2)
    alphas = np.logspace(-3, 3, 13)

    for tr_idx, te_idx in kf.split(X):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        # Ridge nuisance
        m_y = RidgeCV(alphas=alphas).fit(X_tr, y[tr_idx])
        m_d = RidgeCV(alphas=alphas).fit(X_tr, d[tr_idx])
        py = m_y.predict(X_te)
        pd_pred = m_d.predict(X_te)
        if use_nonlinear:
            # Blend regularized linear + shallow HistGradientBoosting for nonlinear confounders (e.g., IHDP)
            gb_y = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, random_state=seed)
            gb_d = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, random_state=seed)
            gb_y.fit(X_tr, y[tr_idx])
            gb_d.fit(X_tr, d[tr_idx])
            py = 0.5 * py + 0.5 * gb_y.predict(X_te)
            pd_pred = 0.5 * pd_pred + 0.5 * gb_d.predict(X_te)
        y_hat[te_idx] = py
        d_hat[te_idx] = pd_pred

    v = d - d_hat
    u = y - y_hat
    denom = float(np.sum(v * v))
    if denom <= 1e-12:
        return {"ok": False, "reason": "degenerate_treatment_residual"}

    theta = float(np.sum(v * u) / denom)
    psi = v * (u - theta * v)
    se = float(math.sqrt(float(np.sum(psi * psi))) / denom)
    res: Dict[str, Any] = {
        "ok": True,
        "method": "dml_plr_hybrid" if use_nonlinear else "dml_plr_ridge",
        "estimate": theta,
        "se": se if math.isfinite(se) and se > 0 else None,
        "n": n,
        "n_controls": len(x_cols),
        "df_resid": max(1, n - len(x_cols) - 2),
    }

    # If binary treatment {0, 1}, also compute cross-fitted AIPW (Doubly Robust) for comparison
    uniq_d = set(np.unique(d))
    if uniq_d == {0.0, 1.0} and (d == 1.0).sum() >= 15 and (d == 0.0).sum() >= 15:
        aipw = _estimate_aipw_binary(X, d, y, k=k, seed=seed)
        if aipw.get("ok"):
            res["aipw_estimate"] = aipw["estimate"]
            res["aipw_se"] = aipw["se"]
    return res


def _estimate_aipw_binary(
    X: np.ndarray, d: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42
) -> Dict[str, Any]:
    """Cross-fitted Augmented Inverse Probability Weighting (AIPW) for binary treatment."""
    n = len(y)
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    mu1 = np.zeros(n, dtype=float)
    mu0 = np.zeros(n, dtype=float)
    ehat = np.zeros(n, dtype=float)
    alphas = np.logspace(-3, 3, 11)

    for tr_idx, te_idx in kf.split(X):
        d_tr = d[tr_idx]
        if (d_tr == 1.0).sum() < 5 or (d_tr == 0.0).sum() < 5:
            return {"ok": False, "reason": "fold_class_imbalance"}
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        clf = LogisticRegression(C=1.0, max_iter=300).fit(X_tr, d_tr.astype(int))
        ehat[te_idx] = np.clip(clf.predict_proba(X_te)[:, 1], 0.05, 0.95)
        m1 = RidgeCV(alphas=alphas).fit(X_tr[d_tr == 1.0], y[tr_idx][d_tr == 1.0])
        m0 = RidgeCV(alphas=alphas).fit(X_tr[d_tr == 0.0], y[tr_idx][d_tr == 0.0])
        mu1[te_idx] = m1.predict(X_te)
        mu0[te_idx] = m0.predict(X_te)

    scores = (mu1 - mu0) + d * (y - mu1) / ehat - (1.0 - d) * (y - mu0) / (1.0 - ehat)
    est = float(np.mean(scores))
    se = float(np.std(scores, ddof=1) / math.sqrt(n))
    return {"ok": math.isfinite(est) and math.isfinite(se) and se > 0, "estimate": est, "se": se}


def _estimate_iv_2sls_ref(
    df: pd.DataFrame, t_col: str, y_col: str, z_cols: List[str], ctrl_cols: List[str]
) -> Dict[str, Any]:
    """Clean FWL-2SLS reference estimator strictly conditioned on LLM's declared IV spec."""
    z_p = [z for z in z_cols if z in df.columns and z not in (t_col, y_col)]
    if not z_p or t_col not in df.columns or y_col not in df.columns:
        return {"ok": False, "reason": "missing_iv_cols"}
    X_df = _prepare_numeric_matrix(df, [c for c in ctrl_cols if c not in ({t_col, y_col} | set(z_p))])
    Z_df = df[z_p].apply(pd.to_numeric, errors="coerce")
    work = pd.concat(
        [pd.to_numeric(df[y_col], errors="coerce").rename("_y"), pd.to_numeric(df[t_col], errors="coerce").rename("_d"), Z_df, X_df],
        axis=1,
    ).dropna()
    n = len(work)
    if n < 25 or work["_d"].nunique() < 2:
        return {"ok": False, "reason": "too_few_rows"}
    y = work["_y"].to_numpy(dtype=float)
    d = work["_d"].to_numpy(dtype=float)
    Z_mat = work[z_p].to_numpy(dtype=float)
    x_cols = [c for c in X_df.columns if c in work.columns]
    C_mat = np.column_stack([np.ones(n), work[x_cols].to_numpy(dtype=float)]) if x_cols else np.ones((n, 1))
    # Stage 1: project D on [Z, C]
    W1 = np.column_stack([Z_mat, C_mat])
    beta1, *_ = np.linalg.lstsq(W1, d, rcond=None)
    d_hat = W1 @ beta1
    # Stage 2: OLS Y on [d_hat, C], with structural residuals using true D
    W2_hat = np.column_stack([d_hat, C_mat])
    W2_act = np.column_stack([d, C_mat])
    beta2, *_ = np.linalg.lstsq(W2_hat, y, rcond=None)
    resid = y - W2_act @ beta2
    df_r = max(1, n - W2_hat.shape[1])
    try:
        bread = np.linalg.pinv(W2_hat.T @ W2_hat)
        meat = (W2_hat * resid[:, None]).T @ (W2_hat * resid[:, None])
        vcov = (n / df_r) * (bread @ meat @ bread)
        se = float(math.sqrt(max(0.0, float(vcov[0, 0]))))
    except Exception:
        se = float("nan")
    est = float(beta2[0])
    if not math.isfinite(est):
        return {"ok": False, "reason": "non_finite"}
    return {
        "ok": True,
        "method": "iv_2sls_hc1",
        "estimate": est,
        "se": se if math.isfinite(se) and se > 0 else None,
        "n": n,
        "df_resid": df_r,
    }


def _estimate_did_twfe_ref(
    df: pd.DataFrame, t_col: str, y_col: str, g_col: Optional[str], time_col: Optional[str], ctrl_cols: List[str]
) -> Dict[str, Any]:
    """Within-demeaned TWFE reference estimator strictly conditioned on LLM's declared DiD spec."""
    if not (g_col and time_col and all(c in df.columns for c in (t_col, y_col, g_col, time_col))):
        return {"ok": False, "reason": "missing_did_cols"}
    c_clean = [c for c in ctrl_cols if c not in {t_col, y_col, g_col, time_col}]
    X_df = _prepare_numeric_matrix(df, c_clean)
    work = pd.concat(
        [
            pd.to_numeric(df[y_col], errors="coerce").rename("_y"),
            pd.to_numeric(df[t_col], errors="coerce").rename("_d"),
            df[g_col].rename("_g"),
            df[time_col].rename("_t"),
            X_df,
        ],
        axis=1,
    ).dropna()
    n = len(work)
    if n < 25 or work["_d"].nunique() < 2 or work["_g"].nunique() < 2 or work["_t"].nunique() < 2:
        return {"ok": False, "reason": "too_few_rows"}
    num_cols = ["_y", "_d"] + [c for c in X_df.columns if c in work.columns]
    # Alternating projections (2-way demeaning for balanced/unbalanced panels)
    arr = work[num_cols].copy().astype(float)
    g_codes = work["_g"]
    t_codes = work["_t"]
    for _ in range(12):
        arr = arr - arr.groupby(g_codes).transform("mean")
        arr = arr - arr.groupby(t_codes).transform("mean")
    if arr["_d"].std() < 1e-10:
        return {"ok": False, "reason": "collinear_after_twfe"}
    X_reg = arr[["_d"] + [c for c in X_df.columns if c in work.columns]]
    keep = [c for c in X_reg.columns if X_reg[c].std() > 1e-10]
    if "_d" not in keep:
        return {"ok": False, "reason": "treatment_absorbed_by_fe"}
    m = sm.OLS(arr["_y"], X_reg[keep]).fit(cov_type="cluster", cov_kwds={"groups": g_codes})
    est, se = float(m.params["_d"]), float(m.bse["_d"])
    df_r = max(1, n - int(g_codes.nunique()) - int(t_codes.nunique()) - len(keep))
    return {
        "ok": math.isfinite(est),
        "method": "did_twfe_clustered",
        "estimate": est,
        "se": se if math.isfinite(se) and se > 0 else None,
        "n": n,
        "df_resid": df_r,
    }


def _estimate_rdd_local_linear_ref(
    df: pd.DataFrame, t_col: str, y_col: str, rv_col: Optional[str], cutoff: Optional[float]
) -> Dict[str, Any]:
    """Triangular-kernel local linear RDD estimator strictly conditioned on LLM's declared RDD spec."""
    if not (rv_col and cutoff is not None and all(c in df.columns for c in (y_col, rv_col))):
        return {"ok": False, "reason": "missing_rdd_cols"}
    co = float(cutoff)
    r = pd.to_numeric(df[rv_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    sub = pd.DataFrame({"r": r, "y": y}).dropna()
    sub["xc"] = sub["r"] - co
    if (sub["xc"] < 0).sum() < 10 or (sub["xc"] >= 0).sum() < 10:
        return {"ok": False, "reason": "insufficient_support"}
    sd = float(sub["xc"].std())
    if not math.isfinite(sd) or sd <= 1e-12:
        return {"ok": False, "reason": "const_rv"}
    # Silverman-like bandwidth expanded if needed to keep >= 15 obs per side
    h = 1.06 * sd * (len(sub) ** (-0.2))
    loc = sub[sub["xc"].abs() <= h]
    if (loc["xc"] < 0).sum() < 15 or (loc["xc"] >= 0).sum() < 15:
        h = float(np.percentile(sub["xc"].abs(), 50))
        loc = sub[sub["xc"].abs() <= max(h, 1e-9)]
    if (loc["xc"] < 0).sum() < 8 or (loc["xc"] >= 0).sum() < 8:
        return {"ok": False, "reason": "too_few_local_obs"}
    w = np.maximum(1e-6, 1.0 - loc["xc"].abs() / max(h, 1e-9))
    above = (loc["xc"] >= 0).astype(float)
    X = pd.DataFrame({"const": 1.0, "above": above, "xc": loc["xc"], "inter": above * loc["xc"]})
    m = sm.WLS(loc["y"], X, weights=w).fit(cov_type="HC1")
    est, se = float(m.params["above"]), float(m.bse["above"])
    return {
        "ok": math.isfinite(est),
        "method": "rdd_local_linear_tri",
        "estimate": est,
        "se": se if math.isfinite(se) and se > 0 else None,
        "n": len(loc),
        "bandwidth": round(h, 5),
        "df_resid": max(1, int(m.df_resid)),
    }


def compute_orthogonal_spec_reference(
    df: pd.DataFrame,
    spec: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute zero-gold orthogonal/econometric reference estimate for the LLM's own spec `phi`."""
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    st = spec.get("strategy")
    t_cols = spec.get("treatments") or []
    y_cols = spec.get("outcomes") or []
    if not t_cols or not y_cols:
        return {"ok": False, "reason": "missing_t_or_y"}
    t_col, y_col = t_cols[0], y_cols[0]
    ctrls = list(spec.get("controls") or [])

    if st in ("RCT", "Conditional Exogeneity"):
        return estimate_dml_plr(df, t_col, y_col, ctrls if st == "Conditional Exogeneity" else [], seed=seed)
    if st == "Instrumental Variable":
        return _estimate_iv_2sls_ref(df, t_col, y_col, list(spec.get("instrument") or []), ctrls)
    if st == "Difference-in-Differences":
        return _estimate_did_twfe_ref(df, t_col, y_col, spec.get("group_variable"), spec.get("time_variable"), ctrls)
    if st == "Regression Discontinuity":
        return _estimate_rdd_local_linear_ref(df, t_col, y_col, spec.get("running_variable"), spec.get("cutoff"))
    return {"ok": False, "reason": f"unsupported_strategy:{st}"}


# =============================================================================
# 3. Extended Refutation Battery: RDD Boundary Density + 80% Subsample Stability
# =============================================================================

def check_rdd_density_manipulation(
    df: pd.DataFrame, rv_col: str, cutoff: float
) -> Dict[str, Any]:
    """Lightweight boundary density continuity check around RDD cutoff.

    Inspired by Cattaneo, Jansson & Ma (2020, JASA): tests whether observations bunch
    asymmetrically just above vs just below the cutoff within a symmetric local window.
    """
    if rv_col not in df.columns:
        return {"ok": False, "reason": "missing_rv"}
    r = pd.to_numeric(df[rv_col], errors="coerce").dropna()
    xc = r - float(cutoff)
    if (xc < 0).sum() < 15 or (xc >= 0).sum() < 15:
        return {"ok": False, "reason": "too_few_obs"}
    sd = float(xc.std())
    if not math.isfinite(sd) or sd <= 1e-12:
        return {"ok": False, "reason": "const_rv"}
    # Symmetric local window (narrower than outcome bandwidth to focus on boundary sorting)
    h = min(0.5 * sd, float(np.percentile(xc.abs(), 25)))
    if h <= 1e-12:
        h = float(np.percentile(xc.abs(), 35))
    n_left = int(((xc >= -h) & (xc < 0)).sum())
    n_right = int(((xc >= 0) & (xc <= h)).sum())
    n_win = n_left + n_right
    if n_win < 20:
        return {"ok": False, "reason": "too_few_boundary_obs", "n_left": n_left, "n_right": n_right}
    # Two-sided exact binomial test under H0: p_right = 0.5 at symmetric boundary [-h, 0) vs [0, h]
    p_val = float(stats.binomtest(n_right, n_win, p=0.5).pvalue)
    z_stat = (n_right - 0.5 * n_win) / math.sqrt(0.25 * n_win)
    return {
        "ok": True,
        "n_left": n_left,
        "n_right": n_right,
        "ratio_right_left": round((n_right + 0.5) / (n_left + 0.5), 4),
        "z_stat": round(float(z_stat), 4),
        "p_value": round(p_val, 6),
        "manipulation_suspected": bool(p_val < 0.01 and abs(z_stat) >= 2.58),
    }


def check_subsample_stability(
    df: pd.DataFrame,
    spec: Dict[str, Any],
    n_reps: int = 5,
    frac: float = 0.8,
    seed: int = 7,
) -> Dict[str, Any]:
    """DoWhy-style 80% subsample refutation stability on the orthogonal spec estimator."""
    rng = np.random.default_rng(seed)
    ests: List[float] = []
    for rep in range(n_reps):
        sub_df = df.sample(frac=frac, random_state=int(rng.integers(0, 100_000)))
        r = compute_orthogonal_spec_reference(sub_df, spec, seed=seed + rep)
        if r.get("ok") and r.get("estimate") is not None and math.isfinite(r["estimate"]):
            ests.append(float(r["estimate"]))
    if len(ests) < 3:
        return {"ok": False, "reason": "insufficient_valid_subsamples", "n_valid": len(ests)}
    arr = np.array(ests, dtype=float)
    mean_e = float(np.mean(arr))
    std_e = float(np.std(arr, ddof=1))
    sign_agree = float(max(np.mean(arr > 0), np.mean(arr < 0)))
    return {
        "ok": True,
        "n_valid": len(ests),
        "mean_estimate": round(mean_e, 6),
        "std_estimate": round(std_e, 6),
        "rel_std": round(std_e / max(abs(mean_e), 1e-6), 4),
        "sign_stability": round(sign_agree, 4),
    }


# =============================================================================
# 4. Full 2D Epistemic Audit Entrypoint for a Single Candidate/Arm
# =============================================================================

def run_epistemic_audit_for_spec(
    df: pd.DataFrame,
    spec: Dict[str, Any],
    llm_effect: Optional[float] = None,
    llm_se: Optional[float] = None,
    e_falsify: Optional[float] = None,
    run_subsample: bool = False,
) -> Dict[str, Any]:
    """Run full 2D Epistemic Audit (Orthogonal DML/Ref + Cinelli-Hazlett RV_q + Refutations)."""
    ref = compute_orthogonal_spec_reference(df, spec)
    out: Dict[str, Any] = {
        "e_falsify": e_falsify,
        "orthogonal_ref": ref,
        "concordance": None,
        "cinelli_hazlett_rv": None,
        "rdd_density": None,
        "subsample_stability": None,
    }

    if ref.get("ok") and ref.get("estimate") is not None:
        r_est = float(ref["estimate"])
        r_se = ref.get("se")
        if r_se is not None:
            out["cinelli_hazlett_rv"] = compute_cinelli_hazlett_rv(
                r_est, float(r_se), int(ref.get("df_resid", max(5, int(ref.get("n", 50)) - 5)))
            )
        if llm_effect is not None and math.isfinite(llm_effect):
            denom_se = math.sqrt(
                (float(llm_se) ** 2 if (llm_se is not None and llm_se > 0) else 0.0)
                + (float(r_se) ** 2 if (r_se is not None and r_se > 0) else 0.0)
            )
            z_diff = abs(float(llm_effect) - r_est) / denom_se if denom_se > 1e-12 else None
            same_sign = (float(llm_effect) * r_est) > 0
            out["concordance"] = {
                "llm_effect": float(llm_effect),
                "ref_effect": r_est,
                "z_diff": round(z_diff, 4) if z_diff is not None else None,
                "same_sign": bool(same_sign),
                "concordant_2se": bool(z_diff is not None and z_diff <= 2.0),
            }

    if spec.get("strategy") == "Regression Discontinuity" and spec.get("running_variable") and spec.get("cutoff") is not None:
        out["rdd_density"] = check_rdd_density_manipulation(df, str(spec["running_variable"]), float(spec["cutoff"]))

    if run_subsample and ref.get("ok"):
        out["subsample_stability"] = check_subsample_stability(df, spec, n_reps=5)

    return out
