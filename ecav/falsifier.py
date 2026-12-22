"""Executable Statistical Falsification Engine L_falsify(D | h) for BayesFalsify.

Computes a calibrated, zero-gold falsification log-likelihood and a compact
Causal Diagnostic Certificate for any candidate causal hypothesis
h = (identification_spec, estimation_code) evaluated on the real CSV D.

Four orthogonal diagnostic modules (each independently ablatable):
  1. integrity: column existence, non-degenerate variance, no illegal role overlap.
  2. design:    assignment balance (RCT vs CE), RDD local discontinuity + placebo cutoff,
                IV first-stage F-stat (Staiger-Stock / Lee et al.), DiD panel & switching.
  3. ovb_route: Cinelli-Hazlett confounding sensitivity screening on *unclassified*
                covariates (surfaces top-3 high-impact variables for LLM semantic
                pre/post-treatment audit; NEVER auto-adds controls).
  4. refutation: isolated execution of the candidate Python script + code-spec
                 consistency check + universal outcome-permutation placebo refutation.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from .evalue import (
    compute_composite_evalue,
    pval_did_panel,
    pval_iv_first_stage,
    pval_placebo_null,
    pval_rct_balance,
    pval_rdd_jump,
)

warnings.filterwarnings("ignore")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _log_prob(p: float, eps: float = 1e-3) -> float:
    return math.log(max(eps, min(1.0, float(p))))


@dataclass
class FalsificationResult:
    log_likelihood: float
    components: Dict[str, float]
    flags: List[str]
    details: Dict[str, Any]
    exec_effect: Optional[float] = None
    exec_se: Optional[float] = None
    ovb_audit_candidates: List[Dict[str, Any]] = field(default_factory=list)
    e_value: float = 1.0
    calibrated_ll: float = 0.0
    spec_flags: List[str] = field(default_factory=list)
    code_flags: List[str] = field(default_factory=list)

    def needs_revision(self, threshold: float = -1.8) -> bool:
        return self.log_likelihood < threshold or len(self.flags) > 0

    def spec_needs_revision(self, threshold: float = -1.8) -> bool:
        """True iff empirical design/integrity/placebo falsification flagged the specification."""
        if self.spec_flags:
            return True
        if any("PLACEBO REFUTATION" in f for f in self.code_flags):
            return True
        return self.calibrated_ll < threshold

    def code_needs_repair(self) -> bool:
        """True iff identification spec passed falsification but Python estimation failed."""
        if self.spec_needs_revision():
            return False
        if self.exec_effect is None or self.exec_se is None:
            return True
        return any("Code-spec mismatch" in f for f in self.code_flags)

    def to_certificate_text(self, include_ovb: bool = False) -> str:
        """Compact, evidence-only diagnostic report for Posterior Revision (zero gold leakage)."""
        lines = [
            (
                f"=== CAUSAL DIAGNOSTIC CERTIFICATE (log L_falsify = {self.log_likelihood:.2f}, "
                f"E_falsify={self.e_value:.2f}, calibrated_ll={self.calibrated_ll:.2f}) ==="
            ),
            "Component log-likelihoods: "
            + ", ".join(f"{k}={v:.2f}" for k, v in self.components.items()),
        ]
        if self.exec_effect is not None:
            se_str = f"{self.exec_se:.6g}" if self.exec_se is not None else "missing"
            lines.append(f"Executed code output: effect_estimate={self.exec_effect:.6g}, standard_error={se_str}")
        if self.flags:
            lines.append("FALSIFICATION WARNINGS (must investigate and repair if invalid):")
            for fl in self.flags:
                lines.append(f"  - {fl}")
        else:
            lines.append("All structural and executable falsification checks PASSED.")
        if include_ovb and self.ovb_audit_candidates:
            lines.append(
                "OMITTED-VARIABLE SENSITIVITY AUDIT (high joint association with D and Y; "
                "ONLY add to `controls` if semantically PRE-TREATMENT confounder; EXCLUDE if post-treatment/mediator/collider):"
            )
            for c in self.ovb_audit_candidates:
                lines.append(
                    f"  - `{c['col']}`: Cinelli-Hazlett sqrt(R2_D * R2_Y|D)={c['ch_prod']:.3f}, "
                    f"coef_shift={c['shift_se']:.2f} SE"
                )
        return "\n".join(lines)


# =============================================================================
# 1. Data Integrity & Schema Checks
# =============================================================================

def check_integrity(df: pd.DataFrame, spec: Dict[str, Any]) -> Tuple[float, List[str], Dict[str, Any]]:
    cols = set(df.columns)
    flags: List[str] = []
    ll = 0.0
    info: Dict[str, Any] = {}

    strategy = spec.get("strategy")
    if strategy not in (
        "RCT",
        "Conditional Exogeneity",
        "Instrumental Variable",
        "Regression Discontinuity",
        "Difference-in-Differences",
    ):
        flags.append(f"Invalid or missing strategy: {strategy!r}.")
        ll += _log_prob(0.02)

    treatments = [c for c in (spec.get("treatments") or [])]
    outcomes = [c for c in (spec.get("outcomes") or [])]
    controls = [c for c in (spec.get("controls") or [])]

    missing_t = [c for c in treatments if c not in cols]
    missing_y = [c for c in outcomes if c not in cols]
    missing_c = [c for c in controls if c not in cols]

    if not treatments or missing_t:
        flags.append(f"Treatment column(s) missing from CSV: {treatments} (missing: {missing_t}).")
        ll += _log_prob(0.02)
    if not outcomes or missing_y:
        flags.append(f"Outcome column(s) missing from CSV: {outcomes} (missing: {missing_y}).")
        ll += _log_prob(0.02)
    if missing_c:
        flags.append(f"Control column(s) not found in CSV: {missing_c[:6]}.")
        ll += _log_prob(0.15)

    # Check non-zero variance of primary treatment and outcome
    t_col = next((c for c in treatments if c in cols), None)
    y_col = next((c for c in outcomes if c in cols), None)
    if t_col and df[t_col].dropna().nunique() < 2:
        flags.append(f"Treatment column `{t_col}` is constant (nunique < 2).")
        ll += _log_prob(0.02)
    if y_col and df[y_col].dropna().nunique() < 2:
        flags.append(f"Outcome column `{y_col}` is constant (nunique < 2).")
        ll += _log_prob(0.02)
    if t_col and y_col and t_col == y_col:
        flags.append(f"Treatment and outcome are identical (`{t_col}`).")
        ll += _log_prob(0.01)

    # Strategy-specific required fields present in CSV
    if strategy == "Instrumental Variable":
        inst = spec.get("instrument") or []
        miss_z = [z for z in inst if z not in cols]
        if not inst or miss_z:
            flags.append(f"IV strategy requires valid `instrument` column(s) in CSV; got {inst} (missing: {miss_z}).")
            ll += _log_prob(0.03)
        elif set(inst) & set(controls):
            flags.append(f"Instrument {set(inst) & set(controls)} must NOT also be listed in `controls`.")
            ll += _log_prob(0.15)
        if spec.get("is_encouragement_design") is None:
            flags.append("IV strategy requires boolean `is_encouragement_design`.")
            ll += _log_prob(0.35)
    elif strategy == "Regression Discontinuity":
        rv = spec.get("running_variable")
        co = spec.get("cutoff")
        if not rv or rv not in cols:
            flags.append(f"RDD requires `running_variable` in CSV; got {rv!r}.")
            ll += _log_prob(0.03)
        if co is None or not isinstance(co, (int, float)) or not math.isfinite(co):
            flags.append(f"RDD requires finite numeric `cutoff`; got {co!r}.")
            ll += _log_prob(0.05)
    elif strategy == "Difference-in-Differences":
        tv = spec.get("time_variable")
        gv = spec.get("group_variable")
        if not tv or tv not in cols:
            flags.append(f"DiD requires `time_variable` in CSV; got {tv!r}.")
            ll += _log_prob(0.05)
        if not gv or gv not in cols:
            flags.append(f"DiD requires `group_variable` in CSV; got {gv!r}.")
            ll += _log_prob(0.05)
        if tv and gv and tv == gv:
            flags.append(f"DiD `time_variable` and `group_variable` cannot be the same column (`{tv}`).")
            ll += _log_prob(0.02)

    info["t_col"] = t_col
    info["y_col"] = y_col
    return float(ll), flags, info


# =============================================================================
# 2. Statistical Design Falsification Primitives (D1-D4)
# =============================================================================

def _covariate_balance(df: pd.DataFrame, d_col: str, cov_cols: List[str]) -> Dict[str, Any]:
    if len(df) > 15_000:
        df = df.sample(n=15_000, random_state=0)
    d_raw = pd.to_numeric(df[d_col], errors="coerce")
    valid = d_raw.dropna()
    uniq = sorted(valid.unique())
    if len(uniq) < 2:
        return {"ok": False}
    if len(uniq) == 2:
        d_bin = (d_raw == uniq[1]).astype(float)
        d_bin[d_raw.isna()] = np.nan
    else:
        med = valid.median()
        d_bin = (d_raw > med).astype(float)
        d_bin[d_raw.isna()] = np.nan

    smds, pvals, used = [], [], []
    for c in cov_cols[:40]:
        if c == d_col or c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        sub = pd.DataFrame({"d": d_bin, "x": x}).dropna()
        if len(sub) < 20 or sub["d"].nunique() < 2 or sub["x"].nunique() < 2:
            continue
        x1 = sub.loc[sub["d"] == 1, "x"]
        x0 = sub.loc[sub["d"] == 0, "x"]
        if len(x1) < 5 or len(x0) < 5:
            continue
        sd_pool = math.sqrt(0.5 * (x1.var(ddof=1) + x0.var(ddof=1)))
        if sd_pool <= 1e-12:
            continue
        smd = abs(x1.mean() - x0.mean()) / sd_pool
        _, pv = stats.ttest_ind(x1, x0, equal_var=False)
        if np.isfinite(smd) and np.isfinite(pv):
            smds.append(float(smd))
            pvals.append(float(pv))
            used.append(c)
    if not smds:
        return {"ok": False}

    prop_auc = float("nan")
    try:
        sc = used[:25]
        sdf = df[sc].apply(pd.to_numeric, errors="coerce").assign(_d=d_bin).dropna()
        if len(sdf) >= 40 and sdf["_d"].value_counts().min() >= 10:
            X = StandardScaler().fit_transform(sdf[sc].values)
            y = sdf["_d"].values.astype(int)
            cv = StratifiedKFold(n_splits=min(5, int(sdf["_d"].value_counts().min())), shuffle=True, random_state=0)
            pr = cross_val_predict(LogisticRegression(C=1.0, max_iter=300), X, y, cv=cv, method="predict_proba")[:, 1]
            prop_auc = float(roc_auc_score(y, pr))
    except Exception:
        pass

    min_p_bonf = min(1.0, min(pvals) * len(pvals))
    max_smd = float(max(smds))
    imbalanced = bool((max_smd > 0.20 and min_p_bonf < 0.01) or (np.isfinite(prop_auc) and prop_auc > 0.60))
    return {
        "ok": True,
        "max_smd": max_smd,
        "min_p_bonf": float(min_p_bonf),
        "prop_auc": prop_auc,
        "imbalanced": imbalanced,
        "n_covs": len(smds),
    }


def _rdd_local_jump(df: pd.DataFrame, rv: str, cutoff: float, d_col: str) -> Dict[str, Any]:
    r = pd.to_numeric(df[rv], errors="coerce") - float(cutoff)
    d = pd.to_numeric(df[d_col], errors="coerce")
    sub = pd.DataFrame({"r": r, "d": d}).dropna()
    if len(sub) < 20:
        return {"ok": False, "reason": "too_few_rows"}
    n_l, n_r = int((sub["r"] < 0).sum()), int((sub["r"] >= 0).sum())
    if n_l < 5 or n_r < 5:
        return {"ok": False, "reason": "one_sided_support", "n_left": n_l, "n_right": n_r}
    bw = max(float(np.quantile(np.abs(sub["r"]), 0.35 if len(sub) > 200 else 0.60)), 1e-9)
    loc = sub[np.abs(sub["r"]) <= bw].copy()
    if (loc["r"] < 0).sum() < 5 or (loc["r"] >= 0).sum() < 5:
        loc = sub.copy()
    loc["above"] = (loc["r"] >= 0).astype(float)
    loc["r_above"] = loc["r"] * loc["above"]
    d_sd = float(loc["d"].std())
    if d_sd <= 1e-12:
        return {"ok": True, "n_left": n_l, "n_right": n_r, "jump_t": 0.0, "jump_abs": 0.0}
    ml, mr = loc.loc[loc["above"] == 0, "d"], loc.loc[loc["above"] == 1, "d"]
    if ml.std() < 1e-9 and mr.std() < 1e-9 and abs(mr.mean() - ml.mean()) > 1e-9:
        return {"ok": True, "n_left": n_l, "n_right": n_r, "jump_t": 100.0, "jump_abs": float(abs(mr.mean() - ml.mean()) / d_sd)}
    try:
        fit = sm.OLS(loc["d"], sm.add_constant(loc[["above", "r", "r_above"]], has_constant="add")).fit(cov_type="HC1")
        coef, se = float(fit.params["above"]), float(fit.bse["above"])
        tval = abs(coef / se) if se > 1e-12 else (100.0 if abs(coef) > 1e-9 else 0.0)
        return {"ok": True, "n_left": n_l, "n_right": n_r, "jump_t": float(min(tval, 100.0)), "jump_abs": float(abs(coef) / d_sd)}
    except Exception:
        return {"ok": False, "reason": "ols_fail"}


def _iv_first_stage(df: pd.DataFrame, z_cols: List[str], d_col: str, ctrl_cols: List[str]) -> Dict[str, Any]:
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    z_p = list(dict.fromkeys(z for z in z_cols if z in df.columns and z != d_col))
    if not z_p or d_col not in df.columns:
        return {"ok": False, "reason": "missing_cols"}
    c_p = list(dict.fromkeys(
        c for c in ctrl_cols
        if c in df.columns and c not in z_p and c != d_col
        and pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.8
    ))[:20]
    sub = df[[d_col] + z_p + c_p].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < max(20, len(z_p) + len(c_p) + 5) or sub[d_col].nunique() < 2:
        # Retry unconditionally if optional controls dropped too many rows (e.g., CRB IV q=74)
        if c_p:
            c_p = []
            sub = df[[d_col] + z_p].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) < max(20, len(z_p) + 5) or sub[d_col].nunique() < 2:
            return {"ok": False, "reason": "too_few_rows"}
    z_v = [z for z in z_p if sub[z].nunique() >= 2]
    c_v = [c for c in c_p if sub[c].nunique() >= 2]
    if not z_v:
        return {"ok": False, "reason": "const_instrument"}
    try:
        X_full = sm.add_constant(sub[z_v + c_v], has_constant="add")
        X_rest = sm.add_constant(sub[c_v], has_constant="add") if c_v else pd.DataFrame({"const": np.ones(len(sub))}, index=sub.index)
        mf = sm.OLS(sub[d_col], X_full).fit()
        mr = sm.OLS(sub[d_col], X_rest).fit()
        df_d = max(1, int(mf.df_model - mr.df_model))
        df_r = max(1, int(mf.df_resid))
        rss_d = max(0.0, float(mr.ssr - mf.ssr))
        f_stat = (rss_d / df_d) / (float(mf.ssr) / df_r) if mf.ssr > 1e-12 else 1e6
        return {
            "ok": True,
            "f_stat": float(f_stat),
            "partial_r2": float(rss_d / max(float(mr.ssr), 1e-12)),
            "n": len(sub),
            "df1": int(df_d),
            "df2": int(df_r),
        }
    except Exception as e:
        return {"ok": False, "reason": str(e)[:60]}


def _did_panel_check(df: pd.DataFrame, g_col: str, t_col: str, d_col: str) -> Dict[str, Any]:
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    if not all(c in df.columns for c in (g_col, t_col, d_col)) or len({g_col, t_col, d_col}) < 3:
        return {"ok": False, "reason": "invalid_cols"}
    sub = df[[g_col, t_col, d_col]].dropna()
    if len(sub) < 10:
        return {"ok": False, "reason": "too_few_rows"}
    n_g, n_t = int(sub[g_col].nunique()), int(sub[t_col].nunique())
    if n_g < 2 or n_t < 2:
        return {"ok": False, "reason": "degenerate_panel"}
    frac_multi_t = float((sub.groupby(g_col)[t_col].nunique() >= 2).mean())
    frac_multi_g = float((sub.groupby(t_col)[g_col].nunique() >= 2).mean())
    d_num = pd.to_numeric(sub[d_col], errors="coerce")
    if d_num.notna().mean() < 0.8 or d_num.nunique() < 2:
        return {"ok": False, "reason": "non_varying_treat"}
    sub = sub.assign(_d=d_num).dropna()
    unit_var = float((sub.groupby(g_col)["_d"].nunique() >= 2).mean())
    time_var = float((sub.groupby(t_col)["_d"].nunique() >= 2).mean())
    valid = frac_multi_t >= 0.5 and frac_multi_g >= 0.5 and unit_var > 0.0 and time_var > 0.0
    score = (
        0.35 * frac_multi_t
        + 0.35 * frac_multi_g
        + 0.15 * float(unit_var > 0.0)
        + 0.15 * float(time_var > 0.0)
    )
    return {
        "ok": True,
        "valid_did": bool(valid),
        "score": float(score),
        "n_g": n_g,
        "n_t": n_t,
        "frac_multi_t": frac_multi_t,
        "frac_multi_g": frac_multi_g,
        "unit_var": unit_var,
        "time_var": time_var,
    }


def check_design_falsification(
    df: pd.DataFrame, spec: Dict[str, Any], t_col: Optional[str], y_col: Optional[str]
) -> Tuple[float, List[str], Dict[str, Any]]:
    st = spec.get("strategy")
    flags: List[str] = []
    info: Dict[str, Any] = {}
    ll = 0.0
    if not t_col or t_col not in df.columns:
        return 0.0, flags, info

    if st == "RCT":
        covs = [c for c in df.columns if c not in {t_col, y_col}]
        bal = _covariate_balance(df, t_col, covs)
        info["balance"] = bal
        if bal.get("ok") and bal.get("imbalanced"):
            p_pass = _sigmoid(-2.5 * (bal["max_smd"] - 0.15))
            ll += _log_prob(max(0.02, p_pass))
            auc_s = f", propensity_AUC={bal['prop_auc']:.3f}" if np.isfinite(bal.get("prop_auc", float("nan"))) else ""
            flags.append(
                f"RCT FALSIFIED by covariate imbalance: max|SMD|={bal['max_smd']:.2f}, "
                f"Bonferroni p={bal['min_p_bonf']:.2e}{auc_s}. This looks like an observational study "
                f"(consider Conditional Exogeneity with pre-treatment covariates, or IV/DiD/RDD if applicable)."
            )
    elif st == "Conditional Exogeneity":
        covs = [c for c in df.columns if c not in {t_col, y_col}]
        bal = _covariate_balance(df, t_col, covs)
        info["balance"] = bal
        if bal.get("ok") and bal.get("imbalanced") and not (spec.get("controls") or []):
            ll += _log_prob(0.15)
            flags.append(
                f"Conditional Exogeneity specifies empty `controls=[]`, yet covariates are strongly imbalanced "
                f"(max|SMD|={bal['max_smd']:.2f}). Check metadata for pre-treatment confounders."
            )
    elif st == "Regression Discontinuity":
        rv, co = spec.get("running_variable"), spec.get("cutoff")
        if rv in df.columns and co is not None:
            co_f = float(co)
            jmp = _rdd_local_jump(df, rv, co_f, t_col)
            if jmp.get("ok"):
                r_vals = pd.to_numeric(df[rv], errors="coerce").dropna()
                left_vals = r_vals[r_vals < co_f]
                right_vals = r_vals[r_vals >= co_f]
                p_logs = []
                for side in (left_vals, right_vals):
                    if len(side) >= 10:
                        pc = float(np.median(side))
                        if abs(pc - co_f) > 1e-9:
                            pj = _rdd_local_jump(df, rv, pc, t_col)
                            if pj.get("ok"):
                                p_logs.append(math.log1p(pj["jump_t"]))
                delta_plac = float(np.clip(math.log1p(jmp["jump_t"]) - np.mean(p_logs), -4.0, 4.0)) if p_logs else 0.0
                jmp["placebo_contrast"] = round(delta_plac, 4)
            info["rdd_jump"] = jmp
            if not jmp.get("ok"):
                ll += _log_prob(0.05)
                flags.append(f"RDD FALSIFIED: cannot verify support around cutoff {co} on `{rv}` ({jmp.get('reason')}).")
            elif jmp["jump_t"] < 2.0:
                ll += _log_prob(_sigmoid(jmp["jump_t"] - 2.5))
                flags.append(
                    f"RDD WARNING: weak/no treatment discontinuity at cutoff {co} on `{rv}` "
                    f"(local linear t={jmp['jump_t']:.2f}). Verify running_variable, cutoff, and treatment column."
                )
    elif st == "Instrumental Variable":
        inst = [z for z in (spec.get("instrument") or []) if z in df.columns]
        ctrls = [c for c in (spec.get("controls") or []) if c in df.columns]
        if inst:
            fs = _iv_first_stage(df, inst, t_col, ctrls)
            if fs.get("ok"):
                work = df.sample(n=15_000, random_state=0).copy() if len(df) > 15_000 else df.copy()
                rng = np.random.default_rng(0)
                for zc in inst:
                    vals = work[zc].values.copy()
                    rng.shuffle(vals)
                    work[zc] = vals
                fp = _iv_first_stage(work, inst, t_col, [])
                if fp.get("ok"):
                    delta_plac = float(np.clip(math.log1p(fs["f_stat"]) - math.log1p(fp["f_stat"]), -4.0, 4.0))
                else:
                    delta_plac = 0.0
                fs["placebo_contrast"] = round(delta_plac, 4)
            info["iv_first_stage"] = fs
            if not fs.get("ok"):
                ll += _log_prob(0.05)
                flags.append(f"IV FALSIFIED: first-stage regression {inst} -> `{t_col}` failed ({fs.get('reason')}).")
            elif fs["f_stat"] < 10.0:
                # Smooth Staiger-Stock likelihood
                ll += _log_prob(_sigmoid(0.4 * (fs["f_stat"] - 6.0)))
                flags.append(
                    f"IV WEAK FIRST STAGE: F={fs['f_stat']:.2f} (< 10) for {inst} -> `{t_col}`. "
                    f"Verify instrument and treatment column names."
                )
    elif st == "Difference-in-Differences":
        gv, tv = spec.get("group_variable"), spec.get("time_variable")
        if gv in df.columns and tv in df.columns:
            pan = _did_panel_check(df, gv, tv, t_col)
            info["did_panel"] = pan
            if not pan.get("ok") or not pan.get("valid_did"):
                ll += _log_prob(0.08)
                flags.append(
                    f"DiD PANEL FALSIFIED for group=`{gv}`, time=`{tv}`, treatment=`{t_col}` "
                    f"(multi_period_units={pan.get('frac_multi_t')}, unit_treat_var={pan.get('unit_var')}, "
                    f"time_treat_var={pan.get('time_var')}). Verify panel indices and treatment indicator."
                )
    return float(ll), flags, info


# =============================================================================
# 3. OVB Semantic Routing (never auto-adds; surfaces top-3 unclassified cols)
# =============================================================================

def screen_ovb_unclassified(
    df: pd.DataFrame, spec: Dict[str, Any], t_col: Optional[str], y_col: Optional[str], top_k: int = 3
) -> List[Dict[str, Any]]:
    """Surface up to top_k unclassified columns with high Cinelli-Hazlett confounding sensitivity
    ONLY for Conditional Exogeneity / DiD / IV when controls might be incomplete.
    Never suggests columns already in controls or explicitly classified as post-treatment/bad controls.
    """
    if spec.get("strategy") not in ("Conditional Exogeneity", "Difference-in-Differences", "Instrumental Variable"):
        return []
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    if not (t_col and y_col and t_col in df.columns and y_col in df.columns):
        return []
    if len(df) > 15_000:
        df = df.sample(n=15_000, random_state=0)
    excluded = {t_col, y_col}
    excluded.update(spec.get("controls") or [])
    excluded.update(spec.get("instrument") or [])
    for f in ("running_variable", "time_variable", "group_variable"):
        if spec.get(f):
            excluded.add(spec[f])
    roles = spec.get("_variable_roles")
    if isinstance(roles, dict):
        for rk in ("post_treatment_or_bad_controls", "mediators_or_colliders", "irrelevant_or_id"):
            vals = roles.get(rk)
            if isinstance(vals, list):
                excluded.update(str(v).strip() for v in vals)

    cands = [c for c in df.columns if c not in excluded][:40]
    scored = []
    for c in cands:
        sub = df[[t_col, y_col, c]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) < 30 or sub[c].nunique() < 2 or sub[t_col].nunique() < 2 or sub[y_col].nunique() < 2:
            continue
        try:
            m0 = sm.OLS(sub[y_col], sm.add_constant(sub[[t_col]], has_constant="add")).fit()
            m1 = sm.OLS(sub[y_col], sm.add_constant(sub[[t_col, c]], has_constant="add")).fit()
            tau0, se0 = float(m0.params[t_col]), max(float(m0.bse[t_col]), 1e-12)
            shift_se = abs(float(m1.params[t_col]) - tau0) / se0
            r_cd = float(sub[c].corr(sub[t_col]))
            r2_d = r_cd * r_cd if np.isfinite(r_cd) else 0.0
            r2_yd = max(0.0, float(m0.ssr - m1.ssr) / max(float(m0.ssr), 1e-12))
            ch = math.sqrt(max(0.0, r2_d * r2_yd))
            if ch >= 0.12 and shift_se >= 0.5:
                scored.append({"col": c, "ch_prod": round(ch, 4), "shift_se": round(min(shift_se, 50.0), 2)})
        except Exception:
            continue
    scored.sort(key=lambda r: r["ch_prod"], reverse=True)
    return scored[:top_k]


# =============================================================================
# 4. Isolated Code Execution Sandbox + Outcome-Permutation Placebo Refutation
# =============================================================================

def execute_estimation_code(
    code: str, csv_path: Path, python_exe: Optional[str] = None, timeout: int = 25
) -> Dict[str, Any]:
    """Execute LLM-generated estimation Python script against `data.csv` in a clean temp dir."""
    if not code or not code.strip():
        return {"ok": False, "reason": "empty_code"}
    py_exe = python_exe or sys.executable
    with tempfile.TemporaryDirectory(prefix="ecav_exec_") as td:
        td_p = Path(td)
        local_csv = td_p / "data.csv"
        os.symlink(csv_path.resolve(), local_csv)

        # Patch any .csv string literal to point to local_csv
        patched = re.sub(r"""(['"])([^'"\n]*?\.csv)\1""", f"'{local_csv.as_posix()}'", code)
        # Fair shared standard preamble (eliminates NameError: json across ALL arms equally)
        preamble = (
            "import json, math, sys, warnings\n"
            "warnings.filterwarnings('ignore')\n"
            "import numpy as np\n"
            "import pandas as pd\n"
        )
        lines = patched.splitlines(keepends=True)
        insert_at = 0
        while insert_at < len(lines) and (
            lines[insert_at].strip() == ""
            or lines[insert_at].lstrip().startswith("#")
            or lines[insert_at].lstrip().startswith("from __future__ import")
        ):
            insert_at += 1
        patched = "".join(lines[:insert_at]) + preamble + "".join(lines[insert_at:])
        run_py = td_p / "estimate.py"
        run_py.write_text(patched, encoding="utf-8")
        try:
            proc = subprocess.run(
                [py_exe, str(run_py), str(local_csv)],
                cwd=str(td_p),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "reason": "timeout"}

        if proc.returncode != 0:
            err = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-4:])
            return {"ok": False, "reason": "runtime_error", "traceback": err[:400]}

        stdout = proc.stdout or ""
        eff, se = None, None
        # 1. Check any JSON output in stdout or files
        for m in reversed(list(re.finditer(r"\{[^{}]*\}", stdout, re.S))):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    for ek in ("effect_estimate", "effect", "estimate", "ate", "att", "late", "coef", "tau"):
                        if ek in obj and obj[ek] is not None:
                            eff = float(obj[ek])
                            break
                    for sk in ("standard_error", "std_error", "se", "std_err", "stderr"):
                        if sk in obj and obj[sk] is not None:
                            se = float(obj[sk])
                            break
                    if eff is not None:
                        break
            except Exception:
                continue
        if eff is None:
            m_e = re.search(r"(?:effect_estimate|effect|estimate|ate|att|late|tau)\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", stdout, re.I)
            m_s = re.search(r"(?:standard_error|standard error|std_error|std_err|\bse\b)\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", stdout, re.I)
            if m_e:
                eff = float(m_e.group(1))
            if m_s:
                se = float(m_s.group(1))
        if eff is None or not math.isfinite(eff):
            return {"ok": False, "reason": "no_numeric_output", "stdout": stdout[:250]}
        se_ok = se if (se is not None and math.isfinite(se) and se > 0) else None
        return {"ok": True, "effect": float(eff), "se": se_ok, "stdout": stdout[:250]}


def check_code_refutation(
    df: pd.DataFrame,
    csv_path: Path,
    spec: Dict[str, Any],
    code: Optional[str],
    t_col: Optional[str],
    y_col: Optional[str],
    python_exe: Optional[str] = None,
    run_placebo: bool = True,
    placebo_seed: int = 101,
) -> Tuple[float, List[str], Dict[str, Any], Optional[float], Optional[float]]:
    flags: List[str] = []
    info: Dict[str, Any] = {}
    ll = 0.0
    if not code:
        flags.append("No executable Python estimation script provided.")
        return _log_prob(0.05), flags, info, None, None

    # Static code-spec consistency check
    if t_col and t_col not in code:
        flags.append(f"Code-spec mismatch: declared treatment `{t_col}` does not appear in estimation code.")
        ll += _log_prob(0.20)
    if y_col and y_col not in code:
        flags.append(f"Code-spec mismatch: declared outcome `{y_col}` does not appear in estimation code.")
        ll += _log_prob(0.20)

    ex = execute_estimation_code(code, csv_path, python_exe=python_exe)
    info["exec"] = ex
    if not ex.get("ok"):
        ll += _log_prob(0.03)
        tb = ex.get("traceback") or ex.get("stdout") or ex.get("reason")
        flags.append(f"Estimation code failed ({ex.get('reason')}): {tb}")
        return float(ll), flags, info, None, None

    eff, se = ex["effect"], ex["se"]
    if se is None:
        ll += _log_prob(0.30)
        flags.append("Estimation code returned effect_estimate but missing/non-positive standard_error.")

    # Universal Outcome-Permutation Placebo Refutation
    if run_placebo and y_col and y_col in df.columns:
        with tempfile.TemporaryDirectory(prefix="ecav_pl_") as td:
            p_csv = Path(td) / "placebo.csv"
            rng = np.random.default_rng(placebo_seed)
            df_p = df.sample(n=40_000, random_state=placebo_seed).copy() if len(df) > 40_000 else df.copy()
            vals = df_p[y_col].values.copy()
            rng.shuffle(vals)
            df_p[y_col] = vals
            df_p.to_csv(p_csv, index=False)
            pl = execute_estimation_code(code, p_csv, python_exe=python_exe)
            info["placebo"] = pl
            if pl.get("ok"):
                pe, pse = pl["effect"], pl["se"]
                t_pl = abs(pe / pse) if pse else None
                # Fail placebo if code returns identical nonzero value (hardcoded) or extreme |t| > 3.5 without collapsing
                identical_nonzero = abs(eff) > 1e-6 and abs(pe - eff) <= 1e-9 * max(1.0, abs(eff))
                no_collapse = (t_pl is not None and t_pl > 3.5) and (abs(pe) >= 0.7 * max(abs(eff), 1e-6))
                info["placebo"]["t_placebo"] = float(t_pl) if t_pl is not None else None
                info["placebo"]["identical_nonzero"] = bool(identical_nonzero)
                if identical_nonzero:
                    ll += _log_prob(0.02)
                    flags.append(
                        f"PLACEBO REFUTATION FAILED: permuting outcome `{y_col}` produced identical estimate "
                        f"({pe:.4g} == {eff:.4g}). Code may ignore `{y_col}` or hardcode numbers."
                    )
                elif no_collapse:
                    ll += _log_prob(0.15)
                    flags.append(
                        f"PLACEBO REFUTATION WARNING: permuting outcome `{y_col}` still yielded strong effect "
                        f"(placebo={pe:.4g}, t={t_pl:.2f} vs orig={eff:.4g}). Check estimation formula/outcome column."
                    )
    return float(ll), flags, info, eff, se


# =============================================================================
# Unified Falsification Likelihood L_falsify(D | h)
# =============================================================================

def evaluate_hypothesis(
    df: pd.DataFrame,
    csv_path: Path,
    spec: Dict[str, Any],
    code: Optional[str],
    python_exe: Optional[str] = None,
    enable_design: bool = True,
    enable_ovb_route: bool = True,
    enable_refutation: bool = True,
    enable_placebo: bool = True,
    placebo_seed: int = 101,
    scoring_mode: str = "legacy",
) -> FalsificationResult:
    """Compute log L_falsify(D | h) and structured Causal Diagnostic Certificate."""
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]
    ll_int, fl_int, d_int = check_integrity(df, spec)
    t_col, y_col = d_int.get("t_col"), d_int.get("y_col")

    ll_des, fl_des, d_des = (0.0, [], {})
    if enable_design:
        ll_des, fl_des, d_des = check_design_falsification(df, spec, t_col, y_col)

    ovb_cands: List[Dict[str, Any]] = []
    if enable_ovb_route:
        ovb_cands = screen_ovb_unclassified(df, spec, t_col, y_col, top_k=3)

    ll_ref, fl_ref, d_ref, eff, se = (0.0, [], {}, spec.get("effect_estimate"), spec.get("standard_error"))
    if enable_refutation:
        ll_ref, fl_ref, d_ref, eff, se = check_code_refutation(
            df, csv_path, spec, code, t_col, y_col,
            python_exe=python_exe, run_placebo=enable_placebo, placebo_seed=placebo_seed,
        )

    # Proposition 2: calibrated composite e-value across heterogeneous, dependent diagnostics
    named_pvals: Dict[str, float] = {}
    delta_plac = 0.0
    st = spec.get("strategy")
    if st == "RCT" and d_des.get("balance", {}).get("ok"):
        named_pvals["rct_balance"] = pval_rct_balance(d_des["balance"]["min_p_bonf"])
    elif st == "Conditional Exogeneity" and d_des.get("balance", {}).get("ok"):
        named_pvals["ce_empty_controls"] = (
            1.0 if (spec.get("controls") or []) else pval_rct_balance(d_des["balance"]["min_p_bonf"])
        )
    elif st == "Regression Discontinuity" and "rdd_jump" in d_des:
        jmp = d_des["rdd_jump"]
        if jmp.get("ok"):
            named_pvals["rdd_jump"] = pval_rdd_jump(jmp["jump_t"])
            delta_plac = float(jmp.get("placebo_contrast", 0.0))
        elif jmp.get("reason") != "too_few_rows":
            named_pvals["rdd_jump"] = 1e-4
    elif st == "Instrumental Variable" and "iv_first_stage" in d_des:
        fs = d_des["iv_first_stage"]
        if fs.get("ok"):
            named_pvals["iv_first_stage"] = pval_iv_first_stage(
                fs["f_stat"], df1=fs.get("df1", 1), df2=fs.get("df2", 200)
            )
            delta_plac = float(fs.get("placebo_contrast", 0.0))
        elif fs.get("reason") != "too_few_rows":
            named_pvals["iv_first_stage"] = 1e-4
    elif st == "Difference-in-Differences" and "did_panel" in d_des:
        pan = d_des["did_panel"]
        named_pvals["did_panel"] = pval_did_panel(
            bool(pan.get("ok") and pan.get("valid_did")), panel_score=pan.get("score")
        )

    if enable_refutation and d_ref.get("placebo", {}).get("ok"):
        pl_info = d_ref["placebo"]
        named_pvals["placebo_null"] = pval_placebo_null(
            pl_info.get("t_placebo"),
            identical_nonzero=bool(pl_info.get("identical_nonzero", False)),
        )

    e_comp, cal_ll, e_parts = compute_composite_evalue(
        named_pvals, placebo_contrast=delta_plac, lam_plac=0.25
    )
    evalue_payload = {
        "e_value": round(e_comp, 4),
        "calibrated_ll": round(cal_ll, 4),
        "placebo_contrast": round(delta_plac, 4),
        "named_pvals": {k: float(v) for k, v in named_pvals.items()},
        "e_components": e_parts,
    }

    components = {
        "integrity": round(ll_int, 4),
        "design": round(ll_des, 4),
        "refutation": round(ll_ref, 4),
    }
    total_ll = (ll_int + cal_ll) if scoring_mode == "evalue" else (ll_int + ll_des + ll_ref)
    return FalsificationResult(
        log_likelihood=round(total_ll, 4),
        components=components,
        flags=fl_int + fl_des + fl_ref,
        details={"integrity": d_int, "design": d_des, "refutation": d_ref, "evalue": evalue_payload},
        exec_effect=eff,
        exec_se=se,
        ovb_audit_candidates=ovb_cands,
        e_value=round(e_comp, 4),
        calibrated_ll=round(cal_ll, 4),
        spec_flags=fl_int + fl_des,
        code_flags=fl_ref,
    )
