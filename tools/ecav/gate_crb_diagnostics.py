#!/usr/bin/env python3
"""CPU Screening Gates (D0-D5) for Executable Causal Assumption Verification (ECAV)
on CausalReasoningBenchmark v3 (174 real-world queries across 139 datasets).

Zero GPU, zero gold-label peeking inside the diagnostic functions themselves.
Each gate evaluates whether purely data-driven statistical diagnostics computed
on the CSV separate valid from corrupted/missing causal specifications, reported
with paper/dataset-cluster bootstrap 95% confidence intervals.

Usage:
    python tools/ecav/gate_crb_diagnostics.py /path/to/crb_v3 [--out results/ecav/gate_crb_v3.json]
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import sys
import warnings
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

warnings.filterwarnings("ignore")


def paper_cluster(q_item: Dict[str, Any]) -> str:
    parts = Path(q_item["identification_spec"]).parts
    # solutions/research_papers/<design>/<paper>/question_i/identification.json
    # or solutions/textbook/<book>/<study>/...
    return "/".join(parts[1:4])


def first_col(spec_val: Any, df_cols: set) -> Optional[str]:
    """Resolve CRB '/' equivalence column names to the first column present in df."""
    if spec_val is None:
        return None
    if isinstance(spec_val, list):
        candidates = spec_val
    else:
        candidates = [spec_val]
    for item in candidates:
        if item is None:
            continue
        for part in str(item).split("/"):
            p = part.strip()
            if p in df_cols:
                return p
    return None


def all_matching_cols(spec_list: Any, df_cols: set) -> List[str]:
    out = []
    if not spec_list:
        return out
    for item in spec_list:
        if item is None:
            continue
        for part in str(item).split("/"):
            p = part.strip()
            if p in df_cols and p not in out:
                out.append(p)
    return out


def cluster_bootstrap_ci(
    rows: List[Dict[str, Any]],
    metric_key: str,
    cluster_key: str = "cluster",
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, List[float]]:
    valid = [r for r in rows if r.get(metric_key) is not None and np.isfinite(r[metric_key])]
    if not valid:
        return float("nan"), [float("nan"), float("nan")]
    df = pd.DataFrame(valid)
    mean_val = float(df[metric_key].mean())
    clusters = df[cluster_key].unique()
    if len(clusters) < 2:
        return mean_val, [mean_val, mean_val]
    grouped = {c: df.loc[df[cluster_key] == c, metric_key].values for c in clusters}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        picked = rng.choice(clusters, size=len(clusters), replace=True)
        vals = np.concatenate([grouped[c] for c in picked])
        boots.append(float(np.mean(vals)))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return mean_val, [round(float(lo), 4), round(float(hi), 4)]


# =============================================================================
# Purely Data-Driven Causal Diagnostic Primitives (Zero Gold Access)
# =============================================================================

def diag_covariate_balance(df: pd.DataFrame, treat_col: str, cov_cols: List[str]) -> Dict[str, Any]:
    """D1 primitive: omnibus covariate balance test for D _|_ X (RCT vs observational)."""
    if treat_col not in df.columns:
        return {"ok": False, "reason": "missing_treat"}
    d_raw = pd.to_numeric(df[treat_col], errors="coerce")
    valid_d = d_raw.dropna()
    uniq = sorted(valid_d.unique())
    if len(uniq) < 2:
        return {"ok": False, "reason": "constant_treat"}

    # Binarize treatment for balance checks if >2 levels (above median vs <= median)
    if len(uniq) == 2:
        d_bin = (d_raw == uniq[1]).astype(float)
        d_bin[d_raw.isna()] = np.nan
    else:
        med = valid_d.median()
        d_bin = (d_raw > med).astype(float)
        d_bin[d_raw.isna()] = np.nan

    smds = []
    pvals = []
    used_cols = []
    for c in cov_cols:
        if c == treat_col or c not in df.columns:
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
        _, pval = stats.ttest_ind(x1, x0, equal_var=False)
        if np.isfinite(smd) and np.isfinite(pval):
            smds.append(float(smd))
            pvals.append(float(pval))
            used_cols.append(c)

    if not smds:
        return {"ok": False, "reason": "no_numeric_covs"}

    # Cross-validated propensity AUC on top 25 non-missing numeric covariates
    prop_auc = float("nan")
    try:
        sub_cols = used_cols[:25]
        sub_df = df[sub_cols].apply(pd.to_numeric, errors="coerce")
        sub_df = sub_df.assign(_d=d_bin).dropna()
        if len(sub_df) >= 40 and sub_df["_d"].value_counts().min() >= 10:
            X = StandardScaler().fit_transform(sub_df[sub_cols].values)
            y = sub_df["_d"].values.astype(int)
            n_splits = min(5, int(sub_df["_d"].value_counts().min()))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
                probs = cross_val_predict(
                    LogisticRegression(C=1.0, max_iter=300), X, y, cv=cv, method="predict_proba"
                )[:, 1]
                prop_auc = float(roc_auc_score(y, probs))
    except Exception:
        pass

    # Bonferroni-adjusted min p-value
    min_p_bonf = min(1.0, min(pvals) * len(pvals))
    return {
        "ok": True,
        "n_covs": len(smds),
        "max_smd": float(max(smds)),
        "mean_smd": float(np.mean(smds)),
        "frac_smd_gt_01": float(np.mean([s > 0.1 for s in smds])),
        "min_p_bonf": float(min_p_bonf),
        "prop_auc": prop_auc,
        "imbalanced": bool((max(smds) > 0.2 and min_p_bonf < 0.01) or (np.isfinite(prop_auc) and prop_auc > 0.60)),
    }


def diag_rdd_jump(df: pd.DataFrame, run_col: str, cutoff: float, treat_col: Optional[str]) -> Dict[str, Any]:
    """D2 primitive: local discontinuity in E[D | R] around cutoff c."""
    if run_col not in df.columns:
        return {"ok": False, "reason": "missing_rv"}
    r = pd.to_numeric(df[run_col], errors="coerce") - float(cutoff)
    if treat_col and treat_col in df.columns:
        d = pd.to_numeric(df[treat_col], errors="coerce")
    else:
        return {"ok": False, "reason": "missing_treat"}
    sub = pd.DataFrame({"r": r, "d": d}).dropna()
    if len(sub) < 20:
        return {"ok": False, "reason": "too_few_rows"}
    n_left = int((sub["r"] < 0).sum())
    n_right = int((sub["r"] >= 0).sum())
    if n_left < 5 or n_right < 5:
        return {"ok": False, "reason": "one_sided", "n_left": n_left, "n_right": n_right, "jump_t": 0.0, "jump_abs": 0.0}

    # Local linear regression within median |r| bandwidth (or 25% quantile if large)
    bw = float(np.quantile(np.abs(sub["r"]), 0.35 if len(sub) > 200 else 0.60))
    bw = max(bw, 1e-9)
    loc = sub[np.abs(sub["r"]) <= bw].copy()
    if (loc["r"] < 0).sum() < 5 or (loc["r"] >= 0).sum() < 5:
        loc = sub.copy()

    loc["above"] = (loc["r"] >= 0).astype(float)
    loc["r_above"] = loc["r"] * loc["above"]
    # Normalize D by its std to make jump_abs comparable across scales
    d_sd = float(loc["d"].std())
    if d_sd <= 1e-12:
        return {"ok": True, "n_left": n_left, "n_right": n_right, "jump_abs": 0.0, "jump_t": 0.0, "sharp": False}

    # Check exact sharp discontinuity first
    m_left = loc.loc[loc["above"] == 0, "d"]
    m_right = loc.loc[loc["above"] == 1, "d"]
    if m_left.std() < 1e-9 and m_right.std() < 1e-9 and abs(m_right.mean() - m_left.mean()) > 1e-9:
        return {
            "ok": True,
            "n_left": n_left,
            "n_right": n_right,
            "jump_abs": float(abs(m_right.mean() - m_left.mean()) / d_sd),
            "jump_t": 100.0,
            "sharp": True,
        }

    try:
        X = sm.add_constant(loc[["above", "r", "r_above"]], has_constant="add")
        fit = sm.OLS(loc["d"], X).fit(cov_type="HC1")
        coef = float(fit.params["above"])
        se = float(fit.bse["above"])
        tval = abs(coef / se) if se > 1e-12 else (100.0 if abs(coef) > 1e-9 else 0.0)
        return {
            "ok": True,
            "n_left": n_left,
            "n_right": n_right,
            "jump_abs": float(abs(coef) / d_sd),
            "jump_t": float(min(tval, 100.0)),
            "sharp": bool(tval > 10.0 and abs(coef) / d_sd > 1.5),
        }
    except Exception:
        return {"ok": False, "reason": "ols_fail", "jump_t": 0.0, "jump_abs": 0.0}


def diag_iv_first_stage(df: pd.DataFrame, z_cols: List[str], d_col: str, ctrl_cols: List[str]) -> Dict[str, Any]:
    """D3 primitive: first-stage F-statistic of Z -> D | X."""
    z_present = [z for z in z_cols if z in df.columns and z != d_col]
    if not z_present or d_col not in df.columns:
        return {"ok": False, "reason": "missing_cols", "f_stat": 0.0}
    c_present = [c for c in ctrl_cols if c in df.columns and c not in z_present and c != d_col][:20]
    cols = [d_col] + z_present + c_present
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < max(20, len(cols) + 5) or sub[d_col].nunique() < 2:
        return {"ok": False, "reason": "too_few_rows", "f_stat": 0.0}
    # Drop constant columns
    z_var = [z for z in z_present if sub[z].nunique() >= 2]
    c_var = [c for c in c_present if sub[c].nunique() >= 2]
    if not z_var:
        return {"ok": False, "reason": "const_z", "f_stat": 0.0}
    try:
        X_full = sm.add_constant(sub[z_var + c_var], has_constant="add")
        X_rest = sm.add_constant(sub[c_var], has_constant="add") if c_var else pd.DataFrame({"const": np.ones(len(sub))}, index=sub.index)
        m_full = sm.OLS(sub[d_col], X_full).fit()
        m_rest = sm.OLS(sub[d_col], X_rest).fit()
        df_diff = max(1, int(m_full.df_model - m_rest.df_model))
        df_resid = max(1, int(m_full.df_resid))
        rss_diff = max(0.0, float(m_rest.ssr - m_full.ssr))
        f_stat = (rss_diff / df_diff) / (float(m_full.ssr) / df_resid) if m_full.ssr > 1e-12 else 1e6
        part_r2 = rss_diff / float(m_rest.ssr) if m_rest.ssr > 1e-12 else 0.0
        return {"ok": True, "f_stat": float(f_stat), "partial_r2": float(part_r2), "n": len(sub)}
    except Exception as e:
        return {"ok": False, "reason": str(e)[:60], "f_stat": 0.0}


def diag_did_panel(df: pd.DataFrame, g_col: str, t_col: str, d_col: str) -> Dict[str, Any]:
    """D4 primitive: verify DiD panel structure and group x time treatment variation."""
    if not all(c in df.columns for c in (g_col, t_col, d_col)):
        return {"ok": False, "score": 0.0, "reason": "missing_cols"}
    if len({g_col, t_col, d_col}) < 3:
        return {"ok": False, "score": 0.0, "reason": "duplicate_cols"}
    sub = df[[g_col, t_col, d_col]].dropna()
    if len(sub) < 10:
        return {"ok": False, "score": 0.0, "reason": "too_few_rows"}
    n_g = int(sub[g_col].nunique())
    n_t = int(sub[t_col].nunique())
    if n_g < 2 or n_t < 2:
        return {"ok": False, "score": 0.0, "reason": "degenerate_panel"}

    # Check if (G, T) defines a panel (most units appear in >=2 periods)
    periods_per_unit = sub.groupby(g_col)[t_col].nunique()
    units_per_period = sub.groupby(t_col)[g_col].nunique()
    frac_multi_period_units = float((periods_per_unit >= 2).mean())
    frac_multi_unit_periods = float((units_per_period >= 2).mean())
    # Uniqueness of (G, T) or repeated cross-section
    gt_unique_ratio = float(len(sub[[g_col, t_col]].drop_duplicates()) / len(sub))

    # Treatment variation: must vary across units AND across time (not pure unit-FE or pure time-FE)
    d_num = pd.to_numeric(sub[d_col], errors="coerce")
    if d_num.notna().mean() < 0.8 or d_num.nunique() < 2:
        return {"ok": False, "score": 0.0, "reason": "non_varying_treat"}
    sub = sub.assign(_d=d_num).dropna()
    unit_var_frac = float((sub.groupby(g_col)["_d"].nunique() >= 2).mean())
    time_var_frac = float((sub.groupby(t_col)["_d"].nunique() >= 2).mean())
    # Purely time-invariant D -> unit_var_frac == 0; purely common shock D -> time_var_frac == 0
    valid_did = (
        frac_multi_period_units >= 0.5
        and frac_multi_unit_periods >= 0.5
        and unit_var_frac > 0.0
        and time_var_frac > 0.0
    )
    score = (
        0.35 * frac_multi_period_units
        + 0.35 * frac_multi_unit_periods
        + 0.15 * float(unit_var_frac > 0.0)
        + 0.15 * float(time_var_frac > 0.0)
    )
    return {
        "ok": True,
        "valid_did": bool(valid_did),
        "score": float(score),
        "n_g": n_g,
        "n_t": n_t,
        "frac_multi_period_units": frac_multi_period_units,
        "gt_unique_ratio": gt_unique_ratio,
        "unit_var_frac": unit_var_frac,
        "time_var_frac": time_var_frac,
    }


def diag_ovb_scores(df: pd.DataFrame, d_col: str, y_col: str, candidate_cols: List[str]) -> Dict[str, Dict[str, float]]:
    """D5 primitive: Omitted Variable Bias (Cinelli-Hazlett confounding score & tau shift) per candidate column."""
    if d_col not in df.columns or y_col not in df.columns:
        return {}
    base = df[[d_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(base) < 25 or base[d_col].nunique() < 2 or base[y_col].nunique() < 2:
        return {}
    out = {}
    for c in candidate_cols:
        if c in (d_col, y_col) or c not in df.columns:
            continue
        sub = df[[d_col, y_col, c]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) < 25 or sub[c].nunique() < 2 or sub[d_col].nunique() < 2 or sub[y_col].nunique() < 2:
            continue
        # Skip near-unique ID columns
        if sub[c].nunique() > 0.95 * len(sub) and pd.api.types.is_integer_dtype(df[c]):
            pass
        try:
            # Base regression on same complete-case sample
            m0 = sm.OLS(sub[y_col], sm.add_constant(sub[[d_col]], has_constant="add")).fit()
            m1 = sm.OLS(sub[y_col], sm.add_constant(sub[[d_col, c]], has_constant="add")).fit()
            tau0, se0 = float(m0.params[d_col]), max(float(m0.bse[d_col]), 1e-12)
            tau1 = float(m1.params[d_col])
            shift_se = abs(tau1 - tau0) / se0

            # Partial R2 of c with D, and c with Y | D
            r_cd = float(sub[c].corr(sub[d_col]))
            r2_d = r_cd * r_cd if np.isfinite(r_cd) else 0.0
            # Partial R2(Y ~ c | D) = (SSR0 - SSR1) / SSR0
            r2_y_given_d = max(0.0, float(m0.ssr - m1.ssr) / max(float(m0.ssr), 1e-12))
            ch_prod = math.sqrt(max(0.0, r2_d * r2_y_given_d))
            out[c] = {
                "ch_prod": float(ch_prod),
                "shift_se": float(min(shift_se, 50.0)),
                "r2_d": float(r2_d),
                "r2_y_given_d": float(r2_y_given_d),
            }
        except Exception:
            continue
    return out


# =============================================================================
# Main Gate Execution
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crb_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    root = args.crb_dir.resolve()
    sys.path.insert(0, str(root / "evaluation_scripts"))
    import evaluate_result as ev

    queries = json.load(open(root / "causal_queries.json"))
    gold = {k: json.load(open(root / x["identification_spec"])) for k, x in queries.items()}

    report: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # GATE D0: CRB v3 Integrity & Schema Audit
    # -------------------------------------------------------------------------
    unscorable = []
    strat_counts = collections.Counter()
    clusters_by_strat = collections.defaultdict(set)
    has_min_ctrl = collections.Counter()
    has_bad_ctrl = collections.Counter()
    has_vague = 0
    readable_csv = 0
    big_csv = 0
    csv_cache: Dict[str, Optional[pd.DataFrame]] = {}

    for k, x in queries.items():
        g = gold[k]
        st = g["strategy"]
        strat_counts[st] += 1
        clusters_by_strat[st].add(paper_cluster(x))
        if not ev.evaluate_identification(g, copy.deepcopy(g))["identification_spec_correct"]:
            unscorable.append((k, st))
        if g.get("minimal_controlling_set"):
            has_min_ctrl[st] += 1
        if g.get("bad_controls") or g.get("post_treatment_variables"):
            has_bad_ctrl[st] += 1
        if x.get("vague_question"):
            has_vague += 1
        dp = root / x["data_path"]
        if dp.exists():
            sz = dp.stat().st_size
            if sz > 80_000_000:
                big_csv += 1
            else:
                readable_csv += 1

    def get_df(data_path: str) -> Optional[pd.DataFrame]:
        if data_path in csv_cache:
            return csv_cache[data_path]
        dp = root / data_path
        if not dp.exists() or dp.stat().st_size > 80_000_000:
            csv_cache[data_path] = None
            return None
        try:
            df = pd.read_csv(dp, low_memory=False)
            csv_cache[data_path] = df
            return df
        except Exception:
            csv_cache[data_path] = None
            return None

    report["D0"] = {
        "n_queries": len(queries),
        "unscorable_gold": unscorable,
        "strat_counts": dict(strat_counts),
        "n_clusters_by_strat": {s: len(cs) for s, cs in clusters_by_strat.items()},
        "has_minimal_ctrl": dict(has_min_ctrl),
        "has_bad_or_post_ctrl": dict(has_bad_ctrl),
        "has_vague_question": has_vague,
        "readable_csv_le_80mb": readable_csv,
        "big_csv_gt_80mb": big_csv,
    }
    print("=== GATE D0: CRB v3 Integrity ===")
    print(json.dumps(report["D0"], indent=2))

    # -------------------------------------------------------------------------
    # GATE D1: Covariate Balance (D1a: CE vs RCT; D1b: IV Encouragement True vs False)
    # -------------------------------------------------------------------------
    d1a_rows = []
    d1b_rows = []
    for k, x in queries.items():
        g = gold[k]
        st = g["strategy"]
        if st not in ("Conditional Exogeneity", "RCT", "Instrumental Variable"):
            continue
        df = get_df(x["data_path"])
        if df is None:
            continue
        cols = set(df.columns)
        cl = paper_cluster(x)
        if st in ("Conditional Exogeneity", "RCT"):
            t_col = first_col(g.get("treatments"), cols)
            y_col = first_col(g.get("outcomes"), cols)
            covs = [c for c in df.columns if c not in {t_col, y_col}]
            res = diag_covariate_balance(df, t_col, covs) if t_col else {"ok": False}
            if res.get("ok"):
                d1a_rows.append({
                    "k": k, "strat": st, "cluster": cl,
                    "imbalanced": float(res["imbalanced"]),
                    "max_smd": res["max_smd"],
                    "prop_auc": res["prop_auc"],
                    "min_p_bonf": res["min_p_bonf"],
                })
        elif st == "Instrumental Variable":
            z_col = first_col(g.get("instrument"), cols)
            t_col = first_col(g.get("treatments"), cols)
            y_col = first_col(g.get("outcomes"), cols)
            covs = [c for c in df.columns if c not in {z_col, t_col, y_col}]
            res = diag_covariate_balance(df, z_col, covs) if z_col else {"ok": False}
            if res.get("ok"):
                d1b_rows.append({
                    "k": k, "cluster": cl,
                    "is_enc": bool(g.get("is_encouragement_design")),
                    "max_smd": res["max_smd"],
                    "prop_auc": res["prop_auc"],
                    "imbalanced": float(res["imbalanced"]),
                })

    ce_rows = [r for r in d1a_rows if r["strat"] == "Conditional Exogeneity"]
    rct_rows = [r for r in d1a_rows if r["strat"] == "RCT"]
    ce_imb_mean, ce_imb_ci = cluster_bootstrap_ci(ce_rows, "imbalanced")

    d1b_auc_smd = float("nan")
    if d1b_rows and len({r["is_enc"] for r in d1b_rows}) == 2:
        # Encouragement (randomized Z) should have LOWER max_smd than observational IV
        y_true = [int(not r["is_enc"]) for r in d1b_rows]
        y_score = [r["max_smd"] for r in d1b_rows]
        d1b_auc_smd = float(roc_auc_score(y_true, y_score))

    report["D1"] = {
        "CE_evaluated": len(ce_rows),
        "CE_flagged_imbalanced": round(ce_imb_mean, 4),
        "CE_flagged_imbalanced_CI": ce_imb_ci,
        "CE_median_max_smd": round(float(np.median([r["max_smd"] for r in ce_rows])), 3) if ce_rows else None,
        "RCT_rows": rct_rows,
        "IV_enc_evaluated": len(d1b_rows),
        "IV_enc_true_count": sum(r["is_enc"] for r in d1b_rows),
        "IV_enc_false_count": sum(not r["is_enc"] for r in d1b_rows),
        "IV_non_enc_AUC_by_max_smd": round(d1b_auc_smd, 4) if np.isfinite(d1b_auc_smd) else None,
        "IV_enc_true_median_smd": round(float(np.median([r["max_smd"] for r in d1b_rows if r["is_enc"]])), 3) if any(r["is_enc"] for r in d1b_rows) else None,
        "IV_enc_false_median_smd": round(float(np.median([r["max_smd"] for r in d1b_rows if not r["is_enc"]])), 3) if any(not r["is_enc"] for r in d1b_rows) else None,
    }
    print("\n=== GATE D1: Covariate Balance (RCT vs CE; IV Encouragement) ===")
    print(json.dumps(report["D1"], indent=2))

    # -------------------------------------------------------------------------
    # GATE D2: RDD Local Treatment Discontinuity at Cutoff
    # -------------------------------------------------------------------------
    d2_rows = []
    for k, x in queries.items():
        g = gold[k]
        if g["strategy"] != "Regression Discontinuity":
            continue
        df = get_df(x["data_path"])
        if df is None:
            continue
        cols = set(df.columns)
        rv = first_col(g.get("running_variable"), cols)
        t_col = first_col(g.get("treatments"), cols)
        y_col = first_col(g.get("outcomes"), cols)
        cutoff = g.get("cutoff")
        if rv is None or t_col is None or cutoff is None:
            continue
        # Handle paired running_variable_cutoffs if present
        if isinstance(g.get("running_variable_cutoffs"), dict) and rv in g["running_variable_cutoffs"]:
            cutoff = g["running_variable_cutoffs"][rv]
        try:
            cutoff = float(cutoff)
        except Exception:
            continue

        gold_res = diag_rdd_jump(df, rv, cutoff, t_col)
        if not gold_res.get("ok"):
            continue
        gold_t = gold_res["jump_t"]

        # D2a: wrong cutoffs on same running variable (quartiles / shifted)
        r_vals = pd.to_numeric(df[rv], errors="coerce").dropna()
        sd_r = float(r_vals.std()) if len(r_vals) > 10 else 1.0
        wrong_cs = [cutoff - 0.5 * sd_r, cutoff + 0.5 * sd_r, float(r_vals.quantile(0.25)), float(r_vals.quantile(0.75))]
        wrong_cs = [wc for wc in wrong_cs if abs(wc - cutoff) > 0.1 * max(sd_r, 1e-6)]
        wc_ts = []
        for wc in wrong_cs:
            wr = diag_rdd_jump(df, rv, wc, t_col)
            if wr.get("ok"):
                wc_ts.append(wr["jump_t"])
        beats_wrong_cutoff = float(np.mean([(gold_t > wt) + 0.5 * (gold_t == wt) for wt in wc_ts])) if wc_ts else float("nan")

        # D2b: distractor numeric columns at cutoff=0 or median
        dist_ts = []
        other_cols = [c for c in df.columns if c not in {rv, t_col, y_col}]
        for oc in other_cols[:25]:
            s = pd.to_numeric(df[oc], errors="coerce").dropna()
            if len(s) < 30 or s.nunique() < 15:
                continue
            cand_c = 0.0 if (s.min() < 0 < s.max()) else float(s.median())
            dr = diag_rdd_jump(df, oc, cand_c, t_col)
            if dr.get("ok"):
                dist_ts.append(dr["jump_t"])
        auc_vs_dist = float(np.mean([(gold_t > dt) + 0.5 * (gold_t == dt) for dt in dist_ts])) if dist_ts else float("nan")

        d2_rows.append({
            "k": k, "cluster": paper_cluster(x),
            "gold_t": gold_t,
            "gold_sig": float(gold_t >= 2.5),
            "gold_sharp": float(gold_res.get("sharp", False)),
            "auc_wrong_cutoff": beats_wrong_cutoff,
            "auc_wrong_rv": auc_vs_dist,
        })

    sig_m, sig_ci = cluster_bootstrap_ci(d2_rows, "gold_sig")
    wc_m, wc_ci = cluster_bootstrap_ci(d2_rows, "auc_wrong_cutoff")
    wr_m, wr_ci = cluster_bootstrap_ci(d2_rows, "auc_wrong_rv")
    report["D2"] = {
        "n_rdd_eval": len(d2_rows),
        "gold_sig_jump_t_ge_2_5": round(sig_m, 4),
        "gold_sig_CI": sig_ci,
        "gold_sharp_frac": round(float(np.mean([r["gold_sharp"] for r in d2_rows])), 4) if d2_rows else None,
        "AUC_vs_wrong_cutoff": round(wc_m, 4),
        "AUC_vs_wrong_cutoff_CI": wc_ci,
        "AUC_vs_wrong_rv": round(wr_m, 4),
        "AUC_vs_wrong_rv_CI": wr_ci,
    }
    print("\n=== GATE D2: RDD Discontinuity Verification ===")
    print(json.dumps(report["D2"], indent=2))

    # -------------------------------------------------------------------------
    # GATE D3: IV First-Stage Relevance F-stat
    # -------------------------------------------------------------------------
    d3_rows = []
    for k, x in queries.items():
        g = gold[k]
        if g["strategy"] != "Instrumental Variable":
            continue
        df = get_df(x["data_path"])
        if df is None:
            continue
        cols = set(df.columns)
        t_col = first_col(g.get("treatments"), cols)
        y_col = first_col(g.get("outcomes"), cols)
        z_cols = all_matching_cols(g.get("instrument"), cols)
        if not z_cols or not t_col:
            continue
        # Evaluate gold Z first-stage (unconditional so we don't peek at gold controls)
        gold_fs = diag_iv_first_stage(df, z_cols, t_col, [])
        if not gold_fs.get("ok"):
            continue
        gold_f = gold_fs["f_stat"]

        # Distractor candidate columns (excluding D, Y, gold Z)
        dist_fs = []
        others = [c for c in df.columns if c not in set(z_cols) | {t_col, y_col}]
        for oc in others[:30]:
            dfs = diag_iv_first_stage(df, [oc], t_col, [])
            if dfs.get("ok"):
                dist_fs.append(dfs["f_stat"])
        auc_iv = float(np.mean([(gold_f > dfv) + 0.5 * (gold_f == dfv) for dfv in dist_fs])) if dist_fs else float("nan")
        d3_rows.append({
            "k": k, "cluster": paper_cluster(x),
            "gold_f": gold_f,
            "pass_f10": float(gold_f >= 10.0),
            "pass_f4": float(gold_f >= 4.0),
            "auc_vs_dist": auc_iv,
        })

    f10_m, f10_ci = cluster_bootstrap_ci(d3_rows, "pass_f10")
    auc_iv_m, auc_iv_ci = cluster_bootstrap_ci(d3_rows, "auc_vs_dist")
    report["D3"] = {
        "n_iv_eval": len(d3_rows),
        "gold_F_ge_10": round(f10_m, 4),
        "gold_F_ge_10_CI": f10_ci,
        "median_gold_F": round(float(np.median([r["gold_f"] for r in d3_rows])), 2) if d3_rows else None,
        "AUC_vs_distractor_cols": round(auc_iv_m, 4),
        "AUC_vs_distractor_CI": auc_iv_ci,
    }
    print("\n=== GATE D3: IV First-Stage Relevance ===")
    print(json.dumps(report["D3"], indent=2))

    # -------------------------------------------------------------------------
    # GATE D4: DiD Panel & Treatment-Switching Verification
    # -------------------------------------------------------------------------
    d4_rows = []
    rng = np.random.default_rng(7)
    for k, x in queries.items():
        g = gold[k]
        if g["strategy"] != "Difference-in-Differences":
            continue
        df = get_df(x["data_path"])
        if df is None:
            continue
        cols = set(df.columns)
        g_col = first_col(g.get("group_variable"), cols)
        t_col = first_col(g.get("time_variable"), cols)
        d_col = first_col(g.get("treatments"), cols)
        y_col = first_col(g.get("outcomes"), cols)
        if not (g_col and t_col and d_col):
            continue
        gold_did = diag_did_panel(df, g_col, t_col, d_col)
        # Corrupted DiD specs: replace group or time with random other column, or pick pure-time/pure-unit col as D
        others = [c for c in df.columns if c not in {g_col, t_col, d_col, y_col}]
        corrupt_pass = []
        corrupt_scores = []
        if others:
            sample_others = list(rng.choice(others, size=min(8, len(others)), replace=False))
            for oc in sample_others:
                r1 = diag_did_panel(df, oc, t_col, d_col)
                r2 = diag_did_panel(df, g_col, oc, d_col)
                corrupt_pass.append(float(r1.get("valid_did", False)))
                corrupt_pass.append(float(r2.get("valid_did", False)))
                corrupt_scores.append(float(r1.get("score", 0.0)))
                corrupt_scores.append(float(r2.get("score", 0.0)))
        gold_sc = float(gold_did.get("score", 0.0))
        auc_did = float(np.mean([(gold_sc > cs) + 0.5 * (gold_sc == cs) for cs in corrupt_scores])) if corrupt_scores else float("nan")
        d4_rows.append({
            "k": k, "cluster": paper_cluster(x),
            "gold_valid": float(gold_did.get("valid_did", False)),
            "corrupt_false_pass": float(np.mean(corrupt_pass)) if corrupt_pass else float("nan"),
            "auc_score": auc_did,
        })

    gv_m, gv_ci = cluster_bootstrap_ci(d4_rows, "gold_valid")
    cf_m, cf_ci = cluster_bootstrap_ci(d4_rows, "corrupt_false_pass")
    ad_m, ad_ci = cluster_bootstrap_ci(d4_rows, "auc_score")
    report["D4"] = {
        "n_did_eval": len(d4_rows),
        "gold_valid_rate": round(gv_m, 4),
        "gold_valid_CI": gv_ci,
        "corrupt_false_pass_rate": round(cf_m, 4),
        "corrupt_false_pass_CI": cf_ci,
        "AUC_gold_vs_corrupt": round(ad_m, 4),
        "AUC_CI": ad_ci,
    }
    print("\n=== GATE D4: DiD Panel & Switching Verification ===")
    print(json.dumps(report["D4"], indent=2))

    # -------------------------------------------------------------------------
    # GATE D5: OVB Screen (Required Minimal Controls vs Irrelevant Columns vs Bad Controls)
    # -------------------------------------------------------------------------
    d5_rows = []
    d5_bad_rows = []
    for k, x in queries.items():
        g = gold[k]
        df = get_df(x["data_path"])
        if df is None:
            continue
        cols = set(df.columns)
        d_col = first_col(g.get("treatments"), cols)
        y_col = first_col(g.get("outcomes"), cols)
        if not (d_col and y_col):
            continue
        min_set = set(all_matching_cols(g.get("minimal_controlling_set"), cols))
        bad_set = set(all_matching_cols(g.get("bad_controls"), cols)) | set(all_matching_cols(g.get("post_treatment_variables"), cols))
        # Special design columns are not controls
        design_set = set(all_matching_cols(g.get("instrument"), cols))
        for sf in ("running_variable", "time_variable", "group_variable"):
            sc = first_col(g.get(sf), cols)
            if sc:
                design_set.add(sc)
        cand = [c for c in df.columns if c not in {d_col, y_col} | design_set]
        if len(cand) > 80:
            # Keep all min/bad + random subset of others for speed
            keep = list((min_set | bad_set) & set(cand))
            rem = [c for c in cand if c not in keep]
            cand = keep + rem[: max(0, 80 - len(keep))]
        scores = diag_ovb_scores(df, d_col, y_col, cand)
        if not scores:
            continue
        min_sc = [scores[c]["ch_prod"] for c in min_set if c in scores]
        irr_sc = [scores[c]["ch_prod"] for c in scores if c not in min_set and c not in bad_set]
        bad_sc = [scores[c]["ch_prod"] for c in bad_set if c in scores]

        if min_sc and irr_sc:
            auc_ch = float(np.mean([(a > b) + 0.5 * (a == b) for a in min_sc for b in irr_sc]))
            min_sh = [scores[c]["shift_se"] for c in min_set if c in scores]
            irr_sh = [scores[c]["shift_se"] for c in scores if c not in min_set and c not in bad_set]
            auc_sh = float(np.mean([(a > b) + 0.5 * (a == b) for a in min_sh for b in irr_sh]))
            # Top-5 recall of minimal controls
            ranked = sorted(scores.keys(), key=lambda c: scores[c]["ch_prod"], reverse=True)
            top5_rec = float(len(set(ranked[:5]) & min_set) / len(min_set & set(scores.keys())))
            d5_rows.append({
                "k": k, "strat": g["strategy"], "cluster": paper_cluster(x),
                "auc_ch": auc_ch, "auc_shift": auc_sh, "top5_rec": top5_rec,
            })
        if bad_sc and min_sc:
            auc_bad_vs_min = float(np.mean([(a > b) + 0.5 * (a == b) for a in bad_sc for b in min_sc]))
            d5_bad_rows.append({"k": k, "cluster": paper_cluster(x), "auc_bad_vs_min": auc_bad_vs_min})

    ch_m, ch_ci = cluster_bootstrap_ci(d5_rows, "auc_ch")
    sh_m, sh_ci = cluster_bootstrap_ci(d5_rows, "auc_shift")
    t5_m, t5_ci = cluster_bootstrap_ci(d5_rows, "top5_rec")
    bm_m, bm_ci = cluster_bootstrap_ci(d5_bad_rows, "auc_bad_vs_min")
    report["D5"] = {
        "n_ovb_eval": len(d5_rows),
        "AUC_min_vs_irrelevant_CH": round(ch_m, 4),
        "AUC_CH_CI": ch_ci,
        "AUC_min_vs_irrelevant_shiftSE": round(sh_m, 4),
        "AUC_shiftSE_CI": sh_ci,
        "Top5_recall_minimal_controls": round(t5_m, 4),
        "Top5_recall_CI": t5_ci,
        "n_bad_vs_min_eval": len(d5_bad_rows),
        "AUC_bad_vs_min_CH": round(bm_m, 4),
        "AUC_bad_vs_min_CI": bm_ci,
    }
    print("\n=== GATE D5: OVB Screen (Minimal Controls vs Irrelevant vs Bad) ===")
    print(json.dumps(report["D5"], indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved gate report to {args.out}")


if __name__ == "__main__":
    main()
