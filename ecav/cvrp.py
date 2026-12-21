"""Extension #1: Contrastive Variable-Role Probing (CVRP).

Implements Cinelli, Forney & Pearl (2024) 5-role semantic-temporal classification
combined with symbolic bad-control veto and safe conditional-association tie-breaking.
Breaks the Markov-equivalence wall proved in Proposition 1 and measured in Gate D5
(AUC_bad_vs_min = 0.4436) by applying semantic-temporal gating BEFORE statistical
association ranking.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .schema import _as_opt_bool, extract_json_object

CVRP_ROLES = (
    "pre_treatment_confounder",
    "precision_covariate",
    "post_treatment_mediator",
    "collider_or_selection",
    "instrument_or_irrelevant",
)

ALLOWED_CONTROL_ROLES = {"pre_treatment_confounder", "precision_covariate"}

VETO_ROLES = {
    "post_treatment_mediator",
    "collider_or_selection",
    "instrument_or_irrelevant",
}

ROLE_ALIASES = {
    "pre_treatment_confounder": "pre_treatment_confounder",
    "pre-treatment confounder": "pre_treatment_confounder",
    "confounder": "pre_treatment_confounder",
    "pre_treatment": "pre_treatment_confounder",
    "pre-treatment": "pre_treatment_confounder",
    "precision_covariate": "precision_covariate",
    "precision covariate": "precision_covariate",
    "precision": "precision_covariate",
    "prognostic": "precision_covariate",
    "outcome_predictor": "precision_covariate",
    "post_treatment_mediator": "post_treatment_mediator",
    "post-treatment mediator": "post_treatment_mediator",
    "post_treatment": "post_treatment_mediator",
    "post-treatment": "post_treatment_mediator",
    "mediator": "post_treatment_mediator",
    "bad_control": "post_treatment_mediator",
    "collider_or_selection": "collider_or_selection",
    "collider": "collider_or_selection",
    "selection": "collider_or_selection",
    "m_bias": "collider_or_selection",
    "m-bias": "collider_or_selection",
    "descendant_of_outcome": "collider_or_selection",
    "instrument_or_irrelevant": "instrument_or_irrelevant",
    "instrument": "instrument_or_irrelevant",
    "pure_instrument": "instrument_or_irrelevant",
    "irrelevant": "instrument_or_irrelevant",
    "id": "instrument_or_irrelevant",
    "identifier": "instrument_or_irrelevant",
    "noise": "instrument_or_irrelevant",
}


def _normalize_role(raw_role: Any) -> str:
    s = str(raw_role or "").strip().lower().replace("-", "_")
    if s in ROLE_ALIASES:
        return ROLE_ALIASES[s]
    s_space = s.replace("_", " ")
    if s_space in ROLE_ALIASES:
        return ROLE_ALIASES[s_space]
    if "mediator" in s or "post" in s:
        return "post_treatment_mediator"
    if "collider" in s or "select" in s:
        return "collider_or_selection"
    if "confound" in s:
        return "pre_treatment_confounder"
    if "precis" in s or "prognos" in s:
        return "precision_covariate"
    return "instrument_or_irrelevant"


def build_cvrp_messages(
    question: str,
    metadata: str,
    treatment_cols: Iterable[str],
    outcome_cols: Iterable[str],
    candidate_cols: Iterable[str],
    strategy: Optional[str] = None,
    max_candidates: int = 35,
) -> List[Dict[str, str]]:
    """Build structured CVRP prompt following Cinelli, Forney & Pearl (2024)."""
    t_list = [str(c) for c in treatment_cols]
    y_list = [str(c) for c in outcome_cols]
    cands = [str(c) for c in candidate_cols][:max_candidates]
    strat_line = f"Proposed identification strategy: {strategy}\n" if strategy else ""
    meta_trim = metadata.strip()
    if len(meta_trim) > 4500:
        meta_trim = meta_trim[:4500] + "\n...[metadata truncated]..."

    sys_msg = (
        "You are an expert empirical causal-inference researcher classifying covariate roles "
        "using the Cinelli, Forney & Pearl (2024) taxonomy of good and bad controls. "
        "Reason strictly from causal and temporal ordering described in the study metadata; "
        "do NOT guess from correlations."
    )
    user_msg = (
        f"CAUSAL QUESTION:\n{question.strip()}\n\n"
        f"{strat_line}"
        f"Treatment column(s): {t_list}\n"
        f"Outcome column(s): {y_list}\n\n"
        f"STUDY METADATA:\n{meta_trim}\n\n"
        f"CANDIDATE COVARIATES TO CLASSIFY ({len(cands)} columns):\n"
        + "\n".join(f"  - {c}" for c in cands)
        + "\n\nFor EACH candidate column, assign exactly one `role` from:\n"
        "  * `pre_treatment_confounder`: measured BEFORE treatment; affects both treatment and outcome (GOOD control).\n"
        "  * `precision_covariate`: measured BEFORE treatment; affects outcome only, not caused by treatment (GOOD control).\n"
        "  * `post_treatment_mediator`: caused by or on the causal path from treatment to outcome (BAD control — VETO).\n"
        "  * `collider_or_selection`: affected by both treatment and outcome, or post-outcome selection variable (BAD control — VETO).\n"
        "  * `instrument_or_irrelevant`: pure instrument (affects treatment only), ID/index, or unrelated noise (VETO from controls).\n\n"
        "Also answer two binary temporal-causal checks per column:\n"
        "  * `affected_by_treatment`: true if treatment can causally change this column.\n"
        "  * `measured_after_treatment`: true if realized/measured after treatment assignment.\n\n"
        "Respond with a ```json``` block in this exact format:\n"
        '{"variable_role_probes": [{"col": "<name>", "role": "<one of 5 roles>", '
        '"affected_by_treatment": false, "measured_after_treatment": false, "confidence": 0.9}]}'
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def parse_cvrp_response(
    text: str,
    valid_cols: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Parse LLM CVRP JSON output into normalized dict keyed by column name."""
    raw = extract_json_object(text)
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("variable_role_probes")
    if not isinstance(entries, list):
        # Fallback if model used dict mapping col -> info
        if all(isinstance(v, dict) for v in raw.values()):
            entries = [{"col": k, **v} for k, v in raw.items()]
        else:
            return {}
    allowed = set(valid_cols) if valid_cols is not None else None
    out: Dict[str, Dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        col = str(item.get("col") or item.get("column") or item.get("name") or "").strip()
        if not col or (allowed is not None and col not in allowed):
            continue
        role = _normalize_role(item.get("role"))
        aff_t = _as_opt_bool(item.get("affected_by_treatment"))
        meas_after = _as_opt_bool(item.get("measured_after_treatment"))
        try:
            conf = float(item.get("confidence", 0.5))
            if not math.isfinite(conf):
                conf = 0.5
            conf = max(0.0, min(1.0, conf))
        except Exception:
            conf = 0.5
        out[col] = {
            "col": col,
            "role": role,
            "affected_by_treatment": bool(aff_t) if aff_t is not None else False,
            "measured_after_treatment": bool(meas_after) if meas_after is not None else False,
            "confidence": round(conf, 4),
        }
    return out


def symbolic_bad_control_veto(
    probes: Dict[str, Dict[str, Any]],
    design_cols: Optional[Iterable[str]] = None,
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Hard symbolic veto following Cinelli, Forney & Pearl (2024) good/bad control rules."""
    design_set = set(str(c) for c in (design_cols or []))
    vetted_pre: List[str] = []
    vetoed: List[str] = []
    reasons: Dict[str, str] = {}
    for col, info in probes.items():
        if col in design_set:
            vetoed.append(col)
            reasons[col] = "design_variable"
        elif info.get("affected_by_treatment"):
            vetoed.append(col)
            reasons[col] = "affected_by_treatment"
        elif info.get("measured_after_treatment"):
            vetoed.append(col)
            reasons[col] = "measured_after_treatment"
        elif info.get("role") in VETO_ROLES:
            vetoed.append(col)
            reasons[col] = f"role:{info.get('role')}"
        else:
            vetted_pre.append(col)
    return vetted_pre, vetoed, reasons


def _categorical_r2(y: pd.Series, cat: pd.Series) -> float:
    """Between-group sum of squares fraction R^2 of y explained by categorical levels."""
    sub = pd.DataFrame({"y": y, "c": cat.astype(str)}).dropna()
    if len(sub) < 20 or sub["c"].nunique() < 2 or sub["c"].nunique() > 50:
        return 0.0
    sst = float(((sub["y"] - sub["y"].mean()) ** 2).sum())
    if sst <= 1e-12:
        return 0.0
    gm = sub.groupby("c")["y"].transform("mean")
    ssb = float(((gm - sub["y"].mean()) ** 2).sum())
    return max(0.0, min(1.0, ssb / sst))


def safe_data_control_ranker(
    df: pd.DataFrame,
    d_col: str,
    y_col: str,
    vetted_pre_cols: Iterable[str],
    r2_thresh: float = 0.005,
    max_rows: int = 15_000,
) -> List[Dict[str, Any]]:
    """Rank ONLY semantically vetted pre-treatment covariates by R^2_{T~W} + R^2_{Y~W|T}.

    Because post-treatment mediators, colliders, and instruments are vetoed upstream,
    higher conditional association safely prioritizes relevant confounders and precision
    covariates without triggering the Markov-equivalence failure of Gate D5.
    """
    if d_col not in df.columns or y_col not in df.columns:
        return []
    work = df.sample(n=max_rows, random_state=0) if len(df) > max_rows else df
    t_num = pd.to_numeric(work[d_col], errors="coerce")
    y_num = pd.to_numeric(work[y_col], errors="coerce")
    rows: List[Dict[str, Any]] = []
    for c in vetted_pre_cols:
        if c in (d_col, y_col) or c not in work.columns:
            continue
        w_raw = work[c]
        w_num = pd.to_numeric(w_raw, errors="coerce")
        is_cat = False
        r2_t = 0.0
        r2_y_given_t = 0.0
        if w_num.notna().mean() >= 0.8:
            sub = pd.DataFrame({"t": t_num, "y": y_num, "w": w_num}).dropna()
            if len(sub) < 25 or sub["w"].nunique() < 2 or sub["t"].nunique() < 2 or sub["y"].nunique() < 2:
                continue
            try:
                corr = float(sub["w"].corr(sub["t"]))
                r2_t = corr * corr if math.isfinite(corr) else 0.0
                m0 = sm.OLS(sub["y"], sm.add_constant(sub[["t"]], has_constant="add")).fit()
                m1 = sm.OLS(sub["y"], sm.add_constant(sub[["t", "w"]], has_constant="add")).fit()
                r2_y_given_t = max(0.0, float(m0.ssr - m1.ssr) / max(float(m0.ssr), 1e-12))
            except Exception:
                continue
        else:
            nunq = int(w_raw.dropna().nunique())
            if 2 <= nunq <= 50:
                is_cat = True
                sub = pd.DataFrame({"t": t_num, "y": y_num, "w": w_raw}).dropna()
                if len(sub) < 25 or sub["t"].nunique() < 2 or sub["y"].nunique() < 2:
                    continue
                try:
                    m0 = sm.OLS(sub["y"], sm.add_constant(sub[["t"]], has_constant="add")).fit()
                    resid = pd.Series(m0.resid, index=sub.index)
                    r2_t = _categorical_r2(sub["t"], sub["w"])
                    r2_y_given_t = _categorical_r2(resid, sub["w"])
                except Exception:
                    continue
            else:
                continue

        safe_score = float(r2_t + r2_y_given_t)
        ch_prod = float(math.sqrt(max(0.0, r2_t * r2_y_given_t)))
        rows.append({
            "col": c,
            "r2_t": round(r2_t, 5),
            "r2_y_given_t": round(r2_y_given_t, 5),
            "safe_score": round(safe_score, 5),
            "ch_prod": round(ch_prod, 5),
            "is_categorical": is_cat,
            "passes_thresh": bool(safe_score >= r2_thresh),
        })
    rows.sort(key=lambda r: r["safe_score"], reverse=True)
    return rows


def select_controls_cvrp(
    df: pd.DataFrame,
    d_col: str,
    y_col: str,
    probes: Dict[str, Dict[str, Any]],
    design_cols: Optional[Iterable[str]] = None,
    r2_thresh: float = 0.005,
    keep_all_confounders: bool = True,
) -> Dict[str, Any]:
    """Full CVRP control selection: symbolic bad-control veto -> safe data ranker."""
    vetted_pre, vetoed, veto_reasons = symbolic_bad_control_veto(probes, design_cols=design_cols)
    ranked = safe_data_control_ranker(df, d_col, y_col, vetted_pre, r2_thresh=r2_thresh)
    ranked_map = {r["col"]: r for r in ranked}
    selected: List[str] = []
    dropped_weak: List[str] = []
    for col in vetted_pre:
        role = probes.get(col, {}).get("role")
        r_info = ranked_map.get(col)
        passes = bool(r_info and r_info["passes_thresh"])
        if passes or (keep_all_confounders and role == "pre_treatment_confounder"):
            selected.append(col)
        else:
            dropped_weak.append(col)
    return {
        "selected_controls": selected,
        "vetted_pre": vetted_pre,
        "vetoed": vetoed,
        "veto_reasons": veto_reasons,
        "dropped_weak": dropped_weak,
        "ranked": ranked,
    }
