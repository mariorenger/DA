"""Calibrated Safe-Testing E-Value Composition (Proposition 2 of docs/research_v2/01_academic_survey_and_method_theory.md).

Combines heterogeneous, arbitrarily dependent econometric falsification diagnostics into a single
cross-strategy-comparable Composite Falsification E-value:
    e_j = kappa * max(p_j, p_min)^(kappa - 1)          (Vovk & Wang 2021, Prop. 2.1)
    E_falsify(h; D) = sum_{j=1}^{m_s} w_{s,j} * e_j    (Vovk & Wang 2021, Prop. 3.1)
    log L_falsify = -log(1 + min([E_falsify - 1]_+, B)) + lam_plac * Delta_plac

Under H_0(h*): E[E_falsify(h*; D)] <= 1 and P(E_falsify >= 1/alpha) <= alpha, invariant to m_s.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from scipy import stats


def p_to_e(p: float, kappa: float = 0.5, p_min: float = 1e-12) -> float:
    """Admissible p-to-e calibrator e = kappa * p^(kappa - 1) (Vovk & Wang 2021, Prop. 2.1)."""
    if not (0.0 < kappa < 1.0):
        raise ValueError(f"kappa must be in (0, 1), got {kappa}")
    if p is None or not math.isfinite(p):
        return 1.0
    p_clamped = max(p_min, min(1.0, float(p)))
    return float(kappa * (p_clamped ** (kappa - 1.0)))


def merge_evalues(e_vals: List[float], weights: Optional[List[float]] = None) -> float:
    """Simplex-weighted arithmetic mean of e-values (valid under arbitrary dependence)."""
    if not e_vals:
        return 1.0
    if weights is None:
        w = [1.0 / len(e_vals)] * len(e_vals)
    else:
        if len(weights) != len(e_vals):
            raise ValueError("weights and e_vals must have the same length")
        s = float(sum(max(0.0, float(x)) for x in weights))
        if s <= 0.0:
            w = [1.0 / len(e_vals)] * len(e_vals)
        else:
            w = [max(0.0, float(x)) / s for x in weights]
    return float(sum(wi * max(0.0, float(ei)) for wi, ei in zip(w, e_vals)))


def bounded_e_log_likelihood(
    e_comp: float,
    max_penalty_B: float = math.exp(5.0) - 1.0,
    placebo_contrast: float = 0.0,
    lam_plac: float = 0.25,
) -> float:
    """Bounded falsification log-likelihood with optional placebo contrast margin."""
    excess = max(0.0, float(e_comp) - 1.0)
    capped = min(excess, float(max_penalty_B))
    return float(-math.log(1.0 + capped) + float(lam_plac) * float(placebo_contrast))


# =============================================================================
# Null-Calibrated P-Value Converters per Econometric Implication
# =============================================================================

def pval_rct_balance(min_p_bonf: float) -> float:
    """Bonferroni-adjusted minimum covariate balance p-value under H_0: RCT (D _|_ X)."""
    if min_p_bonf is None or not math.isfinite(min_p_bonf):
        return 1.0
    return float(max(1e-12, min(1.0, min_p_bonf)))


def pval_rdd_jump(jump_t: float, t0: float = 2.0) -> float:
    """One-sided normal tail p-value for H_0: local treatment discontinuity |delta|/SE >= t0."""
    if jump_t is None or not math.isfinite(jump_t):
        return 1e-6
    return float(max(1e-12, min(1.0, stats.norm.cdf(float(jump_t) - float(t0)))))


def pval_iv_first_stage(
    f_stat: float,
    df1: int = 1,
    df2: int = 200,
    nc0: float = 10.0,
) -> float:
    """Lower-tail noncentral F CDF for H_0: first-stage noncentrality >= nc0 (Staiger-Stock / Lee et al.)."""
    if f_stat is None or not math.isfinite(f_stat) or f_stat < 0.0:
        return 1e-6
    df1 = max(1, int(df1))
    df2 = max(10, int(df2))
    val = float(stats.ncf.cdf(float(f_stat), df1, df2, nc=float(nc0)))
    if not math.isfinite(val):
        return 1e-6 if f_stat < nc0 else 1.0
    return float(max(1e-12, min(1.0, val)))


def pval_did_panel(valid_did: bool, panel_score: Optional[float] = None) -> float:
    """Deterministic panel-structure validity check (strictly Y-free, immune to Roth 2022 pre-testing)."""
    if valid_did:
        return 1.0
    if panel_score is None or not math.isfinite(panel_score):
        return 1e-4
    s = max(0.0, min(0.99, float(panel_score)))
    return float(max(1e-6, min(0.05, 1e-6 * (5e4 ** s))))


def pval_placebo_null(t_placebo: Optional[float], identical_nonzero: bool = False) -> float:
    """Two-sided normal p-value under outcome-permutation null collapse (exact Uniform(0,1) under H_0)."""
    if identical_nonzero:
        return 1e-6
    if t_placebo is None or not math.isfinite(t_placebo):
        return 1.0
    return float(max(1e-12, min(1.0, 2.0 * (1.0 - stats.norm.cdf(abs(float(t_placebo)))))))


def compute_composite_evalue(
    named_pvals: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
    kappa: float = 0.5,
    max_penalty_B: float = math.exp(5.0) - 1.0,
    placebo_contrast: float = 0.0,
    lam_plac: float = 0.25,
) -> Tuple[float, float, Dict[str, float]]:
    """Convert named p-values into individual e-values, composite E_falsify, and bounded log-likelihood."""
    if not named_pvals:
        return 1.0, 0.0, {}
    e_components = {k: p_to_e(v, kappa=kappa) for k, v in named_pvals.items()}
    keys = list(e_components.keys())
    e_list = [e_components[k] for k in keys]
    w_list = [weights.get(k, 1.0) for k in keys] if weights else None
    e_comp = merge_evalues(e_list, w_list)
    cal_ll = bounded_e_log_likelihood(
        e_comp, max_penalty_B=max_penalty_B, placebo_contrast=placebo_contrast, lam_plac=lam_plac
    )
    return float(e_comp), float(cal_ll), {k: round(v, 4) for k, v in e_components.items()}
