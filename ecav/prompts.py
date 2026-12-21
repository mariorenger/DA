"""Strictly controlled, equal-schema prompts and CSV profiler for BayesFalsify and all baselines.

Every arm (B1_pot, B2_pot_sc, B3_react, M1_bayesfalsify) receives the EXACT same:
  - OutputSchema field definitions and CausalQuantity definitions
  - Natural-language causal question (either `causal_question` or `vague_question`)
  - Metadata text
  - Zero-gold CSV column profile (`build_dataset_profile`)
so zero performance gap can come from unfair schema hints or hidden conventions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SCHEMA_SPEC_TEXT = """Required JSON schema for `identification_output`:
- `strategy`: exact string from {"RCT", "Conditional Exogeneity", "Instrumental Variable", "Regression Discontinuity", "Difference-in-Differences"}
- `causal_quantity`: exact string from {"ATE", "ATT", "ATC", "LATE", "CATE", "CATT", "CLATE", "Other/Unclear"}
  Definitions:
  * ATE: Average Treatment Effect over the entire eligible population.
  * ATT: Average Treatment Effect on the Treated subset (standard for DiD).
  * ATC: Average Treatment Effect on the Control group.
  * LATE: Local Average Treatment Effect for compliers affected by an instrument (standard for IV and fuzzy RDD).
  * CATE: Conditional Average Treatment Effect for a subgroup or at a specific covariate/cutoff value (standard for sharp RDD at cutoff).
  * CATT: Conditional ATT for treated units within a subgroup.
  * CLATE: Conditional LATE for compliers within a subgroup.
- `treatments`: list of treatment column name(s) from the CSV.
- `outcomes`: list of outcome column name(s) from the CSV.
- `controls`: list of pre-treatment covariate control column names from the CSV (MUST exclude post-treatment variables, mediators, colliders, treatments, outcomes, and instruments).
- Strategy-specific fields (set unused ones to null):
  * For Instrumental Variable: `instrument` (list of column names), `is_encouragement_design` (boolean: true if randomized binary encouragement, false otherwise).
  * For Regression Discontinuity: `running_variable` (column name), `cutoff` (numeric threshold).
  * For Difference-in-Differences: `time_variable` (column name), `group_variable` (unit/group identifier column name).
- `effect_estimate`: numeric point estimate (null if only computed by code).
- `standard_error`: numeric standard error (null if only computed by code).

Python script requirements (`estimation_code`):
- Must read the CSV from `data.csv` (or `sys.argv[1]` if provided, defaulting to `'data.csv'`).
- Must use only standard scientific Python libraries (`pandas`, `numpy`, `scipy`, `statsmodels`, `linearmodels`, `sklearn`).
- Must print a single JSON line at the end: `print(json.dumps({"effect_estimate": float(est), "standard_error": float(se)}))`."""


def build_dataset_profile(csv_path: Path, max_cols: int = 45, df: Optional[pd.DataFrame] = None) -> str:
    """Zero-gold compact summary of the CSV table, shared identically across all arms."""
    if df is None:
        df = pd.read_csv(csv_path, low_memory=False)
    n_rows, n_cols = df.shape
    lines = [f"Dataset shape: {n_rows} rows x {n_cols} columns."]
    cols = list(df.columns)
    shown = cols[:max_cols]
    lines.append("Columns summary (name | dtype | nunique | missing% | range_or_samples):")
    for c in shown:
        s = df[c]
        miss = 100.0 * s.isna().mean()
        nunq = int(s.nunique(dropna=True))
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.8 and num.notna().sum() > 0:
            desc = f"min={num.min():.4g}, med={num.median():.4g}, max={num.max():.4g}"
        else:
            vals = [str(v)[:20] for v in s.dropna().unique()[:4]]
            desc = f"samples={vals}"
        lines.append(f"  - {c} | {s.dtype} | uniq={nunq} | miss={miss:.1f}% | {desc}")
    if n_cols > max_cols:
        lines.append(f"  ... ({n_cols - max_cols} additional columns omitted: {cols[max_cols:max_cols+20]})")
    return "\n".join(lines)


def _base_context(question: str, metadata: str, profile: str, max_meta_chars: int = 4500) -> str:
    meta_trim = metadata.strip()
    if len(meta_trim) > max_meta_chars:
        meta_trim = meta_trim[:max_meta_chars] + "\n...[metadata truncated]..."
    return (
        f"CAUSAL QUESTION:\n{question.strip()}\n\n"
        f"STUDY METADATA:\n{meta_trim}\n\n"
        f"CSV DATA PROFILE (`data.csv`):\n{profile}\n\n"
        f"{SCHEMA_SPEC_TEXT}"
    )


def build_pot_messages(question: str, metadata: str, profile: str) -> List[Dict[str, str]]:
    """Standard PoT / Self-Consistency prompt (baselines B1 and B2)."""
    sys_msg = (
        "You are an expert empirical causal-inference researcher. "
        "Reason carefully in natural language about the research design, identification assumptions, "
        "and estimation procedure, then output a valid JSON object and executable Python script."
    )
    user_msg = (
        _base_context(question, metadata, profile)
        + "\n\nRespond with:\n"
        "1. Brief natural-language causal reasoning explaining the identification strategy, estimand, and variable roles.\n"
        "2. A ```json``` block containing `identification_output`.\n"
        "3. A ```python``` block implementing the causal estimator on `data.csv` and printing "
        "`{\"effect_estimate\": ..., \"standard_error\": ...}`."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_role_decomposition_messages(question: str, metadata: str, profile: str) -> List[Dict[str, str]]:
    """BayesFalsify Stage 1: Semantic Causal Role Decomposition + Hypothesis Proposal."""
    sys_msg = (
        "You are an expert empirical causal-inference researcher. "
        "Before choosing controls or writing code, explicitly classify the causal and temporal role "
        "of relevant variables from the study context so that pre-treatment confounders are included "
        "and post-treatment variables, mediators, and colliders are strictly excluded."
    )
    user_msg = (
        _base_context(question, metadata, profile)
        + "\n\nFollow these steps explicitly:\n"
        "Step 1 (Design & Assignment Mechanism): Determine how treatment is assigned (randomized experiment vs "
        "observational confounding vs natural experiment: IV, RDD threshold, or DiD panel). Match the estimand "
        "(ATE/ATT/LATE/CATE) to the exact design.\n"
        "Step 2 (Semantic Causal Role Classification): Partition relevant CSV columns into:\n"
        "  - `pre_treatment_confounders`: measured BEFORE treatment that affect treatment and/or outcome.\n"
        "  - `post_treatment_or_bad_controls`: measured AFTER treatment, mediators, colliders, or alternative outcomes (MUST EXCLUDE from controls).\n"
        "  - `design_variables`: instruments, running variable, panel unit/time indices.\n"
        "Step 3 (Output): Emit a ```json``` block with keys `variable_roles` and `identification_output`, "
        "followed by a ```python``` block implementing the estimator on `data.csv` and printing "
        "`{\"effect_estimate\": ..., \"standard_error\": ...}`."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_traceback_repair_messages(
    prev_messages: List[Dict[str, str]], prev_response: str, traceback_text: str
) -> List[Dict[str, str]]:
    """Traceback-only code repair for B1_pot (no statistical falsification diagnostics)."""
    return prev_messages + [
        {"role": "assistant", "content": prev_response},
        {
            "role": "user",
            "content": (
                f"Your Python script failed to execute cleanly:\n{traceback_text}\n\n"
                "Fix the Python script so it runs cleanly on `data.csv` and prints "
                "`{\"effect_estimate\": ..., \"standard_error\": ...}`. "
                "Return the updated ```json``` block (`identification_output`) and ```python``` block."
            ),
        },
    ]


def build_generic_reflection_messages(
    prev_messages: List[Dict[str, str]], prev_response: str, exec_summary: str
) -> List[Dict[str, str]]:
    """Equal-compute B3_react ablation: generic self-critique WITHOUT statistical falsification certificate."""
    return prev_messages + [
        {"role": "assistant", "content": prev_response},
        {
            "role": "user",
            "content": (
                f"Execution summary of your script: {exec_summary}\n\n"
                "Now carefully review your own causal identification specification and Python estimation code. "
                "Check whether the strategy, causal_quantity, treatment/outcome columns, controls (no missing "
                "pre-treatment confounders and no post-treatment bad controls), and strategy-specific fields "
                "are fully accurate for this study. Output your final revised ```json``` block and ```python``` block."
            ),
        },
    ]


def build_posterior_revision_messages(
    prev_messages: List[Dict[str, str]], prev_response: str, certificate_text: str
) -> List[Dict[str, str]]:
    """BayesFalsify Stage 3: Posterior Revision conditioned on the Causal Diagnostic Certificate."""
    return prev_messages + [
        {"role": "assistant", "content": prev_response},
        {
            "role": "user",
            "content": (
                f"An executable statistical falsification check was run on your proposed specification and code "
                f"against `data.csv`:\n\n{certificate_text}\n\n"
                "Use this empirical evidence together with the study metadata to revise your hypothesis:\n"
                "1. Address every FALSIFICATION WARNING (e.g., if RCT is falsified by strong covariate imbalance, "
                "re-evaluate whether this is Conditional Exogeneity / IV / DiD / RDD; if IV first-stage F is weak, "
                "RDD jump is absent, DiD panel fails, or placebo refutation fails, correct the variable/design/code).\n"
                "2. For any variable flagged in OMITTED-VARIABLE SENSITIVITY AUDIT, check the study metadata: "
                "add it to `controls` ONLY if it is a pre-treatment confounder; explicitly place it in "
                "`post_treatment_or_bad_controls` if it is post-treatment, a mediator, or a collider.\n"
                "3. Output your revised ```json``` block (`variable_roles` + `identification_output`) and ```python``` block."
            ),
        },
    ]
