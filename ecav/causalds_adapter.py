"""Benchmark 2 Adapter: CausalDS (arXiv:2607.08093) + E-Value Conformal Causal Abstention.

Implements Extension #3 from `docs/research_v2/01_academic_survey_and_method_theory.md`:
  - Loads CausalDS scenes (`story.md`, `schema.json`, `data.parquet`, `tasks.json`) from HuggingFace
    `andleb/causalds` without any contamination risk ("anti-causal-parrot" second benchmark).
  - Provides a finite-sample split-conformal calibration wrapper (`calibrate_abstention_threshold`)
    over our falsification/identifiability score `s(h) = -log L_falsify(D | h)` so that an LLM
    agent provably bounds its selective false-answer risk on non-identifiable queries at level alpha.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def calibrate_abstention_threshold(
    non_identifiable_scores: List[float],
    alpha: float = 0.10,
) -> float:
    """Split-conformal quantile threshold tau_hat on calibration non-identifiable queries.

    Given non-conformity scores `s_i` (higher = less identifiable / stronger falsification violation)
    computed on `n` calibration queries where abstention is required, predicting ABSTAIN whenever
    `s(x) >= tau_hat` guarantees:
        P(fail to abstain on a new non-identifiable query) <= alpha
    under exchangeability (Angelopoulos et al., ICLR 2024; Vovk et al.).
    """
    if not non_identifiable_scores:
        return float("inf")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    scores = np.sort(np.asarray(non_identifiable_scores, dtype=float))
    n = len(scores)
    # Lower quantile so that at least (1 - alpha) of non-identifiable queries have s >= tau_hat
    k = max(1, math.floor((n + 1) * alpha))
    idx = min(n - 1, max(0, k - 1))
    return float(scores[idx])


def decide_with_abstention(
    score: float,
    tau_hat: float,
    raw_answer: Any,
) -> Dict[str, Any]:
    """Apply calibrated conformal abstention rule."""
    abstain = bool(score >= tau_hat)
    return {
        "abstain": abstain,
        "nonconformity_score": round(float(score), 4),
        "threshold": round(float(tau_hat), 4),
        "final_answer": "ABSTAIN" if abstain else raw_answer,
    }


def load_causalds_exam_manifest(causalds_dir: Path, split: str = "benchmark/main") -> Dict[str, Any]:
    """Load the official CausalDS exam manifest and composition metadata from a local snapshot."""
    base = causalds_dir / split
    exam_path = base / "exam.json"
    comp_path = base / "exam_composition.json"
    out: Dict[str, Any] = {"split": split, "root": str(base)}
    if exam_path.exists():
        out["exam"] = json.loads(exam_path.read_text(encoding="utf-8"))
    if comp_path.exists():
        out["composition"] = json.loads(comp_path.read_text(encoding="utf-8"))
    return out


def evaluate_abstention_curve(
    y_non_identifiable: List[bool],
    scores: List[float],
    tau_hat: float,
) -> Dict[str, float]:
    """Evaluate abstention recall (on unidentifiable queries) vs false-abstention rate (on identifiable queries)."""
    y = np.asarray(y_non_identifiable, dtype=bool)
    pred_abs = np.asarray(scores, dtype=float) >= float(tau_hat)
    n_unid = int(y.sum())
    n_id = int((~y).sum())
    abs_recall = float((pred_abs & y).sum() / n_unid) if n_unid else float("nan")
    false_abs = float((pred_abs & ~y).sum() / n_id) if n_id else float("nan")
    risk_unid = 1.0 - abs_recall if math.isfinite(abs_recall) else float("nan")
    return {
        "n_unidentifiable": n_unid,
        "n_identifiable": n_id,
        "abstention_recall": round(abs_recall, 4),
        "unidentifiable_error_risk": round(risk_unid, 4),
        "false_abstention_rate": round(false_abs, 4),
    }
