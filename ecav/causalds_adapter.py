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


def summarize_causalds_exam(causalds_dir: Path, split: str = "benchmark/main") -> Dict[str, Any]:
    """Summarize task composition, rung counts, observation variants, and non-ID pool metadata."""
    import collections

    manifest = load_causalds_exam_manifest(causalds_dir, split=split)
    exam = manifest.get("exam") or {}
    items = exam.get("items") or []
    comp = manifest.get("composition") or {}

    by_rung = collections.Counter()
    by_task_type = collections.Counter()
    by_output_type = collections.Counter()
    by_output_variant = collections.Counter()
    by_obs_variant = collections.Counter()
    by_input_mode = collections.Counter()
    by_symbolic = collections.Counter()
    by_struct = collections.Counter()
    has_non_id_option = 0
    scenes = set()

    for it in items:
        scenes.add(str(it.get("scene_id")))
        by_rung[str(it.get("rung"))] += 1
        by_task_type[str(it.get("task_type"))] += 1
        by_output_type[str(it.get("output_type"))] += 1
        by_output_variant[str(it.get("output_variant"))] += 1
        by_obs_variant[str(it.get("observation_variant"))] += 1
        by_input_mode[str(it.get("input_mode"))] += 1
        by_symbolic[str(bool(it.get("is_symbolic")))] += 1
        by_struct[str(it.get("scene_structure_label"))] += 1
        schema_str = json.dumps(it.get("response_schema") or {})
        prompt_str = str(it.get("prompt") or "").lower()
        scoring_str = json.dumps(it.get("scoring_key") or {}).lower()
        if any(tok in schema_str.lower() or tok in prompt_str or tok in scoring_str for tok in ("non_id", "abstain", "identifiable", "not_identifiable")):
            has_non_id_option += 1

    # Explicit binary/boolean/sign/argmax tasks live in output_variant (output_type is json/csv)
    n_binary_or_sign_variant = sum(
        v
        for k, v in by_output_variant.items()
        if any(tok in k.lower() for tok in ("bool", "sign", "argmax"))
    )
    n_items = len(items)
    return {
        "exam_id": exam.get("exam_id"),
        "seed": exam.get("seed"),
        "n_items": n_items,
        "n_unique_scenes": len(scenes),
        "by_rung": dict(sorted(by_rung.items())),
        "by_task_type": dict(sorted(by_task_type.items())),
        "by_output_type": dict(sorted(by_output_type.items())),
        "by_output_variant": dict(sorted(by_output_variant.items())),
        "by_observation_variant": dict(sorted(by_obs_variant.items())),
        "by_input_mode": dict(sorted(by_input_mode.items())),
        "by_is_symbolic": dict(sorted(by_symbolic.items())),
        "by_structure_label": dict(sorted(by_struct.items())),
        "items_with_non_id_or_abstain_schema": int(has_non_id_option),
        "frac_non_id_or_abstain_schema": round(has_non_id_option / n_items, 4) if n_items else 0.0,
        "n_binary_or_sign_output_variant": int(n_binary_or_sign_variant),
        "binary_random_floor": 0.5,
        "composition_name": (comp.get("requested") or {}).get("composition", {}).get("name"),
        "composition_total_scenes": (comp.get("requested") or {}).get("total_scenes"),
    }
