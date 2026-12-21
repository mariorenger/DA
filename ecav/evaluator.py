"""Official CRB v3 evaluator wrapper with paper-cluster bootstrap 95% CIs and per-strategy breakdown."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .splits import paper_cluster


def _cluster_boot_ci(
    df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 42
) -> Tuple[float, List[float]]:
    sub = df[df[col].notna()].copy()
    if len(sub) == 0:
        return float("nan"), [float("nan"), float("nan")]
    mean_v = float(sub[col].astype(float).mean())
    clusters = sub["cluster"].unique()
    if len(clusters) < 2:
        return mean_v, [mean_v, mean_v]
    grouped = {c: sub.loc[sub["cluster"] == c, col].astype(float).values for c in clusters}
    rng = np.random.default_rng(seed)
    boots = [
        float(np.mean(np.concatenate([grouped[c] for c in rng.choice(clusters, size=len(clusters), replace=True)])))
        for _ in range(n_boot)
    ]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return round(mean_v, 4), [round(float(lo), 4), round(float(hi), 4)]


def evaluate_predictions(
    crb_dir: Path,
    predictions: Dict[str, Dict[str, Any]],
    auto_rescale: bool = True,
) -> Dict[str, Any]:
    """Score predictions keyed by string query index using CRB v3's exact evaluate_result.py."""
    root = crb_dir.resolve()
    sys.path.insert(0, str(root / "evaluation_scripts"))
    import evaluate_result as ev

    queries = json.load(open(root / "causal_queries.json"))
    rows = []
    for k, pred in sorted(predictions.items(), key=lambda kv: int(kv[0])):
        q = queries[str(k)]
        gold_spec = json.load(open(root / q["identification_spec"]))
        id_m = ev.evaluate_identification(gold_spec, pred or {})

        eff_p = (pred or {}).get("effect_estimate")
        se_p = (pred or {}).get("standard_error")
        eff_g = q.get("effect")
        se_g = q.get("standard_error")
        if auto_rescale and eff_p is not None and eff_g is not None:
            eff_u, se_u, _ = ev.maybe_rescale_prediction(
                eff_p, se_p, eff_g, ev.DEFAULT_SCALE_FACTORS, ev.DEFAULT_SCALE_MIN_IMPROVEMENT
            )
        else:
            eff_u, se_u = eff_p, se_p
        est_m = ev.evaluate_estimation(eff_u, se_u, eff_g, se_g)

        row = {
            "index": str(k),
            "strategy": gold_spec["strategy"],
            "cluster": paper_cluster(q),
            **{mk: float(bool(id_m.get(mk, False))) for mk in ev.IDENT_BOOL_KEYS},
            "within_gold_ci": float(est_m["estimate_within_solution_ci"]) if est_m["estimate_within_solution_ci"] is not None else 0.0,
            "ci_overlap": float(est_m["ci_overlap"]) if est_m["ci_overlap"] is not None else 0.0,
            "null_agree": float(est_m["null_hypothesis_decision_correct"]) if est_m["null_hypothesis_decision_correct"] is not None else 0.0,
            "opposite_dir": float(est_m["opposite_effect_direction"]) if est_m["opposite_effect_direction"] is not None else 0.0,
            "pct_error": est_m["percentage_error"],
            "ci_jaccard": est_m["ci_jaccard_overlap"] if est_m["ci_jaccard_overlap"] is not None else 0.0,
            "has_estimate": float(eff_p is not None),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    headline_keys = [
        "identification_spec_correct",
        "strategy_correct",
        "causal_quantity_correct",
        "treatments_correct",
        "outcomes_correct",
        "controls_correct",
        "minimal_controlling_set_included",
        "post_treatment_set_excluded",
        "strategy_specific_fields_correct",
        "within_gold_ci",
        "ci_overlap",
        "null_agree",
        "opposite_dir",
        "has_estimate",
    ]
    overall = {}
    for mk in headline_keys:
        m, ci = _cluster_boot_ci(df, mk)
        overall[mk] = {"mean": m, "ci95": ci}
    valid_pct = df["pct_error"].dropna()
    overall["median_pct_error"] = round(float(valid_pct.median()), 2) if len(valid_pct) else None
    overall["mean_ci_jaccard"] = round(float(df["ci_jaccard"].mean()), 4) if len(df) else None

    by_strategy = {}
    for st, grp in df.groupby("strategy"):
        by_strategy[st] = {
            "n": int(len(grp)),
            "strategy_correct": round(float(grp["strategy_correct"].mean()), 4),
            "identification_spec_correct": round(float(grp["identification_spec_correct"].mean()), 4),
            "controls_correct": round(float(grp["controls_correct"].mean()), 4),
            "within_gold_ci": round(float(grp["within_gold_ci"].mean()), 4),
            "null_agree": round(float(grp["null_agree"].mean()), 4),
        }

    return {
        "n_evaluated": int(len(df)),
        "n_clusters": int(df["cluster"].nunique()) if len(df) else 0,
        "overall": overall,
        "by_strategy": by_strategy,
        "per_item": rows,
    }


def paired_cluster_diff(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    metric: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster-bootstrap difference: A minus B on shared query indices."""
    da = pd.DataFrame(rows_a).set_index("index")
    db = pd.DataFrame(rows_b).set_index("index")
    common = sorted(set(da.index) & set(db.index), key=int)
    if not common:
        return {"n": 0, "diff": None, "ci95": [None, None]}
    diff_df = pd.DataFrame({
        "cluster": da.loc[common, "cluster"].values,
        "diff": da.loc[common, metric].astype(float).values - db.loc[common, metric].astype(float).values,
    })
    m, ci = _cluster_boot_ci(diff_df, "diff", n_boot=n_boot, seed=seed)
    return {"n": len(common), "diff": m, "ci95": ci}
