#!/usr/bin/env python3
"""Track A (0-GPU CPU): Epistemic Audit & Identification vs Estimation Error Decomposition.

Runs Cross-Fitted Orthogonal DML/AIPW + Cinelli-Hazlett RV_q + RDD Density Check
strictly conditioned on each arm's OWN declared causal specification `phi` from any
completed pilot directory (`raw_candidates.jsonl.gz`), producing:
  1. Identification Error vs Estimation Coding Error Decomposition (`LLM code` vs `Orthogonal Ref on LLM spec`),
  2. Estimator-Spec Concordance rates,
  3. 2D Epistemic Certificate statistics (E_falsify x RV_{q=1}).

Usage:
  python tools/ecav/run_epistemic_audit.py \
      --pilot_dir results/ecav/pilot_qwen3_8b \
      --crb_dir /path/to/crb_v3 \
      --out results/ecav/pilot_qwen3_8b/epistemic_audit.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ecav.epistemic_audit import run_epistemic_audit_for_spec
from ecav.evaluator import evaluate_predictions, paired_cluster_diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_dir", type=Path, required=True)
    ap.add_argument("--crb_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--run_subsample", action="store_true")
    args = ap.parse_args()

    raw_gz = args.pilot_dir / "raw_candidates.jsonl.gz"
    if not raw_gz.exists():
        raise FileNotFoundError(f"Missing {raw_gz}")

    queries = json.load(open(args.crb_dir / "causal_queries.json"))
    records: List[Dict[str, Any]] = [
        json.loads(line) for line in gzip.open(raw_gz, "rt", encoding="utf-8") if line.strip()
    ]

    arm_names = args.arms or sorted({a for r in records for a in (r.get("arms") or {}).keys()})
    df_cache: Dict[str, pd.DataFrame] = {}

    def _get_df(q_idx: str) -> pd.DataFrame:
        if q_idx not in df_cache:
            csv_p = args.crb_dir / queries[q_idx]["data_path"]
            df = pd.read_csv(csv_p, low_memory=False)
            if df.columns.duplicated().any():
                df = df.loc[:, ~df.columns.duplicated()]
            df_cache[q_idx] = df
        return df_cache[q_idx]

    preds_llm: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arm_names}
    preds_orth: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arm_names}
    preds_hybrid: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arm_names}
    audit_stats: Dict[str, Dict[str, Any]] = {}

    for arm in arm_names:
        rvs: List[float] = []
        rv_alphas: List[float] = []
        z_diffs: List[float] = []
        concordant_n = 0
        same_sign_n = 0
        both_est_n = 0
        orth_ok_n = 0
        rdd_checked = 0
        rdd_manip = 0

        for rec in records:
            q_idx = str(rec["index"])
            arm_obj = (rec.get("arms") or {}).get(arm) or {}
            spec = dict(arm_obj.get("pred") or {})
            llm_eff = spec.get("effect_estimate")
            llm_se = spec.get("standard_error")
            preds_llm[arm][q_idx] = spec

            df = _get_df(q_idx)
            aud = run_epistemic_audit_for_spec(
                df,
                spec,
                llm_effect=llm_eff,
                llm_se=llm_se,
                e_falsify=arm_obj.get("e_value"),
                run_subsample=args.run_subsample,
            )
            ref = aud["orthogonal_ref"] or {}
            spec_orth = dict(spec)
            spec_hyb = dict(spec)
            if ref.get("ok") and ref.get("estimate") is not None and math.isfinite(ref["estimate"]):
                orth_ok_n += 1
                spec_orth["effect_estimate"] = float(ref["estimate"])
                if ref.get("se") is not None:
                    spec_orth["standard_error"] = float(ref["se"])
                # Hybrid: keep LLM code estimate if valid & concordant, else fallback to orthogonal ref on SAME LLM spec
                if llm_eff is None or not math.isfinite(llm_eff):
                    spec_hyb["effect_estimate"] = float(ref["estimate"])
                    if ref.get("se") is not None:
                        spec_hyb["standard_error"] = float(ref["se"])
            else:
                spec_orth["effect_estimate"] = None
                spec_orth["standard_error"] = None

            preds_orth[arm][q_idx] = spec_orth
            preds_hybrid[arm][q_idx] = spec_hyb

            ch = aud.get("cinelli_hazlett_rv") or {}
            if ch.get("ok"):
                rvs.append(float(ch["rv_q"]))
                rv_alphas.append(float(ch["rv_q_alpha"]))
            conc = aud.get("concordance") or {}
            if conc:
                both_est_n += 1
                if conc.get("same_sign"):
                    same_sign_n += 1
                if conc.get("z_diff") is not None:
                    z_diffs.append(float(conc["z_diff"]))
                if conc.get("concordant_2se"):
                    concordant_n += 1
            rdd_d = aud.get("rdd_density") or {}
            if rdd_d.get("ok"):
                rdd_checked += 1
                if rdd_d.get("manipulation_suspected"):
                    rdd_manip += 1

        ev_llm = evaluate_predictions(args.crb_dir, preds_llm[arm], auto_rescale=True)
        ev_orth = evaluate_predictions(args.crb_dir, preds_orth[arm], auto_rescale=True)
        ev_hyb = evaluate_predictions(args.crb_dir, preds_hybrid[arm], auto_rescale=True)

        diff_orth_vs_llm = paired_cluster_diff(ev_orth["per_item"], ev_llm["per_item"], "within_gold_ci")
        diff_hyb_vs_llm = paired_cluster_diff(ev_hyb["per_item"], ev_llm["per_item"], "within_gold_ci")

        audit_stats[arm] = {
            "n_queries": len(records),
            "llm_has_est_pct": round(100.0 * ev_llm["overall"]["has_estimate"]["mean"], 2),
            "llm_within_ci_pct": round(100.0 * ev_llm["overall"]["within_gold_ci"]["mean"], 2),
            "orth_ok_n": orth_ok_n,
            "orth_has_est_pct": round(100.0 * ev_orth["overall"]["has_estimate"]["mean"], 2),
            "orth_within_ci_pct": round(100.0 * ev_orth["overall"]["within_gold_ci"]["mean"], 2),
            "hybrid_within_ci_pct": round(100.0 * ev_hyb["overall"]["within_gold_ci"]["mean"], 2),
            "paired_diff_orth_minus_llm_ci": diff_orth_vs_llm,
            "paired_diff_hybrid_minus_llm_ci": diff_hyb_vs_llm,
            "concordance": {
                "n_both_est": both_est_n,
                "same_sign_rate": round(same_sign_n / both_est_n, 4) if both_est_n else None,
                "concordant_2se_rate": round(concordant_n / both_est_n, 4) if both_est_n else None,
                "median_z_diff": round(float(np.median(z_diffs)), 4) if z_diffs else None,
            },
            "cinelli_hazlett_rv": {
                "n_valid": len(rvs),
                "median_rv_q1": round(float(np.median(rvs)), 4) if rvs else None,
                "median_rv_q1_alpha05": round(float(np.median(rv_alphas)), 4) if rv_alphas else None,
            },
            "rdd_density_check": {
                "n_checked": rdd_checked,
                "n_manipulation_suspected": rdd_manip,
            },
        }

    report = {
        "pilot_dir": str(args.pilot_dir),
        "n_queries": len(records),
        "arms": audit_stats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== EPISTEMIC AUDIT & ID-vs-ESTIMATION DECOMPOSITION ({args.pilot_dir.name}) ===")
    print(f"{'Arm':18s} | {'LLM_Est%':8s} | {'LLM_InCI':8s} | {'Orth_Est%':9s} | {'Orth_InCI':9s} | {'Hyb_InCI':8s} | {'Med_RVq1':8s} | {'SameSign':8s}")
    print("-" * 96)
    for arm in arm_names:
        s = audit_stats[arm]
        rv_s = f"{s['cinelli_hazlett_rv']['median_rv_q1']:.3f}" if s["cinelli_hazlett_rv"]["median_rv_q1"] is not None else "   n/a"
        ss_s = f"{100*s['concordance']['same_sign_rate']:5.1f}%" if s["concordance"]["same_sign_rate"] is not None else "   n/a"
        print(
            f"{arm:18s} | {s['llm_has_est_pct']:7.1f}% | {s['llm_within_ci_pct']:7.1f}% "
            f"| {s['orth_has_est_pct']:8.1f}% | {s['orth_within_ci_pct']:8.1f}% "
            f"| {s['hybrid_within_ci_pct']:7.1f}% | {rv_s:>8s} | {ss_s:>8s}"
        )
    print(f"\nSaved epistemic audit report to {args.out}")


if __name__ == "__main__":
    main()
