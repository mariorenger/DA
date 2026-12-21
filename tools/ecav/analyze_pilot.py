#!/usr/bin/env python3
"""Comprehensive CPU analyzer for BayesFalsify Phase-2 Pilot outputs.

Reads `raw_candidates.jsonl.gz` and `summary.json` downloaded from Kaggle, and computes:
  1. Official CRB v3 metrics + cluster-bootstrap 95% CIs across all 4 arms + token efficiency.
  2. Offline zero-GPU ablations reconstructed from saved `raw_candidates.jsonl.gz`:
     - `M1_role_only`: greedy Turn-1 Semantic Role Decomposition without falsification or revision.
     - `M1_rerank_only`: K-candidate selection by L_falsify WITHOUT Posterior Revision.
     - `M1_bayesfalsify`: full method (Role Decomposition + L_falsify + Posterior Revision).
  3. Exact empirical audit of Pre-Registered Hypotheses H-P2a, H-P2b, H-P2c, and H-P2d
     (including exact gold accuracy of Label-Free F-DPO chosen vs rejected pairs -> Proposition 3 check!).
  4. Per-strategy breakdown and error-repair case log (which exact queries M1 fixed vs broke).

Usage:
    python tools/ecav/analyze_pilot.py --crb_dir /path/to/crb_v3 --pilot_dir results/ecav/pilot_qwen3_8b
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecav.evaluator import evaluate_predictions, paired_cluster_diff
from ecav.falsifier import evaluate_hypothesis
from ecav.fdpo_pairs import extract_fdpo_pairs
from ecav.pilot_runner import attach_exec_numbers
from ecav.spec_curve import analyze_raw_file, compute_posterior_spec_curve


def _safe_evalue_rescore(
    cands: List[Dict[str, Any]],
    q_item: Dict[str, Any],
    crb_dir: Path,
    csv_cache: Dict[str, Any],
) -> Dict[str, Any]:
    """Re-score saved M1_* candidates with Proposition 2 calibrated e-value (0 GPU)."""
    import pandas as pd

    data_path = q_item["data_path"]
    if data_path not in csv_cache:
        dp = crb_dir / data_path
        if not dp.exists() or dp.stat().st_size > 80_000_000:
            csv_cache[data_path] = None
        else:
            try:
                csv_cache[data_path] = pd.read_csv(dp, low_memory=False)
            except Exception:
                csv_cache[data_path] = None
    df = csv_cache[data_path]
    if df is None:
        return max(cands, key=lambda c: float(c.get("log_likelihood", -999.0)))

    best_cand = None
    best_score = -1e9
    for c in cands:
        if c.get("calibrated_ll") is not None:
            sc = float(c["calibrated_ll"])
        else:
            fr = evaluate_hypothesis(
                df,
                crb_dir / data_path,
                c.get("spec") or {},
                code=None,
                enable_design=True,
                enable_ovb_route=False,
                enable_refutation=False,
                scoring_mode="evalue",
            )
            # Combine calibrated design/placebo log-likelihood with saved refutation viability
            has_exec = c.get("exec_effect") is not None
            sc = float(fr.log_likelihood) + (0.0 if has_exec else -2.5)
        if sc > best_score:
            best_score = sc
            best_cand = c
    return best_cand or cands[0]


def reconstruct_offline_ablations(raw_gz: Path, crb_dir: Path | None = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    role_only: Dict[str, Dict[str, Any]] = {}
    rerank_only: Dict[str, Dict[str, Any]] = {}
    spec_curve_bma: Dict[str, Dict[str, Any]] = {}
    evalue_rerank: Dict[str, Dict[str, Any]] = {}
    queries: Dict[str, Any] = {}
    if crb_dir is not None and (crb_dir / "causal_queries.json").exists():
        queries = json.loads((crb_dir / "causal_queries.json").read_text(encoding="utf-8"))
    csv_cache: Dict[str, Any] = {}

    with gzip.open(raw_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = str(rec["index"])
            props = [c for c in rec.get("raw_candidates", []) if str(c.get("arm", "")).startswith("M1_prop_")]
            all_m1 = [c for c in rec.get("raw_candidates", []) if str(c.get("arm", "")).startswith("M1_")]
            if props:
                # M1_prop_0 is the greedy Turn-1 proposal (temperature=0.0)
                p0 = next((c for c in props if c["arm"] == "M1_prop_0"), props[0])
                role_only[k] = attach_exec_numbers(p0.get("spec") or {}, p0.get("exec_effect"), p0.get("exec_se"))
                # Rerank-only: pick best L_falsify among Turn-1 proposals (no revision)
                best_p = max(props, key=lambda c: float(c.get("log_likelihood", -999.0)))
                rerank_only[k] = attach_exec_numbers(best_p.get("spec") or {}, best_p.get("exec_effect"), best_p.get("exec_se"))
            else:
                role_only[k] = {}
                rerank_only[k] = {}

            # Extension #2: Posterior-Weighted Specification Curve BMA (0 extra GPU)
            base_pred = dict((rec.get("arms", {}).get("M1_bayesfalsify") or {}).get("pred") or {})
            if all_m1:
                sc = compute_posterior_spec_curve(all_m1, beta=1.0)
                if sc.get("ok") and sc.get("se_total", 0.0) > 0.0:
                    base_pred["effect_estimate"] = float(sc["posterior_mean_tau"])
                    base_pred["standard_error"] = float(sc["se_total"])
            spec_curve_bma[k] = base_pred

            # Proposition 2: E-Value Calibrated Rerank across saved M1_* candidates (0 GPU)
            if crb_dir is not None and all_m1 and k in queries:
                best_ev = _safe_evalue_rescore(all_m1, queries[k], crb_dir, csv_cache)
                evalue_rerank[k] = attach_exec_numbers(best_ev.get("spec") or {}, best_ev.get("exec_effect"), best_ev.get("exec_se"))
            elif all_m1:
                best_ev = max(all_m1, key=lambda c: float(c.get("calibrated_ll", c.get("log_likelihood", -999.0))))
                evalue_rerank[k] = attach_exec_numbers(best_ev.get("spec") or {}, best_ev.get("exec_effect"), best_ev.get("exec_se"))
            else:
                evalue_rerank[k] = {}

    return {
        "M1_role_only": role_only,
        "M1_rerank_only": rerank_only,
        "M1_evalue_rerank": evalue_rerank,
        "M1_spec_curve_bma": spec_curve_bma,
    }


def _score_pair_list(
    pairs: List[Dict[str, Any]],
    queries: Dict[str, Any],
    crb_dir: Path,
    ev: Any,
    extract_json_object: Any,
    normalize_spec: Any,
) -> Dict[str, Any]:
    if not pairs:
        return {"n_pairs": 0}
    strict_better = 0
    ge_or_better = 0
    strict_worse = 0
    keys = [
        "strategy_correct", "causal_quantity_correct", "treatments_correct", "outcomes_correct",
        "minimal_controlling_set_included", "post_treatment_set_excluded", "strategy_specific_fields_correct",
    ]
    for p in pairs:
        q = queries[str(p["index"])]
        gold_spec = json.load(open(crb_dir / q["identification_spec"]))
        sp_pos = normalize_spec(extract_json_object(p["chosen"]))
        sp_neg = normalize_spec(extract_json_object(p["rejected"]))
        m_pos = ev.evaluate_identification(gold_spec, sp_pos)
        m_neg = ev.evaluate_identification(gold_spec, sp_neg)
        s_pos = sum(bool(m_pos[k]) for k in keys)
        s_neg = sum(bool(m_neg[k]) for k in keys)
        if s_pos > s_neg:
            strict_better += 1
            ge_or_better += 1
        elif s_pos == s_neg:
            ge_or_better += 1
        else:
            strict_worse += 1

    n = len(pairs)
    return {
        "n_pairs": n,
        "chosen_strictly_better": strict_better,
        "chosen_ge_rejected": ge_or_better,
        "chosen_strictly_worse_flip": strict_worse,
        "precision_ge": round(ge_or_better / n, 4),
        "empirical_flip_rate": round(strict_worse / n, 4),
    }


def audit_fdpo_pairs(crb_dir: Path, raw_gz: Path, min_chosen_ll: float = -1.5, min_margin: float = 1.5) -> Dict[str, Any]:
    """Check H-P2d & Proposition 3: audit both intra_strategy and all_pairs on dev."""
    sys.path.insert(0, str(crb_dir.resolve() / "evaluation_scripts"))
    import evaluate_result as ev
    from ecav.schema import extract_json_object, normalize_spec

    queries = json.load(open(crb_dir / "causal_queries.json"))
    pairs_intra = extract_fdpo_pairs(
        raw_gz, min_chosen_ll=min_chosen_ll, min_margin=min_margin, intra_strategy_only=True
    )
    pairs_all = extract_fdpo_pairs(
        raw_gz, min_chosen_ll=min_chosen_ll, min_margin=min_margin, intra_strategy_only=False
    )
    res_intra = _score_pair_list(pairs_intra, queries, crb_dir, ev, extract_json_object, normalize_spec)
    res_all = _score_pair_list(pairs_all, queries, crb_dir, ev, extract_json_object, normalize_spec)
    primary = res_intra if res_intra.get("n_pairs", 0) > 0 else res_all
    return {
        **primary,
        "intra_strategy": res_intra,
        "all_pairs": res_all,
    }


def build_error_repair_audit(evals: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize exact queries fixed vs broken by M1_bayesfalsify relative to B1_pot and B3_react."""
    if "M1_bayesfalsify" not in evals:
        return {}
    m1_map = {str(r["index"]): r for r in evals["M1_bayesfalsify"]["per_item"]}
    audit: Dict[str, Any] = {}
    for ref in ("B1_pot", "B3_react"):
        if ref not in evals:
            continue
        ref_map = {str(r["index"]): r for r in evals[ref]["per_item"]}
        fixed_full, broken_full = [], []
        fixed_strat, fixed_ctrl, fixed_ci = [], [], []
        for k in sorted(set(m1_map) & set(ref_map), key=int):
            a, b = m1_map[k], ref_map[k]
            tag = {"index": k, "strategy": a["strategy"]}
            if a["identification_spec_correct"] > b["identification_spec_correct"]:
                fixed_full.append(tag)
            elif a["identification_spec_correct"] < b["identification_spec_correct"]:
                broken_full.append(tag)
            if a["strategy_correct"] > b["strategy_correct"]:
                fixed_strat.append(tag)
            if a["controls_correct"] > b["controls_correct"]:
                fixed_ctrl.append(tag)
            if a["within_gold_ci"] > b["within_gold_ci"]:
                fixed_ci.append(tag)
        audit[f"M1_vs_{ref}"] = {
            "fixed_full_id": fixed_full,
            "broken_full_id": broken_full,
            "fixed_strategy": fixed_strat,
            "fixed_controls": fixed_ctrl,
            "fixed_within_ci": fixed_ci,
        }
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crb_dir", type=Path, required=True)
    ap.add_argument("--pilot_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    raw_gz = args.pilot_dir / "raw_candidates.jsonl.gz"
    summary = json.loads((args.pilot_dir / "summary.json").read_text())

    # Re-evaluate all arms + offline ablations
    arm_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with gzip.open(raw_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = str(rec["index"])
            for arm, payload in rec.get("arms", {}).items():
                arm_preds.setdefault(arm, {})[k] = payload.get("pred") or {}

    abl = reconstruct_offline_ablations(raw_gz, crb_dir=args.crb_dir)
    arm_preds.update(abl)

    evals = {arm: evaluate_predictions(args.crb_dir, preds, auto_rescale=True) for arm, preds in arm_preds.items()}
    fdpo_audit = audit_fdpo_pairs(args.crb_dir, raw_gz)
    sc_audit = analyze_raw_file(raw_gz)
    repair_audit = build_error_repair_audit(evals)

    print("=== PILOT + OFFLINE ABLATION TABLE ===")
    order = [
        "B1_pot", "B2_pot_sc", "B3_react",
        "M1_role_only", "M1_rerank_only", "M1_evalue_rerank",
        "M1_bayesfalsify", "M1_spec_curve_bma", "M2_bayesfalsify_cvrp",
    ]
    for arm in order:
        if arm not in evals:
            continue
        ov = evals[arm]["overall"]
        tok = summary["arms"].get(arm, {}).get("mean_completion_tokens", "-")
        print(
            f"{arm:20s} | FullID={100*ov['identification_spec_correct']['mean']:5.1f}% "
            f"{[round(100*x,1) for x in ov['identification_spec_correct']['ci95']]} "
            f"| Strat={100*ov['strategy_correct']['mean']:5.1f}% "
            f"| Ctrl={100*ov['controls_correct']['mean']:5.1f}% "
            f"| Fields={100*ov['strategy_specific_fields_correct']['mean']:5.1f}% "
            f"| InCI={100*ov['within_gold_ci']['mean']:5.1f}% "
            f"| tok={tok}"
        )

    diffs = {}
    if "M1_bayesfalsify" in evals:
        print("\n=== PAIRED CLUSTER-BOOTSTRAP DIFFS (M1_bayesfalsify minus X) ===")
        for ref in ("B1_pot", "B2_pot_sc", "B3_react", "M1_role_only", "M1_rerank_only", "M1_evalue_rerank", "M1_spec_curve_bma"):
            if ref not in evals:
                continue
            diffs[ref] = {
                mk: paired_cluster_diff(evals["M1_bayesfalsify"]["per_item"], evals[ref]["per_item"], mk)
                for mk in ("identification_spec_correct", "strategy_correct", "controls_correct", "within_gold_ci")
            }
            d_id = diffs[ref]["identification_spec_correct"]
            d_ci = diffs[ref]["within_gold_ci"]
            print(
                f"M1 - {ref:18s} | FullID: {100*d_id['diff']:+5.1f} {[round(100*x,1) for x in d_id['ci95']]} "
                f"| InCI: {100*d_ci['diff']:+5.1f} {[round(100*x,1) for x in d_ci['ci95']]}"
            )

    print("\n=== H-P2d / PROPOSITION 3: LABEL-FREE F-DPO PAIR AUDIT ===")
    print(json.dumps(fdpo_audit, indent=2))
    print("\n=== SPECIFICATION CURVE UNCERTAINTY ===")
    print(json.dumps({k: v for k, v in sc_audit.items() if k != "per_query"}, indent=2))
    if repair_audit:
        print("\n=== ERROR-REPAIR CASE COUNTS ===")
        for key, val in repair_audit.items():
            print(
                f"  {key}: fixed_full_id={len(val['fixed_full_id'])}, broken_full_id={len(val['broken_full_id'])}, "
                f"fixed_strat={len(val['fixed_strategy'])}, fixed_ctrl={len(val['fixed_controls'])}, fixed_ci={len(val['fixed_within_ci'])}"
            )

    report = {
        "model": summary.get("model"),
        "n_queries": summary.get("n_queries"),
        "evals": {a: {"overall": e["overall"], "by_strategy": e["by_strategy"]} for a, e in evals.items()},
        "paired_diffs": diffs,
        "fdpo_audit": fdpo_audit,
        "spec_curve": {k: v for k, v in sc_audit.items() if k != "per_query"},
        "error_repair_audit": repair_audit,
    }
    out_p = args.out or (args.pilot_dir / "analysis_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full analysis report to {out_p}")


if __name__ == "__main__":
    main()
