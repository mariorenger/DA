#!/usr/bin/env python3
"""Gate D8: CPU Screening for Extension #1 Contrastive Variable-Role Probing (CVRP).

Compares pure statistical OVB selection (reproducing Gate D5 Markov-equivalence wall)
against naive include-all and CVRP (semantic-temporal role probing + symbolic veto +
safe conditional-association tie-breaking) across simulated LLM role-accuracy levels
rho in {0.60, 0.70, 0.80, 0.90, 1.00}.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecav.cvrp import safe_data_control_ranker, select_controls_cvrp
from ecav.splits import paper_cluster
from tools.ecav.gate_crb_diagnostics import (
    all_matching_cols,
    cluster_bootstrap_ci,
    diag_ovb_scores,
    first_col,
)

EXCLUDED_GOLD = {"75", "128", "131"}


def _simulate_probes(
    cand_cols: List[str],
    min_set: set,
    bad_set: set,
    rho: float,
    rng: np.random.Generator,
) -> Dict[str, Dict[str, Any]]:
    probes: Dict[str, Dict[str, Any]] = {}
    for c in cand_cols:
        correct = bool(rng.random() < rho)
        if c in min_set:
            if correct:
                probes[c] = {
                    "col": c, "role": "pre_treatment_confounder",
                    "affected_by_treatment": False, "measured_after_treatment": False, "confidence": rho,
                }
            else:
                mis_role = "post_treatment_mediator" if rng.random() < 0.5 else "instrument_or_irrelevant"
                probes[c] = {
                    "col": c, "role": mis_role,
                    "affected_by_treatment": (mis_role == "post_treatment_mediator"),
                    "measured_after_treatment": (mis_role == "post_treatment_mediator"),
                    "confidence": 1.0 - rho,
                }
        elif c in bad_set:
            if correct:
                probes[c] = {
                    "col": c, "role": "post_treatment_mediator",
                    "affected_by_treatment": True, "measured_after_treatment": True, "confidence": rho,
                }
            else:
                probes[c] = {
                    "col": c, "role": "pre_treatment_confounder",
                    "affected_by_treatment": False, "measured_after_treatment": False, "confidence": 1.0 - rho,
                }
        else:
            if correct:
                probes[c] = {
                    "col": c, "role": "instrument_or_irrelevant",
                    "affected_by_treatment": False, "measured_after_treatment": False, "confidence": rho,
                }
            else:
                probes[c] = {
                    "col": c, "role": "precision_covariate",
                    "affected_by_treatment": False, "measured_after_treatment": False, "confidence": 1.0 - rho,
                }
    return probes


def _score_controls(ev_mod: Any, gold_spec: Dict[str, Any], pred_ctrls: List[str], min_set: set, bad_set: set) -> Dict[str, float]:
    pred_spec = {
        "strategy": gold_spec.get("strategy"),
        "causal_quantity": gold_spec.get("causal_quantity"),
        "treatments": gold_spec.get("treatments") or [],
        "outcomes": gold_spec.get("outcomes") or [],
        "controls": pred_ctrls,
        "instrument": gold_spec.get("instrument"),
        "is_encouragement_design": gold_spec.get("is_encouragement_design"),
        "running_variable": gold_spec.get("running_variable"),
        "cutoff": gold_spec.get("cutoff"),
        "time_variable": gold_spec.get("time_variable"),
        "group_variable": gold_spec.get("group_variable"),
    }
    m = ev_mod.evaluate_identification(gold_spec, pred_spec)
    pset = set(pred_ctrls)
    bad_excl = float(len(bad_set - pset) / len(bad_set)) if bad_set else float("nan")
    min_rec = float(len(min_set & pset) / len(min_set)) if min_set else float("nan")
    return {
        "minimal_included": float(bool(m.get("minimal_controlling_set_included", False))),
        "post_excluded": float(bool(m.get("post_treatment_set_excluded", False))),
        "controls_correct": float(bool(m.get("controls_correct", False))),
        "bad_exclusion_rate": bad_excl,
        "min_recall": min_rec,
    }


def _agg_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {"n": len(rows)}
    for key in ("controls_correct", "minimal_included", "post_excluded", "bad_exclusion_rate", "min_recall", "post_veto_auc"):
        if any(np.isfinite(r.get(key, float("nan"))) for r in rows):
            m, ci = cluster_bootstrap_ci(rows, key)
            out[key] = round(m, 4)
            out[f"{key}_CI"] = ci
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crb_dir", type=Path)
    ap.add_argument("--split", type=Path, default=Path("results/ecav/crb_split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/ecav/gate_d8_cvrp.json"))
    ap.add_argument("--n_seeds", type=int, default=10)
    args = ap.parse_args()

    root = args.crb_dir.resolve()
    sys.path.insert(0, str(root / "evaluation_scripts"))
    import evaluate_result as ev

    queries = json.load(open(root / "causal_queries.json"))
    split = json.load(open(args.split))
    dev_set = {str(x) for x in split["dev_ids"]}

    # Pre-load eligible CRB queries (non-empty minimal_controlling_set OR bad_controls/post_treatment_variables)
    items: List[Dict[str, Any]] = []
    csv_cache: Dict[str, Any] = {}
    for k, q in sorted(queries.items(), key=lambda kv: int(kv[0])):
        if str(k) in EXCLUDED_GOLD:
            continue
        dp = root / q["data_path"]
        if not dp.exists() or dp.stat().st_size > 80_000_000:
            continue
        g = json.load(open(root / q["identification_spec"]))
        if q["data_path"] not in csv_cache:
            csv_cache[q["data_path"]] = pd.read_csv(dp, low_memory=False)
        df = csv_cache[q["data_path"]]
        cols = set(df.columns)
        d_col = first_col(g.get("treatments"), cols)
        y_col = first_col(g.get("outcomes"), cols)
        if not (d_col and y_col):
            continue
        min_set = set(all_matching_cols(g.get("minimal_controlling_set"), cols))
        bad_set = set(all_matching_cols(g.get("bad_controls"), cols)) | set(
            all_matching_cols(g.get("post_treatment_variables"), cols)
        )
        if not min_set and not bad_set:
            continue
        design_set = set(all_matching_cols(g.get("instrument"), cols))
        for sf in ("running_variable", "time_variable", "group_variable"):
            sc = first_col(g.get(sf), cols)
            if sc:
                design_set.add(sc)
        cand = [c for c in df.columns if c not in {d_col, y_col} | design_set]
        if len(cand) > 80:
            keep = list((min_set | bad_set) & set(cand))
            rem = [c for c in cand if c not in keep]
            cand = keep + rem[: max(0, 80 - len(keep))]
        work_df = df.sample(n=15_000, random_state=0) if len(df) > 15_000 else df
        ovb = diag_ovb_scores(work_df, d_col, y_col, cand)
        # Pre-compute safe data scores across all candidates for speed
        safe_all = {
            r["col"]: r["safe_score"]
            for r in safe_data_control_ranker(work_df, d_col, y_col, cand, r2_thresh=0.005, max_rows=15_000)
        }
        items.append({
            "k": k,
            "cluster": paper_cluster(q),
            "is_dev": str(k) in dev_set,
            "gold": g,
            "df": work_df,
            "d_col": d_col,
            "y_col": y_col,
            "min_set": min_set,
            "bad_set": bad_set,
            "design_set": design_set,
            "cand": cand,
            "ovb": ovb,
            "safe_all": safe_all,
        })

    # Baselines: raw_ovb_only and include_all_covariates
    raw_rows, all_rows = [], []
    for it in items:
        ovb_sel = [c for c, sc in it["ovb"].items() if sc["ch_prod"] >= 0.05]
        rs = _score_controls(ev, it["gold"], ovb_sel, it["min_set"], it["bad_set"])
        # Raw AUC min vs irr (matching D5 baseline)
        m_sc = [it["ovb"][c]["ch_prod"] for c in it["min_set"] if c in it["ovb"]]
        i_sc = [it["ovb"][c]["ch_prod"] for c in it["ovb"] if c not in it["min_set"] and c not in it["bad_set"]]
        rs["post_veto_auc"] = float(np.mean([(a > b) + 0.5 * (a == b) for a in m_sc for b in i_sc])) if (m_sc and i_sc) else float("nan")
        raw_rows.append({"k": it["k"], "cluster": it["cluster"], "is_dev": it["is_dev"], **rs})

        all_sc = _score_controls(ev, it["gold"], it["cand"], it["min_set"], it["bad_set"])
        all_rows.append({"k": it["k"], "cluster": it["cluster"], "is_dev": it["is_dev"], **all_sc})

    # CVRP sweep across rho in {0.60, 0.70, 0.80, 0.90, 1.00}
    rhos = [0.60, 0.70, 0.80, 0.90, 1.00]
    sweep_all: Dict[str, Any] = {}
    sweep_dev: Dict[str, Any] = {}
    for rho in rhos:
        rows_full, rows_sym = [], []
        for it in items:
            acc_full = []
            acc_sym = []
            for s in range(args.n_seeds):
                rng = np.random.default_rng(1000 * int(rho * 100) + 17 * int(it["k"]) + s)
                probes = _simulate_probes(it["cand"], it["min_set"], it["bad_set"], rho, rng)
                # Fast evaluation mirroring select_controls_cvrp (and sanity-check exact function for seed 0)
                if s == 0:
                    cvrp_res = select_controls_cvrp(
                        it["df"], it["d_col"], it["y_col"], probes,
                        design_cols=it["design_set"], r2_thresh=0.005, keep_all_confounders=True,
                    )
                    sel_full = cvrp_res["selected_controls"]
                    vetted = cvrp_res["vetted_pre"]
                else:
                    vetted = [
                        c for c, p in probes.items()
                        if c not in it["design_set"]
                        and not p["affected_by_treatment"]
                        and not p["measured_after_treatment"]
                        and p["role"] in ("pre_treatment_confounder", "precision_covariate")
                    ]
                    sel_full = [
                        c for c in vetted
                        if (it["safe_all"].get(c, 0.0) >= 0.005) or (probes[c]["role"] == "pre_treatment_confounder")
                    ]
                m_f = _score_controls(ev, it["gold"], sel_full, it["min_set"], it["bad_set"])
                m_s = _score_controls(ev, it["gold"], vetted, it["min_set"], it["bad_set"])
                # Post-veto AUC: score vetted min vs vetted irr using safe_all
                mv = [it["safe_all"][c] for c in vetted if c in it["min_set"] and c in it["safe_all"]]
                iv = [it["safe_all"][c] for c in vetted if c not in it["min_set"] and c not in it["bad_set"] and c in it["safe_all"]]
                m_f["post_veto_auc"] = float(np.mean([(a > b) + 0.5 * (a == b) for a in mv for b in iv])) if (mv and iv) else float("nan")
                acc_full.append(m_f)
                acc_sym.append(m_s)

            def _mean_metrics(lst):
                d = {"k": it["k"], "cluster": it["cluster"], "is_dev": it["is_dev"]}
                for mk in ("minimal_included", "post_excluded", "controls_correct", "bad_exclusion_rate", "min_recall", "post_veto_auc"):
                    vals = [x[mk] for x in lst if mk in x and np.isfinite(x[mk])]
                    d[mk] = float(np.mean(vals)) if vals else float("nan")
                return d

            rows_full.append(_mean_metrics(acc_full))
            rows_sym.append(_mean_metrics(acc_sym))

        key = f"rho={rho:.2f}"
        sweep_all[key] = {
            "cvrp_veto_plus_data": _agg_rows(rows_full),
            "cvrp_symbolic_only": _agg_rows(rows_sym),
        }
        sweep_dev[key] = {
            "cvrp_veto_plus_data": _agg_rows([r for r in rows_full if r["is_dev"]]),
            "cvrp_symbolic_only": _agg_rows([r for r in rows_sym if r["is_dev"]]),
        }

    report = {
        "gate": "D8_cvrp_cpu_simulation",
        "n_eligible_all": len(items),
        "n_eligible_dev": sum(it["is_dev"] for it in items),
        "n_with_min_ctrl": sum(bool(it["min_set"]) for it in items),
        "n_with_bad_ctrl": sum(bool(it["bad_set"]) for it in items),
        "n_seeds": args.n_seeds,
        "all_valid": {
            "raw_ovb_only": _agg_rows(raw_rows),
            "include_all_covariates": _agg_rows(all_rows),
            "cvrp_sweep": sweep_all,
        },
        "dev_only": {
            "raw_ovb_only": _agg_rows([r for r in raw_rows if r["is_dev"]]),
            "include_all_covariates": _agg_rows([r for r in all_rows if r["is_dev"]]),
            "cvrp_sweep": sweep_dev,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== GATE D8: CVRP CPU Screening (n_all={len(items)}, n_dev={report['n_eligible_dev']}) ===")
    for name in ("raw_ovb_only", "include_all_covariates"):
        d = report["all_valid"][name]
        print(f"  {name:24s} | CtrlOK={100*d['controls_correct']:5.1f}% | MinInc={100*d['minimal_included']:5.1f}% | PostExcl={100*d['post_excluded']:5.1f}% | BadExcl={100*d.get('bad_exclusion_rate',0):5.1f}%")
    for key, val in sweep_all.items():
        d = val["cvrp_veto_plus_data"]
        print(f"  CVRP+data {key:14s} | CtrlOK={100*d['controls_correct']:5.1f}% | MinInc={100*d['minimal_included']:5.1f}% | PostExcl={100*d['post_excluded']:5.1f}% | BadExcl={100*d.get('bad_exclusion_rate',0):5.1f}%")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
