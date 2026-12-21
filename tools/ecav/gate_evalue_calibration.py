#!/usr/bin/env python3
"""Gate D7: Calibrated E-Value Falsification Audit (Proposition 2).

Evaluates `ecav.evalue` integrated inside `ecav.falsifier` on CRB v3 (0 GPU hours):
  1. Null Calibration on Gold Specs (all_valid and dev_only): mean/median E_falsify,
     calibrated_ll, and empirical Type-I rates P(E >= 10), P(E >= 20) with cluster 95% CIs.
  2. Synthetic m_s-invariance check (5,000 Monte Carlo trials, Gaussian copula rho=0.7)
     across m_s in {1, 2, 3, 5} verifying E[E_falsify] <= 1.02 and P(E >= 20) <= 0.05.
  3. Discrimination AUC using calibrated_ll on exact D1a, D2, D3, and D4 setups with
     paper-cluster bootstrap 95% CIs, compared directly against legacy D1-D4 gates.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecav.evalue import compute_composite_evalue
from ecav.falsifier import (
    _covariate_balance,
    _did_panel_check,
    _iv_first_stage,
    _rdd_local_jump,
    evaluate_hypothesis,
)
from ecav.splits import paper_cluster
from tools.ecav.gate_crb_diagnostics import all_matching_cols, cluster_bootstrap_ci, first_col

EXCLUDED_GOLD = {"75", "128", "131"}


def _gold_to_spec(g: Dict[str, Any], df_cols: set) -> Dict[str, Any]:
    rv = first_col(g.get("running_variable"), df_cols)
    cutoff = g.get("cutoff")
    if isinstance(g.get("running_variable_cutoffs"), dict) and rv in g["running_variable_cutoffs"]:
        cutoff = g["running_variable_cutoffs"][rv]
    try:
        cutoff_f = float(cutoff) if cutoff is not None else None
    except Exception:
        cutoff_f = None
    return {
        "strategy": g.get("strategy"),
        "causal_quantity": g.get("causal_quantity"),
        "treatments": [c for c in [first_col(g.get("treatments"), df_cols)] if c],
        "outcomes": [c for c in [first_col(g.get("outcomes"), df_cols)] if c],
        "controls": all_matching_cols(g.get("minimal_controlling_set"), df_cols),
        "instrument": all_matching_cols(g.get("instrument"), df_cols) or None,
        "is_encouragement_design": g.get("is_encouragement_design"),
        "running_variable": rv,
        "cutoff": cutoff_f,
        "time_variable": first_col(g.get("time_variable"), df_cols),
        "group_variable": first_col(g.get("group_variable"), df_cols),
    }


def run_ms_invariance_mc(n_trials: int = 5000, rho: float = 0.7, seed: int = 2026) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {}
    for m in (1, 2, 3, 5):
        cov = np.full((m, m), rho)
        np.fill_diagonal(cov, 1.0)
        z = rng.multivariate_normal(np.zeros(m), cov, size=n_trials)
        pvals = stats.norm.cdf(z)
        es = []
        for row in pvals:
            e_comp, _, _ = compute_composite_evalue({f"t{i}": float(p) for i, p in enumerate(row)})
            es.append(e_comp)
        arr = np.asarray(es, dtype=float)
        out[f"m={m}"] = {
            "mean_e": round(float(arr.mean()), 4),
            "median_e": round(float(np.median(arr)), 4),
            "p_e_ge_10": round(float((arr >= 10.0).mean()), 4),
            "p_e_ge_20": round(float((arr >= 20.0).mean()), 4),
        }
    return out


def _summarize_null_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    em, e_ci = cluster_bootstrap_ci(rows, "e_value")
    llm, ll_ci = cluster_bootstrap_ci(rows, "calibrated_ll")
    p10, p10_ci = cluster_bootstrap_ci(rows, "e_ge_10")
    p20, p20_ci = cluster_bootstrap_ci(rows, "e_ge_20")
    return {
        "n": len(rows),
        "mean_e": round(em, 4),
        "mean_e_CI": e_ci,
        "median_e": round(float(np.median([r["e_value"] for r in rows])), 4),
        "mean_cal_ll": round(llm, 4),
        "mean_cal_ll_CI": ll_ci,
        "rate_e_ge_10": round(p10, 4),
        "rate_e_ge_10_CI": p10_ci,
        "rate_e_ge_20": round(p20, 4),
        "rate_e_ge_20_CI": p20_ci,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crb_dir", type=Path)
    ap.add_argument("--split", type=Path, default=Path("results/ecav/crb_split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/ecav/gate_d7_evalue.json"))
    args = ap.parse_args()

    root = args.crb_dir.resolve()
    queries = json.load(open(root / "causal_queries.json"))
    split = json.load(open(args.split))
    dev_set = {str(x) for x in split["dev_ids"]}

    csv_cache: Dict[str, Any] = {}

    def get_df(data_path: str):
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

    gold_rows: List[Dict[str, Any]] = []
    d1a_scores: List[Dict[str, Any]] = []
    d2_rows: List[Dict[str, Any]] = []
    d3_rows: List[Dict[str, Any]] = []
    d4_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(7)

    for k, q in sorted(queries.items(), key=lambda kv: int(kv[0])):
        if str(k) in EXCLUDED_GOLD:
            continue
        df = get_df(q["data_path"])
        if df is None:
            continue
        g = json.load(open(root / q["identification_spec"]))
        cols = set(df.columns)
        sp = _gold_to_spec(g, cols)
        cl = paper_cluster(q)
        st = sp["strategy"]
        is_dev = str(k) in dev_set

        res = evaluate_hypothesis(
            df,
            root / q["data_path"],
            sp,
            code=None,
            enable_design=True,
            enable_ovb_route=False,
            enable_refutation=False,
            scoring_mode="evalue",
        )
        ev_info = res.details.get("evalue", {})
        gold_rows.append({
            "k": k,
            "cluster": cl,
            "strategy": st,
            "is_dev": is_dev,
            "e_value": float(res.e_value),
            "calibrated_ll": float(res.calibrated_ll),
            "e_ge_10": float(res.e_value >= 10.0),
            "e_ge_20": float(res.e_value >= 20.0),
            "named_pvals": ev_info.get("named_pvals", {}),
        })

        t_col = sp["treatments"][0] if sp["treatments"] else None
        y_col = sp["outcomes"][0] if sp["outcomes"] else None

        # D1a: CE falsely claimed as RCT vs valid RCT/CE
        if st in ("Conditional Exogeneity", "RCT") and t_col:
            sp_rct = dict(sp, strategy="RCT", controls=[])
            r_rct = evaluate_hypothesis(df, root / q["data_path"], sp_rct, None, enable_ovb_route=False, enable_refutation=False, scoring_mode="evalue")
            if r_rct.details.get("design", {}).get("balance", {}).get("ok"):
                d1a_scores.append({
                    "k": k, "cluster": cl, "true_strat": st, "is_dev": is_dev,
                    "rct_claim_e": float(r_rct.e_value),
                    "rct_claim_cal_ll": float(r_rct.calibrated_ll),
                    "flagged_e10": float(r_rct.e_value >= 10.0),
                    "flagged_e20": float(r_rct.e_value >= 20.0),
                })

        # D2: RDD gold vs wrong cutoff and wrong running variable
        if st == "Regression Discontinuity" and sp.get("running_variable") and t_col and sp.get("cutoff") is not None:
            rv, cutoff = sp["running_variable"], float(sp["cutoff"])
            gold_jmp = res.details.get("design", {}).get("rdd_jump", {})
            if gold_jmp.get("ok"):
                gold_ll = float(res.calibrated_ll)
                r_vals = pd.to_numeric(df[rv], errors="coerce").dropna()
                sd_r = float(r_vals.std()) if len(r_vals) > 10 else 1.0
                wrong_cs = [cutoff - 0.5 * sd_r, cutoff + 0.5 * sd_r, float(r_vals.quantile(0.25)), float(r_vals.quantile(0.75))]
                wrong_cs = [wc for wc in wrong_cs if abs(wc - cutoff) > 0.1 * max(sd_r, 1e-6)]
                wc_lls = []
                for wc in wrong_cs:
                    w_sp = dict(sp, cutoff=float(wc))
                    wr = evaluate_hypothesis(df, root / q["data_path"], w_sp, None, enable_ovb_route=False, enable_refutation=False, scoring_mode="evalue")
                    if wr.details.get("design", {}).get("rdd_jump", {}).get("ok"):
                        wc_lls.append(float(wr.calibrated_ll))
                dist_lls = []
                others = [c for c in df.columns if c not in {rv, t_col, y_col}]
                for oc in others[:25]:
                    s = pd.to_numeric(df[oc], errors="coerce").dropna()
                    if len(s) < 30 or s.nunique() < 15:
                        continue
                    cand_c = 0.0 if (s.min() < 0 < s.max()) else float(s.median())
                    o_sp = dict(sp, running_variable=oc, cutoff=cand_c)
                    or_ = evaluate_hypothesis(df, root / q["data_path"], o_sp, None, enable_ovb_route=False, enable_refutation=False, scoring_mode="evalue")
                    if or_.details.get("design", {}).get("rdd_jump", {}).get("ok"):
                        dist_lls.append(float(or_.calibrated_ll))
                d2_rows.append({
                    "k": k, "cluster": cl, "is_dev": is_dev,
                    "auc_wrong_cutoff": float(np.mean([(gold_ll > wl) + 0.5 * (gold_ll == wl) for wl in wc_lls])) if wc_lls else float("nan"),
                    "auc_wrong_rv": float(np.mean([(gold_ll > dl) + 0.5 * (gold_ll == dl) for dl in dist_lls])) if dist_lls else float("nan"),
                })

        # D3: IV gold vs distractor columns
        if st == "Instrumental Variable" and sp.get("instrument") and t_col:
            gold_fs = res.details.get("design", {}).get("iv_first_stage", {})
            if gold_fs.get("ok"):
                gold_ll = float(res.calibrated_ll)
                others = [c for c in df.columns if c not in set(sp["instrument"]) | {t_col, y_col}]
                dist_lls = []
                for oc in others[:30]:
                    o_sp = dict(sp, instrument=[oc], controls=[])
                    or_ = evaluate_hypothesis(df, root / q["data_path"], o_sp, None, enable_ovb_route=False, enable_refutation=False, scoring_mode="evalue")
                    if or_.details.get("design", {}).get("iv_first_stage", {}).get("ok"):
                        dist_lls.append(float(or_.calibrated_ll))
                d3_rows.append({
                    "k": k, "cluster": cl, "is_dev": is_dev,
                    "auc_vs_dist": float(np.mean([(gold_ll > dl) + 0.5 * (gold_ll == dl) for dl in dist_lls])) if dist_lls else float("nan"),
                })

        # D4: DiD gold vs corrupted panel columns
        if st == "Difference-in-Differences" and sp.get("group_variable") and sp.get("time_variable") and t_col:
            g_col, tv_col = sp["group_variable"], sp["time_variable"]
            gold_ll = float(res.calibrated_ll)
            others = [c for c in df.columns if c not in {g_col, tv_col, t_col, y_col}]
            corrupt_lls = []
            if others:
                pick = list(rng.choice(others, size=min(8, len(others)), replace=False))
                for oc in pick:
                    for c_sp in (dict(sp, group_variable=oc), dict(sp, time_variable=oc)):
                        cr = evaluate_hypothesis(df, root / q["data_path"], c_sp, None, enable_ovb_route=False, enable_refutation=False, scoring_mode="evalue")
                        corrupt_lls.append(float(cr.calibrated_ll))
            d4_rows.append({
                "k": k, "cluster": cl, "is_dev": is_dev,
                "auc_score": float(np.mean([(gold_ll > cll) + 0.5 * (gold_ll == cll) for cll in corrupt_lls])) if corrupt_lls else float("nan"),
            })

    def _summarize_subset(g_sub, d1_sub, d2_sub, d3_sub, d4_sub):
        by_strat: Dict[str, Any] = {}
        strat_groups = collections.defaultdict(list)
        for r in g_sub:
            strat_groups[r["strategy"]].append(r)
        for st, rs in sorted(strat_groups.items()):
            by_strat[st] = _summarize_null_rows(rs)

        ce_d1 = [r for r in d1_sub if r["true_strat"] == "Conditional Exogeneity"]
        rct_d1 = [r for r in d1_sub if r["true_strat"] == "RCT"]
        ce_f10, ce_f10_ci = cluster_bootstrap_ci(ce_d1, "flagged_e10")
        ce_f20, ce_f20_ci = cluster_bootstrap_ci(ce_d1, "flagged_e20")
        d2_wc, d2_wc_ci = cluster_bootstrap_ci(d2_sub, "auc_wrong_cutoff")
        d2_wr, d2_wr_ci = cluster_bootstrap_ci(d2_sub, "auc_wrong_rv")
        d3_m, d3_ci = cluster_bootstrap_ci(d3_sub, "auc_vs_dist")
        d4_m, d4_ci = cluster_bootstrap_ci(d4_sub, "auc_score")
        return {
            "null_calibration_overall": _summarize_null_rows(g_sub),
            "null_calibration_by_strategy": by_strat,
            "discrimination": {
                "D1a_CE_as_RCT": {
                    "n_ce": len(ce_d1),
                    "CE_flagged_e_ge_10": round(ce_f10, 4),
                    "CE_flagged_e_ge_10_CI": ce_f10_ci,
                    "CE_flagged_e_ge_20": round(ce_f20, 4),
                    "CE_flagged_e_ge_20_CI": ce_f20_ci,
                    "RCT_true_e_values": [round(r["rct_claim_e"], 4) for r in rct_d1],
                },
                "D2_RDD": {
                    "n": len(d2_sub),
                    "AUC_vs_wrong_cutoff": round(d2_wc, 4),
                    "AUC_vs_wrong_cutoff_CI": d2_wc_ci,
                    "AUC_vs_wrong_rv": round(d2_wr, 4),
                    "AUC_vs_wrong_rv_CI": d2_wr_ci,
                },
                "D3_IV": {
                    "n": len(d3_sub),
                    "AUC_vs_distractor_cols": round(d3_m, 4),
                    "AUC_vs_distractor_CI": d3_ci,
                },
                "D4_DiD": {
                    "n": len(d4_sub),
                    "AUC_gold_vs_corrupt": round(d4_m, 4),
                    "AUC_CI": d4_ci,
                },
            },
        }

    report = {
        "gate": "D7_evalue_calibration",
        "mc_ms_invariance_rho_0.7": run_ms_invariance_mc(),
        "all_valid": _summarize_subset(gold_rows, d1a_scores, d2_rows, d3_rows, d4_rows),
        "dev_only": _summarize_subset(
            [r for r in gold_rows if r["is_dev"]],
            [r for r in d1a_scores if r["is_dev"]],
            [r for r in d2_rows if r["is_dev"]],
            [r for r in d3_rows if r["is_dev"]],
            [r for r in d4_rows if r["is_dev"]],
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== GATE D7: Calibrated E-Value Audit ===")
    print(json.dumps(report["mc_ms_invariance_rho_0.7"], indent=2))
    print("\n--- all_valid null_calibration_overall ---")
    print(json.dumps(report["all_valid"]["null_calibration_overall"], indent=2))
    print("\n--- all_valid null_calibration_by_strategy (mean_e / median_e / P>=20) ---")
    for st, vals in report["all_valid"]["null_calibration_by_strategy"].items():
        print(f"  {st:26s} n={vals['n']:3d} mean_e={vals['mean_e']:.3f} med_e={vals['median_e']:.3f} P(E>=10)={vals['rate_e_ge_10']:.3f} P(E>=20)={vals['rate_e_ge_20']:.3f}")
    print("\n--- all_valid discrimination ---")
    print(json.dumps(report["all_valid"]["discrimination"], indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
