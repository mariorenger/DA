"""Posterior-Weighted Specification Curve Uncertainty (Extension #1, 0 extra GPU hours).

Decomposes total causal-effect uncertainty across K candidate hypotheses {h_k} for a query
using the law of total variance under the BayesFalsify posterior weights
w_k = softmax(beta * log L_falsify(D | h_k)):

    Var_total(tau) = E_w[SE_k^2]  +  Var_w(tau_k)
                     ^^^^^^^^^^^     ^^^^^^^^^^^^
                     Estimation      Identification
                     Variance        (Specification) Variance

Based on Simonsohn, Simmons & Nelson (2020) Specification Curve Analysis, combined with
our calibrated Bayesian falsification posterior weights.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def compute_posterior_spec_curve(
    candidates: List[Dict[str, Any]],
    beta: float = 1.0,
    score_key: str = "log_likelihood",
) -> Dict[str, Any]:
    valid = [
        c for c in candidates
        if score_key in c
        and c.get(score_key) is not None
        and c.get("exec_effect") is not None
        and math.isfinite(float(c["exec_effect"]))
    ]
    if not valid:
        return {"ok": False, "n_valid": 0}

    lls = np.array([float(c[score_key]) for c in valid], dtype=float)
    taus = np.array([float(c["exec_effect"]) for c in valid], dtype=float)
    ses = np.array(
        [float(c["exec_se"]) if (c.get("exec_se") is not None and float(c["exec_se"]) > 0) else 0.0 for c in valid],
        dtype=float,
    )

    scaled = beta * (lls - np.max(lls))
    w = np.exp(np.clip(scaled, -60.0, 0.0))
    w = w / np.sum(w)

    tau_bar = float(np.sum(w * taus))
    var_est = float(np.sum(w * (ses ** 2)))
    var_id = float(np.sum(w * ((taus - tau_bar) ** 2)))
    var_tot = var_est + var_id
    se_tot = math.sqrt(max(var_tot, 0.0))
    id_share = float(var_id / var_tot) if var_tot > 1e-12 else 0.0
    n_eff = float(1.0 / np.sum(w ** 2))
    p_sign = float(max(np.sum(w[taus > 0]), np.sum(w[taus < 0]), np.sum(w[taus == 0])))

    return {
        "ok": True,
        "n_valid": len(valid),
        "n_eff": round(n_eff, 3),
        "posterior_mean_tau": round(tau_bar, 6),
        "se_estimation": round(math.sqrt(max(var_est, 0.0)), 6),
        "se_identification": round(math.sqrt(max(var_id, 0.0)), 6),
        "se_total": round(se_tot, 6),
        "identification_variance_share": round(id_share, 4),
        "posterior_sign_agreement": round(p_sign, 4),
    }


def analyze_raw_file(raw_gz: Path, beta: float = 1.0, score_key: str = "log_likelihood") -> Dict[str, Any]:
    per_query = []
    with gzip.open(raw_gz, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sc = compute_posterior_spec_curve(rec.get("raw_candidates", []), beta=beta, score_key=score_key)
            if sc.get("ok"):
                sc["index"] = rec["index"]
                per_query.append(sc)
    if not per_query:
        return {"n_queries": 0}
    return {
        "n_queries": len(per_query),
        "mean_n_eff": round(float(np.mean([r["n_eff"] for r in per_query])), 3),
        "mean_id_var_share": round(float(np.mean([r["identification_variance_share"] for r in per_query])), 4),
        "mean_sign_agreement": round(float(np.mean([r["posterior_sign_agreement"] for r in per_query])), 4),
        "per_query": per_query,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_gz", type=Path)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--score_key", default="log_likelihood")
    args = ap.parse_args()
    res = analyze_raw_file(args.raw_gz, beta=args.beta, score_key=args.score_key)
    print(json.dumps({k: v for k, v in res.items() if k != "per_query"}, indent=2))
