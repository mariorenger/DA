#!/usr/bin/env python3
"""Gate D9: Benchmark 2 (CausalDS) CPU Metadata Audit & Conformal Abstention Verification.

Audits the frozen `andleb/causalds` realistic main exam manifest fetched into scratch,
inspects 3 sample scene ground_truth schemas, and verifies Extension #3 finite-sample
split-conformal abstention control across alpha in {0.05, 0.10, 0.20}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecav.causalds_adapter import (
    calibrate_abstention_threshold,
    evaluate_abstention_curve,
    summarize_causalds_exam,
)


def inspect_sample_scenes(causalds_dir: Path, split: str = "benchmark/main") -> List[Dict[str, Any]]:
    base = causalds_dir / split
    scenes_dir = base / "scenes"
    priv_dir = base / "scenes_private"
    out = []
    if not scenes_dir.exists():
        return out
    for sd in sorted(scenes_dir.iterdir()):
        if not sd.is_dir():
            continue
        sid = sd.name
        story_p = sd / "story.md"
        gt_p = priv_dir / sid / "ground_truth.json"
        info: Dict[str, Any] = {"scene_id": sid}
        if story_p.exists():
            txt = story_p.read_text(encoding="utf-8", errors="replace")
            info["story_chars"] = len(txt)
            info["story_preview"] = txt[:160].replace("\n", " ")
        if gt_p.exists():
            gt = json.loads(gt_p.read_text(encoding="utf-8"))
            info["gt_top_keys"] = sorted(list(gt.keys())) if isinstance(gt, dict) else [type(gt).__name__]
            if isinstance(gt, dict):
                for tk in ("graph", "tasks", "identifiability", "observation_model", "dag"):
                    if tk in gt:
                        v = gt[tk]
                        info[f"{tk}_type_len"] = f"{type(v).__name__}:{len(v) if hasattr(v, '__len__') else 'scalar'}"
        out.append(info)
    return out


def run_conformal_mc_audit(n_trials: int = 200, seed: int = 2026) -> Dict[str, Any]:
    """Verify P(fail to abstain on new non-identifiable query) <= alpha in finite samples."""
    rng = np.random.default_rng(seed)
    results: Dict[str, Any] = {}
    for alpha in (0.05, 0.10, 0.20):
        risks, recalls, false_abs = [], [], []
        for _ in range(n_trials):
            # Non-identifiable queries carry higher falsification/entropy scores than identifiable ones
            n_cal_unid, n_test_unid, n_test_id = 30, 30, 70
            cal_unid = rng.normal(loc=2.5, scale=1.0, size=n_cal_unid)
            test_unid = rng.normal(loc=2.5, scale=1.0, size=n_test_unid)
            test_id = rng.normal(loc=0.5, scale=0.8, size=n_test_id)
            tau = calibrate_abstention_threshold(cal_unid.tolist(), alpha=alpha)
            y = [True] * n_test_unid + [False] * n_test_id
            scores = np.concatenate([test_unid, test_id]).tolist()
            ev = evaluate_abstention_curve(y, scores, tau)
            risks.append(ev["unidentifiable_error_risk"])
            recalls.append(ev["abstention_recall"])
            false_abs.append(ev["false_abstention_rate"])
        results[f"alpha={alpha:.2f}"] = {
            "mean_unid_error_risk": round(float(np.mean(risks)), 4),
            "target_le_alpha": bool(float(np.mean(risks)) <= alpha + 0.015),
            "mean_abstention_recall": round(float(np.mean(recalls)), 4),
            "mean_false_abstention_rate": round(float(np.mean(false_abs)), 4),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causalds_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/ecav/gate_d9_causalds.json"))
    args = ap.parse_args()

    summary = summarize_causalds_exam(args.causalds_dir)
    scenes = inspect_sample_scenes(args.causalds_dir)
    conformal = run_conformal_mc_audit()

    report = {
        "gate": "D9_causalds_metadata_and_conformal",
        "exam_summary": summary,
        "sample_scenes": scenes,
        "conformal_abstention_mc": conformal,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== GATE D9: CausalDS Metadata & Conformal Abstention Audit ===")
    print(f"Exam: {summary['exam_id']} | n_items={summary['n_items']} | n_scenes={summary['n_unique_scenes']} | non_id_schema={summary['items_with_non_id_or_abstain_schema']}")
    print("By rung:", summary["by_rung"])
    print("By task_type:", summary["by_task_type"])
    print("By observation_variant:", summary["by_observation_variant"])
    print("Conformal MC:", json.dumps(conformal, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
