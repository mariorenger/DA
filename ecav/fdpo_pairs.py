"""Label-Free Falsification-DPO (F-DPO) Preference Pair Extractor.

Reads compressed `raw_candidates.jsonl.gz` saved by `ecav.pilot_runner` and builds
`(prompt, chosen, rejected)` preference pairs purely from the zero-gold statistical
falsification log-likelihood `L_falsify(D | h)` — requiring ZERO gold labels!

A pair `(c_pos, c_neg)` is extracted for query q iff:
  - `L_falsify(c_pos) >= min_chosen_ll` (passes structural & executable falsification), AND
  - `L_falsify(c_pos) - L_falsify(c_neg) >= min_margin` (clear empirical falsification gap).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List


def extract_fdpo_pairs(
    raw_gz_path: Path,
    min_chosen_ll: float = -1.5,
    min_margin: float = 1.5,
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            q_idx = rec["index"]
            # Collect all candidates that have L_falsify scored
            scored = [c for c in rec.get("raw_candidates", []) if "log_likelihood" in c and c.get("text")]
            if len(scored) < 2:
                continue
            scored.sort(key=lambda c: float(c["log_likelihood"]), reverse=True)
            best = scored[0]
            if float(best["log_likelihood"]) < min_chosen_ll:
                continue
            for neg in scored[1:]:
                margin = float(best["log_likelihood"]) - float(neg["log_likelihood"])
                if margin >= min_margin and best["text"].strip() != neg["text"].strip():
                    pairs.append({
                        "index": q_idx,
                        "chosen_arm": best["arm"],
                        "rejected_arm": neg["arm"],
                        "chosen_ll": float(best["log_likelihood"]),
                        "rejected_ll": float(neg["log_likelihood"]),
                        "margin": round(margin, 4),
                        "chosen": best["text"],
                        "rejected": neg["text"],
                        "rejected_flags": neg.get("flags", []),
                    })
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_gz", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min_chosen_ll", type=float, default=-1.5)
    ap.add_argument("--min_margin", type=float, default=1.5)
    args = ap.parse_args()
    pairs = extract_fdpo_pairs(args.raw_gz, min_chosen_ll=args.min_chosen_ll, min_margin=args.min_margin)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as gf:
        for p in pairs:
            gf.write(json.dumps(p) + "\n")
    print(f"Extracted {len(pairs)} label-free F-DPO pairs -> {args.out}")
