"""Label-Free Falsification-DPO (F-DPO) Preference Pair Extractor.

Reads compressed `raw_candidates.jsonl.gz` saved by `ecav.pilot_runner` and builds
`(prompt, chosen, rejected)` preference pairs purely from the zero-gold statistical
falsification log-likelihood `L_falsify(D | h)` — requiring ZERO gold labels!

By default enforces Proposition 3 **Intra-Strategy Contrastive Pairing**
(`intra_strategy_only=True`): pairs `(c_pos, c_neg)` are constructed only within the
same causal strategy family `s` so the policy cannot hack the verifier by shifting
toward strategies with fewer falsification constraints (e.g., CE over RDD/IV).

A pair `(c_pos, c_neg)` is extracted for query q iff:
  - `L_falsify(c_pos) >= min_chosen_ll` (passes structural & executable falsification), AND
  - `L_falsify(c_pos) - L_falsify(c_neg) >= min_margin` (clear empirical falsification gap).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _build_query_prompt(crb_dir: Path, queries: Dict[str, Any], q_idx: str) -> Optional[str]:
    item = queries.get(str(q_idx))
    if not item:
        return None
    try:
        from .prompts import build_dataset_profile, build_role_decomposition_messages

        question = item.get("causal_question") or ""
        metadata = (crb_dir / item["metadata_path"]).read_text(encoding="utf-8", errors="replace")
        profile = build_dataset_profile(crb_dir / item["data_path"])
        msgs = build_role_decomposition_messages(question, metadata, profile)
        return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in msgs)
    except Exception:
        return None


def _emit_pairs_from_group(
    q_idx: Any,
    group: List[Dict[str, Any]],
    min_chosen_ll: float,
    min_margin: float,
    same_strategy: bool,
    prompt_text: Optional[str],
) -> List[Dict[str, Any]]:
    if len(group) < 2:
        return []
    ordered = sorted(group, key=lambda c: float(c["log_likelihood"]), reverse=True)
    best = ordered[0]
    if float(best["log_likelihood"]) < min_chosen_ll:
        return []
    best_strat = (best.get("spec") or {}).get("strategy")
    out: List[Dict[str, Any]] = []
    for neg in ordered[1:]:
        margin = float(best["log_likelihood"]) - float(neg["log_likelihood"])
        if margin >= min_margin and best["text"].strip() != neg["text"].strip():
            neg_strat = (neg.get("spec") or {}).get("strategy")
            rec: Dict[str, Any] = {
                "index": q_idx,
                "chosen_arm": best["arm"],
                "rejected_arm": neg["arm"],
                "chosen_strategy": best_strat,
                "rejected_strategy": neg_strat,
                "same_strategy": bool(same_strategy or (best_strat is not None and best_strat == neg_strat)),
                "chosen_ll": float(best["log_likelihood"]),
                "rejected_ll": float(neg["log_likelihood"]),
                "margin": round(margin, 4),
                "chosen": best["text"],
                "rejected": neg["text"],
                "rejected_flags": neg.get("flags", []),
            }
            if prompt_text is not None:
                rec["prompt"] = prompt_text
            out.append(rec)
    return out


def extract_fdpo_pairs(
    raw_gz_path: Path,
    min_chosen_ll: float = -1.5,
    min_margin: float = 1.5,
    intra_strategy_only: bool = True,
    crb_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    queries: Dict[str, Any] = {}
    if crb_dir is not None:
        q_file = Path(crb_dir) / "causal_queries.json"
        if q_file.exists():
            queries = json.loads(q_file.read_text(encoding="utf-8"))

    pairs: List[Dict[str, Any]] = []
    with gzip.open(raw_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            q_idx = rec["index"]
            scored = [c for c in rec.get("raw_candidates", []) if "log_likelihood" in c and c.get("text")]
            if len(scored) < 2:
                continue
            prompt_text = _build_query_prompt(Path(crb_dir), queries, str(q_idx)) if queries else None
            if intra_strategy_only:
                by_strat: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
                for c in scored:
                    st = (c.get("spec") or {}).get("strategy")
                    if st:
                        by_strat[str(st)].append(c)
                for grp in by_strat.values():
                    pairs.extend(
                        _emit_pairs_from_group(
                            q_idx, grp, min_chosen_ll, min_margin, same_strategy=True, prompt_text=prompt_text
                        )
                    )
            else:
                pairs.extend(
                    _emit_pairs_from_group(
                        q_idx, scored, min_chosen_ll, min_margin, same_strategy=False, prompt_text=prompt_text
                    )
                )
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_gz", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min_chosen_ll", type=float, default=-1.5)
    ap.add_argument("--min_margin", type=float, default=1.5)
    ap.add_argument("--allow_cross_strategy", action="store_true")
    ap.add_argument("--crb_dir", type=Path, default=None)
    args = ap.parse_args()
    pairs = extract_fdpo_pairs(
        args.raw_gz,
        min_chosen_ll=args.min_chosen_ll,
        min_margin=args.min_margin,
        intra_strategy_only=not args.allow_cross_strategy,
        crb_dir=args.crb_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as gf:
        for p in pairs:
            gf.write(json.dumps(p) + "\n")
    mode = "cross+intra" if args.allow_cross_strategy else "intra_strategy_only"
    print(f"Extracted {len(pairs)} label-free F-DPO pairs ({mode}) -> {args.out}")
