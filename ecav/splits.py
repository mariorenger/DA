"""Deterministic, paper-cluster-stratified Dev / Sealed-Test split for CausalReasoningBenchmark v3.

Guarantees zero leakage of papers/datasets between `dev` (used for pilot and diagnostic calibration)
and `test_sealed` (strictly untouched until final confirmatory evaluation).
Excludes the 3 gold-inconsistent queries where the official CRB scorer rejects the benchmark's own gold.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def paper_cluster(q_item: Dict[str, Any]) -> str:
    """Correlation cluster: paper directory or textbook dataset directory."""
    parts = Path(q_item["identification_spec"]).parts
    return "/".join(parts[1:4])


def build_crb_split(
    crb_dir: Path,
    dev_target: int = 45,
    seed: int = 20261221,
) -> Dict[str, Any]:
    root = crb_dir.resolve()
    sys.path.insert(0, str(root / "evaluation_scripts"))
    import evaluate_result as ev

    queries = json.load(open(root / "causal_queries.json"))
    gold = {k: json.load(open(root / x["identification_spec"])) for k, x in queries.items()}

    # 1. Exclude gold-inconsistent items
    unscorable = sorted(
        [
            k
            for k, g in gold.items()
            if not ev.evaluate_identification(g, copy.deepcopy(g))["identification_spec_correct"]
        ],
        key=int,
    )
    unscorable_set = set(unscorable)

    # 2. Group scorable items by (strategy, cluster)
    # Note: one paper cluster can have multiple queries (usually same strategy)
    cluster_items: Dict[str, List[str]] = collections.defaultdict(list)
    cluster_strat: Dict[str, str] = {}
    for k in sorted(queries.keys(), key=int):
        if k in unscorable_set:
            continue
        cl = paper_cluster(queries[k])
        cluster_items[cl].append(k)
        cluster_strat[cl] = gold[k]["strategy"]

    # 3. Stratified sampling of clusters into dev (~dev_target items total)
    rng = np.random.default_rng(seed)
    by_strat: Dict[str, List[str]] = collections.defaultdict(list)
    for cl, st in cluster_strat.items():
        by_strat[st].append(cl)

    total_scorable = sum(len(v) for v in cluster_items.values())
    dev_clusters: List[str] = []
    test_clusters: List[str] = []

    for st in sorted(by_strat.keys()):
        cls = sorted(by_strat[st])
        rng.shuffle(cls)
        n_st_items = sum(len(cluster_items[c]) for c in cls)
        if len(cls) <= 1:
            # Put single-cluster strategy (RCT, n=1) into test_sealed (or dev? test_sealed preserves unbiased eval)
            test_clusters.extend(cls)
            continue
        target_st = max(4, round(dev_target * n_st_items / total_scorable))
        acc = 0
        for c in cls:
            sz = len(cluster_items[c])
            # Keep at least 60% of clusters in test_sealed
            if acc < target_st and (acc + sz) <= int(0.42 * n_st_items):
                dev_clusters.append(c)
                acc += sz
            else:
                test_clusters.append(c)

    dev_ids = sorted([k for c in dev_clusters for k in cluster_items[c]], key=int)
    test_ids = sorted([k for c in test_clusters for k in cluster_items[c]], key=int)

    # Hard assertions: disjoint clusters & disjoint IDs
    assert set(dev_clusters).isdisjoint(set(test_clusters)), "Cluster leakage!"
    assert set(dev_ids).isdisjoint(set(test_ids)), "Item leakage!"
    assert len(dev_ids) + len(test_ids) == total_scorable

    def strat_dist(ids: List[str]) -> Dict[str, int]:
        return dict(collections.Counter(gold[k]["strategy"] for k in ids))

    return {
        "seed": seed,
        "benchmark": "CausalReasoningBenchmark_v3",
        "total_queries": len(queries),
        "unscorable_excluded": unscorable,
        "dev_count": len(dev_ids),
        "test_sealed_count": len(test_ids),
        "dev_clusters_count": len(dev_clusters),
        "test_sealed_clusters_count": len(test_clusters),
        "dev_strategy_counts": strat_dist(dev_ids),
        "test_sealed_strategy_counts": strat_dist(test_ids),
        "dev_ids": dev_ids,
        "test_sealed_ids": test_ids,
        "dev_clusters": sorted(dev_clusters),
        "test_sealed_clusters": sorted(test_clusters),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("crb_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/ecav/crb_split.json"))
    ap.add_argument("--dev_target", type=int, default=45)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()
    split = build_crb_split(args.crb_dir, dev_target=args.dev_target, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in split.items() if not k.endswith("_ids") and not k.endswith("_clusters")}, indent=2))
