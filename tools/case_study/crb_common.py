"""Common loader for the CausalReasoningBenchmark gates (Round 66): queries, gold identification specs, the original scorer.

    python3 -I tools/case_study/crb_common.py CRB_DIR
CRB_DIR is a snapshot of the HF dataset syrgkanislab/CausalReasoningBenchmark (not stored in the repo, 530 MB).
Prints the items the original scorer cannot score even for its own gold (gold spec inconsistent: minimal_controlling_set
not contained in controls), which must be excluded from every identification metric.
"""
import copy
import json
import sys
from pathlib import Path

STRATS = {"Difference-in-Differences", "Instrumental Variable", "Conditional Exogeneity"}   # the 129-item subset of Round 66


def load(root):
    root = Path(root)
    sys.path.insert(0, str(root / "evaluation_scripts"))
    import evaluate_result as ev                                                          # the benchmark's own scorer
    q = json.load(open(root / "causal_queries.json"))
    gold = {k: json.load(open(root / x["identification_spec"])) for k, x in q.items()}
    return root, q, gold, ev


def unscorable(gold, ev):
    return [k for k, g in gold.items() if not ev.evaluate_identification(g, copy.deepcopy(g))["identification_spec_correct"]]


if __name__ == "__main__":
    root, q, gold, ev = load(sys.argv[1])
    bad = unscorable(gold, ev)
    sub = [k for k, g in gold.items() if g["strategy"] in STRATS]
    print("items", len(q), "subset", len(sub), "unscorable", {k: gold[k]["strategy"] for k in bad},
          "scorable in subset", len([k for k in sub if k not in bad]))


def paper_of(x):
    """Correlation group of an item: the paper (research_papers/<design>/<paper>) or the textbook dataset."""
    parts = Path(x["identification_spec"]).parts
    return "/".join(parts[1:4])
