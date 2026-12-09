"""Round 61 analysis: merge the items.csv of every shard/arm run, then the registered hypotheses H-P1a to H-P1d.

    python tools/analyze_r61.py --runs results/cladder4/q3-8b_* --out results/cladder4/q3-8b
Each run directory holds items.csv from hgcd.cladder4 (one shard, some arms); rows are joined by id, arm columns are
taken from whichever run has them.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hgcd.cladder4 import boot  # noqa: E402

ARMS = ["plain_nothink", "plain_think", "think_cap", "think_sc", "demo_text", "ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2"]


def merge(runs):
    base, cols = None, {}
    for r in runs:
        f = os.path.join(r, "items.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d.replace("notrun", np.nan)                      # an item a chunked arm did not reach is a missing arm, not a wrong answer
        key = d[["id", "story_id", "graph_id", "query_type", "rung", "label"]]
        base = key if base is None else pd.concat([base, key]).drop_duplicates("id")
        for a in ARMS + ["gold_engine"]:
            for c in (a, "tok_" + a, a + "_raw"):
                if c in d:
                    cols.setdefault(c, {}).update(dict(zip(d.id, d[c])))
    base = base.sort_values("id").reset_index(drop=True)
    for c, m in cols.items():
        base[c] = base.id.map(m)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", nargs="*", default=[], help="arms to ignore (an arm run on part of the items would shrink the complete set)")
    a = ap.parse_args()
    runs = sorted({r for p in a.runs for r in glob.glob(p)})
    d = merge(runs)
    for k in a.drop:
        for c in (k, "tok_" + k, k + "_raw"):
            if c in d:
                d = d.drop(columns=[c])
    os.makedirs(a.out, exist_ok=True)
    have = [k for k in ARMS if k in d and d[k].notna().any()]
    # a missing value in an arm column means the arm did not run on that id (cladder4 writes "unparsed" for a run without an
    # answer, which counts as wrong); only the former drops an item
    full = d.dropna(subset=have, how="any") if have else d
    out = dict(runs=runs, n_items=len(d), n_complete=len(full), arms=have)
    for k in have:
        ok = (full[k] == full.label).astype(float)
        full[k + "_ok"] = ok
        out["acc_" + k] = float(ok.mean())
        out["tok_" + k] = float(full["tok_" + k].mean()) if "tok_" + k in full else None
    for k in ("ret1", "retK", "retK_ood", "ret1_ood", "ret1_hint", "ret_d0", "ret_d1", "ret_d2"):
        if k + "_raw" in full:
            raw = full[k + "_raw"]
            ans = raw.notna()
            out[k + "_answered"] = float(ans.mean())
            out[k + "_acc_when_answered"] = float((raw[ans] == full.label[ans]).mean()) if ans.any() else None
    base_set = [b for b in ("plain_think", "think_cap", "think_sc", "demo_text") if b in have]
    # main method after the pilot amendment (REVIEW.md, Round 61): M = ret1 (one greedy translation + engine); retK (K = 4) is
    # the secondary voting test; the out-of-distribution arm is ret1_ood
    if "ret1" in have and base_set:
        best = max(base_set, key=lambda b: out["acc_" + b])
        diff, lo, hi = boot(full.ret1_ok, full[best + "_ok"])
        sd, slo, shi = boot(full.ret1_ok, full[best + "_ok"], B=2000, clusters=list(full.story_id))
        tok_ok = None
        if "think_cap" in have and out.get("tok_ret1") is not None:
            tok_ok = out["tok_ret1"] <= out["tok_think_cap"]
        out["H-P1a"] = dict(best_baseline=best, diff=diff, ci=[lo, hi], story_ci=[slo, shi], tokens_ok=tok_ok,
                            holds=bool(diff >= 0.05 and lo > 0 and (tok_ok is not False)))
        if "plain_think" in have and out.get("tok_plain_think"):
            out["token_ratio_ret1_over_plain_think"] = out["tok_ret1"] / out["tok_plain_think"]
    if "ret1" in have and "demo_text" in have:
        diff, lo, hi = boot(full.ret1_ok, full.demo_text_ok)
        out["H-P1b"] = dict(diff=diff, ci=[lo, hi], holds=bool(diff >= 0.03 and lo > 0))
    if "retK" in have and "ret1" in have:
        diff, lo, hi = boot(full.retK_ok, full.ret1_ok)
        out["H-P1c"] = dict(diff=diff, ci=[lo, hi], holds=bool(diff >= 0.02 and lo > 0))
    if "ret1_hint" in have and "ret1" in have:
        diff, lo, hi = boot(full.ret1_hint_ok, full.ret1_ok)
        out["hint_minus_ret1"] = dict(diff=diff, ci=[lo, hi])
    if "ret1_ood" in have and base_set:
        best = max(base_set, key=lambda b: out["acc_" + b])
        diff, lo, hi = boot(full.ret1_ood_ok, full[best + "_ok"])
        out["H-P1d"] = dict(best_baseline=best, diff=diff, ci=[lo, hi], holds=bool(diff >= 0.03 and lo > 0))
    oks = [k + "_ok" for k in have]
    out["by_type"] = full.groupby("query_type")[oks].mean().round(3).to_dict()
    out["by_rung"] = full.groupby("rung")[oks].mean().round(3).to_dict()
    full.to_csv(os.path.join(a.out, "merged_items.csv"), index=False)
    json.dump(out, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_type", "by_rung", "runs")}, indent=1, default=str))


if __name__ == "__main__":
    main()
