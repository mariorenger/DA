"""Gate 3a (REVIEW.md): is choosing the adjustment set the step that fails on real studies? CPU only, saved candidates and gold annotation.
Usage: python3 tools/case_study/gate3a.py CRB_DIR"""
import collections, copy, gzip, json, sys; from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = ["/home/user/DA", "/home/user/DA/tools/case_study"]
import crb_common as C
from hgcd.specselect import select
src = open("/home/user/DA/tools/case_study/r108_score.py").read(); src = src[src.index("def parse(text)"):src.index("def specs(k)")]; import re; exec(src)      # the parser of Round 108, unchanged
root, Q, G, ev = C.load(sys.argv[1]); bad = set(C.unscorable(G, ev)); rng = np.random.default_rng(3); ORDER = ["strategy_correct", "causal_quantity_correct", "treatments_correct", "outcomes_correct", "strategy_specific_fields_correct", "minimal_controlling_set_included", "post_treatment_set_excluded"]
def ci(v, c):
    v = np.asarray(v, float); _, c = np.unique(c, return_inverse=True); a, n = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(a), (4000, len(a))); b = a[i].sum(1) / n[i].sum(1); return f"{100*v.mean():.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
def good(g):
    """Controls the scorer accepts: one name of every required group, none of the excluded ones."""
    ex = set().union(*ev.parse_equivalence_groups((g.get("post_treatment_variables") or []) + (g.get("bad_controls") or [])), set()); r = [sorted(x - ex, key=len)[0] for x in ev.parse_equivalence_groups(g.get("minimal_controlling_set")) if x - ex]; return r
print("G3a-1, development questions")
for tag in ("qwen3_8b", "llama31_8b"):
    raw = json.load(gzip.open(f"/home/user/DA/results/crb_candidates/r108_{tag}.json.gz", "rt"))["rows"]
    for part in ("dev", "test_sealed"):
        K = [k for k, r in raw.items() if r["part"] == part]; a, b, first, cl, best, bestc, strat = [], [], collections.Counter(), [], [], [], []
        for k in K:
            g = G[k]; cs = [s for s in (parse(t[0]) for t in raw[k]["sample"]) if s]; cl.append(C.paper_of(Q[k]))
            if not cs: a.append(0); b.append(0); best.append(0); bestc.append(0); first["no answer"] += 1; strat.append(0); continue
            s = cs[select(cs, how="V")]; m = ev.evaluate_identification(g, s); fix = lambda s: ev.evaluate_identification(g, dict(s, controls=good(g)))["identification_spec_correct"]; f = fix(s)
            a.append(m["identification_spec_correct"]); b.append(f); first[next((o for o in ORDER if not m[o]), "all right")] += 1; strat.append(m["strategy_correct"]); best.append(max(ev.evaluate_identification(g, x)["identification_spec_correct"] for x in cs)); bestc.append(max(map(fix, cs)))
        a, b, best, bestc = (np.array(x, float) for x in (a, b, best, bestc)); print(f"\n{tag} {part} n {len(K)} strategy {100*np.mean(strat):.1f} | majority {ci(a, cl)} | with right controls {ci(b, cl)} | GAIN {ci(b - a, cl)} | best of 8: {100*best.mean():.1f}, with right controls {100*bestc.mean():.1f}"); print("  first wrong field:", dict(first.most_common()))
print("\nG3a-2, all scorable questions, other fields gold")
R = []
for k, g in G.items():
    if k in bad: continue
    cols = list(pd.read_csv(root / Q[k]["data_path"], nrows=0).columns); norm = ev.normalize_token; cols = [norm(c) for c in cols]
    role = set()
    for f in ("treatments", "outcomes", "instrument", "running_variable", "post_treatment_variables"):
        v = g.get(f); v = v if isinstance(v, list) else [v] if v else []; role |= set().union(*ev.parse_equivalence_groups(v), set())
    post = set().union(*ev.parse_equivalence_groups(g.get("post_treatment_variables")), set()); allc = [c for c in cols if c not in role]; sc = lambda c: ev.evaluate_identification(g, dict(copy.deepcopy(g), controls=c))
    m = sc(allc); R.append(dict(k=k, strat=g["strategy"], paper=C.paper_of(Q[k]), rule=m["controls_correct"], incl=m["minimal_controlling_set_included"], excl=m["post_treatment_set_excluded"], none=sc([])["controls_correct"], noroles=sc([c for c in cols if c not in role - post])["controls_correct"], hasmin=bool(g.get("minimal_controlling_set")), hasbad=bool(g.get("bad_controls")), haspost=bool(post), ncol=len(cols)))
d = pd.DataFrame(R); print(f"n {len(d)} | adjust for every remaining column {ci(d.rule, d.paper)} | room {100 - 100*d.rule.mean():.1f} | same rule without knowing the post-treatment columns {ci(d.noroles, d.paper)} | no controls {ci(d.none, d.paper)}")
print(d.groupby("strat").agg(n=("rule", "size"), rule=("rule", "mean"), required_missing=("incl", lambda v: (~v).sum()), excluded_used=("excl", lambda v: (~v).sum()), none=("none", "mean"), has_minimal=("hasmin", "sum"), has_bad=("hasbad", "sum"), has_post=("haspost", "sum")).round(3).to_string())
print("items where the rule fails:", d[~d.rule].k.tolist()); print("papers among them", d[~d.rule].paper.nunique())
