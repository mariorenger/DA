"""Component-wise accuracy of the translation step (Round 61 report shards) against the gold JSON of every item.

    python tools/analyze_translation.py --runs results/cladder4/q3-8b_s1 results/cladder4/q3-8b_s2 --arm ret1 --out results/cladder4/translation_q3-8b

For each item the model's first translation (`<arm>_info`, field j0) is compared with the gold JSON of hgcd.cladder4.demo_json4.
Variables are matched by their description (lower case, equality or containment), so a model that names the treatment V1 and the
outcome X is not penalised for letters. Components:
  type    the query type;   vars   every gold variable found among the model's descriptions;
  edges   the set of directed edges equals the gold set after mapping;   probs   the multiset of stated probability values equals
  the gold multiset (rounded to 2 decimals) and the number of rows is the same;   dir   yes_if equals the gold yes_if (numeric types);
  xy      treatment and outcome map to the gold X and Y.
Attribution: the first failing component in the order type, vars, edges, probs, xy, dir.
"""
import argparse
import glob
import itertools
import json
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hgcd.cladder import load, threshold  # noqa: E402
from hgcd.cladder3 import NONNUM  # noqa: E402
from hgcd.cladder4 import demo_json4, engine4  # noqa: E402


def _rows(probs, f):
    out = []
    for p in probs or []:
        try:
            ev = tuple(sorted((f.get(k, k), int(v)) for k, v in (p.get("event") or {}).items()))
            gv = tuple(sorted((f.get(k, k), int(v)) for k, v in (p.get("given") or {}).items()))
            out.append((ev, gv, round(float(p["p"]), 2)))
        except Exception:
            out.append(None)
    return Counter(out)


def _vars(j):
    v = set()
    for e in j.get("edges") or []:
        v |= {str(x) for x in e}
    for p in j.get("probabilities") or []:
        v |= {str(k) for k in (p.get("event") or {})} | {str(k) for k in (p.get("given") or {})}
    for k in ("treatment", "outcome"):
        if j.get(k) is not None:
            v.add(str(j[k]))
    return v


def compare(gold, model):
    """Structure-based comparison: some bijection of the model's variables onto the gold variables that sends the model's treatment
    to X and its outcome to Y makes the edge set (and then the probability rows, the adjustment sets) equal to the gold ones."""
    r = dict(type=model.get("query") == gold["query"])
    gv, mv = _vars(gold) | {"X", "Y"}, _vars(model)
    t, o = str(model.get("treatment")), str(model.get("outcome"))
    ge = {tuple(map(str, e)) for e in gold["edges"]}
    gp = _rows(gold["probabilities"], {})
    best = None
    if t != o and t in mv and o in mv and len(mv) == len(gv):
        rest_m = sorted(mv - {t, o})
        rest_g = sorted(gv - {"X", "Y"})
        for perm in itertools.permutations(rest_g):
            f = {t: "X", o: "Y", **dict(zip(rest_m, perm))}
            me = {(f.get(str(e[0]), str(e[0])), f.get(str(e[1]), str(e[1]))) for e in model.get("edges") or [] if len(e) == 2}
            eq = me == ge
            pq = _rows(model.get("probabilities"), f) == gp
            score = (eq, eq and pq)
            if best is None or score > best[0]:
                best = (score, f)
    r["graph"] = bool(best and best[0][0])
    r["probs"] = bool(best and best[0][1]) if gold["probabilities"] else None
    if gold["query"] == "backadj":
        f = best[1] if best else {}
        norm_set = lambda xs, m: frozenset(m.get(str(x), str(x)) for x in xs or [])
        r["adjust"] = bool(best) and norm_set(model.get("adjust1"), f) == frozenset(map(str, gold["adjust1"])) and \
            norm_set(model.get("adjust2"), f) == frozenset(map(str, gold["adjust2"]))
    else:
        r["adjust"] = None
    r["dir"] = (model.get("yes_if") == gold.get("yes_if")) if gold["query"] not in NONNUM else None
    return r


ORDER = ["type", "graph", "probs", "adjust", "dir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--arm", default="ret1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    full = load("full_v1.5_default.csv").set_index("id", drop=False)
    rows = []
    for r in sorted({x for p in a.runs for x in glob.glob(p)}):
        d = pd.read_csv(os.path.join(r, "items.csv"))
        for it in d.itertuples():
            info = json.loads(getattr(it, a.arm + "_info"))
            gold_row = full.loc[it.id]
            gold = demo_json4(gold_row, full)
            if gold is None:
                continue
            j0 = info.get("j0")
            rec = dict(id=it.id, query_type=it.query_type, graph_id=it.graph_id, rung=it.rung, label=it.label,
                       final_ok=getattr(it, a.arm) == it.label, answered=pd.notna(getattr(it, a.arm + "_raw")),
                       raw_ok=(getattr(it, a.arm + "_raw") == it.label) if pd.notna(getattr(it, a.arm + "_raw")) else None)
            if j0 is None:
                rec.update(valid_json=False)
            else:
                rec.update(valid_json=True, **compare(gold, json.loads(j0)))
            rows.append(rec)
    d = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, "components.csv"), index=False)
    v = d[d.valid_json == True]  # noqa: E712
    out = dict(n=len(d), valid_json=float(d.valid_json.mean()), arm=a.arm)
    for c in ORDER:
        s = v[c].dropna()
        out["acc_" + c] = float(s.astype(float).mean()) if len(s) else None
    v = v.assign(**{c: v[c].where(v[c].notna(), True) for c in ORDER})
    out["all_components"] = float(v[ORDER].astype(bool).all(axis=1).mean())

    def first_fail(r):
        for c in ORDER:
            if r[c] is False or (r[c] is not None and not r[c] and pd.notna(r[c])):
                return c
        return "none"
    v = v.assign(first_fail=v.apply(first_fail, axis=1))
    out["first_failing_component"] = v.first_fail.value_counts().to_dict()
    out["final_acc_when_all_components_right"] = float(v[v.first_fail == "none"].final_ok.mean())
    out["final_acc_when_some_component_wrong"] = float(v[v.first_fail != "none"].final_ok.mean())
    out["by_type"] = v.groupby("query_type")[ORDER].mean().round(3).to_dict()
    out["by_graph"] = v.groupby("graph_id")[["type", "graph", "probs"]].mean().round(3).to_dict()
    json.dump(out, open(os.path.join(a.out, "translation.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_type", "by_graph")}, indent=1, default=str))
    print(pd.DataFrame(out["by_type"]).assign(n=v.groupby("query_type").size()).to_string())
    print(pd.DataFrame(out["by_graph"]).assign(n=v.groupby("graph_id").size()).to_string())


if __name__ == "__main__":
    main()
