"""Round 108: selectors of Round 107, unchanged, on new candidates of the 171 scorable CRB items.

    python3 tools/case_study/r108_score.py CRB_DIR RAW_JSON_GZ dev|test_sealed prepare SHARD N
    python3 tools/case_study/r108_score.py CRB_DIR RAW_JSON_GZ dev|test_sealed score [OUT.json]
The sealed part is scored once (REVIEW.md, Round 108); the `prepare` step never opens a gold file.
"""
import re
from r107_select import *  # noqa: F401,F403  (loads the scorer from CRB_DIR)

RAW, PART, STEP = json.load(gzip.open(sys.argv[2], "rt")), sys.argv[3], sys.argv[4]
KEYS = sorted((k for k, r in RAW["rows"].items() if r["part"] == PART), key=int)
STAT = {"rct_unbalanced", "iv_weak", "rdd_cutoff_outside", "rdd_no_jump", "did_no_panel", "did_absorbed", "treatment_constant"}
TAG = RAW["model"].split("/")[-1]


def parse(text):
    """Specification from the last json object of an answer, or None."""
    text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) or re.findall(r"(\{[^{}]*\"strategy\"[^{}]*\})", text, re.S)
    for b in reversed(blocks):
        try:
            o = json.loads(re.sub(r",\s*([}\]])", r"\1", b))
        except Exception:
            continue
        o = o.get("identification_output", o) if isinstance(o, dict) else {}
        if not isinstance(o, dict) or "strategy" not in o:
            continue
        lst = lambda v: [str(x) for x in (v if isinstance(v, list) else [v]) if x not in (None, "")] if v not in (None, "") else []
        one = lambda v: (str(v[0]) if v else None) if isinstance(v, list) else None if v in (None, "") else str(v)
        try:
            cut = o.get("cutoff")
            cut = float(cut[0] if isinstance(cut, list) and cut else cut) if cut not in (None, "", []) else None
        except (TypeError, ValueError):
            cut = None
        return dict(strategy=o["strategy"] if isinstance(o["strategy"], str) else None, causal_quantity=one(o.get("causal_quantity")), treatments=lst(o.get("treatments")), outcomes=lst(o.get("outcomes")),
                    controls=lst(o.get("controls")), instrument=lst(o.get("instrument")) or None, is_encouragement_design=o.get("is_encouragement_design") if isinstance(o.get("is_encouragement_design"), bool) else None,
                    running_variable=one(o.get("running_variable")), cutoff=cut, time_variable=one(o.get("time_variable")), group_variable=one(o.get("group_variable")))
    return None


def specs(k):
    r = RAW["rows"][k]
    return [s for s in (parse(t[0]) for t in r["sample"]) if s], {a: parse(r[a][0][0]) for a in ("greedy", "think") if a in r}


def prep(shard, n):
    d = CACHE / f"r108_{TAG}_{PART}"
    d.mkdir(parents=True, exist_ok=True)
    for k in sorted(KEYS, key=lambda k: os.path.getsize(CRB / Q[k]["data_path"]))[shard::n]:
        if (d / f"{k}.json").exists():
            continue
        cs, single = specs(k)
        al = cs + [s for s in single.values() if s]
        need = {c for s in al for v in s.values() for c in (v if isinstance(v, list) else [v]) if isinstance(c, str)}
        df = pd.read_csv(CRB / Q[k]["data_path"], low_memory=False, usecols=lambda c: c in need) if need else pd.DataFrame()
        pool, memo = sorted({c for s in cs for c in s["controls"]}), {}

        def f(s):
            key = json.dumps(s, sort_keys=True)
            if key not in memo:
                memo[key] = dict(viol=violations(s, df, pool), est=estimate(s, df), raw=raw_difference(s, df))
            return memo[key]
        json.dump(dict(cands=[f(s) for s in cs], **{a: f(s) for a, s in single.items() if s}), open(d / f"{k}.json", "w"))


def main(out=None):
    d, M, strat, info = CACHE / f"r108_{TAG}_{PART}", {}, [], dict(parsed=[], tokens=[], viol=[])
    for k in KEYS:
        cs, single = specs(k)
        p = json.load(open(d / f"{k}.json"))
        gold = json.load(open(CRB / Q[k]["identification_spec"]))
        strat.append(gold["strategy"])
        info["parsed"].append(len(cs))
        info["tokens"].append([sum(t[1] for t in RAW["rows"][k][a]) for a in ("sample", "greedy", "think") if a in RAW["rows"][k]])
        viol = [x["viol"] for x in p["cands"]]
        info["viol"].append(np.mean([bool(a or b) for a, b in viol]) if viol else 0)
        row = []
        for s, x in zip(cs, p["cands"]):
            e = ev.evaluate_identification(gold, s)
            row.append((e["identification_spec_correct"], e["strategy_correct"], in_ci(k, x["est"][0]), e["identification_spec_correct"] * in_ci(k, x["est"][0]), in_ci(k, x["raw"])))
        row = np.array(row, float) if row else np.zeros((1, 5))
        only = lambda keep: [([a for a in v[0] if (a in STAT) == keep], [b for b in v[1] if (b in STAT) == keep]) for v in viol]
        pick = dict(V=[0], C=[0], D=[0], K=[0], static=[0], stat=[0], P=[0], R=[0])
        if cs:
            pick = dict(V=[select(cs, how="V")], C=[select(cs, how="C")], D=[select(cs, viol, "D")], K=[select(cs, viol, "K")], static=[select(cs, only(False), "D")], stat=[select(cs, only(True), "D")],
                        P=placebo(cs, viol), R=list(range(len(cs))))
        for h, i in pick.items():
            M.setdefault(h, []).append(row[np.array(i)].mean(0))
        M.setdefault("oracle", []).append(row.max(0))
        for a in ("greedy", "think"):
            if a in RAW["rows"][k]:
                s = single.get(a)
                e = ev.evaluate_identification(gold, s) if s else None
                M.setdefault(a, []).append(np.array((e["identification_spec_correct"], e["strategy_correct"], in_ci(k, p[a]["est"][0]), e["identification_spec_correct"] * in_ci(k, p[a]["est"][0]), in_ci(k, p[a]["raw"])), float) if s else np.zeros(5))
    M, strat, cl = {h: np.array(v) for h, v in M.items()}, np.array(strat), np.array([cluster(k) for k in KEYS])
    print(f"== {RAW['model']} {PART}: {len(KEYS)} items, {len(set(cl))} clusters; parsed {np.mean(info['parsed']):.2f} of 8; tokens per item (sample, greedy, think) {np.mean(info['tokens'], 0).round()}; candidates with a violation {np.mean(info['viol']):.2f}")
    print("   full specification / strategy / in gold CI / both / raw difference in CI")
    for h, a in M.items():
        print(f"  {h:7s}", " ".join(f"{100 * x:5.1f}" for x in a.mean(0)), " | ", {s[:11]: f"{a[strat == s, 0].sum():.1f}/{(strat == s).sum()}" for s in sorted(set(strat))})
    pairs = [("D", "V"), ("D", "static"), ("D", "P"), ("D", "greedy"), ("K", "V"), ("stat", "V"), ("static", "V"), ("C", "V")] + ([("D", "think")] if "think" in M else [])
    res = {f"{a}-{b}": dict(spec=boot(M[a][:, 0] - M[b][:, 0], cl), both=boot(M[a][:, 3] - M[b][:, 3], cl), wins=int((M[a][:, 0] > M[b][:, 0]).sum()), losses=int((M[a][:, 0] < M[b][:, 0]).sum())) for a, b in pairs}
    ni = cl != "ihdp"
    res["D-V without IHDP"] = dict(spec=boot((M["D"] - M["V"])[ni, 0], cl[ni]))
    for a, b in res.items():
        print("  ", a, {x: [float(z) for z in y] if isinstance(y, list) else y for x, y in b.items()})
    print("   always zero in gold CI", round(100 * np.mean([in_ci(k, 0.0) for k in KEYS]), 1))
    if out:
        json.dump(dict(model=RAW["model"], part=PART, n=len(KEYS), means={h: [round(100 * float(x), 1) for x in a.mean(0)] for h, a in M.items()}, diffs=res,
                       per_item={h: dict(zip(KEYS, a[:, 0].tolist())) for h, a in M.items()}), open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    prep(int(sys.argv[5]), int(sys.argv[6])) if STEP == "prepare" else main(sys.argv[5] if len(sys.argv) > 5 else None)
