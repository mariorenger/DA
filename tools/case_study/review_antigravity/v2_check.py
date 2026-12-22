"""Check of the v2 pilots of origin/antigravity/research 4a30293 (read only, 47 development items).

    R107_CACHE=... python3 tools/case_study/review_antigravity/v2_check.py CRB_DIR DIR_WITH_THEIR_RESULTS
"""
import sys
from collections import Counter
from pathlib import Path
A2 = Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r107_select import *  # noqa
CLEAN = lambda s: {a: b for a, b in (s or {}).items() if a not in ("effect_estimate", "standard_error", "_variable_roles")}
full = lambda k, s: float(ev.evaluate_identification(json.load(open(CRB / Q[k]["identification_spec"])), s)["identification_spec_correct"]) if s else 0.0
for m in MODELS:
    R = {str(r["index"]): r for r in map(json.loads, gzip.open(A2 / m / "raw_candidates.jsonl.gz", "rt"))}
    keys = sorted(R, key=int); cl = np.array([cluster(k) for k in keys]); ni = cl != "ihdp"
    au = json.load(open(A2 / m / "epistemic_audit.json"))["arms"]
    arms = ["B1_pot", "B2_pot_sc", "B3_react", "M1_bayesfalsify", "M2_bayesfalsify_cvrp"]
    P = {a: [R[k]["arms"].get(a, {}).get("pred") for k in keys] for a in arms}
    P["M1 first answer"] = [next((c["spec"] for c in R[k]["raw_candidates"] if c["arm"] == "M1_prop_0"), None) for k in keys]
    F = {a: np.array([full(k, s) for k, s in zip(keys, v)]) for a, v in P.items()}
    raw, code = {}, {}
    f = CACHE / f"v2raw_{m}.json"; memo = json.load(open(f)) if f.exists() else {}
    for i, k in enumerate(keys):
        need = {c for a in P for v in (P[a][i] or {}).values() for c in (v if isinstance(v, list) else [v]) if isinstance(c, str)}
        if k not in memo:
            df = pd.read_csv(CRB / Q[k]["data_path"], low_memory=False, usecols=lambda c: c in need) if need else pd.DataFrame()
            memo[k] = {a: raw_difference({**dict(strategy=None, causal_quantity=None, treatments=[], outcomes=[], controls=[]), **CLEAN(P[a][i])}, df) if P[a][i] else None for a in P}
            json.dump(memo, open(f, "w"), default=float)
    print(f"\n== {m}: {len(keys)} items, {len(set(cl))} clusters, IHDP items {int((~ni).sum())}; always zero in CI {100*np.mean([in_ci(k,0.0) for k in keys]):.1f}")
    for a in P:
        rw = np.mean([in_ci(k, memo[k][a]) for k in keys]); q = au.get(a, {})
        lc = np.array([in_ci(k, (s or {}).get("effect_estimate")) for k, s in zip(keys, P[a])])
        print(f"  {a:22s} full {100*F[a].mean():5.1f} | code in CI {100*lc.mean():5.1f} | theirs orth {q.get('orth_within_ci_pct')} hybrid {q.get('hybrid_within_ci_pct')} | raw difference in CI {100*rw:5.1f} | full and code {100*(F[a]*lc).mean():5.1f}")
    M = F["M1_bayesfalsify"]
    for a in P:
        if a != "M1_bayesfalsify":
            d = M - F[a]; print(f"  M1 - {a:22s} {boot(d, cl)} wins {int((d>0).sum())} losses {int((d<0).sum())} | without IHDP {boot(d[ni], cl[ni])}")
    mine = json.load(open(ROOT / f"results/reader/r108_dev_{m}.json"))["per_item"]
    for h in ("greedy", "V", "D"):
        x = np.array([mine[h][k] for k in keys]); d = M - x
        print(f"  Round 108 {h:7s} {100*x.mean():5.1f} | M1 minus it {boot(d, cl)}")
    print("  changed by falsification:", sum(CLEAN(a) != CLEAN(b) for a, b in zip(P["M1_bayesfalsify"], P["M1 first answer"])), "specifications of", len(keys), "| revised", sum(bool(R[k]["arms"]["M1_bayesfalsify"].get("revised")) for k in keys))
    gs = [json.load(open(CRB / Q[k]["identification_spec"]))["strategy"][:12] for k in keys]
    for a in ("B1_pot", "B3_react", "M1_bayesfalsify"): print("   ", a, {s: f"{F[a][np.array(gs)==s].sum():.0f}/{gs.count(s)}" for s in sorted(set(gs))})
    prs = [json.loads(l) for l in gzip.open(A2 / m / "fdpo_pairs.jsonl.gz", "rt") if l.strip()]
    print("  saved F-DPO pairs", len(prs), "items", len({p["index"] for p in prs}))
    # pairs across strategies, rebuilt with their rule (chosen >= -1.5, margin >= 1.5)
    allp = []
    for k in keys:
        sc = sorted([c for c in R[k]["raw_candidates"] if "log_likelihood" in c and c.get("text")], key=lambda c: -c["log_likelihood"])
        if len(sc) > 1 and sc[0]["log_likelihood"] >= -1.5:
            allp += [(k, sc[0]["spec"], n["spec"], n.get("flags", [])) for n in sc[1:] if sc[0]["log_likelihood"] - n["log_likelihood"] >= 1.5 and n["text"].strip() != sc[0]["text"].strip()]
    y = [(full(k, a), full(k, b)) for k, a, b, _ in allp]
    print("  rebuilt pairs", len(allp), "items", len({p[0] for p in allp}), "| full correct chosen, rejected", sum(a for a, _ in y), sum(b for _, b in y), "| strictly better on full", sum(a > b for a, b in y), "| rejected without a valid strategy", sum(not p[2].get("strategy") for p in allp))
    print("   reasons", Counter((p[3][0].split(":")[0][:60] if p[3] else "none") for p in allp).most_common(8))
