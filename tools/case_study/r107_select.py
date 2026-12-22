"""Round 107: selection of a specification among the saved candidates of 47 CRB development items (CPU, no generation).

    python3 tools/case_study/r107_select.py CRB_DIR prepare SHARD N   (data checks and estimates per item, cached outside the repo)
    python3 tools/case_study/r107_select.py CRB_DIR score             (selectors, scorer of the benchmark, bootstrap)
Candidates: results/crb_candidates/*_dev47.jsonl.gz, copied from origin/antigravity/research a505dfd (results/ecav/pilot_*).
"""
import gzip, json, os, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hgcd.specselect import estimate, placebo, raw_difference, select, violations  # noqa: E402

warnings.filterwarnings("ignore")
CRB, MODELS = Path(sys.argv[1]), ("qwen3_8b", "llama31_8b")
CACHE = Path(os.environ.get("R107_CACHE", "/tmp/r107_cache"))
sys.path.insert(0, str(CRB / "evaluation_scripts"))
import evaluate_result as ev  # noqa: E402

Q = json.load(open(CRB / "causal_queries.json"))
PLAIN = ("B1_pot_init", "B2_pot_sc_0", "B2_pot_sc_1", "B2_pot_sc_2")


def candidates(m):
    out = {}
    for line in gzip.open(ROOT / f"results/crb_candidates/{m}_dev47.jsonl.gz", "rt"):
        r = json.loads(line)
        out[str(r["index"])] = [dict(c["spec"], _arm=c["arm"]) for c in r["raw_candidates"] if c.get("spec")]
    return out


def prepare(shard, n):
    CACHE.mkdir(parents=True, exist_ok=True)
    cand = {m: candidates(m) for m in MODELS}
    for k in sorted(cand[MODELS[0]], key=lambda k: os.path.getsize(CRB / Q[k]["data_path"]))[shard::n]:
        need = {c for m in MODELS for s in cand[m][k] for v in s.values() for c in (v if isinstance(v, list) else [v]) if isinstance(c, str)}
        df = pd.read_csv(CRB / Q[k]["data_path"], low_memory=False, usecols=lambda c: c in need) if need else pd.DataFrame()
        out, memo = {}, {}
        for m in MODELS:
            pool = sorted({c for s in cand[m][k] for c in s.get("controls") or []})
            out[m] = []
            for s in cand[m][k]:
                key = json.dumps([{a: b for a, b in s.items() if a not in ("_arm", "effect_estimate", "standard_error")}, pool], sort_keys=True, default=str)
                if key not in memo:
                    memo[key] = dict(viol=violations(s, df, pool), est=estimate(s, df), raw=raw_difference(s, df))
                out[m].append(memo[key])
        json.dump(out, open(CACHE / f"{k}.json", "w"))


def in_ci(k, eff):
    if eff is None or not np.isfinite(eff):
        return 0.0
    g, se = Q[k]["effect"], Q[k]["standard_error"]
    e = ev.maybe_rescale_prediction(eff, None, g, ev.DEFAULT_SCALE_FACTORS, ev.DEFAULT_SCALE_MIN_IMPROVEMENT)[0]
    return float(bool(ev.evaluate_estimation(e, None, g, se)["estimate_within_solution_ci"]))


def cluster(k):
    p = "/".join(Path(Q[k]["identification_spec"]).parts[1:4])
    return "ihdp" if "ihdp" in p else p


def boot(d, cl, B=5000):
    rng = np.random.default_rng(0)
    G = [d[cl == c] for c in np.unique(cl)]
    s = [np.concatenate([G[i] for i in rng.integers(0, len(G), len(G))]).mean() for _ in range(B)]
    return [round(100 * x, 1) for x in (d.mean(), *np.quantile(s, [0.025, 0.975]))]


def score():
    res = {}
    for m in MODELS:
        cand = candidates(m)
        keys = sorted(cand, key=int)
        prep = {k: json.load(open(CACHE / f"{k}.json"))[m] for k in keys}
        cl = np.array([cluster(k) for k in keys])
        for pool in ("all", "plain"):
            M, W = {}, {}
            for k in keys:
                gold = json.load(open(CRB / Q[k]["identification_spec"]))
                ix = [i for i, c in enumerate(cand[k]) if pool == "all" or c["_arm"] in PLAIN]
                order = sorted(ix, key=lambda i: (cand[k][i]["_arm"] != "B1_pot_init", i))                  # the first answer of the plain prompt comes first
                cs, pr = [cand[k][i] for i in order], [prep[k][i] for i in order]
                idm = [ev.evaluate_identification(gold, c) for c in cs]
                y = np.array([e["identification_spec_correct"] for e in idm], float)
                st = np.array([e["strategy_correct"] for e in idm], float)
                ci = np.array([in_ci(k, p["est"][0]) for p in pr])
                raw = np.array([in_ci(k, p["raw"]) for p in pr])
                viol = [p["viol"] for p in pr]
                sel = {"first": [0], "V": [select(cs, how="V")], "C": [select(cs, how="C")], "R": list(range(len(cs)))}
                if cs:
                    sel.update({h: [select(cs, viol, h)] for h in "DGK"}, P=placebo(cs, viol))
                for h in ("first", "V", "C", "D", "G", "K", "P", "R", "oracle"):
                    M.setdefault(h, [])
                    if not cs:
                        M[h].append((0, 0, 0, 0, 0))
                    elif h == "oracle":
                        M[h].append((y.max(), st.max(), ci.max(), (y * ci).max(), raw.max()))
                    else:
                        i = np.array(sel[h])
                        M[h].append((y[i].mean(), st[i].mean(), ci[i].mean(), (y * ci)[i].mean(), raw[i].mean()))
                for h in "VCD":
                    if cs:
                        W.setdefault(h, {})[k] = (cs[sel[h][0]]["_arm"], cs[sel[h][0]].get("strategy"), gold["strategy"], int(y[sel[h][0]]), viol[sel[h][0]])
            A = {h: np.array(v, float) for h, v in M.items()}
            print(f"\n== {m}, pool {pool}: full specification / strategy / in gold CI / both / raw difference in CI")
            for h, a in A.items():
                print(f"  {h:7s}", " ".join(f"{100 * x:5.1f}" for x in a.mean(0)))
            d = {f"{a}-{b}": dict(spec=boot(A[a][:, 0] - A[b][:, 0], cl), both=boot(A[a][:, 3] - A[b][:, 3], cl)) for a, b in (("D", "V"), ("C", "V"), ("D", "C"), ("D", "P"), ("D", "G"), ("D", "first"))}
            for a, b in d.items():
                print("  ", a, b)
            res[f"{m}|{pool}"] = dict(means={h: [round(100 * x, 1) for x in a.mean(0)] for h, a in A.items()}, diffs=d, chosen=W,
                                      zero_in_ci=round(100 * np.mean([in_ci(k, 0.0) for k in keys]), 1), clusters=len(set(cl)))
        n = [len(prep[k]) for k in keys]
        bad = [np.mean([bool(p["viol"][0] or p["viol"][1]) for p in prep[k]]) for k in keys if prep[k]]
        mixed = sum(0 < b < 1 for b in bad)
        print(f"  {m}: candidates per item {np.mean(n):.1f}; share of candidates with a violation {np.mean(bad):.2f}; items where checks differ between candidates {mixed}; always zero in CI {res[m + '|all']['zero_in_ci']}")
    json.dump(res, open(ROOT / "results/reader/r107.json", "w"), indent=1)


if __name__ == "__main__":
    prepare(int(sys.argv[3]), int(sys.argv[4])) if sys.argv[2] == "prepare" else score()
