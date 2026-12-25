"""Gate 3c (REVIEW.md): is the choice of the study design worth training? CPU only, saved candidates and labels.
Usage: python3 tools/case_study/gate3c.py CRB_DIR CAUSCI_DIR [blind]   (blind: prints the texts of G3c-3 without label or model answers)"""
import collections, gzip, json, re, sys
import numpy as np
sys.path[:0] = ["/home/user/DA", "/home/user/DA/tools/case_study"]
import crb_common as C
from hgcd.specselect import select
src = open("/home/user/DA/tools/case_study/r108_score.py").read(); exec(src[src.index("def parse(text)"):src.index("def specs(k)")])
root, Q, G, ev = C.load(sys.argv[1]); bad = set(C.unscorable(G, ev)); rng = np.random.default_rng(3); K = sorted((k for k in G if k not in bad), key=int); gold = {k: G[k]["strategy"] for k in K}
raw = {m: json.load(gzip.open(f"/home/user/DA/results/crb_candidates/r108_{m}.json.gz", "rt"))["rows"] for m in ("qwen3_8b", "llama31_8b")}; dev = [k for k in K if raw["qwen3_8b"][k]["part"] == "dev"]; test = [k for k in K if k not in dev]; paper = {k: C.paper_of(Q[k]) for k in K}
def ci(v, k):
    v = np.asarray(v, float); _, c = np.unique([paper[i] for i in k], return_inverse=True); a, n = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(a), (4000, len(a))); b = a[i].sum(1) / n[i].sum(1); return f"{100*v.mean():.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
right = lambda k, s: bool(s) and ev.evaluate_identification(G[k], s)["strategy_correct"]
full = lambda k, s: bool(s) and bool(ev.evaluate_identification(G[k], s)["identification_spec_correct"])
text = {k: open(root / Q[k]["metadata_path"], errors="replace").read() for k in K}; ask = {k: Q[k]["causal_question"] for k in K}
def rule(k):
    t = (ask[k] + " " + text[k]).lower()
    if re.search(r"cut-?off|threshold|discontinuit|running variable|margin of (victory|win)|vote margin|bandwidth|just (above|below)|barely|narrowly|eligibility score|forcing variable", t): return "Regression Discontinuity"
    if re.search(r"instrument|lottery|encourage|randomly assigned to be offered|exogenous (variation|shock)|draft|distance to|compliers?|two-stage|2sls", t): return "Instrumental Variable"
    if re.search(r"before and after|difference-in-differences|\bpanel\b|\bpre-|\bpost\b|each year|per year|year of observation|relative to .*(before|after)|over time|adopt|reform|\byear\b", t): return "Difference-in-Differences"
    return "Conditional Exogeneity"
if __name__ == "__main__":
    P = {}; print("n", len(K), "dev", len(dev), "test", len(test), collections.Counter(gold.values()))
    for m, R in raw.items():
        a, b, f, o = {}, {}, {}, {}
        for k in K:
            cs = [s for s in (parse(t[0]) for t in R[k]["sample"]) if s]; s = cs[select(cs, how="V")] if cs else None; r = [x for x in cs if right(k, x)]
            a[k], f[k] = right(k, s), full(k, s); o[k] = full(k, r[select(r, how="V")]) if r else False; b[k] = bool(r); P[m, k] = s["strategy"] if s else None
        P[m] = a; print(f"\nG3c-1 {m}: design right {ci([a[k] for k in K], K)} (dev {100*np.mean([a[k] for k in dev]):.1f}, other 124 {100*np.mean([a[k] for k in test]):.1f}) | some candidate has it {100*np.mean(list(b.values())):.1f} | full {ci([f[k] for k in K], K)} | full with the right design kept {ci([o[k] for k in K], K)} | GAIN {ci([o[k] - f[k] for k in K], K)}")
        t = collections.Counter((gold[k][:12], str(P[m, k])[:12]) for k in K); print("  label, answer:", dict(sorted(t.items())))
    from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import make_pipeline
    T = lambda I: [ask[k] + " " + text[k] for k in I]; c = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"), LogisticRegression(C=10, class_weight="balanced", max_iter=2000)).fit(T(dev), [gold[k] for k in dev]); top = collections.Counter(gold[k] for k in dev).most_common(1)[0][0]
    ok = lambda k, s: right(k, dict(G[k], strategy=s)); B = {"most frequent class": [ok(k, top) for k in test], "keyword rule": [ok(k, rule(k)) for k in test], "bag of words": [ok(k, s) for k, s in zip(test, c.predict(T(test)))]}
    print("\nG3c-2 on the 124: keyword rule on dev", round(100 * np.mean([ok(k, rule(k)) for k in dev]), 1)); [print(f"  {n}: {ci(v, test)}") for n, v in B.items()]; best = max(100 * np.mean(v) for v in B.values()); mod = max(100 * np.mean([P[m][k] for k in test]) for m in raw); print(f"  best cheap {best:.1f}, better model {mod:.1f}; met: {best <= 80 and best <= mod + 5}")
    W = [k for k in K if not any(P[m][k] for m in raw)]; S = sorted(np.random.default_rng(316).choice(W, 15, replace=False), key=int); print("\nG3c-3: both models wrong on", len(W), "| sample", S)
    J = json.load(open(sys.argv[2] + "/data/metadata_json/real_input.json")); json.dump(S, open("/tmp/claude-0/s/820112132341/scratchpad/g3c_blind.json", "w")); print("\nG3c-4 items", len(J), type(J), (J[0] if isinstance(J, list) else next(iter(J.items()))).__repr__()[:1500])
