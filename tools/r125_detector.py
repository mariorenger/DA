"""Post hoc check of the number filter on the Round 125 pilot: does a much looser detector find right numbers that the registered one misses?
loose: any number anywhere in the solution, with or without a percent sign, sign ignored, within 0.012 of the size of the true effect. The floor is the same solutions against the true effects of the other back-door questions."""
import gzip, json, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np
NUM = re.compile(r"(?<![\w.])\d*\.?\d+")
def vals(t):
    v = np.array([float(x) for x in NUM.findall(t)]); return np.unique(np.concatenate([v, v / 100])) if len(v) else np.array([np.inf])
for m in ("llama", "q3"):
    Q = [q for q in map(json.loads, gzip.open(f"results/r125p/selfsample_s125_{m}/samples.jsonl.gz", "rt")) if q["rule"] == "back-door"]
    V = [[(vals(s["raw"]), s["pred"] == q["label"]) for s in q["samples"]] for q in Q]; T = [abs(q["truth"]) for q in Q]
    hit = lambda v, t: np.abs(v - t).min() <= .012
    A = np.array([[np.mean([ok and hit(v, t) for v, ok in vs]) for t in T] for vs in V]); n = len(Q); d = np.diag(A); off = (A.sum(1) - d) / (n - 1)
    B = np.array([[any(ok and hit(v, t) for v, ok in vs) for t in T] for vs in V], float); e = np.diag(B); eo = (B.sum(1) - e) / (n - 1)
    rng = np.random.default_rng(0); ci = lambda x: "[{:.1f}, {:.1f}]".format(*(100 * np.quantile(x[rng.integers(0, n, (10000, n))].mean(1), [.025, .975])))
    print(f"{m}: {n} back-door questions; solutions with right answer and a loose hit {100*d.mean():.1f}%, floor {100*off.mean():.1f}%, difference {100*(d-off).mean():.1f} {ci(d-off)}; questions with at least one {100*e.mean():.1f}%, floor {100*eo.mean():.1f}%, difference {100*(e-eo).mean():.1f} {ci(e-eo)}")
    C = np.array([[any(hit(v, t) for v, _ in vs) for t in T] for vs in V], float); c = np.diag(C); co = (C.sum(1) - c) / (n - 1); print(f"  the yes or no ignored: questions with at least one loose hit {100*c.mean():.1f}%, floor {100*co.mean():.1f}%, difference {100*(c-co).mean():.1f} {ci(c-co)}")
    N = [s for q in map(json.loads, gzip.open(f"results/r125p/selfsample_s125_{m}/samples.jsonl.gz", "rt")) for s in q["samples"] if s["pred"] is None]; F = [s for s in N if s["tokens"] < 1500]; print("  no parsed answer", len(N), "of which finished", len(F))
    for s in F[:: max(1, len(F) // 5)][:5]: print("     ...", repr(s["raw"][-170:]))
