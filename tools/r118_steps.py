"""Three steps on saved outputs of the twin questions: read (names, edges, numbers), choose (formula right), compute (the arithmetic of the formula the model itself chose).
Every written step is judged against the stated question, compute against the formula the model wrote. CPU only. Usage: python3 tools/r118_steps.py [items.csv.gz ...]"""
import gzip, json, os, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, stage3_runs as S3
R = [json.loads(l) for f in ("r117", "r126") for l in gzip.open(f"results/synth/twin_sealed_{f}.jsonl.gz", "rt")]; Q = {p["id"] + k: p[k] for p in R for k in "ab"}
def names(t): m = re.search(r"^Let (.*)\.$", t, re.M); return dict(p.split(" = ", 1)[::-1] for p in m[1].split("; ") if " = " in p) if m else {}
def edges(t):                    # by the names of the question, so that another numbering is not an error
    E = set()
    for l in t.split("States:")[0].split("\n")[1:]:
        if " -> " in l:
            a, b = l.split(" -> ", 1); E |= {(" ".join(a.split()[:-1]), " ".join(c.split()[:-1])) for c in b.rstrip(".").split(", ")}
    return E
def numbers(t):
    back = {b: a for a, b in names(t).items()}; f = lambda s: re.sub(r"V\d+", lambda m: back.get(m[0], m[0]), s); T = {}
    for e, c, p in re.findall(r"^P\((\w+)(?: \| ([^)]*))?\) = ([\d.]+)$", t.split("Asked:")[0], re.M): T[f(e), frozenset(f(c).split(", ")) if c else frozenset()] = float(p)
    return T
def formula(t):
    m = re.findall(r"(?:^|(?<=\. ))Use (.*)$", t, re.M)
    if not m: return None
    s = m[-1]; w = re.match(r"the sum over (V\d+)", s)
    if w: return ("adjust-treated" if re.match(r"the sum over V\d+ of P\(V\d+ \| X=1\)", s) else "adjust"), {b: a for a, b in names(t).items()}.get(w[1], w[1])
    return ("raw", None) if s.startswith("P(Y | X=1) - P(Y | X=0)") else ("other", s)
def value(t, f, gold):           # value of the formula the model chose, on the stated numbers
    T = numbers(gold)
    try:
        if f[0] == "raw": return T["Y", frozenset({"X=1"})] - T["Y", frozenset({"X=0"})]
        p = T[f[1], frozenset({"X=1"} if f[0] == "adjust-treated" else ())]; d = [T["Y", frozenset({"X=1", f"{f[1]}={z}"})] - T["Y", frozenset({"X=0", f"{f[1]}={z}"})] for z in (0, 1)]; return (1 - p) * d[0] + p * d[1]
    except KeyError: return None
def rows(path):
    x = pd.read_csv(path); o = []
    for r in x.itertuples():
        q = Q[r.key]; t, g = re.sub(r"[ \t]+$", "", str(r.raw), flags=re.M), q["direct"]; f, gf = formula(t), formula(g); up = "above 0" in g.split("Asked:")[1].split("\n")[0]
        v = value(t, f, g) if f and f[0] != "other" else None; said = None if v is None else ("yes" if (v > 0) == up else "no")
        o.append(dict(id=r.key[:-1], ok=bool(r.ok), graph=edges(t) == edges(g), num=numbers(t) == numbers(g), has=f is not None, choose=f == gf, parsed=bool(edges(t)) and bool(numbers(t)) and f is not None and f[0] != "other", comp=None if said is None else said == r.pred, raw=f == ("raw", None)))
    return pd.DataFrame(o)
def ci(v, c):
    rng = np.random.default_rng(7); v = np.asarray(v, float); c = pd.factorize(c)[0]; a, n = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(a), (4000, len(a))); b = a[i].sum(1) / np.maximum(n[i].sum(1), 1); return f"{100*v.mean():5.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
def show(n, d):
    rd = d.graph & d.num; c = d[d.comp.notna()]
    print(f"{n:20s}{ci(d.graph,d.id):>20s}{ci(d.num,d.id):>20s}{ci(d.choose[rd],d.id[rd]):>20s} ({rd.sum()}){ci(c.comp.astype(bool),c.id):>20s} ({len(c)}){ci(d.ok,d.id):>20s}  {100*d.groupby(['run', 'id']).ok.all().mean():.0f}")
def extra(files):                # any saved run on the same questions, e.g. icl_direct of Round 118; an answer whose steps cannot be read is counted as unread, not as wrong
    for f in files:
        d = rows(f); r = d[d.parsed]; rd = r.graph & r.num; c = r[r.comp.notna()]; e = lambda v, i: ci(v, i) if len(v) else "-"
        print(f"{f}\n  all three steps readable {100 * d.parsed.mean():.1f}% of {len(d)}; among these graph right {e(r.graph, r.id)}, numbers right {e(r.num, r.id)}, formula given both right {e(r.choose[rd], r.id[rd])} (n {rd.sum()}), arithmetic {e(c.comp.astype(bool), c.id)} (n {len(c)}); states a formula {100 * d.has.mean():.1f}%")
if __name__ == "__main__":
    if sys.argv[1:]: extra(sys.argv[1:]); sys.exit()
    w = S3.which(); A = [("direct", (0,))] * (w == "old") + [("direct3", S3.RUNS["direct3"]), ("local", S3.RUNS["local"])]; SETS = ("main", "hard") if w == "old" else ("sealed_main", "sealed_hard", "main", "hard")
    for s in SETS:
        print(f"\n{s}, 200 questions of 100 pairs, {w} runs"); print(f"{'':20s}{'graph right':>20s}{'numbers right':>20s}{'formula | read right':>24s}{'arith | own formula':>24s}{'answer':>20s}  pair")
        for m in ("q3", "llama"):
            for a, S in A:
                T = []
                for i in S:
                    f = S3.path(m, a, i, s) if a != "direct" else f"results/r117/alltrace_s117_{m}_direct/items_{s}.csv.gz"
                    if not os.path.exists(f): print(m, a, i, "missing"); continue
                    d = rows(f).assign(run=i); T.append(d); show(f"{m} {a}" + (f" s{i}" if len(S) > 1 else ""), d)
                    if a != "local": w_ = d[~d.ok]; print(f"{'':20s}wrong answers {len(w_)}: graph wrong {int((~w_.graph).sum())}, graph right but formula wrong {int((w_.graph & ~w_.choose).sum())}, both right {int((w_.graph & w_.choose).sum())}; states no formula {int((~w_.has).sum())}")
                if len(T) > 1: show(f"{m} {a} all", pd.concat(T, ignore_index=True))      # all runs together, bootstrap by pair
