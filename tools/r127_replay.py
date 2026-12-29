"""Which written error produces the wrong formula? Post hoc, CPU only. The search of the generator is run again on what a `local` model wrote, with one part replaced at a time, and the formula it leads to gives the answer.
  as written    the tables of the model and its own descendant verdicts, search run correctly
  desc fixed    the tables of the model, descendant verdicts taken from its own tables
  tables fixed  tables that follow from the edge lines of the model, descendant verdicts of the model
usage: python3 tools/r127_replay.py"""
import collections, glob, re, sys; sys.path[:0] = [".", "tools"]
import networkx as nx, numpy as np, pandas as pd
from hgcd.alltrace import search
from r118_steps import Q, formula, value
from r126_artifact import extra
import r127_first_fault as F
RUNS = [("Qwen3-8B", 0, "r117/alltrace_s117_q3_local"), ("Qwen3-8B", 1, "r123/alltrace_s123_q3_local_s1*"), ("Qwen3-8B", 2, "r123/alltrace_s123_q3_local_s2*"), ("Llama", 0, "r117/alltrace_s117_llama_local"), ("Llama", 1, "r123/alltrace_s123_llama_local_s1*"), ("Llama", 2, "r123/alltrace_s123_llama_local_s2*")]
def tab(t, w): return {p.split(": ")[0].strip(): [v.strip() for v in p.split(": ", 1)[1].split(",") if v.strip() != "none"] for p in re.search(rf"^{w}: (.*)$", t, re.M)[1].strip().rstrip(".").split("; ") if ": " in p}
def closure(ch):
    s, q = set(), list(ch.get("X", []))
    while q:
        v = q.pop()
        if v not in s: s.add(v); q += ch.get(v, [])
    return s
def said(t): return {m[1]: m[2] is None for m in re.finditer(r"^Adjusting for (V\d+): (not a descendant)?", t, re.M)}
def options(t): return [None if m == "nothing" else m for m in re.findall(r"(?<!-door )adjusting for (nothing|V\d+)", re.search(r"^Numbers allow: (.*)$", t, re.M)[1])]
def run(pa, ch, opts, desc):
    for z in opts:
        if z and desc(z): continue
        if not search(pa, ch, [(p, "up") for p in pa["X"]], "X", "Y", z, [], ""): return z or "nothing"
    return None
def one(r, S=None):
    t = re.sub(r"[ \t]+$", "", str(r.raw), flags=re.M); g = Q[r.key]["direct"]; k = F.fault(r)
    o = dict(id=r.key[:-1], key=r.key, ok=bool(r.ok), f=k, n=len({v for e in F.own(g) for v in e}))
    if k < 4: return o
    V = {v for e in F.own(t) for v in e} | set(re.findall(r"\b(?:X|Y|V\d+)\b", t)); C = dict(P=tab(t, "Parents"), C=tab(t, "Children")); w = {v: sorted(a for a, b in F.own(t) if b == v) for v in V}, {v: sorted(b for a, b in F.own(t) if a == v) for v in V}
    pa, ch = [collections.defaultdict(list, {v: x.get(v, []) for v in V}) for x in (C["P"], C["C"])]; s = said(t); opts = options(t); D, W = closure(ch), closure(w[1]); own = lambda T: (lambda z: s.get(z, z in T))
    m = formula(t); c = re.search(r"Use the sum over (V\d+)", t); mine = "nothing" if m and m[0] == "raw" else c[1] if c else None; gold = run(*w, opts, lambda z: z in W)
    o.update(mine=mine, gold=gold, own_tables=run(pa, ch, opts, own(D)), desc_fixed=run(pa, ch, opts, lambda z: z in D), tables_fixed=run(*w, opts, own(W)), false_neg=sum(not s[z] and z in W for z in s), true_desc=sum(z in W for z in s)); return o
def pair(d, good): return 100 * good.groupby([d.seed, d.id]).all().mean()
if __name__ == "__main__":
    A = []
    for m, s, p in RUNS:
        for k in ("main", "hard"):
            x = pd.read_csv(sorted(glob.glob(f"results/{p}/items_{k}.csv.gz"))[0]); x["ok"] = x.pred == x.gold; e = extra(x.raw).to_numpy(); d = pd.DataFrame([one(r) for r in x.itertuples()]); d["model"], d["seed"], d["set"], d["extra"] = m, s, k, e; A.append(d)
    A = pd.concat(A, ignore_index=True)
    for m, d in A[~A.extra].groupby("model"):
        s = d[d.f >= 4]; w = s[s.mine != s.gold]
        print(f"\n{m}: {len(d)} outputs, {len(s)} with a readable search, header right; formula not the right one in {len(w)}")
        for c in ("own_tables", "desc_fixed", "tables_fixed"): print(f"   replay {c:13s} gives the wrong formula of the model in {(w[c] == w.mine).sum():3d}, the right one in {(w[c] == w.gold).sum():3d} of {len(w)}; on all {len(s)} it is right in {100 * (s[c] == s.gold).mean():.1f}% (model {100 * (s.mine == s.gold).mean():.1f}%)")
        print("   a descendant called not a descendant:", int(s.false_neg.sum()), "of", int(s.true_desc.sum()), "true descendants examined; answer right with such an error", f"{100 * s.ok[s.false_neg > 0].mean():.1f}% (n {(s.false_neg > 0).sum()}), without {100 * s.ok[s.false_neg == 0].mean():.1f}%")
        full = d.groupby(["seed", "set", "id"]).filter(lambda g: len(g) == 2)
        for c in ("own_tables", "desc_fixed", "tables_fixed"):
            fix = np.where((full.f >= 4) & (full.mine != full.gold) & (full[c] == full.gold), True, full.ok); print(f"   ceiling, pairs right if the formula of {c} were used: " + "; ".join(f"{k} {100 * full.ok[full.set == k].groupby([full.seed, full.id]).all().mean():.1f} -> {100 * pd.Series(fix, full.index)[full.set == k].groupby([full.seed, full.id]).all().mean():.1f}" for k in ("main", "hard")), f"(n {len(full) // 2} pairs)")
