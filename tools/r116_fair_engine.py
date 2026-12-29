"""Post hoc, saved outputs only: the engine is given exactly what the trained model wrote down (graph, hidden variables, numbers, question), so both sides share one reader and only the reasoning differs.
Usage: python3 tools/r116_fair_engine.py items_cladder.csv.gz [...]"""
import re, sys; sys.path[:0] = ["."]
import networkx as nx, numpy as np, pandas as pd
import hgcd.alltrace as A
F = frozenset
def head(t):
    m = re.search(r"^Let (.*)\.$", t, re.M); order = [p.split(" = ")[0] for p in m[1].split("; ")]; g = nx.DiGraph(); g.add_nodes_from(order)
    for l in t.split("States:")[0].split("\n")[1:]:
        if " -> " in l: a, b = l.split(" -> "); g.add_edges_from((a.split()[-1], c.split()[-1]) for c in b.rstrip(".").split(", "))
    h = re.search(r"^Unobserved: (.*)\.$", t, re.M); T = {}
    for e, c, p in re.findall(r"^P\((\w+)(?: \| ([^)]*))?\) = ([\d.]+)$", t.split("Asked:")[0], re.M): T[e, F((a.split("=")[0], int(a.split("=")[1])) for a in c.split(", ") if a)] = float(p)
    return order, g, tuple(h[1].split(", ")) if h else (), T, re.search(r"^Asked: (.*)$", t, re.M)[1]
def rename(t):
    """The same reading with the naming scheme of the examples. Only names change, no edge or number: the outcome that the model calls V8 (or lists twice) becomes Y, an arrow end written without its code gets it, a variable that appears only in an arrow gets a free code."""
    m = re.search(r"^Let (.*?)\.?$", t, re.M); H = [p.split(" = ", 1) for p in m[1].split("; ") if " = " in p]; H = [(c.strip(), re.sub(r"\s*\(.*\)$", "", n.strip())) for c, n in H]; ask = re.search(r"^Asked: (.*)$", t, re.M)[1]
    y = next((n for c, n in H if c == "Y"), None); k = re.search(r"effect of X on (V\d+)", ask); old = [c for c, n in H if c != "Y" and (n == y or (y is None and k and c == k[1]))]
    for c in old: t = re.sub(rf"\b{c}\b", "Y", t)
    H = {("Y" if c in old else c): n for c, n in H}; code = {n: c for c, n in H.items()}; pre, _, post = t.partition("States:"); L = []
    def end(x):
        x = x.strip()
        if x.split()[-1] in H: return x
        n = x if x in code else " ".join(x.split()[:-1]) if " ".join(x.split()[:-1]) in code else x
        if n not in code: c = next(f"V{i}" for i in range(1, 99) if f"V{i}" not in H); H[c] = n; code[n] = c
        return f"{n} {code[n]}"
    for l in pre.split("\n"):
        if " -> " in l: a, b = l.split(" -> ", 1); L.append(end(a) + " -> " + ", ".join(end(c) for c in b.rstrip(".").split(", ")))
    return "Let " + "; ".join(f"{c} = {n}" for c, n in H.items()) + ".\n" + "\n".join(L) + "\nStates:" + post
def solve(q, t, strict=False):
    try: return solve_strict(q, t)
    except Exception:
        if strict: raise
        return solve_strict(q, rename(re.sub(r"[ \t]+$", "", t, flags=re.M)))
def solve_strict(q, t):
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)      # markdown line breaks (two spaces) are not content
    order, g, hid, T, ask = head(t); de = nx.descendants(g, "X"); w = re.search(r"is it (above|below)", ask); up = w[1] == "above" if w else "above" in ask      # the first statement counts; text invented after it is not the question
    yn = lambda v, c=0: "yes" if (v > c) == up else "no"
    num = lambda k: float(re.search(r"^" + re.escape(k) + r" = ([\d.]+)$", t, re.M)[1])
    if q in ("ate", "ett", "nde", "nie"):
        _, r, z = A.identify(q, g, order, T, hid); return yn(A.compute(q, r, z, T, []))
    if q == "marginal": p = T["X", F()]; return yn(p * T["Y", F({("X", 1)})] + (1 - p) * T["Y", F({("X", 0)})], .5)
    if q == "correlation":
        p = num("P(X)"); d = num("P(X=1, Y)") / p - num("P(X=0, Y)") / (1 - p); return yn(-d if "P(Y | X=0) - P(Y | X=1)" in ask else d)
    if q == "exp_away": z = re.search(r"among (\w+)=1", ask)[1]; return yn(T["Y", F({("X", 1), (z, 1)})] - T["Y", F({("X", 0), (z, 1)})])
    if q == "collider_bias": return "yes" if ("Y" in de) != ("not" in ask) else "no"
    if q == "det-counterfactual":
        val = {a: int(b) for a, b in re.findall(r"(\w+) = ([01])", (re.search(r"^Observed: (.*)$", t, re.M) or ["", ""])[1])}; m = re.search(r"X set to ([01]), is Y ([01])", ask); val["X"] = int(m[1])
        eq = dict(e.split(" = ") for e in re.search(r"^Equations: (.*)\.$", t, re.M)[1].split("; "))
        for v in nx.topological_sort(g):
            if v in eq and v != "X":
                e = eq[v]; assert re.fullmatch(r"(?:\w+|[() ])+", e); val[v] = int(bool(ev(re.findall(r"\w+|[()]", e), val)))
        return "yes" if val["Y"] == int(m[2]) else "no"
    raise ValueError(q)
def ev(k, val):
    def atom():
        w = k.pop(0)
        if w == "not": return not atom()
        if w == "(": r = expr(); assert k.pop(0) == ")"; return r
        return bool(val[w])
    def expr():
        r = atom()
        while k and k[0] in ("and", "or"): o = k.pop(0); b = atom(); r = (r and b) if o == "and" else (r or b)
        return r
    return expr()
if __name__ == "__main__":
    rng = np.random.default_rng(7); bad = {}
    for f in sys.argv[1:]:
        x = pd.read_csv(f); x["story"] = x.key.astype(str); r = []
        for i in x.itertuples():
            if i.qtype == "backadj": r.append("skip"); continue
            try: r.append(solve(i.qtype, str(i.raw)))
            except Exception as e: r.append(None); bad.setdefault((i.qtype, repr(e)[:60]), []).append(str(i.raw))
        x["eng"] = r; x = x[x.eng != "skip"]; m = x.eng.notna(); x["eok"] = x.eng == x.gold; x["same"] = x.eng == x.pred
        s = pd.read_csv("results/cladder4/confirm_llama/items.csv").drop_duplicates("id").set_index("id"); s.index = s.index.astype(str); c = pd.factorize(x.story.map(s.story_id))[0]
        def ci(v): v = np.asarray(v, float); a, n = np.bincount(c, v), np.bincount(c); i = rng.integers(0, len(a), (4000, len(a))); b = a[i].sum(1) / n[i].sum(1); return f"{100*v.mean():+.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}]"
        print(f"\n{f}\n  without backadj n {len(x)} | engine could run {m.sum()} | model {100*x.ok.mean():.1f} | engine on the same written graph and numbers {100*x.eok.mean():.1f} | model minus engine {ci(x.ok.astype(float) - x.eok)} | where the engine runs: model {100*x.ok[m].mean():.1f} engine {100*x.eok[m].mean():.1f} same answer {100*x.same[m].mean():.1f}")
        print(x.groupby("qtype").agg(n=("ok", "size"), runs=("eng", lambda v: v.notna().sum()), model=("ok", "mean"), engine=("eok", "mean"), same=("same", "mean")).round(3).T.to_string())
    for k, v in sorted(bad.items(), key=lambda t: -len(t[1]))[:8]: print("\nFAIL", k, len(v)); print(v[0][:700] if len(v) > 3 else "")
