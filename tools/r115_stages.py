"""Round 115, descriptive, saved outputs only: at which stage does the written derivation leave the right formula. The stages are judged against what the model itself wrote one stage before:
edges against the question, parent table against the written edges, chosen formula against the search run by program on the written parent table. Usage: python3 tools/r115_stages.py [DIR]"""
import re, sys; sys.path.insert(0, ".")
import networkx as nx, numpy as np, pandas as pd
import hgcd.alltrace as A
D = sys.argv[1] if len(sys.argv) > 1 else "results/alltrace_r115/alltrace_at_q3_local"
def names(t): m = re.search(r"^Let (.*)\.$", t, re.M); return dict(p.split(" = ") for p in m[1].split("; ")) if m else {}
def edges(t):
    E = set()
    for l in t.split("States:")[0].split("\n")[1:]:
        if " -> " in l: a, b = l.split(" -> "); E |= {(a.split()[-1], c.split()[-1]) for c in b.rstrip(".").split(", ")}
    return E
def par(t):
    m = re.search(r"^Parents: (.*)$", t, re.M)
    if not m: return None
    return {(u, v) for v, us in (p.split(": ") for p in m[1].rstrip(".").split("; ")) for u in us.split(",") if u != "none"}
def kids(t):
    m = re.search(r"^Children: (.*)$", t, re.M); return {(v, u) for v, us in (p.split(": ") for p in m[1].rstrip(".").split("; ")) for u in us.split(",") if u != "none"} if m else None
def options(t):
    m = re.search(r"^Numbers allow: (.*)\.$", t, re.M); r = []
    for o in (m[1].split("; ") if m else []): w = o.split(); r.append(("none", None) if o == "adjusting for nothing" else ("back-door", w[-1]) if o.startswith("adjusting") else (w[0], w[-1]))
    return r
def used(t):
    m = re.search(r"^Use (.*)$", t, re.M)
    if not m: return None
    s = m[1]
    if s.startswith("the sum over V"): return ("back-door", s.split()[3])
    if s.startswith("P(Y | X=1) - P(Y | X=0)"): return ("none", None)
    m = re.match(r"\(P\(Y \| (V\d+)=1", s)
    if m: return ("instrument", m[1])
    m = re.match(r"\(P\((V\d+) \|", s); return ("front-door", m[1]) if m else ("?", s)
def program(q, E, order, opts):
    g = nx.DiGraph(); g.add_nodes_from(order); g.add_edges_from(E); keep = A.allowed; A.allowed = lambda *a: opts
    try: _, r, z = A.identify(q, g, order, {})
    except Exception: return ("error", None)
    finally: A.allowed = keep
    return (r, z)
for s in ("big", "small"):
    P = A.twins(*A.EVAL[s]); it = [p[a] for a in "ab" for p in P]; x = pd.read_csv(f"{D}/items_{s}.csv.gz"); R = []
    for r, q in zip(x.itertuples(), it):
        t, gt = str(r.raw), q["local"]; n = names(t); order = list(n); f, gf = used(t), used(gt); og = par(t); full = t.split("\nAnswer")[0]
        R.append(dict(ok=bool(r.ok), skip=og is None or kids(t) is None or used(t) is None, names=n == names(gt), edges=edges(t) == edges(gt), table=og is not None and og == edges(t) and kids(t) == og, tabgold=og == edges(gt), opts=set(options(t)) == set(options(gt)),
                      search=f == program(q["qtype"], og or set(), order, options(t)), formula=f == gf, self=used(gt) == program(q["qtype"], par(gt), list(names(gt)), options(gt))))
    d = pd.DataFrame(R); m = lambda v: f"{100*v.mean():.1f} (n {len(v)})"; print(f"\n{s}: program reproduces the gold formula", m(d.self))
    k = d.skip; print("no search written", k.sum(), "| answer right there", m(d.ok[k]), "| both questions of the pair searched: pair accuracy", m((d.ok[:len(P)].to_numpy() & d.ok[len(P):].to_numpy())[~k[:len(P)].to_numpy() & ~k[len(P):].to_numpy()]))
    e = d.names & d.edges; v = d[~k]; print("where a search is written: edges right", m(e[~k]), "| both tables follow the written edges", m(v.table), "| options right", m(v.opts), "| formula is the one the program finds on the written table", m(v.search), "| formula right", m(v.formula), "| answer right", m(v.ok))
    good = e & d.table & d.opts & ~k; print("  edges, tables, options all right:", m(good), "| then formula right", m(d.formula[good]), "answer right", m(d.ok[good]))
    def split(w): return {a: int(b.sum()) for a, b in dict(no_search=w & k, edges=w & ~k & ~e, tables=w & ~k & e & ~d.table, options=w & ~k & e & d.table & ~d.opts, search=w & good).items()}
    print("  first stage that is wrong, wrong formula:", split(~d.formula), "| wrong answer with wrong formula:", split(~d.ok & ~d.formula), "| wrong answer with right formula", (~d.ok & d.formula).sum())
