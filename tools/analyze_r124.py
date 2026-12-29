"""Round 124 on the registered thresholds, written before any output was seen. Usage: python3 tools/analyze_r124.py [results/r124]"""
import gzip, json, os, re, sys; sys.path.insert(0, ".")
import networkx as nx, numpy as np, pandas as pd
sys.path.insert(0, "tools"); from r126_artifact import extra
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/r124"; rng = np.random.default_rng(124)
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; P = {s: [p for p in R if p["set"] == s] for s in ("main", "hard")}


def boot(v, w=None):
    """Mean with a paired bootstrap over pairs; with w the difference of two independent sets of pairs."""
    f = lambda v: np.asarray(v, float)[rng.integers(0, len(v), (10000, len(v)))].mean(1); b = f(v) - (f(w) if w is not None else 0); m = np.mean(v) - (np.mean(w) if w is not None else 0)
    return 100 * m, 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)


T = lambda r: f"{r[0]:+.1f} [{r[1]:.1f}, {r[2]:.1f}]"


def graph(local):
    """Edges and names by symbol, read from the opening lines of a derivation."""
    L = local.split("\n"); g = nx.DiGraph(); g.add_nodes_from(e.split(" = ")[0] for e in L[0][4:-1].split("; "))
    for l in L[1:]:
        if " -> " not in l: break
        a, b = l.split(" -> "); g.add_edges_from((a.split()[-1], x.split()[-1]) for x in b.split(", "))
    return g


def n_paths(local):
    g = graph(local); u = g.to_undirected(); return sum(1 for p in nx.all_simple_paths(u, "X", "Y") if g.has_edge(p[1], "X"))


def pairs(d, name, ref=None):
    x = pd.read_csv(f"{d}/items_{name}.csv.gz"); k = len(x) // 2; ok = (x.pred == x.gold).to_numpy()
    if ref is not None: assert list(x.key) == [p["id"] + a for a in "ab" for p in ref] and list(x.gold) == [p[a]["label"] for a in "ab" for p in ref]
    return ok[:k] & ok[k:], x


NP = np.array([max(n_paths(p[k]["local"]) for k in "ab") for s in ("main", "hard") for p in P[s]]); print(f"back-door paths, larger count of the pair: median {np.median(NP):.0f}, max {NP.max()}, share with 4 or more {100 * (NP >= 4).mean():.0f}%")
if not os.path.isdir(ROOT): sys.exit()
V = {}
for m in ("q3", "llama"):
    print(f"\n== {m}"); t = json.load(open(f"{ROOT}/alltrace_at_{m}_paths/summary.json"))["train"]; print("training", t["steps"], "of", t["planned"]); valid = t["steps"] == t["planned"]
    A, B = [], []
    for s in P:
        a, _ = pairs(f"results/r117/alltrace_s117_{m}_local", s, P[s]); b, _ = pairs(f"{ROOT}/alltrace_s124_{m}_paths", s, P[s]); A.append(a); B.append(b); print(f"  {s}: states {100*a.mean():.1f}, paths {T(boot(b))}, states minus paths {T(boot(a * 1. - b))}")
    a, b = np.concatenate(A) * 1., np.concatenate(B) * 1.; d = boot(a - b); print(f"  200 pairs: states minus paths {T(d)}"); V[m] = [valid and d[0] >= 10 and d[1] > 0]
    # every further run of the state format scored in Round 123, none left out; the sets of one run may lie in the folders a and b
    for sd in (1, 2):
        D = [next((d for d in (f"results/r123/alltrace_s123_{m}_local_s{sd}{x}" for x in ("", "a", "b")) if os.path.exists(f"{d}/items_{s}.csv.gz")), None) for s in P]
        if None in D: print(f"  run {sd} of the state format: MISSING"); V[m][0] = None if V[m][0] else False; continue
        c = np.concatenate([pairs(d, s, P[s])[0] for d, s in zip(D, P)]) * 1.; e = boot(c - b); print(f"  run {sd} of the state format {100*c.mean():.1f}, minus paths {T(e)}"); V[m][0] = V[m][0] and e[0] > 0
    sa, xa = pairs(f"results/alltrace_r115/alltrace_at_{m}_local", "small"); sb, xb = pairs(f"{ROOT}/alltrace_at_{m}_paths", "small"); assert list(xa.key) == list(xb.key)
    print(f"  5 and 6 variables, 60 pairs: states {100*sa.mean():.1f}, paths {100*sb.mean():.1f}, difference {T(boot(sa * 1. - sb))}"); e = boot(a - b, sa * 1. - sb); print(f"  growth with size {T(e)}"); V[m].append(valid and e[1] > 0)
    hi = NP >= 4; e = boot((a - b)[hi], (a - b)[~hi]); print(f"  4 or more paths {T(boot((a - b)[hi]))}, fewer {T(boot((a - b)[~hi]))}, difference {T(e)}"); V[m].append(valid and e[1] > 0)
    x = pd.read_csv(f"{ROOT}/alltrace_s124_{m}_paths/items_agree.csv.gz"); y = pd.read_csv(f"results/r117/alltrace_s117_{m}_local/items_agree.csv.gz"); print(f"  agree: states {100*(y.pred == y.gold).mean():.1f}, paths {100*(x.pred == x.gold).mean():.1f}")
    # amendment of 29/12/2026, written before any output was opened: extra text on the Asked line in each arm, and the difference on the pairs where no output of either arm has it
    E = []; clean = []
    for s in P:
        q = [pairs(d, s, P[s])[1] for d in (f"results/r117/alltrace_s117_{m}_local", f"{ROOT}/alltrace_s124_{m}_paths")]; e2 = [extra(x.raw).to_numpy() for x in q]; E.append([z.mean() for z in e2]); k = len(P[s]); z = e2[0] | e2[1]; clean.append(~(z[:k] | z[k:]))
    E = 100 * np.mean(E, 0); clean = np.concatenate(clean); r = boot((a - b)[clean]) if clean.any() else (np.nan,) * 3; stop = abs(E[0] - E[1]) > 10 or not clean.any() or r[0] * d[0] < 0 or abs(r[0] - d[0]) > 10
    print(f"  extra text: states {E[0]:.1f}%, paths {E[1]:.1f}%; clean pairs {clean.sum()}, states minus paths {T(r)} -> {'NO CLAIM about the form of the search for this model' if stop else 'the two readings agree'}")
    # where the paths derivation goes wrong: the list against the graph that the model itself wrote
    c = dict(n=0, listed=0, complete=0, invented=0)
    for s in P:
        x = pd.read_csv(f"{ROOT}/alltrace_s124_{m}_paths/items_{s}.csv.gz")
        for raw in x.raw.astype(str):
            c["n"] += 1; w = [l.split(": ", 1)[1].strip() for l in raw.split("\n") if re.match(r"Path \d+: ", l)]
            if "Paths from X to Y" not in raw: continue
            c["listed"] += 1
            try: g = graph(raw)
            except Exception: continue
            u = g.to_undirected(); full = {"".join([p[0]] + [("->" if g.has_edge(p[i], p[i+1]) else "<-") + p[i+1] for i in range(len(p)-1)]) for p in nx.all_simple_paths(u, "X", "Y") if g.has_edge(p[1], "X")} if "X" in g and "Y" in g else set()
            c["complete"] += full <= set(w); c["invented"] += bool(set(w) - full)
    print(f"  lists: {c}")
for i, h in enumerate(("H-124a", "H-124b", "H-124c")): print(h, "NOT met" if any(v[i] is not None and not v[i] for v in V.values()) else "undecided, runs missing" if any(v[i] is None for v in V.values()) else "met", {m: v[i] for m, v in V.items()})
