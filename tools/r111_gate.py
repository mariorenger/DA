"""CPU gate before Round 112: what kind of reading error remains (new local model, 300 larger questions and 300 E4a questions), and four checks for the Round 111 verdict."""
import sys, re, collections; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd
from hgcd.localtrace import big_pairs, spec_of, derive
from hgcd.pairs import get_e4a
R = "results/localtrace_r111/localtrace_lt_q3_"; B = big_pairs(150, 9102); E = get_e4a()[:150]
def parse(raw):
    L = [x.strip() for x in raw.split("\n") if x.strip()]; w = {k: re.sub(r"^(the|a|an) ", "", v.strip().lower()) for k, v in re.findall(r"(\w+) = ([^;]+?)(?:;|\.$)", L[0].replace("Let ", ""))}
    return L, w, re.findall(r"(\w+)->(\w+)", L[1]) if len(L) > 1 else []
def text_edges(p, names):
    """(cause, effect) in the order of the text"""
    out = []; low = p.lower().split("method 1")[0]
    for m in re.finditer(r"([^.:]+?) (?:directly affects?|has a direct effect on|have a direct effect on) ([^.]+)\.", low):
        a = re.sub(r"^(the|a|an) ", "", m[1].strip())
        for b in re.split(r",| and ", m[2]):
            b = re.sub(r"^(the|a|an) ", "", b.strip())
            if a in names and b in names: out.append((a, b))
    return out
def verdicts(raw):
    v = {}
    for a, b in re.findall(r"Method (\d) is (valid|not valid)", raw): v[a] = b == "valid"
    for a in re.findall(r"so Method (\d) is not valid", raw): v[a] = False
    return v
for s, P in (("big", B), ("e4a", E)):
    x = pd.read_csv(f"{R}local_h/items_{s}.csv.gz"); q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]; c = collections.Counter(); D = collections.defaultdict(list); nt = 0
    for raw, p in zip(x.raw.astype(str), q):
        sp = spec_of(p); nm = dict(sp["names"]); sym = {v: k for k, v in nm.items()}; T = {(nm[a], nm[b]) for a, b in sp["edges"]}; L, w, W0 = parse(raw); W = {(w.get(a, a), w.get(b, b)) for a, b in W0}
        te = text_edges(p, set(nm.values())); nt += set(te) == T; so = sorted(T, key=lambda e: (sym[e[0]], sym[e[1]])); lost, add = T - W, W - T
        for i, e in enumerate(te): D["moved " + ("0-1" if abs(so.index(e) - i) <= 1 else "2-4" if abs(so.index(e) - i) <= 4 else "5+")].append(e not in W); D["touches X or Y" if {sym[e[0]], sym[e[1]]} & {"X", "Y"} else "V only"].append(e not in W)
        if W != T:
            c["wrong headers"] += 1; wt = [e for e in lost if any(a == e[0] and (b, a) not in lost for a, b in add)]; rv = [e for e in lost if (e[1], e[0]) in add]
            c["names wrong"] += set(w.values()) != set(nm.values()); c["same cause, wrong effect"] += bool(wt); c["reversed"] += bool(rv); c["only lost"] += bool(lost) and not add; c["only added"] += bool(add) and not lost
            # an added edge: its effect is mentioned next to the cause in the text, or it is a plausible repeat
            c["other"] += not (wt or rv or (lost and not add) or (add and not lost))
    print(s, "text edges parsed", nt, "of", len(q), dict(c)); print("   lost-edge rate", {k: f"{100*np.mean(v):.1f}% of {len(v)}" for k, v in sorted(D.items())})
print("\nfirst 75 larger pairs, own header against right header given")
for m in ("local_h", "line_h", "local_r110", "line_r110"):
    b = pd.read_csv(f"{R}{m}/items_big.csv.gz").ok.to_numpy(bool); g = pd.read_csv(f"{R}{m}/items_gold.csv.gz").ok.to_numpy(bool); b1 = (b[:75] & b[150:225]).astype(float); g1 = (g[:75] & g[75:]).astype(float); i = np.random.default_rng(0).integers(0, 75, (4000, 75)); d = (g1 - b1)[i].mean(1)
    print(f"  {m}: own {100*b1.mean():.1f}, given {100*g1.mean():.1f}, difference {100*(g1-b1).mean():+.1f} [{100*np.quantile(d,.025):.1f}, {100*np.quantile(d,.975):.1f}]")
print("\nanswer against the back-door rule on the model's own edges; both method verdicts right against the true graph")
for m in ("local_h", "local_r110"):
    for s in ("big", "gold"):
        P = B if s == "big" else B[:75]; q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]; x = pd.read_csv(f"{R}{m}/items_{s}.csv.gz"); c = collections.Counter()
        for raw, p, ok, gold, pred in zip(x.raw.astype(str), q, x.ok, x.gold, x.pred):
            sp = spec_of(p); nm = dict(sp["names"]); L, w, W = parse(raw); inv = {v: k for k, v in w.items()}
            if s == "gold" and "->" in (L[1] if len(L) > 1 else "") and not L[0].startswith("Let"): pass
            vr = verdicts(raw); tr = {str(i + 1): v for i, v in enumerate(__import__("hgcd.localtrace", fromlist=["_local"])._local(sp, __import__("networkx").DiGraph(sp["edges"]) if False else (lambda g: (g.add_nodes_from(k for k, _ in sp["names"]), g.add_edges_from(sp["edges"]), g)[2])(__import__("networkx").DiGraph()))[1])}
            c["both verdicts right"] += vr == tr; c["n"] += 1; z = [None if t is None else inv.get(nm[t]) for t in sp["z"]]
            if any(t and v is None for t, v in zip(sp["z"], z)): c["method variable missing"] += 1; continue
            try: _, a = derive(dict(names=list(w.items()), edges=W, z=z), "local")
            except Exception: c["unusable header"] += 1; continue
            c["answer = rule on own edges"] += str(pred) == a
            if a != str(gold).lower(): c["own graph implies another answer"] += 1; c["   and the model follows its own graph"] += str(pred) == a
        print(" ", m, s, dict(c))
