"""Round 111, new local model: what the wrong headers miss, what the first wrong derivation line looks like, which CLADDER items were lost against Round 110."""
import sys, re, collections; sys.path.insert(0, ".")
import pandas as pd
from hgcd.localtrace import big_pairs, spec_of, derive, first_error
from hgcd.pairs import get_e4a
R = "results/localtrace_r111/"; B = big_pairs(150, 9102); q = {p["id"] + s: p["prompt_" + s] for P in (B, get_e4a()[:150]) for p in P for s in "ab"}
def head(raw, s):
    L = [x.strip() for x in raw.strip().split("\n") if x.strip()]
    nm = {k: re.sub(r"^(the|a|an) ", "", v.strip().lower()) for k, v in re.findall(r"(\w+) = ([^;]+?)(?:;|\.$)", L[0].replace("Let ", ""))}
    W = {(nm.get(a, a), nm.get(b, b)) for a, b in re.findall(r"(\w+)->(\w+)", L[1])}; t = dict(s["names"]); T = {(t[a], t[b]) for a, b in s["edges"]}
    return nm, W, T, set(t.values())
for k in ("big", "e4a"):
    x = pd.read_csv(R + f"localtrace_lt_q3_local_h/items_{k}.csv.gz"); c = collections.Counter(); byn = collections.defaultdict(list); bye = collections.defaultdict(list)
    for r in x.itertuples():
        s = spec_of(q[r.key]); nm, W, T, V = head(str(r.raw), s); lost, add = T - W, W - T; rev = {(a, b) for a, b in lost if (b, a) in add}
        n = len(V); byn[n].append((W == T, r.ok)); bye[len(T)].append((W == T, r.ok))
        if W != T:
            c["wrong"] += 1; c["reversed"] += bool(rev); c["lost only"] += bool(lost - rev) and not (add - {(b, a) for a, b in rev}); c["added"] += bool(add - {(b, a) for a, b in rev}); c["name wrong"] += set(nm.values()) != V; c["one edge off"] += len(lost | add) == 1; c["answer still right"] += bool(r.ok)
    print(k, dict(c)); f = lambda D: {a: (len(v), round(100 * sum(e for e, _ in v) / len(v)), round(100 * sum(o for _, o in v) / len(v))) for a, v in sorted(D.items())}
    print("  by variables (n, edge set right, answer right)", f(byn)); print("  by edges", f(bye))
x = pd.read_csv(R + "localtrace_lt_q3_local_h/items_gold.csv.gz"); shown = collections.Counter(); K = collections.Counter()
for r in x.itertuples():
    if r.error == "none": continue
    s = spec_of(q[r.key]); T = derive(s, "local")[0].split("\n"); L = [l.strip() for l in str(r.raw).strip().split("\n") if l.strip()]
    if L[1] != T[1]: L = T[:2] + L
    i = next((i for i in range(2, len(T)) if i >= len(L) or L[i] != T[i]), None)
    if i is None: K["other"] += 1; continue
    same = i < len(L) and sorted(re.findall(r"[\w>-]+", L[i])) == sorted(re.findall(r"[\w>-]+", T[i])); K[r.error, "order only" if same else "content", "ans right" if r.ok else "ans wrong"] += 1
    if shown[r.error] < 3 and not same: shown[r.error] += 1; print(f"-- {r.error} ok={r.ok}\n   want {T[i][:330]}\n   got  {(L[i] if i < len(L) else 'CUT')[:330]}")
for a, b in K.most_common(): print(b, a)
