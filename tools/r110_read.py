"""Round 110, what kind of reading error comes first: a variable left out, a wrong edge set; and is everything after the header right given the header the model wrote?"""
import sys, re, collections
sys.path.insert(0, ".")
import pandas as pd
from hgcd.localtrace import spec_of, derive, big_pairs
from hgcd.pairs import get_e4a
R = "results/localtrace_r110/localtrace_lt_q3_"
def header(raw):
    L = [x.strip() for x in raw.split("\n") if x.strip()]
    nm = {k: re.sub(r"^(the|a|an) ", "", v.strip().lower()) for k, v in re.findall(r"(\w+) = ([^;]+?)(?:;|\.$)", L[0].replace("Let ", ""))}
    return L, nm, re.findall(r"(\w+)->(\w+)", L[1]) if len(L) > 1 else []
def kind(raw, prompt, fmt):
    s = spec_of(prompt); d = dict(s["names"]); true = {(d[a], d[b]) for a, b in s["edges"]}; L, nm, W = header(raw)
    w = {(nm.get(a, a), nm.get(b, b)) for a, b in W}; miss, extra = true - w, w - true
    rev = {(b, a) for a, b in extra} & miss; names = set(d.values()) - set(nm.values())
    e = "right" if not miss and not extra else "reversed" if rev else "lost only" if not extra else "added only" if not miss else "lost and added"
    z = [None if t is None else next((k for k, v in nm.items() if v == d[t]), None) for t in s["z"]]; follow = None
    try:
        if not any(t and q is None for t, q in zip(s["z"], z)):
            t, a = derive(dict(names=list(nm.items()), edges=W, z=z), fmt); T = t.split("\n") + [f"Answer: {a}"]; follow = L[2:] == T[2:]
    except Exception: pass
    return bool(names), e, follow
if __name__ == "__main__":
    for s, P in (("e4a", get_e4a()[:150]), ("big", big_pairs(60, 9001))):
        q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]
        for f in ("local", "line"):
            d = pd.read_csv(f"{R}{f}/items_{s}.csv.gz"); K = [kind(r, p, f) for r, p in zip(d.raw, q)]; k = pd.DataFrame(K, columns=["name_lost", "edges", "follow"]); k["ok"] = d.ok
            fo = k[k.follow.notna()]; g = k[k.edges == "right"]
            print(f"{s} {f}: name left out {100*k.name_lost.mean():.0f}% | edges {dict(collections.Counter(k.edges))} | derivation right given the written header {100*fo.follow.astype(float).mean():.1f}% (n={len(fo)}) | answer right if edges right {100*g.ok.mean():.1f} (n={len(g)}), else {100*k[k.edges!='right'].ok.mean():.1f}")
            if s == "big" and f == "local":
                j = [i for i, x in enumerate(K) if x[0]][:2] + [i for i, x in enumerate(K) if x[1] != "right" and not x[0]][:1]
                for i in j: print("\nPROMPT", q[i][140:700], "\nRAW", d.raw[i][:900])
