"""Round 110, post hoc on saved outputs: (1) first wrong line after the header, given the header the model wrote; (2) does the answer follow the written graph or the text; (3) position of lost edges in compound sentences."""
import sys, re, collections
sys.path.insert(0, "."); sys.path.insert(0, "tools")
import pandas as pd
from hgcd.localtrace import spec_of, derive, big_pairs
from hgcd.pairs import get_e4a
from r110_read import header, R
KIND = (("Back-door", "path list"), ("Parents", "table"), ("Children", "table"), ("Descendants", "descendants"), ("Method", "method"), ("Go up", "search"), ("Both", "verdict"), ("Answer", "answer"))
for s, P in (("e4a", get_e4a()[:150]), ("big", big_pairs(60, 9001))):
    q = [p["prompt_a"] for p in P] + [p["prompt_b"] for p in P]
    for f in ("local", "line"):
        d = pd.read_csv(f"{R}{f}/items_{s}.csv.gz"); first = collections.Counter(); hi = collections.Counter(); fol = collections.Counter(); pos = collections.Counter(); tot = collections.Counter()
        for raw, p, ok, gold, pred in zip(d.raw, q, d.ok, d.gold, d.pred):
            sp = spec_of(p); nm = dict(sp["names"]); L, w, W = header(raw); inv = {v: k for k, v in w.items()}
            tr = {(nm[a], nm[b]) for a, b in sp["edges"]}; wr = {(w.get(a, a), w.get(b, b)) for a, b in W}
            for sent in re.split(r"(?<=\.)\s+", p):
                m = re.search(r"(?:directly affects?|direct effects? on) (.+?)\.", sent)
                if not m: continue
                objs = [re.sub(r"^(the|a|an) ", "", x.strip().lower()) for x in re.split(r",| and ", m[1]) if x.strip()]
                for i, o in enumerate(objs):
                    es = [e for e in tr if e[1] == o and e[0] in sent.lower().split(" direct")[0]]
                    if es: tot[min(i, 3)] += 1; pos[min(i, 3)] += es[0] not in wr
            z = [None if t is None else inv.get(nm[t]) for t in sp["z"]]
            if any(t and x is None for t, x in zip(sp["z"], z)): first["method variable not in header"] += 1; continue
            try: t, a = derive(dict(names=list(w.items()), edges=W, z=z), f)
            except Exception as e: first["header not a DAG or unusable"] += 1; continue
            T = t.split("\n") + [f"Answer: {a}"]; k = next((i for i in range(2, len(T)) if i >= len(L) or L[i] != T[i]), None)
            if k is None: first["none"] += 1
            else:
                kk = "cut" if k >= len(L) else next((n for pre, n in KIND if T[k].startswith(pre)), "search"); first[kk] += 1
                hi["V5+ in line" if re.search(r"V[5-9]", T[k]) else "V1-V4 only"] += 1
            if str(a) != str(gold).lower(): fol["follows the written graph" if ok is False or not ok else "follows the text"] += 1
        print(f"{s} {f}: first wrong line after the header {dict(first)} | {dict(hi)}\n   written graph implies another answer: {dict(fol)}\n   edge lost by object position", {i: f"{100*pos[i]/tot[i]:.1f}% of {tot[i]}" for i in sorted(tot)})
