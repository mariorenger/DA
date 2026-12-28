"""Twin questions whose first graph needs two adjustment variables at once (CPU gate after Round 119).
Two questions carry the same numbers and differ in one arrow (z -> X or X -> z, a covered edge, so both graphs fit the same joint). In the first graph no single variable of the stated pair is a valid
set and neither is the empty set; in the second another stated set is valid and the answer is different (flip) or the same."""
from __future__ import annotations
import random
import networkx as nx
from .alltrace import ASKED, J, Model, Text, clear, closing, f2, f4, item, is_cladder_like, lines_of, random_dag, cap, STORY, tables
from .localtrace import _spread

say = lambda S: "adjusting for " + (" and ".join(S) if S else "nothing")
F = frozenset
valid = lambda g, S: not (set(S) & nx.descendants(g, "X")) and clear(g, "X", "Y", set(S))


def blocks(q, S):
    """Numbers for one adjustment set: the weights as a chain, the outcome in every cell."""
    r = []; c0 = {} if q == "ate" else {"X": 1}
    for i, v in enumerate(S): r += [(v, F({**c0, **dict(zip(S[:i], b))}.items())) for b in cells(i)]
    return r + [("Y", F({"X": x, **dict(zip(S, b))}.items())) for x in (0, 1) for b in cells(len(S))]


def cells(k): return [()] if k == 0 else [c + (b,) for c in cells(k - 1) for b in (0, 1)]


def search(pa, ch, Z, out):
    """The queue search of Rounds 110 to 117, for a set Z."""
    anc = set(Z)
    for z in Z: anc |= _spread(None, z, pa, "<-")[1]
    w = lambda Q: ", ".join(f"{a} {b}" for a, b in Q) or "empty"; q = [(p, "up") for p in pa["X"]]; seen = set(q); out.append(f"Go up from X. Queue: {w(q)}")
    while q:
        v, d = q.pop(0)
        if v == "Y": out.append(f"{v} {d}: {v} is reached."); return True
        up, down = [], []
        if d == "up":
            why = "adjusted, stop" if v in Z else "free"
            if v not in Z: up, down = pa[v], ch[v]
        else:
            if v not in Z: down = ch[v]
            if v in anc: up = pa[v]
            why = ("collider open" if v in anc else "collider closed") + (", adjusted" if v in Z else ", chain free")
        new = [(u, "up") for u in up if u != "X"] + [(u, "down") for u in down if u != "X"]
        for x in new:
            if x not in seen: seen.add(x); q.append(x)
        out.append(f"{v} {d}: {why}." + ("" if v in Z and d == "up" else f" Next {w(new)}.") + f" Queue: {w(q)}")
    return False


def identify(g, order, sets):
    pa, ch = tables(g, order); txt, desc = _spread(g, "X", ch, "->")
    out = ["Numbers allow: " + "; ".join(say(S) for S in sets) + ".", "Parents: " + "; ".join(f"{v}: {J(pa[v])}" for v in order), "Children: " + "; ".join(f"{v}: {J(ch[v])}" for v in order), f"Descendants of X: {txt}. So {J(sorted(desc, key=order.index))}."]
    for S in sets:
        bad = [v for v in S if v in desc]; t = cap(say(S))
        if bad: out.append(f"{t}: {J(bad)} {'is a descendant' if len(bad) == 1 else 'are descendants'} of X, not valid."); continue
        if S:
            A = [(v, *_spread(None, v, pa, "<-")) for v in S]; opened = set(S).union(*(a for _, _, a in A)); out.append(f"{t}: " + ("not a descendant of X. " if len(S) == 1 else "no descendant of X. ") + " ".join(f"Ancestors of {v}: {x}." for v, x, _ in A) + f" Opened as colliders: {J(sorted(opened))}.")
        else: out.append(f"{t}. Opened as colliders: none.")
        r = search(pa, ch, S, out); out.append(f"{t} is " + ("not valid." if r else "valid, Y is not reached."))
        if not r: return out, S
    return out, None


def compute(q, S, T, out):
    P = lambda v, c: T[v, F(c.items())]; c0 = {} if q == "ate" else {"X": 1}; one = ", ".join(S)
    if not S: a, b = P("Y", {"X": 1}), P("Y", {"X": 0}); v = round(a - b, 2); out += ["Use P(Y | X=1) - P(Y | X=0).", f"{f2(a)} - {f2(b)} = {f2(v)}"]; return v
    w = "P(" + (S[0] if q == "ate" else f"{S[0]} | X=1") + ")" + (f" * P({S[1]} | {S[0]}{'' if q == 'ate' else ', X=1'})" if len(S) > 1 else "")
    out.append(f"Use the sum over {' and '.join(S)} of {w} * (P(Y | X=1, {one}) - P(Y | X=0, {one}))."); s = 0.0
    for b in cells(len(S)):
        W = []
        for i, v in enumerate(S): p = P(v, {**c0, **dict(zip(S[:i], b))}); W.append(round(p if b[i] else 1 - p, 2))
        c = dict(zip(S, b)); y1, y0 = P("Y", {"X": 1, **c}), P("Y", {"X": 0, **c}); d = round(y1 - y0, 2); u = W[0] if len(W) == 1 else round(W[0] * W[1], 4); t = round(u * d, 4); s += t
        out.append(", ".join(f"{v}={k}" for v, k in c.items()) + ": " + (f"{f2(W[0])}*{f2(W[1])} = {f4(u)}; " if len(W) > 1 else "") + f"{f2(y1)} - {f2(y0)} = {f2(d)}; {f4(u) if len(W) > 1 else f2(u)}*{f2(d)} = {f4(t)}")
    s = round(s, 4); out.append(f"Sum {f4(s)}"); return s


def question(q, tx, T, sets, up, truth):
    r = tx.ren; g = nx.relabel_nodes(tx.g, r); order = [r[v] for v in tx.order]; R = tx.renamed(T); sets = [tuple(r[v] for v in S) for S in sets]; L, S = identify(g, order, sets)
    if S is None: return None
    c = []; v = compute(q, S, R, c)
    if abs(v) < .03 or (v > 0) != (truth > 0): return None
    end, lab = closing(q, v, up); X, Y = tx.st["X"], tx.st["Y"]
    ask = f"Will {X[1]} {'increase' if up else 'decrease'} the chance of {Y[1]}?" if q == "ate" else f"{cap(tx.gr.format(X[1]))}would it be {'less' if up else 'more'} likely to see {Y[1]} if there had been {X[0]}?"
    used = {"X", "Y"} | {v for S_ in sets for v in S_}; used = {k for k in tx.order if r[k] in used}
    text = STORY + " ".join(tx.edges + [tx.number(e, k, p) for (e, k), p in T.items()]) + " " + ask
    return item(tx.head((), used), lines_of(R) + [f"Asked: {ASKED[q]}, is it {'above' if up else 'below'} 0."], L, c + [end], lab, q, f"set of {len(S)}", text, value=v, truth=truth, n=len(tx.g), sets=sets, used=S)


def twin2(rng, q, n, flip=True):
    g = random_dag(rng, n)
    if g is None: return None
    C = [z for z in g if z not in ("X", "Y") and not nx.has_path(g, "X", z)]
    if not C: return None
    z = rng.choice(C); g.remove_edges_from([(u, "X") for u in list(g.predecessors("X"))]); g.add_edges_from([(u, "X") for u in list(g.predecessors(z)) + [z]])
    if "Y" in g.predecessors("X") or "X" not in nx.ancestors(g, "Y") or not nx.is_weakly_connected(g): return None
    h = g.copy(); h.remove_edge(z, "X"); h.add_edge("X", z)
    if is_cladder_like(g) or is_cladder_like(h) or clear(g, "X", "Y"): return None
    V = [v for v in g if v not in ("X", "Y")]; pairs = [(a, b) for i, a in enumerate(V) for b in V[i + 1:] if valid(g, (a, b)) and not valid(g, (a,)) and not valid(g, (b,)) and not valid(h, (a, b))]
    if not pairs: return None
    tx = Text(g, rng); ty = Text(h, rng, tx); k = tx.order.index; W = tuple(sorted(rng.choice(pairs), key=k)); sort = lambda S: tuple(sorted(S, key=k))
    rest = [v for v in V if v not in W]; rng.shuffle(rest); D = [sort((a, c)) for c in rest for a in rng.sample(W, 2) if not valid(g, (a, c))]      # a second pair of the same size that the first graph forbids
    if not D: return None
    A = [(), (rng.choice(W),), W, D[0]]
    if not any(valid(h, S) for S in A):
        E = [(v,) for v in V if valid(h, (v,)) and not valid(g, (v,))]
        if not E: return None
        A[1] = rng.choice(E)
    A.sort(key=lambda S: (len(S), [k(v) for v in S])); H = [S for S in A if valid(h, S)]
    K = [b for S in rng.sample(A, len(A)) for b in blocks(q, S)]; K = list(dict.fromkeys(K))
    for _ in range(80):
        M = Model.draw(g, rng); N = M.turned(z); a, b = (M.ate(), N.ate()) if q == "ate" else (M.ett(), N.ett())
        if min(abs(a), abs(b)) < .035 or (a * b < 0) != flip: continue
        T = {e: round(M.p({e[0]: 1}, dict(e[1])), 2) for e in K}
        if any(not 0 < t < 1 for t in T.values()): continue
        o = [compute(q, S, T, []) for S in A if not valid(g, S)]
        if flip and not all(u * a < 0 for u in o): continue
        if not flip and not any(u * a < 0 for u in o): continue           # otherwise any formula answers the question
        break
    else: return None
    up = rng.random() < .5; r = [question(q, tx, T, A, up, a), question(q, ty, T, A, up, b)]
    if None in r or (r[0]["label"] != r[1]["label"]) != flip or len(r[0]["used"]) != 2: return None
    for i in r: i["other"] = len(H[0])
    if rng.random() < .5: r.reverse()
    return r


def twins2(n, seed, sizes, flip=True):
    rng = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        r = None
        while not r or r[0]["prompt"] in seen: r = twin2(rng, "ett" if len(out) % 3 == 2 else "ate", sizes[len(out) % len(sizes)], flip)
        seen.add(r[0]["prompt"]); out.append(dict(id=f"two{seed}_{len(out)}", a=r[0], b=r[1]))
    return out


def twin3(rng, q, n, stat=None, pre=None, deep=False):
    """Harder candidate sets (Round 122, second version). Every question lists six sets in random order. At least two pairs without a descendant of X are NOT valid in both graphs, and in each question one of them gives the wrong sign,
    so that size, position and the absence of a descendant do not single out the valid set."""
    tick = lambda k: stat.__setitem__(k, stat.get(k, 0) + 1) if stat is not None else None
    g = random_dag(rng, n)
    if g is None: return None
    C = [z for z in g if z not in ("X", "Y") and not nx.has_path(g, "X", z)]
    if deep: C = [z for z in C if g.in_degree(z) >= 1]      # X has a direct cause in the second graph too
    if not C: return None
    z = rng.choice(C); g.remove_edges_from([(u, "X") for u in list(g.predecessors("X"))]); g.add_edges_from([(u, "X") for u in list(g.predecessors(z)) + [z]])
    if "Y" in g.predecessors("X") or "X" not in nx.ancestors(g, "Y") or not nx.is_weakly_connected(g): return None
    h = g.copy(); h.remove_edge(z, "X"); h.add_edge("X", z)
    if is_cladder_like(g) or is_cladder_like(h) or clear(g, "X", "Y"): return None
    V = [v for v in g if v not in ("X", "Y")]; P = [(a, b) for i, a in enumerate(V) for b in V[i + 1:]]; dh = nx.descendants(h, "X"); one = [v for v in V if valid(g, (v,))]
    W = [S for S in P if valid(g, S) and not set(S) & set(one) and not valid(h, S)]
    full = lambda S: deep and set(g.predecessors("X")) <= set(S)      # a set with every direct cause of X is always valid; in the second graph every valid set is of this kind (tools/twin_parents.py)
    W = [S for S in W if not full(S)]
    if not W: tick("no pair needed"); return None
    E = [S for S in [()] + [(v,) for v in V] + P if valid(h, S) and not valid(g, S)]; D = [S for S in P if not set(S) & dh and not valid(g, S) and not valid(h, S)]
    if not E: tick("nothing valid in the second graph"); return None
    if len(D) < 2: tick("too few decoys"); return None
    tx = Text(g, rng); ty = Text(h, rng, tx); k = tx.order.index; sort = lambda S: tuple(sorted(S, key=k)); w = rng.choice(W); big = [S for S in E if len(S) == 2]; e = rng.choice(big if big and rng.random() < .6 else E); d = rng.sample(D, 2)
    A = [sort(S) for S in dict.fromkeys([(), w, e, *d])]; more = [(v,) for v in V if not valid(g, (v,)) and not valid(h, (v,))] + [S for S in D if S not in d]; rng.shuffle(more)
    A += [sort(S) for S in more if sort(S) not in A][:6 - len(A)]
    if len(A) < 6: tick("too few sets"); return None
    rng.shuffle(A)
    if pre and pre(g, h, A): tick("a simple rule picks a valid set in both graphs"); return None      # hard subset only, before the numbers are drawn
    K = list(dict.fromkeys(b for S in A for b in blocks(q, S))); nd = [S for S in A if len(S) == 2 and not set(S) & dh and not valid(g, S) and not valid(h, S)]
    for _ in range(60):
        M = Model.draw(g, rng); N = M.turned(z); a, b = (M.ate(), N.ate()) if q == "ate" else (M.ett(), N.ett())
        if min(abs(a), abs(b)) < .035 or a * b > 0: continue
        T = {x: round(M.p({x[0]: 1}, dict(x[1])), 2) for x in K}
        if any(not 0 < t < 1 for t in T.values()): continue
        o = [compute(q, S, T, []) for S in nd]
        if min(map(abs, o)) >= .02 and (pre or min(o) < 0 < max(o)): break      # with pre the caller checks every rule on the finished pair
    else: tick("no numbers"); return None
    up = rng.random() < .5; r = [question(q, tx, T, A, up, a), question(q, ty, T, A, up, b)]
    if None in r or r[0]["label"] == r[1]["label"] or len(r[0]["used"]) != 2: tick("rounding"); return None
    if rng.random() < .5: r.reverse()
    return r


def twins3(n, seed, sizes, stat=None):
    rng = random.Random(seed); out = []; seen = set()
    while len(out) < n:
        r = None
        while not r or r[0]["prompt"] in seen: r = twin3(rng, "ett" if len(out) % 3 == 2 else "ate", sizes[len(out) % len(sizes)], stat)
        seen.add(r[0]["prompt"]); out.append(dict(id=f"three{seed}_{len(out)}", a=r[0], b=r[1]))
    return out


def walk(g, rng, steps=25):
    """A Markov equivalent graph reached by random covered reversals: every probability of the variables stays possible unchanged."""
    h = g.copy()
    for _ in range(steps):
        E = [(u, v) for u, v in h.edges if set(h.predecessors(u)) == set(h.predecessors(v)) - {u}]
        if not E: break
        u, v = rng.choice(E); h.remove_edge(u, v); h.add_edge(v, u)
    return h


def effect(M, h, q):
    """Effect of X on Y in graph h for the joint of M, by the direct causes of X in h (always a valid set)."""
    P = sorted(h.predecessors("X")); s = 0.0
    for b in cells(len(P)):
        c = dict(zip(P, b)); w = M.p(c, {} if q == "ate" else {"X": 1}) if P else 1.0; s += w * (M.p({"Y": 1}, {"X": 1, **c}) - M.p({"Y": 1}, {"X": 0, **c})) if w > 1e-12 else 0.0
    return s


def twins4(n, seed, sizes, hard=False, two=None, m=4, skip=()):
    """n pairs. two=None: every other pair needs two variables in at least one question, the others are free (training); two=True: all of them (evaluation)."""
    rng = random.Random(seed); out = []; seen = set(skip)
    while len(out) < n:
        r = None; t = len(out) % 2 == 0 if two is None else two
        while not r or r[0]["prompt"] in seen or r[1]["prompt"] in seen: r = twin4(rng, "ett" if len(out) % 3 == 2 else "ate", rng.choice(sizes), None, hard, t, m)
        seen |= {r[0]["prompt"], r[1]["prompt"]}; out.append(dict(id=f"two{seed}_{len(out)}", set="two", a=r[0], b=r[1]))
    return out


def twin4(rng, q, n, stat=None, hard=True, two=False, m=4):
    """Round 122, third version. The second graph is reached by several covered reversals. With hard, no listed set holds every direct cause of X in either graph, so that a valid set cannot be read off the arrows into X.
    With two, the listed valid set has two variables in at least one of the two questions. m listed sets, one valid per question."""
    tick = lambda k: stat.__setitem__(k, stat.get(k, 0) + 1) if stat is not None else None
    g = random_dag(rng, n); ok = lambda x: "Y" not in x.predecessors("X") and "X" in nx.ancestors(x, "Y") and not is_cladder_like(x)
    if g is None or not ok(g) or (hard and not g.in_degree("X")): return None
    h = walk(g, rng)
    if not ok(h) or set(g.predecessors("X")) == set(h.predecessors("X")) or (hard and not h.in_degree("X")): return None
    V = [v for v in g if v not in ("X", "Y")]; P = [()] + [(v,) for v in V] + [(a, b) for i, a in enumerate(V) for b in V[i + 1:]]; vg, vh = {S: valid(g, S) for S in P}, {S: valid(h, S) for S in P}
    if any(vg[S] and vh[S] for S in P): return None
    full = lambda S: set(g.predecessors("X")) <= set(S) or set(h.predecessors("X")) <= set(S); keep = [S for S in P if not (hard and full(S))]; A, B = [S for S in keep if vg[S]], [S for S in keep if vh[S]]
    if not A or not B: tick("no such set"); return None
    least = lambda L: [S for S in L if len(S) < 2 or not any((v,) in L for v in S)]; A, B = least(A), least(B); w = rng.choice([S for S in A if len(S) == 2] or A); e = rng.choice([S for S in B if len(S) == 2] or B); w, e = () if () in A else w, () if () in B else e      # adjusting for nothing is always listed
    if two and max(len(w), len(e)) < 2: tick("one variable is enough"); return None
    D = [S for S in keep if not vg[S] and not vh[S]]; dg, dh = nx.descendants(g, "X"), nx.descendants(h, "X"); clean = [S for S in D if len(S) == 2 and not set(S) & (dg | dh)]; rng.shuffle(clean); rng.shuffle(D)
    tx = Text(g, rng); ty = Text(h, rng, tx); k = tx.order.index; L = [tuple(sorted(S, key=k)) for S in dict.fromkeys([w, e, (), *clean[:2], *D])][:m]
    if len(L) < m: tick("too few sets"); return None
    rng.shuffle(L); K = list(dict.fromkeys(b for S in L for b in blocks(q, S)))
    for _ in range(60):
        M = Model.draw(g, rng); a, b = effect(M, g, q), effect(M, h, q)
        if min(abs(a), abs(b)) < .035 or a * b > 0: continue
        T = {x: round(M.p({x[0]: 1}, dict(x[1])), 2) for x in K}
        if all(0 < t < 1 for t in T.values()): break
    else: tick("no numbers"); return None
    up = rng.random() < .5; r = [question(q, tx, T, L, up, a), question(q, ty, T, L, up, b)]
    if None in r or r[0]["label"] == r[1]["label"]: tick("rounding"); return None
    if rng.random() < .5: r.reverse()
    return r
