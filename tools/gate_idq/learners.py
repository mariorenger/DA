"""PC-stable (G^2) va hill-climbing BIC viet bang numpy cho du lieu roi rac (nhanh hon pgmpy)."""
import itertools, math
import numpy as np
from scipy.stats import chi2
from gcommon import PDAG, meek, cpdag_from_dag, vstructs


def _strata(X, cols, cards):
    key = np.zeros(X.shape[0], dtype=np.int64)
    for c in cols:
        key = key * cards[c] + X[:, c]
    return key


def g2_pvalue(X, cards, i, j, S):
    n = X.shape[0]
    ci, cj = cards[i], cards[j]
    z = _strata(X, S, cards) if S else np.zeros(n, dtype=np.int64)
    nz = int(np.prod([cards[c] for c in S])) if S else 1
    if n < 5 * (ci - 1) * (cj - 1) * nz:
        return 1.0                                   # it mau: coi la doc lap (thong le pcalg)
    idx = (z * ci + X[:, i]) * cj + X[:, j]
    cnt = np.bincount(idx, minlength=nz * ci * cj).reshape(nz, ci, cj).astype(float)
    rx = cnt.sum(2, keepdims=True); ry = cnt.sum(1, keepdims=True); tz = cnt.sum((1, 2), keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        e = rx * ry / tz
        g = 2 * np.nansum(np.where(cnt > 0, cnt * np.log(cnt / e), 0.0))
    nzx = (rx[:, :, 0] > 0).sum(1); nzy = (ry[:, 0, :] > 0).sum(1)
    df = int(((nzx - 1).clip(0) * (nzy - 1).clip(0)).sum())
    if df <= 0:
        return 1.0
    return float(chi2.sf(g, df))


def pc_stable(X, nodes, cards_list, alpha=0.01, max_depth=3):
    p = len(nodes)
    cards = list(cards_list)
    adj = {i: set(range(p)) - {i} for i in range(p)}
    sep = {}
    for depth in range(max_depth + 1):
        snap = {i: set(adj[i]) for i in adj}
        any_big = False
        for i in range(p):
            for j in sorted(snap[i]):
                if j < i or j not in adj[i]:
                    continue
                cand = sorted(snap[i] - {j})
                cand2 = sorted(snap[j] - {i})
                done = False
                for pool in (cand, cand2):
                    if len(pool) < depth: continue
                    any_big = True
                    for S in itertools.combinations(pool, depth):
                        if g2_pvalue(X, cards, i, j, list(S)) > alpha:
                            adj[i].discard(j); adj[j].discard(i); sep[(i, j)] = sep[(j, i)] = set(S); done = True; break
                    if done: break
        if not any_big:
            break
    g = PDAG(nodes)
    for i in range(p):
        for j in adj[i]:
            if i < j: g.add_und(nodes[i], nodes[j])
    # v-structures (sepset co ban, giai quyet xung dot: bo qua huong den sau neu da bi huong nguoc)
    marks = []
    for k in range(p):
        for i, j in itertools.combinations(sorted(adj[k]), 2):
            if j not in adj[i] and k not in sep.get((i, j), set()):
                marks.append((i, k, j))
    for i, k, j in marks:
        a, b, c = nodes[i], nodes[k], nodes[j]
        for u in (a, c):
            if b in g.und[u] and u not in g.ch[b]:
                g.orient(u, b)
    return meek(g)


class BicCache:
    def __init__(self, X, cards):
        self.X = X; self.cards = cards; self.n = X.shape[0]; self.c = {}

    def local(self, v, pa):
        key = (v, tuple(sorted(pa)))
        r = self.c.get(key)
        if r is not None: return r
        cards = self.cards
        k = cards[v]
        z = _strata(self.X, sorted(pa), cards) if pa else np.zeros(self.n, dtype=np.int64)
        nz = int(np.prod([cards[c] for c in pa])) if pa else 1
        cnt = np.bincount(z * k + self.X[:, v], minlength=nz * k).reshape(nz, k).astype(float)
        tot = cnt.sum(1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            ll = np.nansum(np.where(cnt > 0, cnt * np.log(cnt / tot), 0.0))
        r = ll - 0.5 * math.log(self.n) * nz * (k - 1)
        self.c[key] = r
        return r


def hill_climb(X, nodes, cards_list, max_indegree=4, max_iter=2000):
    p = len(nodes); cards = list(cards_list)
    bic = BicCache(X, cards)
    pa = {i: set() for i in range(p)}
    ch = {i: set() for i in range(p)}
    cur = {i: bic.local(i, []) for i in range(p)}

    def reach(a, b):          # b alcanzable desde a
        seen = {a}; st = [a]
        while st:
            u = st.pop()
            if u == b: return True
            for w in ch[u]:
                if w not in seen: seen.add(w); st.append(w)
        return False
    for _ in range(max_iter):
        best, bd = None, 1e-9
        for i in range(p):
            for j in range(p):
                if i == j: continue
                if i in pa[j]:
                    # xoa i->j
                    d = bic.local(j, pa[j] - {i}) - cur[j]
                    if d > bd: best, bd = ('del', i, j), d
                    # dao j->i
                    if len(pa[i]) < max_indegree and not _creates_cycle_rev(ch, i, j):
                        d = bic.local(j, pa[j] - {i}) - cur[j] + bic.local(i, pa[i] | {j}) - cur[i]
                        if d > bd: best, bd = ('rev', i, j), d
                else:
                    if j in pa[i]: continue
                    if len(pa[j]) >= max_indegree: continue
                    if reach(j, i): continue
                    d = bic.local(j, pa[j] | {i}) - cur[j]
                    if d > bd: best, bd = ('add', i, j), d
        if best is None: break
        op, i, j = best
        if op == 'add':
            pa[j].add(i); ch[i].add(j); cur[j] = bic.local(j, pa[j])
        elif op == 'del':
            pa[j].discard(i); ch[i].discard(j); cur[j] = bic.local(j, pa[j])
        else:
            pa[j].discard(i); ch[i].discard(j); pa[i].add(j); ch[j].add(i)
            cur[j] = bic.local(j, pa[j]); cur[i] = bic.local(i, pa[i])
    edges = [(nodes[i], nodes[j]) for j in range(p) for i in pa[j]]
    return edges


def _creates_cycle_rev(ch, i, j):
    """dao i->j thanh j->i: tao chu trinh neu co duong i ~> j khac canh truc tiep."""
    seen = {i}; st = [w for w in ch[i] if w != j]
    while st:
        u = st.pop()
        if u == j: return True
        if u in seen: continue
        seen.add(u); st.extend(ch[u])
    return False


def learn_cpdag(alg, X, nodes, cards_list):
    if alg == 'pc':
        return pc_stable(X, nodes, cards_list)
    edges = hill_climb(X, nodes, cards_list)
    return cpdag_from_dag(nodes, edges)
