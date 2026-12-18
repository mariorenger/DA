"""Suy dien chinh xac nho (variable elimination bang einsum) tu CPD da cache; lay mau thuan."""
import numpy as np, itertools


class BN:
    def __init__(self, d):
        self.nodes = d['nodes']; self.card = d['card']; self.cpds = d['cpds']
        self.idx = {v: i for i, v in enumerate(self.nodes)}
        self.factors = []
        for v in self.nodes:
            ev, vals, _ = self.cpds[v]
            arr = np.asarray(vals).reshape([self.card[v]] + [self.card[e] for e in ev])
            self.factors.append(([v] + list(ev), arr))
        self.par = {v: list(self.cpds[v][0]) for v in self.nodes}

    def joint(self, Q, max_size=3_000_000, factors=None):
        """P(Q) (chuan hoa) duoi dang (vars, array). Tra ve None neu bang qua lon."""
        Q = list(Q)
        fs = list(self.factors if factors is None else factors)
        elim = {v for f in fs for v in f[0]} - set(Q)
        while elim:
            # min-weight greedy
            best, bw = None, None
            for v in elim:
                nb = set()
                for f in fs:
                    if v in f[0]: nb |= set(f[0])
                w = int(np.prod([self.card[u] for u in nb]))
                if bw is None or w < bw: best, bw = v, w
            if bw > max_size: return None
            v = best; elim.discard(v)
            inv = [f for f in fs if v in f[0]]; fs = [f for f in fs if v not in f[0]]
            vs = []
            for f in inv:
                for u in f[0]:
                    if u not in vs: vs.append(u)
            lab = {u: i for i, u in enumerate(vs)}
            args = []
            for f in inv:
                args += [f[1], [lab[u] for u in f[0]]]
            out = [lab[u] for u in vs if u != v]
            arr = np.einsum(*args, out, optimize=True)
            fs.append(([u for u in vs if u != v], arr))
        vs = []
        for f in fs:
            for u in f[0]:
                if u not in vs: vs.append(u)
        lab = {u: i for i, u in enumerate(vs)}
        args = []
        for f in fs:
            args += [f[1], [lab[u] for u in f[0]]]
        arr = np.einsum(*args, [lab[u] for u in Q], optimize=True)
        s = arr.sum()
        return Q, arr / s

    def do_marginal(self, x, xstate, y):
        """P(y | do(x=xstate)) bang cat canh vao x (truncated factorization)."""
        fs = []
        for vars_, arr in self.factors:
            if vars_[0] == x:
                # thay CPD cua x bang delta
                delta = np.zeros(self.card[x]); delta[xstate] = 1.0
                fs.append(([x], delta))
            else:
                fs.append((vars_, arr))
        r = self.joint([y], factors=fs)
        return None if r is None else r[1]

    def adj_effect(self, x, Z, y, xs=(0, 1), ys=0, max_size=3_000_000):
        """ATE_Z = sum_z P(z)[P(y=ys|x=xs[1],z)-P(y=ys|x=xs[0],z)] (z voi P(x,z)>0 cho ca hai trang thai)."""
        Z = list(Z)
        r = self.joint([y, x] + Z, max_size=max_size)
        if r is None: return None
        _, P = r                                  # chieu: y, x, Z...
        # P(x, z) va P(y, x, z)
        Pxz = P.sum(axis=0)                       # x, Z
        Pz = Pxz.sum(axis=0)                      # Z
        Pyxz = P[ys]                              # x, Z
        with np.errstate(divide='ignore', invalid='ignore'):
            cond = np.where(Pxz > 0, Pyxz / Pxz, 0.0)
        ok = (Pxz[xs[0]] > 0) & (Pxz[xs[1]] > 0)
        w = Pz * ok
        if w.sum() <= 0: return None
        return float((w * (cond[xs[1]] - cond[xs[0]])).sum() / w.sum())


def sample(bn, n, rng, order):
    """Lay mau thuan n dong, tra ve ndarray (n, #nodes) theo bn.nodes."""
    out = np.zeros((n, len(bn.nodes)), dtype=np.int16)
    for v in order:
        ev, vals, _ = bn.cpds[v]
        k = bn.card[v]
        vals = np.asarray(vals).reshape(k, -1)
        if ev:
            cards = [bn.card[e] for e in ev]
            col = np.zeros(n, dtype=np.int64)
            for e, c in zip(ev, cards):
                col = col * c + out[:, bn.idx[e]]
        else:
            col = np.zeros(n, dtype=np.int64)
        cum = np.cumsum(vals, axis=0)             # (k, ncols)
        u = rng.random(n)
        cc = cum[:, col]                          # (k, n)
        out[:, bn.idx[v]] = np.minimum((u[None, :] > cc).sum(axis=0), k - 1)
    return out
