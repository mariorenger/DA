"""Thu vien do thi cho cong ID-Query: PDAG, Meek R1-R4, CPDAG tu DAG, tap cha IDA,
tieu chi dieu chinh tong quat (Perkovic 2017) o muc DAG va lan truyen len CPDAG/MPDAG,
lay mau mo rong DAG trong MEC. Khong co du lieu lon.
"""
import itertools, random
import networkx as nx


class PDAG:
    def __init__(self, nodes):
        self.nodes = list(nodes)
        self.par = {v: set() for v in nodes}
        self.ch = {v: set() for v in nodes}
        self.und = {v: set() for v in nodes}

    def copy(self):
        g = PDAG(self.nodes)
        for v in self.nodes:
            g.par[v] = set(self.par[v]); g.ch[v] = set(self.ch[v]); g.und[v] = set(self.und[v])
        return g

    def adj(self, a, b):
        return b in self.par[a] or b in self.ch[a] or b in self.und[a]

    def add_und(self, a, b):
        self.und[a].add(b); self.und[b].add(a)

    def orient(self, a, b):  # a->b
        self.und[a].discard(b); self.und[b].discard(a)
        self.ch[a].add(b); self.par[b].add(a)

    def undirected_edges(self):
        return {frozenset((a, b)) for a in self.nodes for b in self.und[a]}

    def directed_edges(self):
        return {(a, b) for a in self.nodes for b in self.ch[a]}

    def skeleton(self):
        return {frozenset((a, b)) for a in self.nodes for b in (self.ch[a] | self.und[a])}


def meek(g):
    """Meek R1-R4 tại cho, sua tai cho g. Tra ve g."""
    ch = True
    while ch:
        ch = False
        for a in g.nodes:
            for b in list(g.und[a]):
                if b not in g.und[a]:
                    continue
                # thu dinh huong a->b
                r = False
                for c in g.par[a]:                      # R1
                    if c != b and not g.adj(c, b):
                        r = True; break
                if not r and (g.ch[a] & g.par[b]):      # R2
                    r = True
                if not r:                               # R3
                    ws = [w for w in g.und[a] if w != b and w in g.par[b]]
                    for w1, w2 in itertools.combinations(ws, 2):
                        if not g.adj(w1, w2):
                            r = True; break
                if not r:                               # R4: a-c, c->d->b, c,b khong ke, a ke d
                    for d in g.par[b]:
                        if d == a or not g.adj(a, d):
                            continue
                        for c in g.par[d]:
                            if c in g.und[a] and c != b and not g.adj(c, b):
                                r = True; break
                        if r: break
                if r:
                    g.orient(a, b); ch = True
    return g


def cpdag_from_dag(nodes, edges):
    D = PDAG(nodes)
    for a, b in edges:
        D.add_und(a, b)
    ps = {v: [] for v in nodes}
    for a, b in edges:
        ps[b].append(a)
    adjset = {frozenset(e) for e in edges}
    mark = set()
    for c in nodes:
        for a, b in itertools.combinations(ps[c], 2):
            if frozenset((a, b)) not in adjset:
                mark.add((a, c)); mark.add((b, c))
    for a, c in mark:
        D.orient(a, c)
    return meek(D)


def vstructs(g):
    s = set()
    for c in g.nodes:
        for a, b in itertools.combinations(sorted(g.par[c]), 2):
            if not g.adj(a, b):
                s.add((a, c, b))
    return s


def has_cycle(g):
    G = nx.DiGraph(); G.add_nodes_from(g.nodes)
    for a in g.nodes:
        for b in g.ch[a]:
            G.add_edge(a, b)
    return not nx.is_directed_acyclic_graph(G)


def consistent_with(g, base):
    """g (sau Meek) khong tao v-structure moi so voi base va khong co chu trinh."""
    return vstructs(g) <= vstructs(base) and not has_cycle(g)


def poss_de(g, x):
    """PossDe(x): nut den duoc bang duong 'co the nhan qua' (->, hoac -). Tinh ca x."""
    seen = {x}; st = [x]
    while st:
        u = st.pop()
        for w in (g.ch[u] | g.und[u]):
            if w not in seen:
                seen.add(w); st.append(w)
    return seen


def poss_an(g, x):
    seen = {x}; st = [x]
    while st:
        u = st.pop()
        for w in (g.par[u] | g.und[u]):
            if w not in seen:
                seen.add(w); st.append(w)
    return seen


def parent_sets(g, x, cap_nb=10):
    """Cac tap cha kha di cua x trong CPDAG/MPDAG g (IDA cuc bo, Maathuis 2009), moi tap
    duoc xac nhan bang dinh huong + Meek + kiem tra nhat quan. Tra ve list frozenset hoac None neu qua lon."""
    U = sorted(g.und[x])
    if len(U) > cap_nb:
        return None
    pa = set(g.par[x])
    out = []
    for k in range(len(U) + 1):
        for S in itertools.combinations(U, k):
            # S la clique va ke voi moi cha co huong
            if any(not g.adj(s, p) for s in S for p in pa):
                continue
            if any(not g.adj(s1, s2) for s1, s2 in itertools.combinations(S, 2)):
                continue
            h = g.copy()
            for s in S:
                h.orient(s, x)
            for o in U:
                if o not in S:
                    h.orient(x, o)
            meek(h)
            if consistent_with(h, g):
                out.append(frozenset(pa | set(S)))
    return out


def random_extension(g, rng):
    """DAG ngau nhien trong MEC cua g (CPDAG/MPDAG): dinh huong ngau nhien tung canh + Meek. None neu that bai."""
    h = g.copy()
    base_v = vstructs(g)
    while True:
        es = sorted(tuple(sorted(e)) for e in h.undirected_edges())
        if not es:
            break
        a, b = rng.choice(es)
        if rng.random() < 0.5:
            a, b = b, a
        h.orient(a, b)
        meek(h)
    if vstructs(h) != base_v or has_cycle(h):
        return None
    return h


# ---------- tieu chi dieu chinh (Perkovic 2017) tren DAG ----------
def forb_dag(D, x, y):
    """Forb(x,y,D) = hau due (ke ca ban than) cua cac nut tren duong nhan qua co thuc tu x den y, khac x. D: nx.DiGraph."""
    anc_y = nx.ancestors(D, y) | {y}
    on_path = (nx.descendants(D, x) & anc_y)  # nut != x tren duong nhan qua x->..->y
    forb = set()
    for w in on_path:
        forb |= nx.descendants(D, w) | {w}
    return forb, on_path


def valid_adjustment_dag(D, x, y, Z):
    """Z hop le (adjustment criterion, Perkovic 2017) tai DAG D cho (x,y). D: nx.DiGraph."""
    Z = set(Z)
    if x in Z or y in Z:
        return False
    forb, on_path = forb_dag(D, x, y)
    if Z & forb:
        return False
    # proper backdoor graph: bo canh dau x->c voi c tren duong nhan qua toi y
    H = D.copy()
    for c in on_path:
        if H.has_edge(x, c):
            H.remove_edge(x, c)
    return nx.is_d_separator(H, {x}, {y}, Z)


def to_nx(g):
    G = nx.DiGraph(); G.add_nodes_from(g.nodes)
    for a in g.nodes:
        for b in g.ch[a]:
            G.add_edge(a, b)
    return G


def adjust_set_cpdag(g, x, y):
    """Adjust(x,y,g) = PossAn({x,y}) \\ Forb(x,y,g); None neu khong amenable. g: CPDAG/MPDAG (PDAG)."""
    pdx = poss_de(g, x)
    if y not in pdx:
        return None
    # amenable: moi duong nhan-qua-co-the tu x den y bat dau bang canh co huong
    for w in g.und[x]:
        # co duong nhan qua co the tu w toi y khong qua x
        seen = {w, x}; st = [w]; hit = (w == y)
        while st and not hit:
            u = st.pop()
            for v in (g.ch[u] | g.und[u]):
                if v == y:
                    hit = True; break
                if v not in seen:
                    seen.add(v); st.append(v)
        if hit:
            return None
    on_path = {w for w in pdx if w != x and y in poss_de(g, w)}
    forb = set()
    for w in on_path:
        forb |= poss_de(g, w)
    adj = (poss_an(g, x) | poss_an(g, y)) - forb - {x, y}
    return adj
