"""C2: oracle co nhieu (loi co dinh theo canh) tren CPDAG hoc duoc (PC/HC), ngan sach B canh.
Chinh sach: engine (hoi canh ke X giam |tap cha| nhieu nhat, thich ung), random-B, ask-all (BFS tu X),
greedy kieu MosaCD (canh co lan truyen Meek lon nhat, khong biet X), posterior (engine chon, suy dien xac suat tren cac huong hoa).
Moi chinh sach cung ap quyen phu quyet cua du lieu (bo qua cau tra loi tao v-structure moi / chu trinh).
Chay: python -I gate_c2.py out.json.gz
"""
import sys, json, gzip, time, hashlib, math
sys.path.insert(0, '/home/user/DA/tools/gate_idq')
import numpy as np, networkx as nx
from multiprocessing import Pool
from nets import *
from gcommon import *
from ve import BN, sample
from learners import learn_cpdag
from gate_c1 import est_ate, und_component, choose_median, seed_of

NS = (1000, 5000)
ALGS = ('pc', 'hc')
EPS = (0.0, 0.1, 0.15, 0.2, 0.3, 0.4)
REPS = 6
B = 4
POLS = ('engine', 'random', 'askall', 'greedy', 'posterior')


def make_answer(G, ue, eps):
    def ans(u, v):
        if G.has_edge(u, v): a, b = u, v
        elif G.has_edge(v, u): a, b = v, u
        else: a = None
        if a is None:
            if ue[0] < eps:
                return ('dir', u, v) if ue[1] < .5 else ('dir', v, u)
            return ('none',)
        if ue[0] < eps: return ('dir', b, a)
        return ('dir', a, b)
    return ans


def apply_answer(H, u, v, ans):
    if ans[0] == 'none':
        H.und[u].discard(v); H.und[v].discard(u); return H
    T = H.copy(); T.orient(ans[1], ans[2]); meek(T)
    return T if consistent_with(T, H) else H            # quyen phu quyet cua du lieu


def n_sets(T, x):
    if x in T.und and not T.und[x]: return 1
    ps = parent_sets(T, x, cap_nb=8)
    return len(ps) if ps else 99


def pick_engine(H, x):
    best, bs = None, None
    for w in sorted(H.und[x]):
        sc = []
        for a, b in ((x, w), (w, x)):
            T = H.copy(); T.orient(a, b); meek(T)
            if consistent_with(T, H): sc.append(n_sets(T, x))
        if not sc: continue
        s = np.mean(sc)
        if bs is None or s < bs: best, bs = (x, w), s
    return best


def pick_greedy(H, x):
    best, bs = None, -1
    for u, v in und_component(H, x):
        sc = []
        for a, b in ((u, v), (v, u)):
            T = H.copy(); T.orient(a, b); meek(T)
            if consistent_with(T, H): sc.append(len(H.undirected_edges()) - len(T.undirected_edges()))
        if sc and np.mean(sc) > bs: best, bs = (u, v), np.mean(sc)
    return best


def run_policy(pol, Hc, G, x, ansf, eps, rng):
    H = Hc.copy()
    if pol == 'askall':
        done = set()
        for u, v in und_component(Hc, x):
            e = frozenset((u, v))
            if e in done or v not in H.und[u]: continue
            done.add(e); H = apply_answer(H, u, v, ansf(u, v))
        return H
    if pol == 'random':
        es = sorted(tuple(sorted(e)) for e in {frozenset(t) for t in und_component(Hc, x)})
        order = list(rng.permutation(len(es)))
        q = 0
        for i in order:
            if q >= B: break
            u, v = es[i]
            if v not in H.und[u]: continue
            H = apply_answer(H, u, v, ansf(u, v)); q += 1
        return H
    if pol == 'engine':
        for _ in range(B):
            e = pick_engine(H, x)
            if e is None: break
            H = apply_answer(H, e[0], e[1], ansf(*e))
        return H
    if pol == 'greedy':
        for _ in range(B):
            e = pick_greedy(H, x)
            if e is None: break
            H = apply_answer(H, e[0], e[1], ansf(*e))
        return H
    raise ValueError(pol)


def posterior_sets(Hc, G, x, ansf, eps, rng):
    """Chon B canh ke X (khong thich ung, theo |tap cha| ban dau), hoi, roi MAP cua tap cha qua cac huong hoa lay mau."""
    es = []
    H = Hc.copy()
    for _ in range(B):
        e = pick_engine(H, x)
        if e is None: break
        es.append(e)
        # gia su huong dau tien de chon canh tiep theo khac (khong thich ung theo cau tra loi)
        T = H.copy(); T.orient(*e); meek(T)
        H = T if consistent_with(T, H) else H
        if not H.und[x]: break
    answers = {frozenset(e): ansf(*e) for e in es}
    comp_edges = {frozenset(t) for t in und_component(Hc, x)}
    K = 300; seen = {}; r = np.random.default_rng(rng.integers(1 << 30))
    pyr = __import__('random').Random(int(r.integers(1 << 30)))
    for _ in range(K):
        h = random_extension(Hc, pyr)
        if h is None: continue
        o = frozenset((a, b) for a, b in h.directed_edges() if frozenset((a, b)) in comp_edges)
        seen[o] = frozenset(h.par[x])
    if not seen: return [frozenset(Hc.par[x])]
    lw = {}
    for o, pa in seen.items():
        l = 0.0
        for e, an in answers.items():
            e2 = tuple(e)
            if an[0] == 'none':
                l += math.log(max(eps, 1e-3)) if True else 0   # canh khong that trong CPDAG hoc duoc: hiem, phat
            else:
                match = (an[1], an[2]) in o
                l += math.log(1 - eps if match else max(eps, 1e-3))
        lw[pa] = np.logaddexp(lw.get(pa, -1e18), l)
    best = max(lw, key=lw.get)
    return [best]


def run_net(args):
    name, d, queries = args
    t0 = time.time()
    nodes, edges = d['nodes'], d['edges']
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges)
    bn = BN(d); idx = bn.idx; cards = [bn.card[v] for v in nodes]
    order = list(nx.topological_sort(G))
    xs = sorted({x for x, _ in queries})
    qby = {x: [y for xx, y in queries if xx == x] for x in xs}
    out = []
    seed = 0
    rng0 = np.random.default_rng(seed_of(name) + seed)
    Xfull = sample(bn, max(NS), rng0, order).astype(np.int64)
    for n in NS:
        Xd = Xfull[:n]
        for alg in ALGS:
            Hc = learn_cpdag(alg, Xd, nodes, cards)
            for x in xs:
                ys = qby[x]
                cand = parent_sets(Hc, x, cap_nb=10)
                if not cand: cand = [frozenset(Hc.par[x])]
                zs = {'do_ida': cand, 'do_nd': [frozenset(set(nodes) - poss_de(Hc, x))]}
                def evalz(cl, y):
                    _, Z = choose_median(Hc, x, y, Xd, idx, cards, cl)
                    return int((y not in Z) and valid_adjustment_dag(G, x, y, Z))
                for pn, cl in zs.items():
                    for y in ys:
                        out.append(dict(net=name, family=family(name), n=n, alg=alg, x=x, y=y, pol=pn, eps=0.0, rep=0, valid=evalz(cl, y)))
                for rep in range(REPS):
                    rr = np.random.default_rng(seed_of(name + x) + 1000 * rep + n)
                    ues = {}
                    def ue_of(u, v, rr=rr, ues=ues):
                        e = frozenset((u, v))
                        if e not in ues: ues[e] = (float(rr.random()), float(rr.random()))
                        return ues[e]
                    for eps in EPS:
                        if eps == 0.0 and rep > 0: continue
                        for pol in POLS:
                            def ansf(u, v, eps=eps, ue_of=ue_of):
                                return make_answer(G, ue_of(u, v), eps)(u, v)
                            rng = np.random.default_rng(rep * 7 + 1)
                            if pol == 'posterior':
                                cl = posterior_sets(Hc, G, x, ansf, eps, rng)
                            else:
                                H = run_policy(pol, Hc, G, x, ansf, eps, rng)
                                cl = parent_sets(H, x, cap_nb=10) or [frozenset(H.par[x])]
                            for y in ys:
                                out.append(dict(net=name, family=family(name), n=n, alg=alg, x=x, y=y, pol=pol, eps=eps, rep=rep, valid=evalz(cl, y)))
    return name, out, round(time.time() - t0, 1)


if __name__ == '__main__':
    outp = sys.argv[1]
    sp = json.load(open('/home/user/DA/tools/gate_idq/split.json'))
    dev = set(sp['dev_families'])
    rows = json.load(open('/home/user/DA/tools/gate_idq/results/c0_rows.json'))
    nets, _ = load_all()
    jobs = []
    for r in rows:
        if r['family'] not in dev or not r.get('ida_possible'): continue
        q = [(x['x'], x['y']) for x in r['recs'] if x.get('gac_amb') and x.get('ida_spread', 0) >= 0.02]
        if len(q) < 3: continue
        rr = np.random.default_rng(seed_of(r['net']))
        if len(q) > 40: q = [q[i] for i in sorted(rr.choice(len(q), 40, replace=False))]   # cung truy van voi C1
        jobs.append((r['net'], nets[r['net']], q))
    if len(sys.argv) > 2: jobs = jobs[:int(sys.argv[2])]
    print('mang', len(jobs), flush=True)
    t0 = time.time(); allrec = []
    with Pool(4) as p:
        for name, recs, secs in p.imap_unordered(run_net, jobs):
            allrec += recs
            print(name, len(recs), secs, 's', round(time.time() - t0), flush=True)
    with gzip.open(outp, 'wt') as f:
        json.dump(allrec, f)
    print('done', len(allrec), round(time.time() - t0), 's')
