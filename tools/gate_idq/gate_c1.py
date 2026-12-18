"""C1: tran voi du lieu huu han. PC / hill-climbing (BIC) o n=1000, 5000 tren cac mang dev;
so sanh tren cac truy van (X,Y) nhap nhang THAT (gac_amb va IDA spread>=0.02 theo C0):
  DO_ida : data-only, tap cha IDA co ATE trung vi (tren CPDAG hoc duoc)
  DO_nd  : data-only, dieu chinh moi nut khong phai (co the) hau due cua X trong CPDAG hoc duoc
  O3     : ORACLE tra loi dung moi canh vo huong trong thanh phan chuoi cua X (huong that, hoac "khong co canh" => xoa canh)
  Od     : ORACLE chi tra loi huong (canh khong that giu nguyen vo huong)
  Ov     : nhu Od nhung dua tren quyen phu quyet cua du lieu: bo qua cau tra loi tao v-structure moi / chu trinh
Chi so: tap dieu chinh hop le (tieu chi Perkovic tren DAG that) va sai so tuyet doi ATE.
Chay: python -I gate_c1.py out.json.gz
"""
import sys, json, gzip, time, hashlib
sys.path.insert(0, '/home/user/DA/tools/gate_idq')
import numpy as np, networkx as nx
from multiprocessing import Pool
from nets import *
from gcommon import *
from ve import BN, sample
from learners import learn_cpdag, _strata

NS = (1000, 5000)
SEEDS = (0, 1, 2)
ALGS = ('pc', 'hc')
Q_PER_NET = 40
MIN_Q = 3


def seed_of(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def est_ate(Xd, idx, cards, x, y, Z):
    """Uoc luong ATE_Z = sum_z P(z)[P(y*=0|x=1,z)-P(y*=0|x=0,z)] tu du lieu; None neu khong co tang hop le."""
    xi, yi = idx[x], idx[y]
    Zi = [idx[z] for z in sorted(Z)]
    n = Xd.shape[0]
    if Zi:
        _, key = np.unique(Xd[:, Zi], axis=0, return_inverse=True)
        key = np.asarray(key).reshape(-1); m = int(key.max()) + 1
    else:
        key = np.zeros(n, dtype=np.int64); m = 1
    xs = Xd[:, xi]; ys = (Xd[:, yi] == 0)
    n1 = np.bincount(key[xs == 1], minlength=m); n0 = np.bincount(key[xs == 0], minlength=m)
    y1 = np.bincount(key[(xs == 1) & ys], minlength=m); y0 = np.bincount(key[(xs == 0) & ys], minlength=m)
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any(): return None
    w = (n1 + n0)[ok].astype(float)
    return float((w * (y1[ok] / n1[ok] - y0[ok] / n0[ok])).sum() / w.sum())


def und_component(g, x):
    seen = {x}; st = [x]; es = []
    while st:
        u = st.pop()
        for v in sorted(g.und[u]):
            es.append((u, v))
            if v not in seen: seen.add(v); st.append(v)
    return es


def oracle_graph(H0, G, x, mode):
    H = H0.copy()
    es = und_component(H0, x)
    seen = set()
    for u, v in es:                                     # BFS tu x: gan x truoc
        e = frozenset((u, v))
        if e in seen: continue
        seen.add(e)
        if v not in H.und[u]: continue
        if G.has_edge(u, v): a, b = u, v
        elif G.has_edge(v, u): a, b = v, u
        else:
            if mode == 'o3':
                H.und[u].discard(v); H.und[v].discard(u)
            continue
        if mode == 'ov':
            T = H.copy(); T.orient(a, b); meek(T)
            if not consistent_with(T, H):
                continue
            H = T
        else:
            H.orient(a, b); meek(H)
    return H


def choose_median(Hx, x, y, Xd, idx, cards, cand):
    """Chon tap cha trong cand co ATE uoc luong trung vi (IDA trung vi); y in tap => hieu ung 0."""
    vals = []
    for Z in cand:
        if y in Z: vals.append((0.0, Z)); continue
        a = est_ate(Xd, idx, cards, x, y, Z)
        vals.append((0.0 if a is None else a, Z))
    vals.sort(key=lambda t: t[0])
    return vals[(len(vals) - 1) // 2]


def run_net(args):
    name, d, queries = args
    t0 = time.time()
    nodes, edges = d['nodes'], d['edges']
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges)
    bn = BN(d); idx = bn.idx
    cards = [bn.card[v] for v in nodes]
    order = list(nx.topological_sort(G))
    truth = {}
    for x, y in queries:
        a = bn.adj_effect(x, sorted(G.predecessors(x)), y, max_size=2_000_000)
        truth[(x, y)] = a
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed_of(name) + seed)
        Xfull = sample(bn, max(NS), rng, order).astype(np.int64)
        for n in NS:
            Xd = Xfull[:n]
            for alg in ALGS:
                Hc = learn_cpdag(alg, Xd, nodes, cards)
                gold_sk = frozenset(frozenset(e) for e in edges)
                sk = Hc.skeleton()
                cache = {}
                for (x, y) in queries:
                    ate_t = truth[(x, y)]
                    if ate_t is None: continue
                    if x not in cache:
                        pol = {}
                        cand = parent_sets(Hc, x, cap_nb=10)
                        if not cand: cand = [frozenset(Hc.par[x])]
                        pol['do_ida'] = cand
                        pdx = poss_de(Hc, x)
                        pol['do_nd'] = [frozenset(set(nodes) - pdx)]
                        for mode in ('o3', 'od', 'ov'):
                            H = oracle_graph(Hc, G, x, mode)
                            c2 = parent_sets(H, x, cap_nb=10)
                            if not c2: c2 = [frozenset(H.par[x])]
                            pol[mode] = c2
                        cache[x] = pol
                    rec = dict(net=name, family=family(name), x=x, y=y, n=n, alg=alg, seed=seed, ate_true=ate_t,
                               skel_fp=len(sk - gold_sk), skel_fn=len(gold_sk - sk))
                    for pn, cand in cache[x].items():
                        _, Z = choose_median(Hc, x, y, Xd, idx, cards, cand)
                        if y in Z:
                            valid = False; ate_hat = 0.0
                        else:
                            valid = valid_adjustment_dag(G, x, y, Z)
                            a = est_ate(Xd, idx, cards, x, y, Z); ate_hat = 0.0 if a is None else a
                        rec[pn + '_valid'] = int(valid); rec[pn + '_err'] = abs(ate_hat - ate_t); rec[pn + '_nz'] = len(Z)
                        rec[pn + '_ncand'] = len(cand)
                    out.append(rec)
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
        if len(q) < MIN_Q: continue
        rr = np.random.default_rng(seed_of(r['net']))
        if len(q) > Q_PER_NET:
            q = [q[i] for i in sorted(rr.choice(len(q), Q_PER_NET, replace=False))]
        jobs.append((r['net'], nets[r['net']], q))
    print('mang', len(jobs), 'ho', len({family(j[0]) for j in jobs}), 'truy van', sum(len(j[2]) for j in jobs), flush=True)
    t0 = time.time(); allrec = []
    with Pool(4) as p:
        for name, recs, secs in p.imap_unordered(run_net, jobs):
            allrec += recs
            print(name, len(recs), secs, 's', round(time.time() - t0), flush=True)
    with gzip.open(outp, 'wt') as f:
        json.dump(allrec, f)
    print('done', len(allrec), round(time.time() - t0), 's')
