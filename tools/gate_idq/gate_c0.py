"""C0: ti le truy van (X,Y) (Y la hau due that cua X) co ATE KHONG dinh danh duoc tu CPDAG vang.
Ba thuoc do:
  cons : X co it nhat mot canh vo huong (tieu chi bao thu cua EVAL_5 muc 3.2)
  gac  : khong ton tai tap dieu chinh hop le theo tieu chi dieu chinh tong quat (Perkovic 2017):
         khong amenable, hoac Adjust(X,Y,C) khong hop le o MOT DAG nao trong MEC (lay mau K DAG;
         lay mau chi co the lam lo vi pham => gac_amb la can duoi cua nhap nhang that)
  ida  : (can CPD) tap cha IDA cho ATE khac nhau: max-min ATE_j >= tol, ATE_j = hieu P(y*=0|x=1,z)-P(y*=0|x=0,z) hieu chinh theo tap cha j
Chay: python -I gate_c0.py out.json
"""
import sys, json, random, time, hashlib
sys.path.insert(0, '/home/user/DA/tools/gate_idq')
import numpy as np, networkx as nx
from multiprocessing import Pool
from nets import *
from gcommon import *
from ve import BN

K_EXT = 30
Q_CAP = 150
N_CPD_MAX = 60
TOLS = (0.01, 0.02, 0.05)
MAXNODE_GAC = 150


def seed_of(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def run_net(args):
    name, d = args
    t0 = time.time()
    rng = random.Random(seed_of(name))
    nodes, edges = d['nodes'], d['edges']
    G = nx.DiGraph(); G.add_nodes_from(nodes); G.add_edges_from(edges)
    C = cpdag_from_dag(nodes, edges)
    desc = {x: nx.descendants(G, x) for x in nodes}
    nq = sum(len(v) for v in desc.values())
    row = dict(net=name, family=family(name), n_nodes=len(nodes), n_edges=len(edges),
               n_und=len(C.undirected_edges()), nq=nq)
    nontriv = [(x, y) for x in nodes if C.und[x] for y in desc[x]]
    row['nq_cons'] = len(nontriv)
    row['gac_done'] = len(nodes) <= MAXNODE_GAC
    row['ida_possible'] = bool(d['has_cpd'] and len(nodes) <= N_CPD_MAX)
    if not nontriv:
        row.update(sampled=0, w=0.0, recs=[], secs=round(time.time() - t0, 2)); return row
    sample = nontriv if len(nontriv) <= Q_CAP else rng.sample(nontriv, Q_CAP)
    row['sampled'] = len(sample); row['w'] = len(nontriv) / len(sample)
    # lay mau K DAG trong MEC
    exts = []
    if len(nodes) <= MAXNODE_GAC:
        tries = 0
        while len(exts) < K_EXT and tries < 3 * K_EXT:
            h = random_extension(C, rng); tries += 1
            if h is not None: exts.append(to_nx(h))
    row['k_ext'] = len(exts)
    bn = BN(d) if (d['has_cpd'] and len(nodes) <= N_CPD_MAX) else None
    pa_cache = {}
    recs = []
    for x, y in sample:
        rec = dict(x=x, y=y)
        if exts:
            Z = adjust_set_cpdag(C, x, y)
            if Z is None:
                rec['gac_amb'] = 1; rec['why'] = 'non_amenable'
            else:
                bad = any(not valid_adjustment_dag(D, x, y, Z) for D in exts)
                rec['gac_amb'] = int(bad); rec['why'] = 'invalid' if bad else 'ok'
        if bn is not None:
            if x not in pa_cache:
                pa_cache[x] = parent_sets(C, x, cap_nb=10)
            ps = pa_cache[x]
            if ps is not None and bn.card[x] >= 2:
                ates = []
                for Zs in ps:
                    if y in Zs:
                        ates.append(0.0); continue          # IDA: y la cha cua x trong DAG do => hieu ung 0
                    a = bn.adj_effect(x, sorted(Zs), y, max_size=500_000)
                    if a is None: ates = None; break
                    ates.append(a)
                if ates:
                    rec['ida_spread'] = float(max(ates) - min(ates)); rec['n_ps'] = len(ps)
        recs.append(rec)
    row['gac_done'] = bool(exts)
    row['ida_possible'] = bn is not None
    row['recs'] = recs
    row['secs'] = round(time.time() - t0, 2)
    return row


if __name__ == '__main__':
    out = sys.argv[1]
    sp = json.load(open('/home/user/DA/tools/gate_idq/split.json'))
    nets, _ = load_all()
    keep = sorted(n for ns in sp['members'].values() for n in ns)
    jobs = [(n, nets[n]) for n in keep]
    jobs.sort(key=lambda j: -len(j[1]['nodes']))
    t0 = time.time()
    with Pool(4) as p:
        rows = []
        for r in p.imap_unordered(run_net, jobs):
            rows.append(r)
            if len(rows) % 10 == 0: print(len(rows), round(time.time() - t0), 's', flush=True)
    json.dump(rows, open(out, 'w'))
    print('done', len(rows), round(time.time() - t0), 's')
