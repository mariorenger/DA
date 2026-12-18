"""Nap mang (do thi + CPD), ten ho, loc ten co nghia. Dung chung cho cac cong ID-Query."""
import re, pickle, sys
sys.path.insert(0, '/home/user/DA/tools/gate_idq')

CPD_PKL = '/tmp/claude-0/s/820112132341/scratchpad/k1/cpds_all.pkl'
GRAPH_PKL = '/tmp/claude-0/s/820112132341/scratchpad/gate/graphs_all.pkl'


def family(name):
    base = name.split('/', 1)[1]
    f = re.sub(r'\d+$', '', base)
    return f or base


def tokens(s):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)
    return [t.lower() for t in re.split(r'[^A-Za-z]+', s) if t]


def meaningful(v):
    """ten co nghia: co token chu cai dai >= 4 va co nguyen am (khong phai viet tat kieu 'C', 'FPR', 'X12')."""
    return any(len(t) >= 4 and re.search('[aeiouy]', t) for t in tokens(v))


def name_frac(nodes):
    return sum(meaningful(v) for v in nodes) / max(1, len(nodes))


def load_all():
    cp = pickle.load(open(CPD_PKL, 'rb'))
    gr = pickle.load(open(GRAPH_PKL, 'rb'))
    nets = {}
    for n, d in cp.items():
        nets[n] = dict(nodes=d['nodes'], edges=d['edges'], card=d['card'], cpds=d['cpds'], has_cpd=True)
    for n, (nodes, edges) in gr.items():
        if n not in nets:
            nets[n] = dict(nodes=nodes, edges=edges, card=None, cpds=None, has_cpd=False)
    # bo ban bnrep trung do thi voi mang bnlearn
    sig = lambda d: (frozenset(d['nodes']), frozenset(d['edges']))
    bl = {sig(d) for n, d in nets.items() if n.startswith('bnlearn/')}
    dup = [n for n, d in nets.items() if n.startswith('bnrep/') and sig(d) in bl]
    for n in dup:
        del nets[n]
    return nets, dup
