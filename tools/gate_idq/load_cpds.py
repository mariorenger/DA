"""Tai mot lan cac mang pgmpy (bnlearn + bnrep) va luu pickle CPD (KHONG commit pickle).
Chay: python -I load_cpds.py <out.pkl>
"""
import sys, pickle, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from pgmpy.example_models import list_models, load_model

out_path = sys.argv[1]
names = [n for n in list_models() if n.startswith("bnrep/") or n.startswith("bnlearn/")]
res, fail = {}, []
t0 = time.time()
for n in names:
    try:
        m = load_model(n)
        nodes = list(m.nodes())
        card = {v: int(m.get_cardinality(v)) for v in nodes}
        cpds = {}
        for v in nodes:
            c = m.get_cpds(v)
            ev = list(c.variables[1:])
            cpds[v] = (ev, np.asarray(c.get_values(), dtype=float), list(c.state_names[v]))
        res[n] = dict(nodes=nodes, edges=list(m.edges()), card=card, cpds=cpds)
    except Exception as e:
        fail.append((n, repr(e)[:80]))
pickle.dump(res, open(out_path, "wb"))
print(len(res), "ok", len(fail), "fail", round(time.time() - t0), "s")
for f in fail[:15]: print(f)
