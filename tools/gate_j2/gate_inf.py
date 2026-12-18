from common import *
from pgmpy.example_models import load_model, list_models
import time
L=[x for x in list_models()]
rows=[]
targets=['bnlearn/asia','bnlearn/sachs','bnlearn/child','bnlearn/insurance','bnlearn/alarm','bnlearn/hepar2','bnlearn/cancer','bnlearn/survey','bnlearn/earthquake']
rng=random.Random(0)
bnrep=[x for x in L if x.startswith('bnrep/')]
rng.shuffle(bnrep)
cache={}
def get(n):
    try:
        m=load_model(n); return list(m.nodes()),list(m.edges())
    except Exception as e: return None
for n in targets+bnrep[:70]:
    g=get(n)
    if g is None: continue
    nodes,edges=g
    if len(edges)<5 or len(nodes)>120: continue
    cache[n]=g
    d,u=cpdag_from_dag(edges,nodes)
    # component sizes
    U=nx.Graph(); U.add_edges_from([tuple(e) for e in u])
    comps=[c for c in nx.connected_components(U)]
    rows.append((n,len(nodes),len(edges),len(u),len(comps),max([len(c) for c in comps],default=0)))
    print(rows[-1],flush=True)
pickle.dump(cache,open('graphs_cache.pkl','wb'))
tot=sum(r[2] for r in rows); tu=sum(r[3] for r in rows)
print('nets',len(rows),'edges',tot,'undirected',tu, tu/tot)
import statistics
print('median frac undirected', statistics.median([r[3]/r[2] for r in rows]))
