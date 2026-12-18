from common import *
import math
from pgmpy.example_models import load_model
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import HillClimbSearch, BIC
nets=sys.argv[1].split(','); ns=[int(x) for x in sys.argv[2].split(',')]; seeds=int(sys.argv[3])
class DirBIC(BIC):
    def __init__(self,data,ell): super().__init__(data); self.ell=ell   # ell[(p,v)] = log-odds bonus for edge p->v
    def local_score(self,variable,parents):
        return super().local_score(variable,parents)+sum(self.ell.get((p,variable),0.0) for p in parents)
def st(d,u):
    s={}
    for a,b in d: s[frozenset((a,b))]=('d',a,b)
    for e in u: s[e]=('u',)
    return s
def cp_shd(h,nodes,edges):
    sa=st(*cpdag_from_dag(list(h),nodes)); sb=st(*cpdag_from_dag(edges,nodes))
    return sum(1 for k in set(sa)|set(sb) if sa.get(k)!=sb.get(k))
def dag_shd_dirwrong(h,edges,nodes):
    E=set(edges); d,u=cpdag_from_dag(edges,nodes)
    rev=[(a,b) for (a,b) in h if (b,a) in E]
    return len(rev), sum(1 for (a,b) in rev if frozenset((a,b)) in u), sum(1 for (a,b) in rev if frozenset((a,b)) not in u)
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges())
    for n in ns:
        agg={}
        for seed in range(seeds):
            data=BayesianModelSampling(m).forward_sample(size=n,seed=seed,show_progress=False)
            rng=np.random.default_rng(7+seed)
            def run(ell,label):
                h=list(HillClimbSearch(data).estimate(scoring_method=DirBIC(data,ell),max_indegree=4,show_progress=False).edges())
                agg.setdefault(label,[]).append((cp_shd(h,nodes,edges),)+dag_shd_dirwrong(h,edges,nodes)+(len({frozenset(e) for e in h}-{frozenset(e) for e in edges}),len({frozenset(e) for e in edges}-{frozenset(e) for e in h})))
            run({},'data-only')
            for rho in [0.7,0.8,0.96,1.0]:
                L=math.log(rho/(1-rho)) if rho<1 else 8.0
                ell={}
                gold=set(edges)
                for (u,v) in itertools.combinations(nodes,2):
                    if (u,v) in gold or (v,u) in gold:
                        a,b=(u,v) if (u,v) in gold else (v,u)
                        pref=(a,b) if rng.random()<rho else (b,a)
                    else:
                        pref=(u,v) if rng.random()<0.5 else (v,u)
                    other=(pref[1],pref[0])
                    ell[pref]=0.0; ell[other]=-L     # no net adjacency bonus: preferred dir 0, other -L
                run(ell,f'direction prior (LLM dir acc={rho}, calibrated, adjacent pairs only)')
        print(f'== {name} n={n} true_edges={len(edges)} seeds={seeds}')
        for k,v in agg.items():
            v=np.array(v); print(f'  {k:78s} cpdagSHD={v[:,0].mean():5.1f} reversed={v[:,1].mean():4.1f} (MEC-reversible {v[:,2].mean():4.1f}, compelled {v[:,3].mean():4.1f}) extra_edges={v[:,4].mean():4.1f} missing={v[:,5].mean():4.1f}',flush=True)
