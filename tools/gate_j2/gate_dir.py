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
def dag_shd_dirwrong(h,edges):
    E=set(edges); return sum(1 for (a,b) in h if (b,a) in E)
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges())
    for n in ns:
        agg={}
        for seed in range(seeds):
            data=BayesianModelSampling(m).forward_sample(size=n,seed=seed,show_progress=False)
            rng=np.random.default_rng(7+seed)
            def run(ell,label):
                h=list(HillClimbSearch(data).estimate(scoring_method=DirBIC(data,ell),max_indegree=4,show_progress=False).edges())
                agg.setdefault(label,[]).append((cp_shd(h,nodes,edges),dag_shd_dirwrong(h,edges)))
            run({},'data-only')
            for rho in [0.7,0.8,0.96,1.0]:
                L=math.log(rho/(1-rho)) if rho<1 else 8.0
                ell={}
                for (a,b) in edges:
                    correct=rng.random()<rho
                    ell[(a,b)]= L if correct else -L   # sign: LLM says a->b with prob rho
                    ell[(b,a)]=-ell[(a,b)]
                run(ell,f'direction prior (LLM dir acc={rho}, calibrated, adjacent pairs only)')
        print(f'== {name} n={n} true_edges={len(edges)} seeds={seeds}')
        for k,v in agg.items():
            v=np.array(v); print(f'  {k:78s} cpdagSHD={v[:,0].mean():5.1f} reversed_edges={v[:,1].mean():4.1f}',flush=True)
