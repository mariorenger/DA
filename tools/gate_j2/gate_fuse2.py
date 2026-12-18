from common import *
import time, math
from pgmpy.example_models import load_model
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import HillClimbSearch, BIC
nets=sys.argv[1].split(','); ns=[int(x) for x in sys.argv[2].split(',')]; seeds=int(sys.argv[3])
class PriorBIC(BIC):
    def __init__(self,data,ell): super().__init__(data); self.ell=ell
    def local_score(self,variable,parents):
        s=super().local_score(variable,parents)
        return s+sum(self.ell.get(frozenset((variable,p)),0.0) for p in parents)
def st(d,u):
    s={}
    for a,b in d: s[frozenset((a,b))]=('d',a,b)
    for e in u: s[e]=('u',)
    return s
def cp_shd(h,nodes,edges):
    sa=st(*cpdag_from_dag(list(h),nodes)); sb=st(*cpdag_from_dag(edges,nodes))
    return sum(1 for k in set(sa)|set(sb) if sa.get(k)!=sb.get(k))
def skel(h): return {frozenset(e) for e in h}
def f1(h,edges):
    a,b=skel(h),skel(edges); tp=len(a&b); return 2*tp/(len(a)+len(b))
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges()); gs=skel(edges)
    pairs=[frozenset(e) for e in itertools.combinations(nodes,2)]
    for n in ns:
        agg={}
        for seed in range(seeds):
            data=BayesianModelSampling(m).forward_sample(size=n,seed=seed,show_progress=False)
            rng=np.random.default_rng(100+seed)
            def run(ell,label):
                h=HillClimbSearch(data).estimate(scoring_method=PriorBIC(data,ell),max_indegree=4,show_progress=False).edges()
                agg.setdefault(label,[]).append((cp_shd(h,nodes,edges),f1(h,edges)))
            run({},'data-only')
            run({e:(8.0 if e in gs else -8.0) for e in pairs},'ORACLE (LLM knows gold, +-8 nats)')
            for (r,f) in [(0.6,0.03),(0.8,0.03),(0.9,0.01)]:
                says={e:(rng.random()<(r if e in gs else f)) for e in pairs}
                yes=math.log(r/f); no=math.log((1-r)/(1-f))
                run({e:(yes if says[e] else no) for e in pairs},f'calibrated LLR recall={r} fpr={f} (yes={yes:.1f},no={no:.1f})')
                run({e:(8.0 if says[e] else -8.0) for e in pairs},f'HARD constraint same LLM recall={r} fpr={f}')
            # LLM wrong: names uninformative (AUC .5), calibrated vs hard
            says={e:(rng.random()<0.6*(len(gs)/len(pairs))*5) for e in pairs}   # no info about gs
            run({e:(2.0 if says[e] else -0.3) for e in pairs},'UNINFORMATIVE prior, mild weight (should be ~ data-only)')
            run({e:(8.0 if says[e] else -8.0) for e in pairs},'UNINFORMATIVE prior, HARD (harm)')
        print(f'== {name} n={n} p={len(nodes)} true_edges={len(gs)} seeds={seeds}')
        for k,v in agg.items():
            v=np.array(v); print(f'  {k:62s} cpdagSHD={v[:,0].mean():6.1f}  skelF1={v[:,1].mean():.3f}',flush=True)
