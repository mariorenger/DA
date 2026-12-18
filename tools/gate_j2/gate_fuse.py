from common import *
import time, math
from pgmpy.example_models import load_model
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import HillClimbSearch, BIC
from scipy.stats import norm
nets=sys.argv[1].split(','); ns=[int(x) for x in sys.argv[2].split(',')]; seeds=int(sys.argv[3])
aucs=[0.6,0.7,0.8,0.9]
def mu_from_auc(a): return norm.ppf(a)*math.sqrt(2)
class PriorBIC(BIC):
    def __init__(self,data,ell): super().__init__(data); self.ell=ell
    def local_score(self,variable,parents):
        s=super().local_score(variable,parents)
        return s+sum(self.ell.get(frozenset((variable,p)),0.0) for p in parents)
def cp_shd(h,nodes,edges):
    hd,hu=cpdag_from_dag(list(h),nodes); gd,gu=cpdag_from_dag(edges,nodes)
    def rep(d,u): return {('d',a,b) for a,b in d}|{('u',)+tuple(sorted(e)) for e in u}
    A=rep(hd,hu); B=rep(gd,gu)
    # SHD on CPDAG: count pairs whose status differs
    def st(d,u):
        s={}
        for a,b in d: s[frozenset((a,b))]=('d',a,b)
        for e in u: s[e]=('u',)
        return s
    sa,sb=st(hd,hu),st(gd,gu); keys=set(sa)|set(sb)
    return sum(1 for k in keys if sa.get(k)!=sb.get(k))
def skel(h): return {frozenset(e) for e in h}
def f1(h,edges):
    a,b=skel(h),skel(edges); tp=len(a&b)
    return 2*tp/(len(a)+len(b)) if (len(a)+len(b)) else 1
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges()); gs=skel(edges)
    p=len(nodes); pi=len(gs)/(p*(p-1)/2); base=math.log(pi/(1-pi))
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
            for a in aucs:
                mu=mu_from_auc(a)
                s={e:(rng.normal(mu if e in gs else 0,1)) for e in pairs}
                llr={e:mu*(s[e]-mu/2)+base for e in pairs}          # calibrated posterior log-odds of adjacency (nats)
                run({e:v for e,v in llr.items()},f'calib AUC={a}')
                run({e:0.25*v for e,v in llr.items()},f'calib-underweight(0.25x) AUC={a}')
                run({e:2*v for e,v in llr.items()},f'overconfident(2x) AUC={a}')
                # naive hard: top edges forced? emulate by huge weight on thresholded decision at 0.5 posterior
                run({e:(8.0 if v>0 else -8.0) for e,v in llr.items()},f'hard-vote AUC={a}')
            # LLM only (threshold) skeleton F1 for reference at AUC .8
        print(f'== {name} n={n} p={p} true_edges={len(gs)} seeds={seeds}')
        for k,v in agg.items():
            v=np.array(v); print(f'  {k:38s} cpdagSHD={v[:,0].mean():6.1f}  skelF1={v[:,1].mean():.3f}',flush=True)
