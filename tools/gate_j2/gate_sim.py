from common import *
import pickle, math, numpy as np, random, time
cache=pickle.load(open('graphs_cache.pkl','rb'))
rngn=np.random.default_rng(1)
def canon(e): a,b=sorted(tuple(e)); return (a,b)
# precompute per net: components, AMO lists, gold orientation t_e
nets={}
for n,(nodes,edges) in cache.items():
    d,u=cpdag_from_dag(edges,nodes)
    if len(u)<3: continue
    U=nx.Graph(); U.add_edges_from([tuple(e) for e in u])
    gold={(a,b) for a,b in edges}
    comps=[]
    ok=True
    for cc in nx.connected_components(U):
        ed=[e for e in u if e<=cc]
        A=amos(ed,cap=3000)
        if A is None or len(A)==0: ok=False;break
        cans=[canon(e) for e in ed]
        # orientation vector for each AMO: +1 if (a,b) a->b with a<b
        T=np.array([[1 if (a,b) in o else -1 for (a,b) in cans] for o in A])
        tg=np.array([1 if (a,b) in gold else -1 for (a,b) in cans])
        comps.append((cans,T,tg))
    if ok: nets[n]=comps
print('nets used',len(nets), 'edges',sum(len(c[0]) for v in nets.values() for c in v))
print('AMO count stats (sum edges / mean #AMO):')
import statistics
allA=[c[1].shape[0] for v in nets.values() for c in v]
print('components',len(allA),'median #AMO',statistics.median(allA),'max',max(allA))
def run(d,reps=200,est=False):
    res={'indep':[], 'greedy':[], 'mec_known':[], 'mec_est':[], 'dhat':[]}
    tot=0
    for n,comps in nets.items():
        pass
    corr={k:0 for k in ['indep','greedy','mec_known','mec_est']}; N=0; dh=[]
    for r in range(reps):
        for n,comps in nets.items():
            for cans,T,tg in comps:
                m=len(cans)
                x=tg*d+rngn.standard_normal(m)
                N+=m
                # independent
                corr['indep']+= (np.sign(x)==tg).sum()
                # greedy confidence-down over AMO set
                alive=np.ones(T.shape[0],bool); ori=np.zeros(m)
                for i in np.argsort(-np.abs(x)):
                    vals=np.unique(T[alive][:,i])
                    if len(vals)==1: ori[i]=vals[0]; continue
                    s=np.sign(x[i])
                    ori[i]=s; alive&=(T[:,i]==s)
                corr['greedy']+=(ori==tg).sum()
                def post(dd):
                    ll=dd*(T@x)
                    ll-=ll.max(); p=np.exp(ll); p/=p.sum()
                    return np.sign(p@T)
                o=post(d); corr['mec_known']+=(o==tg).sum()
                if est: pass
            # estimate d globally across all components in net (label-free)
        if est:
            grid=np.linspace(0.0,2.5,26)
            # use last drawn x per comp: redo draw to keep it simple
        
    return {k:v/N for k,v in corr.items()}
for d in [0.0,0.25,0.52,0.84,1.28]:
    t=time.time(); r=run(d,reps=30)
    print('d=%.2f rho=%.2f'%(d,0.5*(1+math.erf(d/math.sqrt(2)))), {k:round(v,3) for k,v in r.items() if k!='mec_est'}, round(time.time()-t,1),'s',flush=True)
