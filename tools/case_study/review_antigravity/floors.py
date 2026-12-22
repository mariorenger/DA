import os
import sys,json,glob,os,warnings; warnings.filterwarnings('ignore')
S=os.environ['REVIEW_WORK']+'/'; sys.path.insert(0,S+'ecavwt')
from pathlib import Path; import numpy as np,pandas as pd
from ecav.evaluator import evaluate_predictions
C=Path(S+'crb_raw'); D={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob(S+'oc/*.json')}
names=list(D['1']); IT={}
def ev(p,rs=True):
    x=pd.DataFrame(evaluate_predictions(C,p,auto_rescale=rs)['per_item']); c=[c for c in x.columns if c in('index','query_index','q','id')][0]; x[c]=x[c].astype(str); return x.set_index(c)
z={k:{'effect_estimate':0.0,'standard_error':1.0} for k in D}; e=ev(z); print('luon doan 0: InCI',round(100*e.within_gold_ci.mean(),1), list(e.columns))
for n in names:
    if n=='GOLD|GOLD' or True:
        r=[]
        for w in ('llm','orth','ols','diff'):
            if w=='llm' and n=='GOLD|GOLD': r.append(float('nan'));continue
            p={k:(d[n]['spec'] if w=='llm' else dict(d[n]['spec'],effect_estimate=d[n][w][0],standard_error=d[n][w][1])) for k,d in D.items()}
            x=ev(p); IT[n,w]=x; r.append(100*x.within_gold_ci.mean())
        f=x.identification_spec_correct.astype(float); o=IT[n,'orth'].within_gold_ci
        print(f"{n:28s} code {r[0]:.1f} orth {r[1]:.1f} ols {r[2]:.1f} diff {r[3]:.1f} | fullID {100*f.mean():.1f} | orth InCI khi ID dung {100*o[f==1].mean():.0f}% (n={int((f==1).sum())}), khi ID sai {100*o[f==0].mean():.0f}% | ca hai {100*((f==1)&(o==1)).mean():.1f}")
g=IT['GOLD|GOLD','orth']; print('GOLD by strategy'); print(g.assign(o=g.within_gold_ci).groupby([c for c in g.columns if 'strat' in c and 'corr' not in c][0]).o.agg(['mean','count']))
print({k:d['GOLD|GOLD']['reason'] for k,d in D.items() if d['GOLD|GOLD']['reason']})
sp=json.load(open(S+'ecav/split.json')); q=json.load(open(C/'causal_queries.json'))
def cl(k):
    p=os.path.dirname(q[k]['identification_spec']).split('/question')[0]; return 'ihdp' if 'ihdp' in p else p.replace('solutions/','')
cc=pd.Series({k:cl(k) for k in D}); 
def boot(d):
    rng=np.random.default_rng(0); G=[d[cc.index[cc==c]].values for c in cc.unique()]; b=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]).mean() for _ in range(4000)]; return f"{100*d.mean():+.1f} [{100*np.quantile(b,.025):+.1f}; {100*np.quantile(b,.975):+.1f}]"
print('cum',cc.nunique())
for m in ('qwen3_8b','llama31_8b'):
    for b in ('B1_pot','B2_pot_sc','B3_react'):
        print(m,'M1-',b,'orth',boot((IT[m+'|M1_bayesfalsify','orth'].within_gold_ci-IT[m+'|'+b,'orth'].within_gold_ci).rename(index=str).reindex(cc.index).astype(float)))
    for a in ('B1_pot','M1_bayesfalsify'):
        print(m,a,'orth-code',boot((IT[m+'|'+a,'orth'].within_gold_ci-IT[m+'|'+a,'llm'].within_gold_ci).rename(index=str).reindex(cc.index).astype(float)),'orth-ols',boot((IT[m+'|'+a,'orth'].within_gold_ci-IT[m+'|'+a,'ols'].within_gold_ci).rename(index=str).reindex(cc.index).astype(float)))
