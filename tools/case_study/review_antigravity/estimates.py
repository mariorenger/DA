import os
import sys,json,gzip,os,time,warnings; warnings.filterwarnings('ignore')
S=os.environ['REVIEW_WORK']+'/'; sys.path.insert(0,S+'ecavwt')
import numpy as np,pandas as pd,statsmodels.api as sm
from ecav.epistemic_audit import compute_orthogonal_spec_reference as orth,_prepare_numeric_matrix as pm
from ecav.schema import normalize_spec
C=S+'crb_raw/'; Q=json.load(open(C+'causal_queries.json')); sh=int(sys.argv[1])
R={m:{str(r['index']):r for r in map(json.loads,gzip.open(f'{S}ecavwt/results/ecav/pilot_{m}/raw_candidates.jsonl.gz','rt'))} for m in('qwen3_8b','llama31_8b')}
A=['B1_pot','B2_pot_sc','B3_react','M1_bayesfalsify']
def ols(df,sp,ctrl):
    try:
        t,y=sp['treatments'][0],sp['outcomes'][0]; X=pm(df,[c for c in (sp.get('controls') or []) if c not in(t,y)]) if ctrl else pd.DataFrame(index=df.index)
        w=pd.concat([pd.to_numeric(df[t],errors='coerce').rename('_d'),pd.to_numeric(df[y],errors='coerce').rename('_y'),X],axis=1).dropna()
        if len(w)>25000: w=w.sample(25000,random_state=0)
        r=sm.OLS(w['_y'],sm.add_constant(w.drop(columns='_y').astype(float))).fit(cov_type='HC1'); return [float(r.params['_d']),float(r.bse['_d'])]
    except Exception: return [None,None]
ks=sorted(R['qwen3_8b'],key=lambda k:os.path.getsize(C+Q[k]['data_path'])); 
for k in ks[sh::4]:
    f=f'{S}oc/{k}.json'
    if os.path.exists(f): continue
    t0=time.time(); specs={(m,a):dict((R[m][k]['arms'].get(a) or {}).get('pred') or {}) for m in R for a in A}
    try: specs[('GOLD','GOLD')]=normalize_spec(json.load(open(C+Q[k]['identification_spec'])))
    except Exception as e: print('goldfail',k,e)
    need=set()
    for s in specs.values():
        for v in s.values():
            for c in (v if isinstance(v,list) else [v]):
                if isinstance(c,str): need.add(c)
    df=pd.read_csv(C+Q[k]['data_path'],low_memory=False,usecols=lambda c:c in need); memo={}; out={}
    for a,sp in specs.items():
        key=json.dumps({x:sp.get(x) for x in sp if x not in('effect_estimate','standard_error','_variable_roles')},sort_keys=True,default=str)
        if key not in memo:
            try: o=orth(df,sp)
            except Exception as e: o={}
            memo[key]=dict(orth=[o.get('estimate'),o.get('se')] if o.get('ok') else [None,None],ols=ols(df,sp,1),diff=ols(df,sp,0),reason=o.get('reason'),method=o.get('method'))
        out['|'.join(a)]=dict(memo[key],spec=sp)
    json.dump(out,open(f,'w'),default=str); print(k,len(df),round(time.time()-t0,1),flush=True)
