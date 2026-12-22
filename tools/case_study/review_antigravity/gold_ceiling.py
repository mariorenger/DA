import os
import sys,json,glob,os,warnings; warnings.filterwarnings('ignore')
S=os.environ['REVIEW_WORK']+'/'; sys.path.insert(0,S+'ecavwt')
from pathlib import Path; import pandas as pd
from concurrent.futures import ProcessPoolExecutor as E
from ecav.epistemic_audit import compute_orthogonal_spec_reference as orth
from ecav.evaluator import evaluate_predictions
C=Path(S+'crb_raw'); q=json.load(open(C/'causal_queries.json')); F='effect_estimate','standard_error'
def one(k):
    sp=json.load(open(f'{S}oc/{k}.json'))['GOLD|GOLD']['spec']; p=C/q[k]['data_path']; H=list(pd.read_csv(p,nrows=2).columns)
    f=lambda c: c if not isinstance(c,str) or c in H else next((x for x in c.split('/') if x in H),c)
    sp={a:([f(x) for x in v] if isinstance(v,list) else f(v) if a.endswith('variable') else v) for a,v in sp.items()}
    need={x for v in sp.values() for x in (v if isinstance(v,list) else [v]) if isinstance(x,str)}
    if sp.get('strategy')=='Regression Discontinuity' and not sp['treatments']: sp['treatments']=['_x']
    o=orth(pd.read_csv(p,usecols=lambda c:c in need,low_memory=False),sp); return k,dict(sp,effect_estimate=o.get('estimate') if o.get('ok') else None,standard_error=o.get('se')),o.get('reason')
ks=[os.path.basename(f)[:-5] for f in glob.glob(S+'oc/*.json')]
with E(4) as x: R=list(x.map(one,ks))
x=pd.DataFrame(evaluate_predictions(C,{k:s for k,s,_ in R})['per_item']); print('GOLD spec + engine: est',x.has_estimate.mean().round(3),'InCI',x.within_gold_ci.mean().round(3)); print(x.groupby('strategy')[['has_estimate','within_gold_ci']].mean().round(2)); print({k:r for k,_,r in R if r})
