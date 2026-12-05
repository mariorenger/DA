import json,os,sys,warnings,collections,re
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')
D=sys.argv[1]
r=json.load(open(D+'/csbrepo/data/metadata_json/real_input.json'))
def q(v): return f"Q('{v}')"
def L(s): return [c.strip() for c in str(s).split(',') if c and c.strip() and str(s)!='None']
res=collections.Counter(); tot=collections.Counter()
for x in r:
  m=x['method']; f=D+'/csv/'+os.path.basename(x['dataset_path'])
  if m not in('ols','iv','did') or not os.path.exists(f): continue
  tot[m]+=1
  try:
    df=pd.read_csv(f); t=x['treatment_var']; y=x['outcome_var']; C=[c for c in L(x['control_variables']) if c in df.columns]
    if m=='ols' or (m=='did' and not x['state_var']):
      est=smf.ols(f"{q(y)} ~ {q(t)}"+''.join(' + '+q(c) for c in C),data=df).fit().params.filter(like=t).iloc[0]
    elif m=='did':
      fe=''.join(f" + C({q(v)})" for v in [x['state_var'],x['temporal_var']] if v and v in df.columns)
      est=smf.ols(f"{q(y)} ~ {q(t)}"+''.join(' + '+q(c) for c in C)+fe,data=df).fit().params.filter(like=t).iloc[0]
    else:
      z=L(x['instrument_var']); d=df[[y,t]+C+z].dropna()
      est=IV2SLS(d[y],d[C].assign(const=1.0),d[[t]],d[z]).fit().params[t]
    ok=abs(est-x['effect'])<=0.05*abs(x['effect'])
    res[m]+=ok
  except Exception as e: pass
print('naive gold-spec ceiling (within 5%):',{k:f"{res[k]}/{tot[k]}" for k in tot}, 'all',sum(res.values()),'/',sum(tot.values()))
