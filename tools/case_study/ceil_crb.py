import json,sys,warnings,collections
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')
D=sys.argv[1]; q=json.load(open(D+'/crb/q.json'))
QQ=lambda v:f"Q('{v}')"
hit=collections.Counter(); hit5=collections.Counter(); tot=collections.Counter(); err=collections.Counter()
for x in q.values():
  s=json.load(open(f"{D}/crbd/{x['index']}.json")); st=s['strategy']; tot[st]+=1
  try:
    import os
    if os.path.getsize(f"{D}/crbd/{x['index']}.csv")>60e6: raise RuntimeError('big')
    df=pd.read_csv(f"{D}/crbd/{x['index']}.csv",low_memory=False)
    t=s['treatments'][0]; y=s['outcomes'][0]
    CV=[c for c in (s.get('minimal_controlling_set') or s.get('controls') or []) if c in df.columns and c not in(t,y)]
    rhs=''.join(' + '+QQ(c) for c in CV)
    if st in('Conditional Exogeneity','RCT'):
      est=smf.ols(f"{QQ(y)} ~ {QQ(t)}{rhs}",data=df).fit().params.filter(like=t).iloc[0]
    elif st=='Difference-in-Differences':
      from linearmodels.panel import PanelOLS
      gv=s.get('group_variable'); tv=s.get('time_variable'); gv=gv[0] if isinstance(gv,list) else gv; tv=tv[0] if isinstance(tv,list) else tv
      d=df[[gv,tv,y,t]+CV].copy()
      for c in [y,t]+CV: d[c]=pd.to_numeric(d[c],errors='coerce')
      d=d.dropna(); d[gv]=d[gv].astype('category').cat.codes; d[tv]=pd.to_numeric(d[tv],errors='coerce')
      d=d.dropna().set_index([gv,tv])
      est=PanelOLS(d[y],d[[t]+CV],entity_effects=True,time_effects=True,drop_absorbed=True,check_rank=False).fit().params[t]
    elif st=='Instrumental Variable':
      z=s['instrument']; d=df[[y,t]+CV+z].apply(pd.to_numeric,errors='coerce').dropna()
      est=IV2SLS(d[y],d[CV].assign(const=1.0),d[[t]],d[z]).fit().params[t]
    else:
      rv=s.get('running_variable'); c=s.get('cutoff'); d=df[[y,rv,t]].apply(pd.to_numeric,errors='coerce').dropna(); d['r']=d[rv]-float(c); d['a']=(d['r']>=0).astype(float)
      h=d['r'].abs().quantile(0.5); d=d[d['r'].abs()<=h]
      est=smf.ols(f"{QQ(y)} ~ a*r",data=d).fit().params['a']
      fs=smf.ols(f"{QQ(t)} ~ a*r",data=d).fit().params['a']
      if abs(fs-1)>0.05 and abs(fs)>0.05: est=est/fs
    g,se=x['effect'],x['standard_error']
    hit[st]+= abs(est-g)<=1.96*se; hit5[st]+=abs(est-g)<=0.05*abs(g)
  except Exception as e:
    err[st]+=1
    if err[st]<=2: print(st,x["index"],repr(e)[:200])
for k in tot: print(f"{k:28s} n={tot[k]:3d} inCI={hit[k]:3d} within5%={hit5[k]:3d} err={err[k]}")
print('ALL inCI',sum(hit.values()),'within5',sum(hit5.values()),'/',sum(tot.values()))
