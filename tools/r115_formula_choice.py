"""Round 115, descriptive: which formula the arm that states it at once chooses, and label balance on CLADDER ett. Usage: python3 tools/r115_formula_choice.py"""
import pandas as pd,re
D='results/alltrace_r115/alltrace_at_q3_direct/'; A='results/alltrace_r115/alltrace_at_q3_ans/'
def uses(r): 
    m=re.findall(r'^Use .*$',str(r),re.M); return m[-1] if m else ''
for n in ('big','agree'):
    x=pd.read_csv(D+f'items_{n}.csv.gz'); x['u']=x.raw.map(uses); x['ans']=x.pred.notna()
    x['kind']=x.u.map(lambda s:'none' if not s else ('sum' if 'sum' in s.lower() else 'raw'))
    print(n,len(x),'answered',x.ans.mean(),'has formula',(x.u!='').mean()); print(x.groupby('kind').ok.agg(['size','mean']))
    if n=='big': x['side']=x.key.str[-1]; print(pd.crosstab(x.side,x.kind))
c=pd.read_csv(A+'items_cladder.csv.gz'); d=pd.read_csv(D+'items_cladder.csv.gz')
for q in ('ett','det-counterfactual'):
    e=c[c.qtype==q]; g=d[d.qtype==q]; print(q,'gold',e.gold.value_counts().to_dict(),'ans pred',e.pred.value_counts().to_dict(),'direct pred',g.pred.value_counts().to_dict())
print((49*(89.8-38.8)/440,79*(92.4-69.6)/440))
