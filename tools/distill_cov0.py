import sys,time,collections
sys.path.insert(0,'/home/user/DA')
import pandas as pd
from hgcd import cladder4 as c4
full=c4.load("full_v1.5_default.csv")
ev,pool=c4.make_sets(full,"report",None)
print(len(ev),len(pool))
t=time.time()
res=collections.defaultdict(lambda:[0,0,0,0])
for r in pool.itertuples():
    j=c4.demo_json4(r,full)
    q=r.query_type
    res[q][0]+=1
    if j is None: continue
    res[q][1]+=1
    e=c4.run_engine(j)
    if e is None: continue
    res[q][2]+=1
    res[q][3]+= (e==r.label)
tot=[0]*4
for q,v in sorted(res.items()):
    print(f"{q:20s} n={v[0]:5d} json={v[1]:5d} engine={v[2]:5d} agree={v[3]:5d}  cover_agree={v[3]/v[0]:.3f}")
    for i in range(4): tot[i]+=v[i]
print("TOTAL",tot, tot[3]/tot[0], time.time()-t)
