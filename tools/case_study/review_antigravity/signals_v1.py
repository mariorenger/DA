import os
import gzip,json,collections as C,sys
S=os.environ['REVIEW_WORK']+'/ecav/'; R=os.environ['REVIEW_WORK']+'/crb_raw/'
s=json.load(open(S+'split.json'))
ih=lambda k:[c for c in s[k] if 'ihdp' in c.lower()]
print('IHDP clusters dev',len(ih('dev_clusters')),'sealed',len(ih('test_sealed_clusters')),ih('test_sealed_clusters')[:4]); print(s['test_sealed_strategy_counts'])
def fam(c): 
    b=c.split('/')[-1]; return 'ihdp' if 'ihdp' in b else b.rsplit('_',1)[0] if 'textbook' in c else b
d={fam(c) for c in s['dev_clusters']}; t={fam(c) for c in s['test_sealed_clusters']}; print('shared dataset families',sorted(d&t))
q=json.load(open(R+'causal_queries.json'))
g=lambda k:(q[k] if isinstance(q,dict) else q[int(k)])
print(list(g('123').keys()))
import os
gold={}
for k in s['dev_ids']:
    p=g(k).get('identification_spec'); p=p if isinstance(p,str) else None
    f=R+p if p else None
    if f and os.path.exists(f): gold[k]=json.load(open(f))
print('gold loaded',len(gold))
for m in ('qwen3_8b','llama31_8b'):
    r=[json.loads(l) for l in gzip.open(S+m+'_raw_candidates.jsonl.gz','rt')]
    print('==',m); st=C.defaultdict(C.Counter)
    for x in r:
        for c in x['raw_candidates']:
            st[c['arm']][(c.get('exec') or {}).get('ok')]+=1
    for a,v in st.items(): print('  exec ok',a,dict(v))
    for a in ('B1_pot','B2_pot_sc','B3_react','M1_bayesfalsify'):
        P=[x['arms'].get(a,{}).get('pred') or {} for x in r]
        print('  ',a,'has estimate',sum(p.get('effect_estimate') is not None for p in P),'| strategies',dict(C.Counter(p.get('strategy') for p in P)))
    if gold:
        gs={k:v.get('strategy') for k,v in gold.items()}
        for a in ('B1_pot','B2_pot_sc','B3_react','M1_bayesfalsify'):
            conf=C.Counter(); fix=0
            for x in r:
                p=(x['arms'].get(a,{}).get('pred') or {}).get('strategy'); gg=gs.get(x['index'])
                conf[(gg,p)]+=gg!=p
                p2='Conditional Exogeneity' if p and ('RCT' in p or 'Random' in p) else p
                fix+=(p2==gg)
            print('  ',a,'strategy exact',sum((x['arms'].get(a,{}).get('pred') or {}).get('strategy')==gs.get(x['index']) for x in r),'with rule RCT->CE',fix,'/',len(r),'| errors',{k:v for k,v in conf.items() if v})
