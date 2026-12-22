import os
import sys,json,gzip,collections as Co
S=os.environ['REVIEW_WORK']+'/'; sys.path.insert(0,S+'crb_raw/evaluation_scripts')
import evaluate_result as ev
C=S+'crb_raw/'; q=json.load(open(C+'causal_queries.json')); K=ev.IDENT_BOOL_KEYS; U=Co.defaultdict(list)
for m in('qwen3_8b','llama31_8b'):
    R=[json.loads(l) for l in gzip.open(f'{S}ecavwt/results/ecav/pilot_{m}/raw_candidates.jsonl.gz','rt')]; hit=[];per=Co.defaultdict(list);n=[];fail=Co.Counter();best=0
    for r in R:
        g=json.load(open(C+q[str(r['index'])]['identification_spec'])); oks=[];res=[]
        for c in r['raw_candidates']:
            if not c.get('spec'): continue
            e=ev.evaluate_identification(g,c['spec']); o=bool(e.get('identification_spec_correct')); oks.append(o); res.append(e); per[c['arm']].append(o)
        hit.append(any(oks)); n.append(len(oks)); U[r['index']].append(any(oks))
        if res and not any(oks):
            for k in K:
                if k!='identification_spec_correct' and not any(e.get(k) for e in res): fail[k]+=1
    print(m,'pass@K',round(100*sum(hit)/len(hit),1),'K tb',sum(n)/len(n),{a:f'{100*sum(v)/47:.0f}' for a,v in per.items()}); print('  cau truot moi ung vien, truong khong ung vien nao dung:',dict(fail))
print('gop hai mo hinh pass@K',round(100*sum(any(v) for v in U.values())/len(U),1))
