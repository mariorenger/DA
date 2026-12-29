"""Tra đồ thị do các mô hình trong ReCITE sinh ra để trả lời câu hỏi cạnh và đường (CPU).
Dữ liệu: HF RyanSaklad/ReCITE, test.parquet và responses.parquet. Cách chạy: python3 -I tools/recite_check.py <thư mục chứa hai file>/"""
import sys
import pandas as pd,json,re,numpy as np,collections,random
D=sys.argv[1].rstrip("/")+"/"
t=pd.read_parquet(D+"test.parquet").set_index('id');r=pd.read_parquet(D+"responses.parquet")
r=r[r.task_type.str.endswith('node_names')]
def norm(s): return re.sub(r'\W+',' ',str(s).lower()).strip()
def reach(E):
    adj=collections.defaultdict(set)
    for a,b in E: adj[a].add(b)
    out={}
    for s in list(adj):
        seen=set();st=list(adj[s])
        while st:
            v=st.pop()
            if v in seen: continue
            seen.add(v);st.extend(adj.get(v,()))
        out[s]=seen
    return out
ex={}
def parse(txt,nodes):
    al=sorted(nodes);m={norm(n):n for n in nodes}
    f=re.findall(r'\{[^{}]*\}',txt or '')
    E=set();miss=0
    for q in f:
        try: d=json.loads(q)
        except Exception: continue
        a=d.get('source');b=d.get('sink',d.get('target'))
        o=[]
        for v in (a,b):
            if isinstance(v,int) or (isinstance(v,str) and v.strip().isdigit()):
                v=int(v); o.append(('i',v))
            else: o.append(('s',m.get(norm(v))))
        E.add(tuple(o))
    idx=[v for e in E for k,v in e if k=='i']
    base=0 if (idx and min(idx)==0) else 1
    G=set()
    for e in E:
        z=[]
        for k,v in e:
            if k=='i': z.append(al[v-base] if 0<=v-base<len(al) else None)
            else: z.append(v)
        if None in z: miss+=1
        elif z[0]!=z[1]: G.add(tuple(z))
    return G,miss,len(idx)>0
for sub in ('all','Engineering & Technology'):
  print('==',sub)
  for mod in ['meta-llama/llama-3.1-8b-instruct','qwen/qwen2.5-32b-instruct','qwen/qwq-32b','anthropic/claude-opus-4.5']:
    P=[];Rr=[];eb=[];pb=[];n=0;emp=0;ix=0;ms=0
    for _,x in r[r.model==mod].iterrows():
        g=t.loc[x.sample_id]
        if sub!='all' and sub not in list(g.domains): continue
        nodes=list(g.nodes) if not callable(g.nodes) else list(g['nodes'])
        gold={(e['source'],e['target']) for e in g['edges'] if e['source']!=e['target']}
        ca=x.corrected_answer
        G,miss,i=parse(ca if isinstance(ca,str) and len(ca)>5 else x.response_answer,nodes)
        n+=1;emp+=not G;ix+=i;ms+=miss
        tp=len(G&gold);P.append(tp/len(G) if G else 0);Rr.append(tp/len(gold))
        neg=[(b,a) for a,b in gold if (b,a) not in gold]
        if neg: eb.append((tp/len(gold)+1-sum(e in G for e in neg)/len(neg))/2)
        rg=reach(gold);rm=reach(G)
        pos=[(a,b) for a in nodes for b in nodes if a!=b and (a,b) not in gold and b in rg.get(a,())]
        ng=[(a,b) for a in nodes for b in nodes if a!=b and b not in rg.get(a,())]
        if pos and ng: pb.append((np.mean([b in rm.get(a,()) for a,b in pos])+1-np.mean([b in rm.get(a,()) for a,b in ng]))/2)
    print(f"{mod:36s} n={n} empty={emp} idx={ix} miss={ms} P={np.mean(P):.3f} R={np.mean(Rr):.3f} edgeBA={np.mean(eb):.3f} pathBA={np.mean(pb):.3f}")
x=r[r.model=='meta-llama/llama-3.1-8b-instruct'].iloc[0];print(x.response_answer[:300],'||',str(x.corrected_answer)[:300])
kw=re.compile(r'software|information system|cyber|\bIT\b|artificial intelligence|machine learning|digital|blockchain|internet of things|cloud comput|data cent',re.I)
print('IT-like titles',sum(bool(kw.search(s)) for s in t.title));print([s[:110] for s in t.title if kw.search(s)][:40])
