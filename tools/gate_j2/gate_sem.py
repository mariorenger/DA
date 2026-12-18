import warnings; warnings.filterwarnings("ignore")
import pickle, re, numpy as np, itertools, random, math, sys
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
G=pickle.load(open('graphs_all.pkl','rb'))
def words(s):
    s=re.sub(r'([a-z])([A-Z])',r'\1 \2',s); s=s.replace('_',' ').replace('.',' ')
    return s.lower().strip()
def fam(n):
    b=n.split('/')[1]; return re.sub(r'\d+$','',b)
# drop bnrep duplicates of bnlearn eval nets
bnl={n.split('/')[1] for n in G if n.startswith('bnlearn/')}
nets={n:g for n,g in G.items() if len(g[1])>=4 and len(g[0])<=90 and not (n.startswith('bnrep/') and n.split('/')[1] in bnl)}
print('networks',len(nets),'families',len({fam(n) for n in nets}))
model=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
rng=random.Random(0)
X=[];Y=[];Gr=[];kind=[];NET=[]
emb={}
for n,(nodes,edges) in nets.items():
    E=model.encode([words(v) for v in nodes],batch_size=64,show_progress_bar=False); idx={v:i for i,v in enumerate(nodes)}
    es=set(edges)
    # direction examples: true edges, both orders; label 1 if u->v
    for (a,b) in edges:
        for (u,v,l) in ((a,b,1),(b,a,0)):
            x=np.concatenate([E[idx[u]],E[idx[v]],E[idx[u]]*E[idx[v]]]); X.append(x);Y.append(l);Gr.append(fam(n));kind.append('dir');NET.append(n)
    # adjacency examples: edges (1) vs sampled non-edges (0), unordered -> symmetric features
    skel={frozenset(e) for e in edges}
    non=[(u,v) for u,v in itertools.combinations(nodes,2) if frozenset((u,v)) not in skel]
    rng.shuffle(non)
    for (u,v) in [tuple(e) for e in skel]+non[:3*len(skel)]:
        l=1 if frozenset((u,v)) in skel else 0
        x=np.concatenate([E[idx[u]]+E[idx[v]],np.abs(E[idx[u]]-E[idx[v]]),E[idx[u]]*E[idx[v]]]); X.append(x);Y.append(l);Gr.append(fam(n));kind.append('adj');NET.append(n)
X=np.array(X);Y=np.array(Y);Gr=np.array(Gr);kind=np.array(kind);NET=np.array(NET)
for k in ['dir','adj']:
    m=kind==k; Xk,Yk,Gk=X[m],Y[m],Gr[m]
    pr=np.zeros(len(Yk))
    for tr,te in GroupKFold(5).split(Xk,Yk,Gk):
        clf=LogisticRegression(C=0.1,max_iter=2000).fit(Xk[tr],Yk[tr]); pr[te]=clf.predict_proba(Xk[te])[:,1]
    if k=='dir':
        # pairwise orientation accuracy: compare p(u->v) vs p(v->u) on same edge; examples are consecutive pairs
        p1=pr[0::2]; p0=pr[1::2]; acc=np.mean(p1>p0)
        # bootstrap over networks
        nets_k=NET[m][0::2]; un=np.unique(nets_k); accs=[]
        for _ in range(500):
            s=np.random.choice(un,len(un)); w=np.concatenate([np.where(nets_k==u)[0] for u in s]); accs.append(np.mean(p1[w]>p0[w]))
        print(f'DIRECTION held-out-family orientation acc (names only, MiniLM+logreg): {acc:.3f}  95% CI by net-bootstrap [{np.percentile(accs,2.5):.3f},{np.percentile(accs,97.5):.3f}]  edges={len(p1)}')
    else:
        print(f'ADJACENCY held-out-family AUC: {roc_auc_score(Yk,pr):.3f} (pairs={len(Yk)}, 1:3 pos:neg)')
