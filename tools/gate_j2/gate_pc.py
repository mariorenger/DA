from common import *
import pickle, time, pandas as pd
from pgmpy.example_models import load_model
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import PC
nets=sys.argv[1].split(','); ns=[int(x) for x in sys.argv[2].split(',')]
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges())
    gd,gu=cpdag_from_dag(edges,nodes)
    gskel={frozenset(e) for e in edges}
    for n in ns:
        t=time.time()
        data=BayesianModelSampling(m).forward_sample(size=n,seed=0,show_progress=False)
        try:
            est=PC(data).estimate(ci_test='chi_square',variant='stable',significance_level=0.01,return_type='pdag',show_progress=False,n_jobs=1)
        except Exception as e:
            print(name,n,'ERR',str(e)[:100]); continue
        pd_dir=set(est.directed_edges) if hasattr(est,'directed_edges') else set()
        pd_und={frozenset(e) for e in est.undirected_edges} if hasattr(est,'undirected_edges') else set()
        # pgmpy PDAG: undirected_edges returns both directions; handle
        pskel={frozenset(e) for e in pd_dir}|pd_und
        miss=len(gskel-pskel); extra=len(pskel-gskel)
        common=gskel&pskel
        # orientation on common edges vs gold DAG: directed correct / directed wrong / undirected
        dc=dw=un=0
        for e in common:
            a,b=tuple(e)
            if (a,b) in pd_dir: dc+= (a,b) in set(edges); dw+= (a,b) not in set(edges)
            elif (b,a) in pd_dir: dc+= (b,a) in set(edges); dw+= (b,a) not in set(edges)
            else: un+=1
        print(f"{name} n={n} true_edges={len(gskel)} pc_edges={len(pskel)} missing={miss} extra={extra} common={len(common)} dir_correct={dc} dir_wrong={dw} undirected={un} time={time.time()-t:.0f}s",flush=True)
