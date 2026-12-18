from common import *
import time
from pgmpy.example_models import load_model
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import HillClimbSearch
import pgmpy.estimators as pe
nets=sys.argv[1].split(','); ns=[int(x) for x in sys.argv[2].split(',')]
for name in nets:
    m=load_model(name); nodes=list(m.nodes()); edges=list(m.edges()); E=set(edges)
    gskel={frozenset(e) for e in edges}
    for n in ns:
        t=time.time()
        data=BayesianModelSampling(m).forward_sample(size=n,seed=0,show_progress=False)
        hc=HillClimbSearch(data)
        try: dag=hc.estimate(scoring_method='bic-d',max_indegree=4,show_progress=False)
        except Exception: dag=hc.estimate(scoring_method=pe.BIC(data),max_indegree=4,show_progress=False)
        h=set(dag.edges()); hskel={frozenset(e) for e in h}
        miss=len(gskel-hskel); extra=len(hskel-gskel); common=gskel&hskel
        wrong_dir=sum(1 for (a,b) in h if frozenset((a,b)) in gskel and (a,b) not in E)
        # of the wrong-direction edges, how many are reversible in the TRUE CPDAG (MEC ambiguity) vs compelled (v-structure errors)
        d,u=cpdag_from_dag(edges,nodes)
        rev_wrong=sum(1 for (a,b) in h if frozenset((a,b)) in gskel and (a,b) not in E and frozenset((a,b)) in u)
        # HC's own CPDAG: how many common edges are undirected there
        hd,hu=cpdag_from_dag(list(h),nodes)
        und_common=sum(1 for e in common if e in hu)
        print(f"{name} n={n} true={len(gskel)} hc={len(hskel)} missing={miss} extra={extra} wrong_dir={wrong_dir} (of which in true-MEC-reversible={rev_wrong}) hc_cpdag_undirected_on_common={und_common} t={time.time()-t:.0f}s",flush=True)
