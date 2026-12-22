"""Round 108: where the changed items come from (descriptive, after the verdict).\n\n    python3 tools/case_study/r108_why.py CRB_DIR RAW_JSON_GZ\n"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
raw=sys.argv[2]
sys.argv=["x",sys.argv[1],raw,"test_sealed","score"]
from r108_score import *
from collections import Counter
wins=[];loss=[]
for k in KEYS:
    cs,_=specs(k)
    if not cs: continue
    v=[x["viol"] for x in json.load(open(CACHE/f"r108_{TAG}_{PART}"/f"{k}.json"))["cands"]]
    g=json.load(open(CRB/Q[k]["identification_spec"]))
    a,b=select(cs,how="V"),select(cs,v,"D"); a=a[0] if isinstance(a,list) else a; b=b[0] if isinstance(b,list) else b
    ea,eb=[ev.evaluate_identification(g,cs[i])["identification_spec_correct"] for i in (a,b)]
    if ea!=eb: (wins if eb>ea else loss).append((k,cluster(k),g["strategy"][:11],cs[a]["strategy"][:11],cs[b]["strategy"][:11],str(v[a]),str(v[b])))
print(TAG)
for n,l in (("WIN",wins),("LOSS",loss)):
    print(n,len(l),"clusters",len({x[1] for x in l}))
    for r,c in Counter(((x[1] if x[1]=="ihdp" else "other"),)+x[2:] for x in l).items(): print("  ",c,r)
print("ihdp items",sum(cluster(k)=="ihdp" for k in KEYS))
