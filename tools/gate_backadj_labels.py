import sys,re; sys.path.insert(0,"/home/user/DA")
import pandas as pd
from hgcd import cladder
from hgcd.synth import backdoor_valid
d=cladder.load("full_v1.5_default.csv"); b=d[d.query_type=="backadj"].copy()
strip=lambda s: re.sub(r"^(the|a|an) ","",s.strip().lower())
def parse(p):
    s=p.split("relationships: ",1)[1]
    story,rest=s.split(" Method 1:",1)
    edges=[]
    for sent in re.split(r"(?<=\.)\s+",story.strip()):
        m=re.match(r"(.+?) has a direct effect on (.+?)\.$",sent.strip())
        if not m: continue
        a=strip(m.group(1))
        for t in re.split(r", and |, | and ",m.group(2)):
            if t.strip(): edges.append((a,strip(t)))
    rest="Method 1:"+rest
    m1=re.search(r"Method 1: (.*?) Method 2:",rest).group(1); m2=re.search(r"Method 2: (.*?) To understand",rest).group(1)
    q=re.search(r"To understand how (.+?) affects (.+?), is it",rest)
    z=lambda m: (lambda k: strip(k.group(1)) if k else None)(re.search(r"according to (.+?)\.",m))
    return edges,strip(q.group(1)),strip(q.group(2)),z(m1),z(m2)
ok=bad=skip=0; per={}; err=None
for _,r in b.iterrows():
    try: e,x,y,z1,z2=parse(r.prompt)
    except Exception as ex: skip+=1; err=repr(ex); continue
    nodes={n for ed in e for n in ed}
    if x not in nodes or y not in nodes: skip+=1; err=("nodes",x,y,nodes); continue
    ren={x:"X",y:"Y"}; E=[(ren.get(a,a),ren.get(t,t)) for a,t in e]
    val=lambda z: backdoor_valid(E,"X","Y",set() if z is None else {ren.get(z,z)})
    v1,v2=val(z1),val(z2)
    if v1 and v2: ans="yes" if z1 is None else "no"
    elif v1: ans="yes"
    else: ans="no"
    g=ans==r.label; ok+=g; bad+=(not g); per.setdefault(r.graph_id,[0,0])[0 if g else 1]+=1
print("parsed",ok+bad,"skipped",skip,"agree",ok,"disagree",bad, err); print(per)
