"""Round 115, descriptive, saved outputs only: how often `local` writes no complete search, by size, type, length and number of edges. Usage: PYTHONPATH=. python3 tools/r115_skip.py"""
import re, pandas as pd
from pathlib import Path
from hgcd.alltrace import EVAL, twins
import sys; D=sys.argv[1] if len(sys.argv)>1 else "results/alltrace_r115/alltrace_at_q3_local"; L=[]
for s in ("small","big"):
    P=twins(*EVAL[s]); it=[p[a] for a in "ab" for p in P]; x=pd.read_csv(f"{D}/items_{s}.csv.gz"); t=x.raw.astype(str)
    has=lambda p: t.str.contains(p,regex=True)
    x["skip"]=~(has(r"(?m)^Parents: ")&has(r"(?m)^Children: ")&has(r"(?m)^Use ")); x["n"]=[q["n"] for q in it]; x["edges"]=[q["local"].split("States:")[0].count("->")and sum(len(l.split(" -> ")[1].split(", ")) for l in q["local"].split("States:")[0].split("\n")[1:] if " -> " in l) for q in it]; x["len"]=[len(q["open"]) for q in it]; L.append(x)
x=pd.concat(L); print(x.groupby("n").skip.agg(["mean","sum","size"]).round(3)); print(x.groupby(["qtype"]).skip.agg(["mean","size"]).round(3)); print(x.groupby(pd.cut(x.len,[0,600,800,900,1000,1200,2000])).skip.agg(["mean","size"]).round(3))
print(x.groupby([x.n>6,pd.cut(x.edges,[0,6,8,10,20])]).skip.agg(["mean","size"]).round(3))
