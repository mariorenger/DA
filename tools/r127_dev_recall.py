"""How often does a corrected Round 126 model (no cut token) see that the variable of a set is a descendant of X? Development data of Round 126 stage A, CPU only. The verdict is judged against the edge lines the model wrote.
usage: python3 tools/r127_dev_recall.py [q3|llama]"""
import sys; M = sys.argv[1] if len(sys.argv) > 1 else "q3"; sys.path[:0] = [".", "tools"]
import glob, re, pandas as pd, networkx as nx
import r127_first_fault as F
rows = []
for f in sorted(glob.glob(f"results/r126/alltrace_at126_{M}_local_s*/items_*.csv.gz")):
    x = pd.read_csv(f); s = f.split("_s")[-1][0]; k = re.search(r"items_(\w+)\.", f)[1]
    for r in x.itertuples():
        t = re.sub(r"[ \t]+$", "", str(r.raw), flags=re.M); G = nx.DiGraph(F.own(t))
        if "X" not in G: continue
        D = nx.descendants(G, "X"); listed = re.search(r"^Descendants of X: .*So (.*)\.$", t, re.M); L = {v.strip() for v in listed[1].split(",")} if listed else set()
        for m in re.finditer(r"^Adjusting for (V\d+): (not a descendant)?", t, re.M): rows.append(dict(seed=s, set=k, n=len(G), true=m[1] in D, listed=m[1] in L, said=m[2] is None, ok=r.pred == r.gold))
d = pd.DataFrame(rows); print("answers:", {f"{k} {b}": int(((d.set == k) & (d.true == b)).sum()) for k in ("small", "agree", "big") for b in (True, False)})
t = d[d.true]
print("true descendants called descendants, by set and seed\n", t.groupby(["set", "seed"]).said.agg(["sum", "size"]).to_string()); print("by number of variables\n", t.groupby("n").said.agg(["sum", "size"]).to_string())
print("true descendants that stand in the model's own list of descendants:", int(t.listed.sum()), "of", len(t)); print("answer right when called right / wrong:", t[t.said].ok.agg(["mean", "size"]).tolist(), t[~t.said].ok.agg(["mean", "size"]).tolist()); print("not descendants called descendants:", int(d[~d.true].said.sum()), "of", int((~d.true).sum()))
