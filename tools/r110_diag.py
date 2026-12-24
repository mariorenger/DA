"""Round 110 diagnosis, part 2 (CPU): edge line against the text, and what the failing edited questions of trace-v3 have in common."""
import sys, gzip, json, collections, re
sys.path.insert(0, "."); sys.path.insert(0, "tools")
import pandas as pd, networkx as nx
from r110_steps import check
from hgcd.pairs import parse_backadj, _strip
from hgcd.synth import backdoor_paths, backdoor_valid
D = "results/kaggle_out_R85_b/distill_d_trace_v3/"

def gold(prompt):
    d = parse_backadj(prompt); return d, {(a, b) for a, b in d["edges"]}
def written(raw):
    L = [x.strip() for x in str(raw).split("\n") if x.strip()]
    nm = dict((k, _strip(v)) for k, v in re.findall(r"(\w+) = ([^;]+?)(?:;|\.$)", L[0].replace("Let ", "")))
    return {(nm.get(a, a), nm.get(b, b)) for a, b in re.findall(r"(\w+)->(\w+)", L[1])} if len(L) > 1 else set()
if __name__ == "__main__":
    from hgcd.cladder import load
    q = load("full_v1.5_default.csv"); q["id"] = q["id"].astype(str); q = q.set_index("id").prompt.to_dict()
    d = pd.read_csv(D + "items_cladder.csv"); d["id"] = d["id"].astype(str); c = collections.Counter()
    for r in d.itertuples():
        g, E = gold(q[r.id]); W = written(r.raw); s, _ = check(r.raw)
        k = "same" if W == E else ("lost" if W < E else "extra" if W > E else "other")
        c[(k, s, bool(r.ok))] += 1
    print("CLADDER 165 (edge line, first wrong later step, answer right):"); [print("  ", k, v) for k, v in c.most_common()]
    P = [json.loads(l) for l in gzip.open("results/synth/e4a_pairs.jsonl.gz", "rt")][:300]
    e = pd.read_csv(D + "items_e4a.csv"); rows = []
    for p, r in zip(P, e.itertuples()):
        assert str(p["id"]) == str(r.id)
        x = {}
        for s in "ab":
            z = parse_backadj(p["prompt_" + s]); ren = {z["x"]: "X", z["y"]: "Y"}; E = [(ren.get(a, a), ren.get(b, b)) for a, b in z["edges"]]
            g = nx.DiGraph(E); g.add_nodes_from("XY"); S = {ren.get(k, k) for k in (z["z1"], z["z2"]) if k}
            x["n" + s] = len(backdoor_paths(g, set())); x["v0" + s] = backdoor_valid(E, "X", "Y", set()); x["vS" + s] = backdoor_valid(E, "X", "Y", S); x["desc" + s] = bool(S & nx.descendants(g, "X")); x["compound" + s] = any(len(re.findall(" and ", t)) for t in p["prompt_" + s].split("Method 1")[0].split("relationships")[2].split(".")) if p["prompt_" + s].count("relationships") > 1 else False
            x["lab" + s] = p["label_" + s]
        rows.append(dict(kind=p["kind"], graph=p["graph_id"], ok_a=r.ok_a, ok_b=r.ok_b, **x))
    t = pd.DataFrame(rows)
    f = lambda k: t.groupby(k).ok_b.agg(["mean", "size"]).round(2)
    for k in ("kind", "nb", "labb", ["v0b", "vSb", "descb"], ["graph", "kind"], "compoundb"): print(f(k).to_string()); print()
    print(t.groupby(["v0a", "vSa", "desca"]).ok_a.agg(["mean", "size"]).round(2))
    t.to_csv("/tmp/claude-0/s/820112132341/scratchpad/r110_e4a.csv", index=False)
