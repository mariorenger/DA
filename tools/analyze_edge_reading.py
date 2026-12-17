"""Edge-reading accuracy of the distilled models on CLADDER backadj items (gold edges parsed from the question, model edges from the 2nd line of its derivation).
usage: python3 tools/analyze_edge_reading.py <items_cladder.csv>..."""
import sys, re, glob
sys.path.insert(0, "/home/user/DA")
import pandas as pd
exec(open("/home/user/DA/tools/gate_backadj_labels.py").read().split("ok=bad=skip=0")[0])   # reuses parse() and the CLADDER backadj items b
gold = {}
for _, r in b.iterrows():
    e, x, y, z1, z2 = parse(r.prompt); ren = {x: "X", y: "Y"}
    names = sorted({n for ed in e for n in ed} - {x, y}); ren.update({n: f"V{i+1}" for i, n in enumerate(names)})   # model names the others V1.. in order of the "Let" line
    gold[str(r.id)] = (e, x, y, names)
for f in sys.argv[1:]:
    d = pd.read_csv(f); d = d[d.query_type == "backadj"].copy(); d["id"] = d["id"].astype(str)
    n = ok = 0; byg = {}
    for _, r in d.iterrows():
        raw = str(r.raw); lines = [l.strip() for l in raw.split("\n") if l.strip()]
        let = lines[0] if lines else ""; edge = lines[1] if len(lines) > 1 else ""
        if r.id not in gold: continue
        e, x, y, names = gold[r.id]
        mp = dict(re.findall(r"(\w+) = ([^;.]+)", let)); inv = {v.strip().lower(): k for k, v in mp.items()}
        try: ge = {(inv[a], inv[t]) for a, t in e}
        except KeyError: continue
        me = set(tuple(q.strip() for q in p.split("->")) for p in edge.split(",") if "->" in p)
        n += 1; g = me == ge; ok += g; byg.setdefault(r.graph_id, []).append(g)
    print(f.split("/")[-3] if "results" in f else f, "edge list exact match", ok, "/", n, round(100 * ok / max(n, 1), 1), {k: round(100 * sum(v) / len(v)) for k, v in byg.items()})
