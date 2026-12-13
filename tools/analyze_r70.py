"""Round 70 analysis (registered in REVIEW.md). Two modes.
  pilot: python3 tools/analyze_r70.py pilot <outdir>                       gate G-A2 on the 150 pilot items
  dev:   python3 tools/analyze_r70.py dev <dir with items*.csv shards> [merged_items.csv of dev_q3-8b_all]   H-G1 to H-G5 on the dev items
Stored B1, B2 and M1 of the dev set are joined by id. The filter, the variants and the statistics run on CPU from the saved files."""
import sys, glob, gzip, json, os
sys.path.insert(0, "/home/user/DA")
import numpy as np, pandas as pd
from hgcd import selfgen as sg
import re
rng = np.random.default_rng(0)
PCT = lambda t: set(re.findall(r'\d+(?:\.\d+)?%', t))
mode = sys.argv[1]
if mode == "pilot":
    out = sys.argv[2]
    d = pd.read_csv(f"{out}/items.csv"); st = json.load(open(f"{out}/stats.json"))
    qt = dict(zip(d.id, d.query_type)); q = dict(zip(d.id, d.label))
    ok = lambda a: (d[a] == d.label).astype(float)
    print(f"n={len(d)}")
    for a in ("plain_nothink", "m1", "s2", "sg_u", "sg_f", "r2", "sg_x"):
        if a in d:
            print(f"{a}: {ok(a).mean()*100:.1f}  engine answered {d[a + '_raw'].notna().mean()*100 if a + '_raw' in d else float('nan'):.1f}")
    # generated demonstrations that pass the engine filter and have the gold query type of the item
    n_pass = n_type = 0
    from hgcd.cladder import load
    fullp = dict(zip(*[load("full_v1.5_default.csv")[c] for c in ("id", "prompt")]))
    raw = [json.loads(l) for l in gzip.open(f"{out}/gen.jsonl.gz", "rt")]
    n_overlap = 0
    for r in raw:
        for t in r["raw"]:
            x = sg.parse_gen(t, "")
            if x is not None and sg.engine_ok(x[1], x[2]):
                n_pass += 1; n_type += (x[1].get("query") == qt[r["id"]])
                pi, pg = PCT(fullp[r["id"]]), PCT(x[0])
                n_overlap += (len(pi & pg) >= max(1, len(pi) // 2))
    print(f"descriptive: kept demonstrations whose percentages overlap at least half of the item's: {n_overlap} of {n_pass}")
    p_type = n_type / max(n_pass, 1)
    d_ = ok("sg_f") - ok("s2")
    print(f"generated demonstrations passing the filter: {n_pass} of {sum(len(r['raw']) for r in raw)}; gold query type matched in {p_type*100:.1f}% (gate: at least 90%)")
    print(f"SG-F query type read: {st['sg_f_qtype_ok']*100:.1f}% (gate: at least 90%)   S2: {st['s2_qtype_ok']*100:.1f}%")
    print(f"SG-F minus S2: {d_.mean()*100:+.1f} (gate: at least +3.0 as a point estimate)")
    go = p_type >= 0.9 and st["sg_f_qtype_ok"] >= 0.9 and d_.mean() * 100 >= 3.0
    tk_sgf = (d.tok_gen + d.tok_sg_f + d.tok_plain_nothink).mean()
    print(f"projected SG-F tokens per item {tk_sgf:.0f} (gen {d.tok_gen.mean():.0f}, translation {d.tok_sg_f.mean():.0f}, B1 {d.tok_plain_nothink.mean():.0f}) against stored B2 2554 on dev: H-G1 token condition {'holds' if tk_sgf <= 2554 else 'FAILS by construction, amend n_gen or gen_tokens on the pilot before dev'}")
    print("G-A2:", "CONTINUE" if go else "STOP (write the reason in the worklog; (a) is then a prompt trick under CLAUDE.md section 3c)")
else:
    shards = sorted(glob.glob(f"{sys.argv[2]}/items*.csv"))
    d = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True).drop_duplicates("id")
    m = pd.read_csv(sys.argv[3] if len(sys.argv) > 3 else "/home/user/DA/results/cladder4/dev_q3-8b_all/merged_items.csv")
    d = d.merge(m[["id", "plain_nothink", "tok_plain_nothink", "plain_think", "tok_plain_think", "plain_think_ok", "ret1_ok", "tok_ret1"]], on="id", how="left")
    n = len(d); print(f"n={n}, stories={d.story_id.nunique()}")
    for a in ("s2", "sg_u", "sg_f", "r2", "sg_x"):
        d[a + "_ok"] = (np.where(d[a + "_raw"].notna(), d[a + "_raw"], d.plain_nothink) == d.label).astype(float)
        d["tok_" + a + "_all"] = d["tok_" + a] + d.tok_plain_nothink + (d.tok_gen if a.startswith("sg") else 0)
        print(f"{a}: {d[a + '_ok'].mean()*100:.2f}  answered {d[a + '_raw'].notna().mean()*100:.1f}  tokens {d['tok_' + a + '_all'].mean():.0f}")
    print(f"B2 thinking {d.plain_think_ok.mean()*100:.2f} tokens {d.tok_plain_think.mean():.0f}; M1 {d.ret1_ok.mean()*100:.2f} tokens {d.tok_ret1.mean():.0f}")
    st = d.story_id.values; u = np.unique(st); idx = {c: np.where(st == c)[0] for c in u}
    def pair(x, y):
        df = x - y
        itm = np.percentile([df[rng.integers(0, n, n)].mean() for _ in range(5000)], [2.5, 97.5]) * 100
        cl = np.percentile([df[np.concatenate([idx[c] for c in rng.choice(u, len(u))])].mean() for _ in range(3000)], [2.5, 97.5]) * 100
        return df.mean() * 100, itm, cl
    A = lambda k: d[k + "_ok"].values
    rows = [("H-G1 sg_f - B2 (needs +4.0, cluster lb > 0, tokens not above B2)", A("sg_f"), d.plain_think_ok.values, "cl"),
            ("H-G2 sg_f - s2 (needs +3.0, item lb > 0)", A("sg_f"), A("s2"), "it"),
            ("H-G3 sg_f - M1 (item lb > -3.0)", A("sg_f"), d.ret1_ok.values, "it"),
            ("H-G4 sg_f - sg_u (needs +1.5, item lb > 0)", A("sg_f"), A("sg_u"), "it")]
    best = "r2" if A("r2").mean() >= A("sg_x").mean() else "sg_x"
    rows.append((f"H-G5 sg_f - max(r2, sg_x)={best} (needs +2.0, item lb > 0)", A("sg_f"), A(best), "it"))
    for lab, x, y, kind in rows:
        mu, itm, cl = pair(x, y)
        print(f"{lab}: {mu:+.2f}  item [{itm[0]:+.2f}, {itm[1]:+.2f}]  cluster [{cl[0]:+.2f}, {cl[1]:+.2f}]")
    print("tokens sg_f vs B2:", round(d.tok_sg_f_all.mean()), "vs", round(d.tok_plain_think.mean()))
    for a in ("s2", "sg_f"):
        print(a, "by type", d.groupby("query_type")[a + "_ok"].mean().round(3).to_dict())
