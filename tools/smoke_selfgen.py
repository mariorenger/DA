"""Smoke test of hgcd/selfgen.py without a model: a fake generator returns gold specifications (no GPU).  python3 tools/smoke_selfgen.py"""
import sys, json, tempfile, os, gzip
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from hgcd import cladder4 as c4, selfgen as sg
from hgcd.cladder import load

full = load("full_v1.5_default.csv")
gold, pool = c4.make_sets(full, "pilot", 30)
byq = {r.prompt: r for r in gold.itertuples()}
js = {r.prompt: c4.demo_json4(r, full) for r in pd.concat([gold, pool]).itertuples()}
prs = [r for r in pool.itertuples() if js[r.prompt] is not None][:50]
state = {"i": 0}

class Fake:
    kind = "fake"
    def __init__(self, *a, **k): pass
    def prompt(self, messages, thinking=False): return "\n".join(m["content"] for m in messages)
    def generate(self, prompts, max_new, n=1, temperature=0.0, seed=0):
        outs = []
        for p in prompts:
            if "Final question:" in p:
                o = []
                for _ in range(n):
                    r = prs[state["i"] % len(prs)]; state["i"] += 1
                    spec = js[r.prompt]
                    ans = "yes" if state["i"] % 5 else "no"             # some wrong own answers so that the filter acts
                    o.append((json.dumps(dict(question=r.prompt, spec=spec, answer=ans)), 100))
                outs.append(o)
            else:
                q = [k for k in byq if p.rstrip().endswith(k)]
                outs.append([(json.dumps(js[q[0]]) if q and js.get(q[0]) else "{}", 50)])
        return outs
    def ntok(self, s): return len(s) // 4
c4.Gen = Fake
c4.reasoned = lambda g, ps, mx, thinking, n=1, temperature=0.0: ([("yes", 1)] * len(ps), [10] * len(ps), 0, [""] * len(ps))
c4.pipeline = lambda g, ret, ev, K, t, mx, og=None, hint=False, nd=4: ([None] * len(ev), [5] * len(ev), [dict(n_json=0, n_eng=0, q0=None, votes={}, j0=None)] * len(ev))
out = tempfile.mkdtemp()
sys.argv = ["x", "--model", "fake", "--outdir", out, "--set", "pilot", "--n", "30", "--with_baselines"]
sg.main()
d = pd.read_csv(f"{out}/items.csv"); print(d.shape); print(d.filter(regex="_raw|n_filtered").notna().mean().round(2).to_dict())
print(json.load(open(f"{out}/stats.json")))
print(sum(1 for _ in gzip.open(f"{out}/gen.jsonl.gz", "rt")), "gen lines")
