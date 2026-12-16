"""Round 79: a cost-matched baseline for the product system: plain CoT with self-consistency (m samples, majority) on the saved
1100 never-evaluated items, so that the token cost of the baseline is at least that of translation plus engine plus reader.
    python -m hgcd.scbase --model Qwen/Qwen3-8B --tag q3-8b --outdir out --m 3"""
from __future__ import annotations
import argparse, os
import pandas as pd
from .cladder import load, parse_yes
from .cladder4 import Gen, _log, ANS, reasoned, maj, Retriever, make_sets, text_msgs
from .reader import inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, choices=["q3-8b", "llama", "granite", "nemo", "phi4"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_new", type=int, default=1500)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--rag", type=int, default=0, help="k > 0: the four retrieved solved examples as chat turns (the text-demonstration arm) before the question, as in hgcd.cladder4 demo_text")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rec = inputs()[a.tag]
    full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str)
    q = full.set_index("id").prompt.to_dict()
    ids = list(rec)[: a.n or None]
    g = Gen(a.model, a.backend, "auto", False, 8192, 4)
    if a.rag:
        _, pool = make_sets(full, "confirm", 1100)
        ret = Retriever(pool, full)
        prompts = [g.prompt(text_msgs(ret.get(q[i], a.rag), q[i])) for i in ids]
    else:
        prompts = [g.prompt([{"role": "user", "content": q[i] + ANS}]) for i in ids]
    ans, toks, nf = [], [], 0
    for k in range(0, len(prompts), a.chunk):      # one generate call per chunk: a single call of 1100 prompts x m samples exceeded the 3600 s watchdog
        a_, t_, f_, _ = reasoned(g, prompts[k:k + a.chunk], a.max_new, thinking=False, n=a.m, temperature=a.temp)
        ans += a_; toks += t_; nf += f_
        _log(f"chunk {k // a.chunk + 1} of {-(-len(prompts) // a.chunk)} done")
    d = pd.DataFrame(dict(id=ids, label=[rec[i][2] for i in ids], sc=[maj(x) for x in ans], tok_sc=toks,
                          samples=[";".join(str(v) for v in x) for x in ans]))
    d.to_csv(f"{a.outdir}/items.csv", index=False)
    _log(f"self-consistency m={a.m} done, forced {nf}")


if __name__ == "__main__":
    main()
