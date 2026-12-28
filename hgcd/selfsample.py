"""Round 125: an untrained model answers the training questions K times with the definitions in the prompt; every solution is saved in full, with the true effect, and the filters are applied afterwards on CPU (tools/r125_select.py).
usage: python -m hgcd.selfsample --model NousResearch/Meta-Llama-3.1-8B-Instruct --outdir out --k 8"""
from __future__ import annotations
import argparse, gzip, json, os, time


def questions(n_train, n_methods):
    """The questions of the `local` arm in the same order, without the 400 larger ones, whose answer the other arms never see."""
    from . import alltrace as A
    ev = {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"}
    return [dict(key=f"q{i}", prompt=x["prompt"], label=x["label"], qtype=x["qtype"], rule=x["rule"], truth=None if x["rule"] in ("methods", "logic") else x["truth"], n=x["n"]) for i, x in enumerate(A.build(n_train, 11) + A.methods(n_methods, 100)) if x["prompt"] not in ev]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--outdir", required=True); ap.add_argument("--k", type=int, default=8); ap.add_argument("--temperature", type=float, default=.8); ap.add_argument("--max_new", type=int, default=1500)
    ap.add_argument("--n_train", type=int, default=1500); ap.add_argument("--n_methods", type=int, default=200); ap.add_argument("--first", type=int, default=0, help="only the first questions, for the pilot"); ap.add_argument("--hours", type=float, default=3.); ap.add_argument("--step", type=int, default=100); a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    from .threestage import ANS, CHOOSE, parse_yes
    from . import cladder4 as C4
    Q = questions(a.n_train, a.n_methods); Q = Q[:a.first] if a.first else Q; C4.GEN_TIMEOUT_S = 5400; g = C4.Gen(a.model, backend="vllm", max_len=6144); t0 = time.time(); tok = n = 0
    with gzip.open(f"{a.outdir}/samples.jsonl.gz", "at") as f:
        for i in range(0, len(Q), a.step):                       # written block by block; a run cut by the clock keeps whole questions
            if (time.time() - t0) / 3600 > a.hours: print(f"STOPPED at question {i} of {len(Q)}", flush=True); break
            B = Q[i:i + a.step]; P = [g.prompt([dict(role="system", content=CHOOSE), dict(role="user", content=q["prompt"] + ANS)], thinking=False) for q in B]
            for q, R in zip(B, g.generate(P, a.max_new, n=a.k, temperature=a.temperature, seed=125 + i)):
                f.write(json.dumps(dict(q, samples=[dict(raw=t, tokens=m, pred=parse_yes(t)) for t, m in R])) + "\n"); tok += sum(m for _, m in R); n += len(R)
            f.flush(); print(f"{i + len(B)} questions, {n} solutions, {tok / n:.0f} tokens each, {tok / (time.time() - t0):.0f} tokens/s, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__": main()
