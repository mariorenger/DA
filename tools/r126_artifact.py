"""The cut token (found 29/12/2026, post hoc). Training questions with 7 to 9 variables stop after the line "Asked: ...". `_tok` strips the final newline, so their last trained token is "." where a full solution has ".\\n" (one token in both tokenizers).
At those sizes the model is therefore taught to go on without a new line. This script measures it on saved outputs: how often text follows the sentence on the Asked line, and the scores with and without it. usage: python3 tools/r126_artifact.py"""
import glob, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd
OLD = r"^effect of X on Y(?: for those with X=1)?, is it (?:above|below) 0\.$"      # until 29/12/2026: also counted sentences that call the outcome by another name of the graph, such as V2
CLEAN = r"^effect of X on \w+(?: for those with X=1)?, is it (?:above|below) 0\.$"
def extra(raw, pat=CLEAN): return ~raw.astype(str).str.extract(r"^Asked: ([^\n]*)$", flags=re.M)[0].fillna("none").str.strip().str.match(pat)
def renamed(raw): return extra(raw, OLD) & ~extra(raw)      # the sentence is complete, only the outcome is not called Y
RUNS = [(f"{n} {a} seed {s}", p) for n, a, s, p in [("Qwen3-8B", "local", 0, "r117/alltrace_s117_q3_local"), ("Qwen3-8B", "local", 1, "r123/alltrace_s123_q3_local_s1*"), ("Qwen3-8B", "local", 2, "r123/alltrace_s123_q3_local_s2*"), ("Qwen3-8B", "direct3", 0, "r117/alltrace_s117_q3_direct3"), ("Qwen3-8B", "direct3", 1, "r123/alltrace_s123_q3_direct3_s1*"),
    ("Llama", "local", 0, "r117/alltrace_s117_llama_local"), ("Llama", "local", 1, "r123/alltrace_s123_llama_local_s1*"), ("Llama", "local", 2, "r123/alltrace_s123_llama_local_s2*"), ("Llama", "direct3", 0, "r117/alltrace_s117_llama_direct3"), ("Llama", "direct3", 1, "r123/alltrace_s123_llama_direct3_s1*")]]
if __name__ == "__main__":
    import stage3_runs as S3
    if S3.which() == "new":      # corrected runs, all sets
        for m in ("q3", "llama"):
            for a, S in S3.RUNS.items():
                for i in S: print(m, a, i, "; ".join(f"{n} {100 * float(extra(pd.read_csv(S3.path(m, a, i, n)).raw).mean()):.1f}%" for n in ("sealed_main", "sealed_hard", "main", "hard")))
        sys.exit()
    for n, p in RUNS:
        o = []
        for s in ("main", "hard"):
            g = sorted(glob.glob(f"results/{p}/items_{s}.csv.gz"))
            if not g: continue
            d = pd.read_csv(g[0]); e = extra(d.raw); ok = d.ok.astype(bool); id = d.key.str[:-1]; pc = ~e.groupby(id).any(); po = ok.groupby(id).all()
            o.append(f"{s}: extra text {100*float(e.mean()):5.1f}% | right with it {100*float(ok[e].mean()) if e.any() else float('nan'):5.1f}, without {100*float(ok[~e].mean()) if (~e).any() else float('nan'):5.1f} | pairs {100*float(po.mean()):4.0f}, pairs where neither has it {100*float(po[pc].mean()) if pc.any() else float('nan'):5.1f} (n {int(pc.sum())})")
        print(f"{n:26s}", "\n                           ".join(o))
    import r118_steps as ST      # larger graphs have the extra text more often, so the two groups are compared at one size
    for n, p in RUNS:
        d = pd.concat([pd.read_csv(g) for s in ("main", "hard") for g in sorted(glob.glob(f"results/{p}/items_{s}.csv.gz"))[:1]]); d["e"] = extra(d.raw).to_numpy(); d["n"] = [len(ST.names(ST.Q[k]["direct"])) for k in d.key]
        print(f"{n:26s} by size: " + "; ".join(f"{v} variables with {100*z.ok[z.e].mean():.1f} (n {int(z.e.sum())}), without {100*z.ok[~z.e].mean():.1f} (n {int((~z.e).sum())})" for v, z in d.groupby("n")))
