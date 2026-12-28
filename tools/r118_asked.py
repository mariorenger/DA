"""Post hoc, descriptive (Round 118): readings that name another variable X and then ask for "the effect of V2 on Y". The program computes effects of X only, so it gives no answer although the reading says which variable is meant. Here V2 and X exchange names before the registered reader runs; no edge and no number changes. Usage: python3 tools/r118_asked.py"""
import re, sys; sys.path[:0] = [".", "tools"]
import pandas as pd, r116_fair_engine as E
from analyze_r120 import boot, T, pair
import glob, os
def asked(t):
    t = t[max(t.find("Let "), 0):]; m = re.search(r"^Asked: effect of (V\d+) on Y", t, re.M)
    if m: t = re.sub(rf"\b(X|{m[1]})\b", lambda k: "X" if k[1] != "X" else m[1], t)
    return re.sub(r"P\(Y \| (V\d+=[01]), (X=[01])\)", r"P(Y | \2, \1)", t), bool(m)
def run(q, t):
    try: return E.solve(q, t)
    except Exception: return None
def main():
    out = {}
    for m, r in (("q3", "118"), ("llama", "118"), ("q14", "120"), ("q32", "120")):
        for s in ("main", "hard", "agree"):
            f = f"results/r{r}/threestage_s{r}_{m}/items_read_{s}.csv.gz"
            if not os.path.exists(f): continue
            x = pd.read_csv(f); raw = x.raw.fillna("").astype(str); reg = [run(q, t[max(t.find("Let X"), 0):]) for q, t in zip(x.qtype, raw)]; A = [asked(t) for t in raw]; p = [a or run(q, t[0]) for a, q, t in zip(reg, x.qtype, A)]
            v = lambda z: (lambda ok: ok.to_numpy(float) if s == "agree" else pair(ok).all(1).astype(float))(pd.Series(z) == x.gold); out[m, s] = v(p)
            print(f"{m:6s}{s:6s} registered reader {T(boot(v(reg)))} answered {100 * pd.Series(reg).notna().mean():.1f} | names exchanged where needed {T(boot(v(p)))} answered {100 * pd.Series(p).notna().mean():.1f} | other variable asked in {100 * sum(b for _, b in A) / len(A):.1f}")
    return out
if __name__ == "__main__": main()
