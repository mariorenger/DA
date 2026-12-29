"""MATH-500 on the registered rule (REVIEW.md, 29/12/2026), written before any run. usage: python3 tools/score_math500.py BASE.json.gz ADAPTER.json.gz ..."""
import gzip, json, sys, numpy as np
from math_verify import parse, verify
rng = np.random.default_rng(500)
def boxed(t):       # from the last \\boxed to its closing brace, None when it never closes
    k = t.rfind("\\boxed"); n = 0
    for i in range(k, len(t) if k >= 0 else k):
        n += (t[i] == "{") - (t[i] == "}")
        if t[i] == "}" and n == 0: return t[k:i + 1]
def ok(x):          # the last boxed answer against the reference; an output without a boxed answer is wrong
    k = boxed(x["raw"])
    if not k: return False
    try: return bool(verify(parse("$" + x["gold"] + "$"), parse("$" + k + "$")))
    except Exception: return False
def load(f):          # several files of one condition are joined with a comma
    D = [json.load(gzip.open(g, "rt")) for g in f.split(",")]; assert len({(d["args"]["model"], d["args"]["budget"], bool(d["args"]["adapter"])) for d in D}) == 1; X = [x for d in D for x in d["items"]]; assert len({x["id"] for x in X}) == len(X)
    return {x["id"]: (ok(x), "\\boxed" in x["raw"], x["tokens"]) for x in X}, D[0]["args"]
if __name__ == "__main__":
    B, a = load(sys.argv[1]); print(a["model"])
    for f in sys.argv[2:]:
        A, c = load(f); I = sorted(set(A) & set(B)); assert c["model"] == a["model"] and c["adapter"] and not a["adapter"] and c["budget"] == a["budget"]; x, y = (np.array([float(D[i][0]) for i in I]) for D in (B, A)); d = y - x; b = 100 * d[rng.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.quantile(b, [.025, .975])
        for n, D in (("before", B), ("after", A)): print(f"  {n}: {100 * np.mean([D[i][0] for i in I]):.1f}% right, boxed answer in {100 * np.mean([D[i][1] for i in I]):.1f}%, {np.mean([D[i][2] for i in I]):.0f} tokens, {100 * np.mean([D[i][2] >= a['budget'] - 1 for i in I]):.1f}% cut")
        print(f"  after minus before on {len(I)} questions {100 * d.mean():.1f} [{lo:.1f}, {hi:.1f}], right only before {int((d < 0).sum())}, only after {int((d > 0).sum())} -> " + ("too few questions" if len(I) < 400 else ("a loss below 5 points" if lo > -5 else "undecided" if hi > -5 else "a loss of more than 5 points") + (", a loss is present" if hi < 0 else ", no loss shown" if lo > -5 else "")))
