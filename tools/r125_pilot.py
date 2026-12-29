"""Round 125 pilot on the registered thresholds, written before any output. Usage: python3 tools/r125_pilot.py results/r125p/selfsample_s125_llama/samples.jsonl.gz ..."""
import gzip, json, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np
from r125_gate import right_number
from r125_select import keep
rng = np.random.default_rng(125)
def ci(v): v = np.asarray(v, float); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return f"{100*v.mean():.1f} [{100*np.quantile(b, .025):.1f}, {100*np.quantile(b, .975):.1f}]"
if __name__ == "__main__":
    for f in sys.argv[1:]:
        Q = [json.loads(l) for l in gzip.open(f, "rt")]; Q = [q for q in Q if q["samples"]]; print(f"\n{f}: {len(Q)} questions, {np.mean([len(q['samples']) for q in Q]):.1f} solutions each, tokens {np.mean([s['tokens'] for q in Q for s in q['samples']]):.0f}, cut {100*np.mean([s['tokens'] >= 1500 for q in Q for s in q['samples']]):.1f}%, no answer {100*np.mean([s['pred'] is None for q in Q for s in q['samples']]):.1f}%")
        for name, R in [("back-door", [q for q in Q if q["rule"] == "back-door"]), ("all", Q)] + [(r, [q for q in Q if q["rule"] == r]) for r in sorted({q["rule"] for q in Q} - {"back-door"})]:
            a, b = ([[keep(q, s, k) for s in q["samples"]] for q in R] for k in ("answer", "number")); print(f"  {name:11s} n {len(R):3d} | solutions kept: answer {ci([np.mean(x) for x in a])}, number {ci([np.mean(x) for x in b])} | questions solved at least once: answer {ci([any(x) for x in a])}, number {ci([any(x) for x in b])}")
            if name == "back-door": g = np.mean([any(x) for x in b]); print("  GATE", "passed: both filters can be trained" if g >= .25 else "failed: the number filter has too few adjusted questions, only the answer filter is trained")
