"""Round 122: hard subset of the second generator. Usage: python3 tools/r122_hard.py seed minutes out.jsonl [--all]
Without --all only pairs on which every rule of the filter list fails are written (the list of tools/r122_filter.py plus highest total degree); with --all every pair, for fitting a learned chooser that is tested on the hard pairs."""
import json, random, sys, time; sys.path[:0] = [".", "tools"]
from r122_filter import RULES, MORE, HELD, score
from hgcd.twopair import twin3, valid
DEG = "held out: highest total degree (in the filter from the second set on)"; F = {**{k: v for k, v in RULES.items() if k != "the search"}, **MORE, DEG: HELD[DEG]}


def pre(g, h, A):
    if any(set(x.predecessors("X")) <= set(S) for x in (g, h) for S in A if S): return True      # a set with every direct cause of X is always valid: no search needed
    L = [()] + [S for S in A if S]; return any(valid(g, f(g, L)) and valid(h, f(h, L)) for f in F.values())


def parents(g, h, A): return any(set(x.predecessors("X")) <= set(S) for x in (g, h) for S in A if S)


if __name__ == "__main__":
    seed, minutes, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; every = "--all" in sys.argv; rng = random.Random(seed); t = time.time(); st = {}; n = kept = 0
    with open(out, "w") as w:
        while time.time() - t < 60 * minutes:
            p = twin3(rng, "ett" if n % 3 == 2 else "ate", rng.choice((7, 8, 9)), st, (parents if "--parents" in sys.argv else lambda *_: False) if every else pre)
            if not p: continue
            n += 1; p = dict(id=f"three{seed}_{n}", a=p[0], b=p[1]); r = score(p); hard = not any(all(v) for k, v in r.items() if k in F or not (k == "the search" or k.startswith("held out")))
            if hard or every: kept += 1; w.write(json.dumps(dict(p, hard=hard, rules={k: [bool(x) for x in v] for k, v in r.items()}), default=list) + "\n"); w.flush()
    print(out, "with numbers", n, "written", kept, st)
