"""Round 122, third generator with numbers and text. Usage: python3 tools/r122_make.py seed seconds out.jsonl [--all] [--two] [--m=4] [--small]"""
import json, random, sys, time; sys.path[:0] = ["."]
from hgcd.twopair import twin4
seed, sec, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; rng = random.Random(seed); t = time.time(); st = {}; n = 0; sizes = {}; M = next((int(x[4:]) for x in sys.argv if x.startswith("--m=")), 4); N = (5, 6) if "--small" in sys.argv else (7, 8, 9)
with open(out, "w") as w:
    while time.time() - t < sec:
        p = twin4(rng, "ett" if n % 3 == 2 else "ate", rng.choice(N), st, "--all" not in sys.argv, "--two" in sys.argv, M)
        if not p: continue
        n += 1; k = "+".join(map(str, sorted(len(x["used"]) for x in p))); sizes[k] = sizes.get(k, 0) + 1; w.write(json.dumps(dict(id=f"walk{seed}_{n}", a=p[0], b=p[1]), default=list) + "\n")
print(out.split("/")[-1], n, "pairs, variables used", sizes, st)
