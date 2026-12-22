"""Round 109: blind annotation sheet (texts and alphabetical factor names only; the key is written apart)."""
import json, random, sys
sys.path.insert(0, ".")
from hgcd.synaug_data import data
from hgcd.e4a_slice import pairs as slice_pairs
from hgcd.pairs import parse_backadj

D, P = data(), slice_pairs()[:120]
rng = random.Random(109)
pick = sorted(rng.sample(range(120), 60))
rows = [(i, s) for i in pick for s in "ab"]
rng.shuffle(rows)
sheet, key = [], []
for n, (i, s) in enumerate(rows):
    names = sorted({x for t in "ab" for e in parse_backadj(P[i]["prompt_" + t])["edges"] for x in e}, key=str.lower)
    sheet.append(dict(n=n, names=names, text=D["L_" + s][i])); key.append(dict(n=n, pair=i, side=s))
json.dump(sheet, open("results/reader/r109/sheet.json", "w"), indent=1, ensure_ascii=False)
json.dump(key, open("results/reader/r109/key.json", "w"))
