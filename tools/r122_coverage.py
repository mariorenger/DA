"""How often each kind of search step occurs per question in the training questions and in the development questions (text only, no model output)."""
import collections, gzip, json, re, sys; sys.path[:0] = ["."]
from hgcd.twopair import twins4
def kinds(t):
    ch = {a: (b.split(",") if b.strip() != "none" else []) for a, b in (z.split(": ") for z in re.search(r"^Children: (.*?)\.?$", t, re.M)[1].split("; "))}; S = set()
    for v, d, why, nx in re.findall(r"^(V\d+) (up|down): ([^.]*)\.(?: Next ([^.]*)\.)?", t, re.M):
        S.add(f"{d}, {why}, " + ("X skipped among children, " if "X" in ch[v] and d == "up" and "adjusted" not in why else "") + ("" if not nx else "next empty" if nx == "empty" else "next up and down" if "up" in nx and "down" in nx else "next up" if "up" in nx else "next down"))
    return S
def freq(I):
    C = collections.Counter(k for t in I for k in kinds(t)); return {k: 100 * n / len(I) for k, n in C.items()}
if __name__ == "__main__":
    T = [p[k]["local"] for p in twins4(200, 12201, (5, 6)) for k in "ab"]; D = [p[k]["local"] for p in map(json.loads, gzip.open("results/synth/r122_dev_two.jsonl.gz", "rt")) for k in "ab"]
    a, b = freq(T), freq(D); print(f"percent of questions with the step: train (n {len(T)}), development (n {len(D)})")
    for k in sorted(b, key=lambda k: a.get(k, 0) / b[k]): print(f"{a.get(k, 0):6.1f} {b[k]:6.1f}  {k}")
