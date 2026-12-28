"""Round 118 input file (CPU): the questions of the opened Round 117 set, the first 50 development pairs of Round 115, and four worked examples from a new seed. Usage: python3 tools/r118_data.py"""
import gzip, hashlib, json, re, sys; sys.path[:0] = ["."]
import hgcd.alltrace as A
def hint(q):
    L = q["direct"].split("\n"); st = next(l for l in L if l.startswith("States:")); u = re.search(r"(Use .*)$", next(l for l in L if "Use " in l))[1]; return f"{L[0]}\n{st}\n{u}"
R = [json.loads(l) for l in gzip.open("results/synth/twin_sealed_r117.jsonl.gz", "rt")]; Q = []
for s, P in [("dev", [dict(p, set="dev") for p in A.twins(*A.EVAL["big"])[:50]])] + [(s, [p for p in R if p["set"] == s]) for s in ("main", "hard", "agree")]:
    Q += [dict(set=s, key=p["id"] + k, qtype=p[k]["qtype"], rule=p[k]["rule"], prompt=p[k]["prompt"], label=p[k]["label"], hint=hint(p[k])) for k in "ab" for p in P if s != "agree" or p[k]["rule"] == "back-door"]
T = A.twins(3, 118, (6, 6, 5), True, 1); D = [T[0]["a"], T[2]["b"], T[0]["b"], T[2]["a"]]; D = [{k: d[k] for k in ("prompt", "qtype", "rule", "label", "local", "direct", "open", "ans")} for d in D]
assert not {d["prompt"] for d in D} & {q["prompt"] for q in Q}
t = json.dumps(dict(questions=Q, demos=D))
with open("results/synth/r118_input.json.gz", "wb") as h, gzip.GzipFile(fileobj=h, mode="wb", mtime=0) as z: z.write(t.encode())
import collections; print(collections.Counter(q["set"] for q in Q), [(d["qtype"], d["rule"], d["label"], len(d["local"].split())) for d in D], "sha256", hashlib.sha256(t.encode()).hexdigest()); print(D[1]["prompt"], "\n--", D[1]["local"], "|", repr(D[1]["ans"]), "\n--open", D[1]["open"][-120:], "\n--hint", Q[0]["hint"])
