"""Round 122 pilot, steps by variable name and not by the model's numbering (post hoc: the reading measure of analyze_r122.py also counts another order of the names as wrong). Usage: python3 tools/r122_steps.py local=<run> direct=<run> [pairs.jsonl.gz]"""
import collections, gzip, json, re, sys; sys.path[:0] = ["tools", "."]
import pandas as pd, r118_steps as ST
A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); f = next((a for a in sys.argv[1:] if "=" not in a), "results/synth/r122_pilot.jsonl.gz")
P = [json.loads(l) for l in gzip.open(f, "rt")]; Q = {p["id"] + k: p[k] for p in P for k in "ab"}
names = lambda t: {c.strip(): n.strip() for c, n in (z.split(" = ", 1) for z in re.search(r"^Let (.*?)\.?$", t, re.M)[1].split("; ") if " = " in z)}
def formula(t):
    m = re.findall(r"^Use (.*)$", t, re.M)
    if not m: return None
    w = re.match(r"the sum over (V\d+)(?: and (V\d+))? of", m[-1]); N = names(t); return frozenset(N.get(x, x) for x in w.groups() if x) if w else frozenset() if m[-1].startswith("P(Y | X=1) - P(Y | X=0)") else None
def verdicts(t):
    """{set of names: valid or not} from the written search"""
    N, o = names(t), {}
    for b in re.split(r"^(?=Adjusting for )", t, flags=re.M)[1:]:
        h = b.split(":")[0]; s = frozenset(N.get(x, x) for x in re.findall(r"V\d+", h)); b = b.split("\nUse ")[0]
        if re.search(r"is valid", b): o[s] = True
        elif re.search(r"not valid|descendant of X(?!\.)|is a descendant|Y is reached|reached", b): o[s] = False
    return o
for a, d in A.items():
    x = pd.read_csv(f"{d}/items_two.csv.gz"); R = []; C = collections.Counter()
    for r in x.itertuples():
        q = Q[r.key]; t, g = str(r.raw), q[a]; read = ST.edges(t) == ST.edges(g) and ST.numbers(t) == ST.numbers(g); fo, gf = formula(t), formula(g); row = dict(ok=r.pred == r.gold, ans=isinstance(r.pred, str), read=read, choose=fo == gf, size=len(q["used"]))
        if a == "local":
            v, w = verdicts(t), verdicts(g); row["first"] = next(iter(v), None) == next(iter(w), None)
            for s in w: C["set right" if v.get(s) == w[s] else "set not examined" if s not in v else "valid called invalid" if w[s] else "invalid called valid"] += 1
        R.append(row)
    d = pd.DataFrame(R); z = d[d.read]; y = z[z.choose]; print(f"{a}: n {len(d)} right {100 * d.ok.mean():.1f} | answered {100 * d.ans.mean():.1f} | read {100 * d.read.mean():.1f} | formula right given that {100 * z.choose.mean():.1f} (n {len(z)}) | answer right given both {100 * y.ok.mean():.1f} (n {len(y)})"); print("  formula right by size of the set:", z.groupby("size").choose.agg(["mean", "size"]).round(2).to_dict("index"), dict(C))
