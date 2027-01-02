"""Post hoc (28/12/2026): is the search that the trained models write correct line by line, and does the formula follow from it? Saved outputs of `local` on the opened Round 117 pairs, no GPU.
Usage: python3 tools/r117_search_lines.py"""
import gzip, json, re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, stage3_runs as S3
NEW = S3.which() == "new"; R = [json.loads(l) for l in gzip.open(f"results/synth/twin_sealed_{'r126' if NEW else 'r117'}.jsonl.gz", "rt")]      # corrected runs: the new sealed pairs, all three trainings together
def parts(t):
    L = t.strip().split("\n"); a = next((i for i, l in enumerate(L) if l.startswith("Numbers allow:")), None); u = next((i for i, l in enumerate(L) if l.startswith("Use ")), None)
    return None if a is None or u is None or u < a else ("\n".join(L[:a]), [l.strip() for l in L[a:u]], L[u].strip())
verdicts = lambda S: [(l.split(" is ")[0], "not valid" not in l) for l in S if re.search(r" is (not )?valid|, not valid", l)]
def norm(l):      # the order in which variables are listed carries no meaning
    return re.sub(r"[A-Z]\d*(?: down| up)?(?:, ?[A-Z]\d*(?: down| up)?)+", lambda m: ",".join(sorted(x.strip() for x in m[0].split(","))), l)
def last(S): v = [l for l in S if re.search(r"is valid", l)]; return v[-1].split(" is valid")[0] if v else ""
for m in ("q3", "llama"):
    rows = []
    for s, sd in [(s, i) for i in (S3.RUNS["local"] if NEW else (0,)) for s in ("main", "hard")]:
        P = [p for p in R if p["set"] == s]; x = pd.read_csv(S3.path(m, "local", sd, "sealed_" * NEW + s)).set_index("key")
        for p in P:
            for k in "ab":
                g, o = parts(p[k]["local"]), parts(str(x.loc[p["id"] + k, "raw"])); ok = x.loc[p["id"] + k, "pred"] == p[k]["label"]
                if o is None: rows.append(dict(run=sd, set=s, id=p["id"], ok=ok, parsed=False, raw=str(x.loc[p["id"] + k, "raw"]))); continue
                n = len(g[1]); same = sum(a == b for a, b in zip(g[1], o[1])); d = next((i for i, (a, b) in enumerate(zip(g[1] + [""] * 99, o[1] + [""] * 99)) if a != b), None)
                rows.append(dict(run=sd, set=s, id=p["id"], ok=ok, parsed=True, read=g[0] == o[0], tables=g[1][:4] == o[1][:4], search=[norm(l) for l in g[1]] == [norm(l) for l in o[1]], verdicts=verdicts(g[1]) == verdicts(o[1]), follows=(last(o[1]) == "Adjusting for nothing") == o[2].startswith("Use P(Y") if last(o[1]) else None, named=bool(last(o[1])) and (last(o[1]).split()[-1] in (o[2] + " nothing").replace(".", " ").split()), formula=g[2] == o[2], first_wrong=None if d is None or g[1] == o[1] else (g[1][d] if d < n else "END", o[1][d] if d < len(o[1]) else "END"), lines=n))
    d = pd.DataFrame(rows); q = d[d.parsed].astype(dict(search=bool, verdicts=bool, named=bool, formula=bool, read=bool, tables=bool)); print(f"\n{m}: {len(d)} questions, search section found {100 * d.parsed.mean():.1f}%, lines per search median {q.lines.median():.0f}, max {q.lines.max():.0f}")
    r = q[q.read]; f = lambda v: f"{100 * v.mean():.1f} (n {len(v)})"
    print("  given the graph and numbers copied right: whole search identical to the algorithm", f(r.search), "| formula right when the search is right", f(r[r.search].formula), "| when the search has an error", f(r[~r.search].formula), "| answer right when the search is right", f(r[r.search].ok), "| when wrong", f(r[~r.search].ok))
    print("  all valid / not valid verdicts right", f(r.verdicts), "| formula right when the verdicts are right", f(r[r.verdicts].formula), "| when not", f(r[~r.verdicts].formula), "| over all parsed questions the formula line is the one the model itself called valid", f((q.follows == True) & q.named))
    N = d[~d.parsed]
    if len(N): print("  no search section, by set", N.set.value_counts().to_dict(), "| has 'Numbers allow'", int(N.raw.str.contains("Numbers allow").sum()), "| ends 'The answer is'", int(N.raw.str.contains("The answer is").sum()), "| has 'Use '", int(N.raw.str.contains("\nUse ").sum()), "| has an Answer line", int(N.raw.str.contains("Answer:").sum()))
    print("  no search section: answer right", f(d[~d.parsed].ok)); print("  pairs with both searches right:", 100 * np.mean([g.search.fillna(False).all() for _, g in d.groupby(["run", "set", "id"])]).round(3))
    for a, b in q.first_wrong.dropna()[:5]: print("   right:", a[:130], "\n   model:", b[:130])
