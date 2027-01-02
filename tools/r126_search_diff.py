"""Post hoc (02/01/2027): where does the written search of the corrected `local` runs first leave the algorithm, and how many lines differ? Sealed pairs of Round 126, only outputs whose reading part equals the reference. No GPU.
Usage: STAGE3=new python3 tools/r126_search_diff.py"""
import collections, difflib, sys; sys.path[:0] = [".", "tools"]
exec(open("tools/r117_search_lines.py").read().split('for m in ("q3"')[0])      # parts(), norm(), the pairs
KINDS = ("Numbers allow", "Parents", "Children", "Descendants", "Adjusting", "Go up")
for m in ("q3", "llama"):
    N, K, total = collections.Counter(), collections.defaultdict(list), 0
    for s, i in [(s, i) for i in S3.RUNS["local"] for s in ("main", "hard")]:
        x = pd.read_csv(S3.path(m, "local", i, "sealed_" + s)).set_index("key")
        for p in (p for p in R if p["set"] == s):
            for k in "ab":
                g, o = parts(p[k]["local"]), parts(str(x.loc[p["id"] + k, "raw"]))
                if o is None or g[0] != o[0]: continue
                a, b = [norm(l) for l in g[1]], [norm(l) for l in o[1]]; total += 1
                if a == b: continue
                N[min(6, sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal"))] += 1
                l = next(u for u, v in zip(a + [""] * 99, b + [""] * 99) if u != v); K[next((w for w in KINDS if l.startswith(w)), "state line")].append(o[2] == g[2])
    print(f"{m}: {total} outputs, {sum(N.values())} differ; by number of different lines (6 = six or more) {dict(sorted(N.items()))}; first different line, count and share with the right formula", {k: (len(v), round(100 * np.mean(v), 1)) for k, v in sorted(K.items(), key=lambda z: -len(z[1]))})
