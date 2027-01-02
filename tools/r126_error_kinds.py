"""Post hoc (02/01/2027): the wrong answers of the corrected `local` runs on the sealed pairs of Round 126, sorted by what is wrong in the formula. No GPU.
desc     the formula adjusts for a variable that is a descendant of X; self: and the output itself lists that variable among the descendants of X
raw      the formula is the raw difference although an open backdoor path exists
other    the formula adjusts for another variable that is not valid
Usage: STAGE3=new python3 tools/r126_error_kinds.py"""
import collections, re, sys; sys.path[:0] = [".", "tools"]
exec(open("tools/r117_search_lines.py").read().split('for m in ("q3"')[0])      # parts(), norm(), the pairs
desc = lambda t: set(re.findall(r"V\d+", (re.search(r"^Descendants of X:.*So (.*)\.$", t, re.M) or [0, ""])[1]))
def used(t):
    f = re.findall(r"^Use (.*)$", t, re.M)
    return None if not f else (re.search(r"sum over (V\d+)", f[-1]) or [0, ""])[1]
def nm(t):
    m = re.search(r"Let (.*?)\.\n", t, re.S); return dict((a.split(" = ")[0], a.split(" = ")[-1]) for a in m.group(1).split("; ")) if m else {}
if __name__ == "__main__":
    for m in ("q3", "llama"):
        for s in ("main", "hard"):
            tot = collections.Counter()
            for i in S3.RUNS["local"]:
                x = pd.read_csv(S3.path(m, "local", i, "sealed_" + s)).set_index("key"); C = collections.Counter()
                for p in (p for p in R if p["set"] == s):
                    for k in "ab":
                        r = x.loc[p["id"] + k]; t = str(r.raw)
                        if r.pred == r.gold: continue
                        C["wrong"] += 1; g = p[k]["local"]; u = used(t); G = {nm(g)[v] for v in desc(g)}; name = nm(t).get(u, "") if u else ""
                        if u is None: C["no formula"] += 1
                        elif u == "": C["raw, and wrong" if used(g) != "" else "raw is right"] += 1
                        elif name in G: C["desc"] += 1; C["desc, self listed"] += u in desc(t)
                        elif used(g) and name == nm(g).get(used(g)): C["right formula"] += 1
                        else: C["other"] += 1
                print(m, s, "seed", i, dict(C)); tot += C
            print("  total", m, s, dict(tot))
