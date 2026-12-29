"""Why does the reading step plus program score 50 pairs for Qwen3-8B and 19 for Llama (post hoc, saved outputs)? Pairs right by type of question, the same with the written direction replaced by the reference direction, and with the reference reading except one part (graph or numbers) taken from the model. Usage: python3 tools/read_by_type.py"""
import re, sys; sys.path[:0] = [".", "tools"]
import numpy as np, pandas as pd, master_table as M, r118_steps as ST
def fix(k, t):      # only the word above or below is replaced; the names that the model gave to the variables stay
    w = re.search(r"^Asked: .*?(above|below)", ST.Q[k]["direct"], re.M)[1]; return re.sub(r"^(Asked: .*?)(?:above|below)", lambda m: m[1] + w, t, count=1, flags=re.M)
def hybrid(k, t, part):      # the reference reading with one part taken from the model, after the same repair of names as in the main analysis
    g = ST.Q[k]["direct"]; N = ST.names(g); t = re.sub(r"[ \t]+$", "", t[max(t.find("Let X"), 0):], flags=re.M)
    try: t = M.E.rename(t)
    except Exception: return ""
    m = re.search(r"^Let (.*?)\.?$", t, re.M); H = {c.strip(): n.strip() for c, n in (p.split(" = ", 1) for p in m[1].split("; ") if " = " in p)}; C = {c: N.get(n) for c, n in H.items()}; pre, _, post = g.partition("States:"); say = lambda c: C.get(c) or "U" + c      # a variable that the question does not have keeps a code of its own
    if part == "graph":
        L = [l for l in pre.split("\n") if " -> " not in l]; E = [(say(a.split()[-1]), say(c.split()[-1])) for a, b in (l.split(" -> ", 1) for l in t.split("States:")[0].split("\n")[1:] if " -> " in l) for c in b.rstrip(".").split(", ")]
        return L[0] + "\n" + "\n".join(f"x {a} -> x {b}" for a, b in E) + "\n" + "\n".join(L[1:]) + "States:" + post
    R = re.compile(r"^P\(\w+(?: \| [^)]*)?\) = [\d.]+$", re.M); new = [re.sub(r"\b(V\d+|X|Y)\b", lambda w: say(w[0]), l) for l in R.findall(t.split("Asked:")[0])]; a, b = post.split("Asked:", 1)
    return pre + "States:" + R.sub("", a) + "\n".join(new) + "\nAsked:" + b
if __name__ == "__main__":
    B = lambda v: "%.1f [%.1f, %.1f]" % M.boot(v.astype(float), np.arange(len(v)))
    for s in ("main", "hard"):
        W = {}
        for m, r in (("q3", "118"), ("llama", "118"), ("q14", "120")):
            d = pd.read_csv(f"results/r{r}/threestage_s{r}_{m}/items_read_{s}.csv.gz"); t = d.raw.fillna("").astype(str); id = d.key.str[:-1]
            for n, p in (("as written", [M.tool(q, x) for q, x in zip(d.qtype, t)]), ("direction given", [M.tool(q, fix(k, x)) for k, q, x in zip(d.key, d.qtype, t)]), ("only its graph", [M.tool(q, hybrid(k, x, "graph")) for k, q, x in zip(d.key, d.qtype, t)]), ("only its numbers", [M.tool(q, hybrid(k, x, "numbers")) for k, q, x in zip(d.key, d.qtype, t)])):
                ok = pd.Series(p == d.gold); g = ok.groupby(id).all(); q = d.qtype.groupby(id).first(); W[m, n] = g
                print(s, m, n, "| all", B(g.to_numpy()), "|", " | ".join(f"{a} pairs {B(g[q == a].to_numpy())} n {int((q == a).sum())}, no answer {100 * pd.Series(p)[(d.qtype == a).to_numpy()].isna().mean():.0f}%" for a in ("ate", "ett")))
        for n in ("as written", "direction given", "only its graph", "only its numbers"):
            e = (W["q3", n].astype(int) - W["llama", n].astype(int)); q = d.qtype.groupby(id).first(); print(s, n, "Qwen3-8B minus Llama", {a: B(e[z].to_numpy()) for a, z in (("all", q == q), ("ate", q == "ate"), ("ett", q == "ett"))})
