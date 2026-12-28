"""Round 125: two filters on the same saved solutions. answer: the yes or no is right. number: the last computed numbers also contain the true effect (questions with one, else yes or no only).
Each filter gives the same count of training items: one solution of every solved question first, then further different ones, in an order fixed by seed 0.
usage: python3 tools/r125_select.py samples.jsonl.gz outdir [n_items]"""
import collections, gzip, json, os, random, re, sys; sys.path[:0] = [".", "tools"]
from r125_gate import right_number


def keep(q, s, rule):
    if s["pred"] != q["label"] or s["tokens"] >= 1500: return False
    return rule == "answer" or q["truth"] in (None, 0.0) or right_number(s["raw"], q["truth"])


def body(t):
    """The solution without its closing answer line, which the trainer writes again in one form."""
    return re.sub(r"[\s*#$]*(?:final\s+)?answer\s*:?[\s*$]*(?:\\boxed\{\s*)?(?:\\text\{\s*)?(?:yes|no)[\s*}.$]*$", "", t.strip(), flags=re.I).strip()


def select(Q, rule, n):
    rng = random.Random(0); C = []
    for q in Q:
        t = list(dict.fromkeys(body(s["raw"]) for s in q["samples"] if keep(q, s, rule))); rng.shuffle(t); C.append(t)
    out = []; r = 0
    while len(out) < n and any(len(t) > r for t in C):
        L = [dict(key=q["key"], prompt=q["prompt"], label=q["label"], trace=t[r]) for q, t in zip(Q, C) if len(t) > r]; rng.shuffle(L); out += L; r += 1
    return out[:n], sum(1 for t in C if t)


if __name__ == "__main__":
    Q = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 2100; os.makedirs(sys.argv[2], exist_ok=True); print(len(Q), "questions,", sum(len(q["samples"]) for q in Q), "solutions")
    for rule in ("answer", "number"):
        I, c = select(Q, rule, n); D = collections.defaultdict(lambda: [0, 0, 0])
        for q in Q:
            d = D[q["rule"]]; k = [keep(q, s, rule) for s in q["samples"]]; d[0] += len(k); d[1] += sum(k); d[2] += any(k)
        print(f"{rule}: {c} questions solved at least once, {len(I)} items"); print("   kept share by rule", {r: f"{100*d[1]/max(1, d[0]):.0f}% ({d[2]} questions)" for r, d in D.items()})
        with gzip.open(f"{sys.argv[2]}/items_{rule}.jsonl.gz", "wt") as f: f.writelines(json.dumps(x) + "\n" for x in I)
