"""Writes the two new training files of Round 127 in the form that `hgcd.alltrace --fmt self --items_file` reads, and checks them."""
import collections, gzip, hashlib, json, types
import hgcd.alltrace as A
def write(B, S):
    rest = [x for x in B if x["qtype"] not in ("ate", "ett")] + A.methods(200, 100); H = A.build(400, 12, (7, 8, 9)); ev = {p[k]["prompt"] for v in A.EVAL.values() for p in A.twins(*v) for k in "ab"}
    for n in ("branch", "length"):
        I = [dict(prompt=x["prompt"], trace=x["local"], label=x["label"]) for x in S[n] + rest] + [dict(prompt=x["prompt"], trace=x["open"], label=x["label"], open=True) for x in H]
        I = [x for x in I if x["prompt"] not in ev]; assert len({x["prompt"] for x in I}) == len(I)
        b = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in I).encode(); f = f"results/synth/r127_train_{n}.jsonl.gz"; open(f, "wb").write(gzip.compress(b, 9, mtime=0))
        print(f, len(I), "questions, yes", round(sum(x["label"] == "yes" for x in I) / len(I), 3), "sha256", hashlib.sha256(b).hexdigest())
