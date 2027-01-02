"""Gate of Round 129 on CPU, before training (REVIEW.md). Works on the token ids that train() itself uses. Writes results/synth/r129_gate.json, which the notebook builder reads, and 60 conversations to read by hand.
usage: HF_HUB_OFFLINE=1 python3 tools/r129_gate.py q3|llama talk.jsonl.gz"""
import gzip, hashlib, json, os, random, sys, types; sys.path[:0] = [".", "tools"]
from transformers import AutoTokenizer
import hgcd.alltrace as A, hgcd.distill as D, hgcd.selftalk as T
from hgcd.lm import LM
from r126_gate import ARMS
NAME = dict(q3="Qwen/Qwen3-8B", llama="NousResearch/Meta-Llama-3.1-8B-Instruct"); OUT = "results/synth/r129_gate.json"; MAX = 2400
# token ids of the 2100 causal questions as encoded by the code of Round 126 (commit 7dab80c), computed once with tools/r129_gate.py --old
if __name__ == "__main__":
    m = sys.argv[1]; tok = AutoTokenizer.from_pretrained(NAME[m]); pr = lambda x: LM.prompt(types.SimpleNamespace(tok=tok), x); I = A.training(types.SimpleNamespace(**ARMS["local"]))
    h = lambda E: hashlib.sha256(json.dumps([(e[0], e[1]) for e in E]).encode()).hexdigest(); E = [D.encode(tok, pr, it, "trace", MAX) for it in I]; G = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if "--old" in sys.argv: G.setdefault(m, {})["causal_ids"] = h(E); json.dump(G, open(OUT, "w"), indent=1); print(m, len(I), h(E)); sys.exit()
    R = [json.loads(l) for l in gzip.open(sys.argv[2], "rt")]; C = T.select(R, 2100); F = A.conversations(types.SimpleNamespace(mix_file=sys.argv[2], mix_n=2100, mix_sha=T.sha(C))); K = [D.encode(tok, pr, it, "trace", MAX) for it in F]
    bad = dict(instruction=0, label=0, end=0, format=0, cut=0, overlap=0); causal = {x["prompt"] for x in I}
    for it, (ids, lab, n, _) in zip(F, K):
        t = [x for x in lab if x != -100]; s = tok.decode(ids); bad["instruction"] += D.ANS.strip() in s; bad["label"] += tok.decode(t[:-1]).rstrip() != it["trace"].strip(); bad["end"] += t[-1] != tok.eos_token_id or t.count(tok.eos_token_id) != 1
        bad["format"] += ids[:n] != tok(pr([{"role": "user", "content": it["prompt"]}]), add_special_tokens=False).input_ids; bad["cut"] += len(ids) >= MAX; bad["overlap"] += it["prompt"] in causal
    same = h(E) == G[m]["causal_ids"]; tc, tg = (sum(x != -100 for e in X for x in e[1]) for X in (E, K)); ok = len(C) >= 1600 and same and not any(bad.values())
    a = sum(r["raw"] is not None for r in R); print(f"{m}: {len(R)} questions, {a} answered, {len(C)} conversations kept; causal token ids equal to Round 126: {same}; longest causal item {max(len(e[0]) for e in E)}, conversation {max(len(e[0]) for e in K)} of {MAX}; target tokens {tc} causal, {tg} conversation, all tokens {sum(len(e[0]) for e in E)} and {sum(len(e[0]) for e in K)}; {bad}")
    G[m].update(n=len(C), sha=T.sha(C), target_tokens=[tc, tg], ok=ok); json.dump(G, open(OUT, "w"), indent=1)
    for i, x in enumerate(random.Random(129).sample(C, 60)) if "--read" in sys.argv else []: print(f"\n[{i}] {x['prompt'][:300]!r}\n    -> {x['trace'][:160]!r}")
    print("GATE", "PASS, conversations still to be read by hand" if ok else "FAIL"); sys.exit(not ok)
