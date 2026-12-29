"""Gate of Round 127 on the ids that train() uses: nothing cut, an end token exactly on full solutions, target tokens of the arms, no test question in the training files.
usage: HF_HUB_OFFLINE=1 python3 tools/r127_gate.py [branch|length|local]"""
import gzip, json, sys, types; sys.path[:0] = [".", "tools"]
from transformers import AutoTokenizer
import hgcd.alltrace as A, hgcd.distill as D
from hgcd.lm import LM
test = {json.loads(l)[k]["prompt"] for r in (116, 117, 126) for l in gzip.open(f"results/synth/twin_sealed_r{r}.jsonl.gz", "rt") for k in "ab"}; good = True
F = {n: [json.loads(l) for l in gzip.open(f"results/synth/r127_train_{n}.jsonl.gz", "rt")] for n in ("branch", "length")}
F["local (Round 126)"] = A.training(types.SimpleNamespace(fmt="local", n_train=1500, n_methods=200, methods_add=0, header_n=400, collider_n=0))
for n, I in F.items():
    if sys.argv[1:] and not n.startswith(sys.argv[1]): continue
    hit = sum(x["prompt"] in test for x in I); good &= not hit; print(n, len(I), "questions; also in a test set:", hit)
    for m in ("Qwen/Qwen3-8B", "NousResearch/Meta-Llama-3.1-8B-Instruct"):
        tok = AutoTokenizer.from_pretrained(m); pr = lambda x: LM.prompt(types.SimpleNamespace(tok=tok), x); T = cut = bad = 0
        for x in I:
            ids, lab, *_ = D.encode(tok, pr, dict(x, aux=[-1] * 5), "trace", 2400); t = [i for i in lab if i != -100]; T += len(t); cut += len(ids) >= 2400; bad += (t[-1] == tok.eos_token_id) == bool(x.get("open"))
        good &= not cut and not bad; print(f"   {m}: target tokens {T}, cut {cut}, wrong end {bad}")
print("GATE", "PASS" if good else "FAIL"); sys.exit(not good)
