"""Gate of Round 126 on the token ids that train() itself uses (hgcd.distill.encode). For each opening-only question the trained ids must be an exact prefix of the ids of the full solution of the same question, with no end token and nothing cut by the length limit; a full solution must end with the end token.
usage: HF_HUB_OFFLINE=1 python3 tools/r126_gate.py"""
import sys, types; sys.path[:0] = [".", "tools"]
from transformers import AutoTokenizer
import hgcd.alltrace as A, hgcd.distill as D
from hgcd.lm import LM
ARMS = dict(local=dict(fmt="local", n_train=1500, n_methods=200, methods_add=0, header_n=400, collider_n=0), direct3=dict(fmt="direct", n_train=4500, n_methods=200, methods_add=400, header_n=1200, collider_n=0))
if __name__ == "__main__":
    good = True
    for m in ("Qwen/Qwen3-8B", "NousResearch/Meta-Llama-3.1-8B-Instruct"):
        tok = AutoTokenizer.from_pretrained(m); pr = lambda x: LM.prompt(types.SimpleNamespace(tok=tok), x)
        for arm, k in ARMS.items():
            a = types.SimpleNamespace(**k); I = A.training(a); full = {x["prompt"]: x[k["fmt"]] for x in A.build(k["header_n"], 12, (7, 8, 9))}; E = [D.encode(tok, pr, it, "trace", 2600) for it in I]; n = pre = eos = cut = old = tokens = bad = 0
            for it, (ids, lab, np_, _) in zip(I, E):
                t = [x for x in lab if x != -100]; tokens += len(t); cut += len(ids) >= 2600
                if not it.get("open"): bad += t[-1] != tok.eos_token_id; continue
                f = [x for x in D.encode(tok, pr, dict(it, trace=full[it["prompt"]], open=False), "trace", 9999)[1] if x != -100]; n += 1; pre += f[:len(t)] == t; eos += tok.eos_token_id in t; w = D._tok(tok, "", it["trace"], 2600)[0][:-1]; old += f[:len(w)] == w
            ok = pre == n and not eos and not cut and not bad; good &= ok
            print(f"{m} {arm}: {len(I)} questions, {tokens} target tokens, opening only {n}, exact prefix {pre} (old code {old}), end token inside {eos}, cut by the limit {cut}, full solutions without an end token {bad} -> {'pass' if ok else 'FAIL'}")
    print("GATE", "PASS" if good else "FAIL"); sys.exit(not good)
