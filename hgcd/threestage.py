"""Round 118: untrained models on the twin questions of Round 117, five ways of asking; Round 120 adds programs (pot, pot_demo) and a forced start of the answer (own, swap). Every output is saved in full, the tool of the `read` arm is applied afterwards on CPU.
usage: python -m hgcd.threestage --model Qwen/Qwen3-8B --outdir out --data r118_input.json.gz"""
from __future__ import annotations
import argparse, glob, gzip, json, os, re, time
from .cladder import parse_yes as _parse

def parse_yes(t):
    """The parser of the earlier rounds; where it finds nothing, the last boxed yes or no counts (Llama ends with a box instead of Answer:)."""
    b = re.findall(r"\\boxed\{\s*(?:\\text\{)?\s*(yes|no)\b", t, re.I); return _parse(t) or (b[-1].lower() if b else None)

ANS = "\nThink step by step, then end with Answer: yes or Answer: no."
READ = "\nWrite only the graph, the numbers and what is asked, in the format of the examples. Do not answer."
RULES = """You answer questions about cause and effect. Find the variable to adjust for by searching the graph, one step per line, then compute.
The effect of X on Y may be computed after adjusting for a set S only if both hold. S contains no descendant of X. No path that enters X through a parent of X reaches Y once S is held fixed.
Search: start from the parents of X, going up. At a variable not in S, go on to its children; if you came to it from below, also to its parents. At a variable in S, stop, except that when you came to it from a parent you go on to its other parents. The same exception holds for a variable with a descendant in S.
If Y is reached the set is not valid, try the next one the numbers allow. Use the first valid set."""
CHOOSE = """You answer questions about cause and effect. State the graph and the numbers, choose the formula that the graph calls for, then compute.
The effect of X on Y may be computed after adjusting for a set S only if both hold. S contains no descendant of X. No path that enters X through a parent of X reaches Y once S is held fixed."""
POT = ("Write a Python program (standard library only) that computes the quantity asked from the probabilities stated in the question, "
       "and prints exactly 'Answer: yes' or 'Answer: no'. Think about which variables the quantity has to be adjusted for, put the numbers "
       "from the question in the program, and put the program in one ```python code block. Do not write anything else after the code block.")   # the text of Round 80
FORCE = "First I read the graph and choose the quantity to compute.\n{}\nNow I put in the numbers.\n"      # the start of the answer in the arms own and swap (Round 120)
RESULT = "First I read the graph and choose the quantity to compute.\n{}\nThe result is {:.4f}.\n"            # end_own, end_swap: the right formula, then a stated result, the right one or that of the twin
FORCED = ("own", "swap", "end_own", "end_swap")
BUDGET = dict(end_own=1500, end_swap=1500, own=1500, swap=1500, pot=1500, pot_demo=1500, cot=2000, hint=1500, read=1100, icl_direct=1500, icl_local=2800, think=6000)


def messages(arm, q, demos):
    if arm.startswith("pot"):
        ex = "Solved examples (reasoning in words):\n\n" + "\n\n".join(f"Question: {d['prompt']}\nReasoning: {d['direct'].strip()}\nAnswer: {d['label']}" for d in demos) + "\n\nNow the new question.\n\n" if arm == "pot_demo" else ""
        return [dict(role="system", content="You are a careful assistant for causal reasoning questions."), dict(role="user", content=f"{ex}{q['prompt'].strip()}\n\n{POT}")]
    if arm in ("cot", "think") + FORCED: return [dict(role="user", content=q["prompt"] + ANS)]
    if arm == "hint": return [dict(role="user", content=q["prompt"] + "\nThis is the correct formula for the question.\n" + q["hint"] + ANS)]
    tail = READ if arm == "read" else ANS; m = [] if arm == "read" else [dict(role="system", content=RULES if arm == "icl_local" else CHOOSE)]
    for d in demos:
        a = d["open"] if arm == "read" else d["local" if arm == "icl_local" else "direct"].rstrip() + "\nAnswer: " + d["label"]
        m += [dict(role="user", content=d["prompt"] + tail), dict(role="assistant", content=a.strip())]
    return m + [dict(role="user", content=q["prompt"] + tail)]


def start(arm, Q, end=None):
    """The forced start of the answer: the formula of the question itself (own) or of its twin (swap). Rows are all a questions, then all b questions in the same order."""
    if arm not in FORCED: return [""] * len(Q)
    k = len(Q) // 2; T = Q if arm.endswith("own") else Q[k:] + Q[:k]
    assert all(t["label"] != q["label"] and t["key"][:-1] == q["key"][:-1] for q, t in zip(Q, T)) or arm.endswith("own")
    if arm.startswith("end"): return [RESULT.format(q["hint"], end[t["key"]]) for q, t in zip(Q, T)]
    return [FORCE.format(t["hint"]) for t in T]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--outdir", required=True); ap.add_argument("--data", default="r118_input.json.gz")
    ap.add_argument("--arms", nargs="+", default=["cot", "hint", "read", "icl_direct", "icl_local"]); ap.add_argument("--sets", nargs="+", default=["main", "hard", "agree"]); ap.add_argument("--max_len", type=int, default=10240); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--gate", type=float, default=0.9); ap.add_argument("--cot_tokens", type=int, default=2000); ap.add_argument("--no_dev", action="store_true"); ap.add_argument("--timeout", type=int, default=7200); a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    import pandas as pd
    from . import cladder4 as C4
    Gen = C4.Gen; C4.GEN_TIMEOUT_S = a.timeout
    X = json.load(gzip.open(sorted(glob.glob(a.data, recursive=True))[0], "rt")); END = json.load(open("r120_end.json")) if any(x.startswith("end") for x in a.arms) else None; t0 = time.time(); g = Gen(a.model, backend="vllm", max_len=a.max_len); summ = {}
    for arm in a.arms:
        for s in ([] if a.no_dev or arm.startswith("end") else ["dev"]) + (["main"] if arm == "think" else [x for x in a.sets if x != "agree" or arm not in FORCED]):
            Q = [q for q in X["questions"] if q["set"] == s]; h = len(Q) // 2; Q = Q[:a.n] + (Q[h:h + a.n] if s != "agree" else []) if a.n else Q; F = start(arm, Q, END)
            P = [g.prompt(messages(arm, q, X["demos"]), thinking=arm == "think") + f for q, f in zip(Q, F)]; o = [r[0] for r in g.generate(P, a.cot_tokens if arm == "cot" else BUDGET[arm])]
            tx = [t for t, _ in o]; pred = [parse_yes(t.split("</think>")[-1]) if arm != "think" or "</think>" in t else None for t in tx]
            done = [re.search(r"Asked: .*(above|below) 0", t) is not None if arm == "read" else re.search(r"```(?:python)?\s*\n.*?```", t, re.S) is not None if arm.startswith("pot") else p is not None for t, p in zip(tx, pred)]
            d = pd.DataFrame(dict(key=[q["key"] for q in Q], qtype=[q["qtype"] for q in Q], rule=[q["rule"] for q in Q], gold=[q["label"] for q in Q], pred=pred, done=done, tokens=[n for _, n in o], raw=tx)); d["ok"] = d.pred == d.gold
            d.to_csv(f"{a.outdir}/items_{arm}_{s}.csv.gz", index=False); k = len(d) // 2; ok = d.ok.to_numpy()
            summ[f"{arm}_{s}"] = dict(n=len(d), acc=float(d.ok.mean()), pair=None if s == "agree" else float((ok[:k] & ok[k:]).mean()), done=float(d.done.mean()), tokens=float(d.tokens.mean()), minutes=(time.time() - t0) / 60)
            json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1); print(arm, s, summ[f"{arm}_{s}"], flush=True)
            if s == "dev" and arm not in ("think", "cot") + FORCED and d.done.mean() < a.gate: print(f"GATE: {arm} finishes {d.done.mean():.2f} of the development questions, its test questions are not asked", flush=True); break


if __name__ == "__main__": main()
