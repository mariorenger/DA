"""Round 80: program-of-thought baseline on CLADDER. The model writes a Python program that computes the asked quantity from the numbers
in the question and prints the answer; the program is executed (subprocess, timeout). No identification engine, no graph criterion
given: the model has to decide itself what to adjust for. Arms: pot_zero (instruction only), pot_demo (the four retrieved solved
examples of the product system, as text, then the program). Items where the program fails or prints no answer keep the plain-CoT answer
(the same fallback as the product system); the number of executed programs is reported.
    python -m hgcd.potcl --model Qwen/Qwen3-8B --tag q3-8b --outdir out --backend vllm"""
from __future__ import annotations
import argparse, os, re, subprocess, sys, tempfile
import pandas as pd
from .cladder import load
from .cladder4 import Gen, Retriever, make_sets, _log
from .reader import inputs

INSTR = ("Write a Python program (standard library only) that computes the quantity asked from the probabilities stated in the question, "
         "and prints exactly 'Answer: yes' or 'Answer: no'. Think about which variables the quantity has to be adjusted for, put the numbers "
         "from the question in the program, and put the program in one ```python code block. Do not write anything else after the code block.")


def build(q: str, demos=None):
    ex = ""
    if demos:
        ex = "Solved examples (reasoning in words):\n\n" + "\n\n".join(f"Question: {dq}\nReasoning: {str(reas).strip()}\nAnswer: {lab}" for dq, _, reas, lab in demos) + "\n\nNow the new question.\n\n"
    return [{"role": "system", "content": "You are a careful assistant for causal reasoning questions."},
            {"role": "user", "content": f"{ex}{q.strip()}\n\n{INSTR}"}]


def run_code(text: str, timeout: int = 10):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    if not m:
        return None, "nocode"
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "p.py")
        open(f, "w").write(m[-1])
        try:
            r = subprocess.run([sys.executable, "-I", f], capture_output=True, text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    ans = re.findall(r"answer\s*:\s*(yes|no)", r.stdout, re.I)
    return (ans[-1].lower(), "ok") if ans else (None, "error" if r.returncode else "noanswer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, choices=["q3-8b", "llama", "granite", "nemo", "phi4"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arms", nargs="+", default=["pot_zero", "pot_demo"], choices=["pot_zero", "pot_demo"])
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max_new", type=int, default=700)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rec = inputs()[a.tag]
    full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str)
    q = full.set_index("id").prompt.to_dict()
    ids = list(rec)[: a.n or None]
    ret = None
    if "pot_demo" in a.arms:
        _, pool = make_sets(full, "confirm", 1100)
        ret = Retriever(pool, full)
    g = Gen(a.model, a.backend, "auto", False, 8192, 4)
    d = pd.DataFrame(dict(id=ids, label=[rec[i][2] for i in ids], b1=[rec[i][1] for i in ids]))
    for arm in a.arms:
        prompts = [g.prompt(build(q[i], ret.get(q[i], 4) if arm == "pot_demo" else None)) for i in ids]
        texts, toks = [], []
        for k in range(0, len(prompts), a.chunk):
            outs = g.generate(prompts[k:k + a.chunk], a.max_new)
            texts += [o[0][0] for o in outs]; toks += [o[0][1] for o in outs]
            _log(f"{arm}: chunk {k // a.chunk + 1} of {-(-len(prompts) // a.chunk)}")
        res = [run_code(t) for t in texts]
        d[arm] = [r[0] for r in res]; d[arm + "_status"] = [r[1] for r in res]; d["tok_" + arm] = toks; d[arm + "_text"] = texts
        d.to_csv(f"{a.outdir}/items.csv", index=False)
        _log(f"{arm} done: executed {sum(r[0] is not None for r in res)} of {len(res)}")


if __name__ == "__main__":
    main()
