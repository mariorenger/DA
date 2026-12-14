"""Round 76: the language model writes the final answer from the engine's report (engine as tool or retrieval, model as reader).

For each item whose saved translation the engine answers, the model receives the question and the engine report and writes a short
answer ending with "Answer: yes/no". Items the engine refuses keep the plain-CoT answer (as in the Engine system).
Arms: read_full    report with the engine verdict line,
      read_value   report without the verdict line: the model must apply the stated rule to the computed value,
      read_check   report with the verdict, plus a warning that the report came from a machine translation and may be wrong.
    python -m hgcd.reader --model Qwen/Qwen3-8B --tag q3-8b --outdir out --arms read_full read_value read_check
"""
from __future__ import annotations

import argparse, base64, gzip, json, os, re, time
import pandas as pd

from .cladder import load, parse_yes
from .cladder4 import Gen, _log, with_sentinel
from .verbalize import explain

SYS = "You are a careful assistant for causal reasoning questions."
TAIL = {
    "read_full": "Using the report, write a short answer to the question: two or three sentences on the result, then end with Answer: yes or Answer: no.",
    "read_value": "The report gives the computed quantity and the rule for turning it into yes or no. Apply the rule yourself, explain the result in two or three sentences, then end with Answer: yes or Answer: no.",
    "read_check": "The report was produced from a machine translation of the question and may contain mistakes. Check it against the question. Write a short answer in two or three sentences, then end with Answer: yes or Answer: no. If the report contradicts the question, answer from your own reasoning.",
}


def inputs():
    from .r76_inputs import BLOB
    return json.loads(gzip.decompress(base64.b64decode(BLOB)))


def report_text(text: str, arm: str) -> str:
    if arm == "read_value":
        return "\n".join(ln for ln in text.split("\n") if not ln.startswith("Answer:"))
    return text


def build(question: str, text: str, arm: str) -> list:
    body = f"{question.strip()}\n\nA causal-inference engine analysed this question. Its report:\n{report_text(text, arm)}\n\n{TAIL[arm]}"
    return [{"role": "system", "content": SYS}, {"role": "user", "content": body}]


def evidence_for(j0):
    try:
        j = json.loads(j0) if j0 else None
        return explain(j) if isinstance(j, dict) else None
    except Exception:                                          # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, choices=["q3-8b", "llama", "granite", "nemo"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arms", nargs="+", default=["read_full", "read_value", "read_check"], choices=list(TAIL))
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max_new", type=int, default=260)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=8192)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rec = inputs()[a.tag]
    full = load("full_v1.5_default.csv")
    full["id"] = full["id"].astype(str)
    q = full.set_index("id").prompt.to_dict()
    ids = list(rec)[: a.n or None]
    rows = []
    for i in ids:
        j0, b1, label = rec[i]
        ev = evidence_for(j0)
        rows.append(dict(id=i, label=label, plain_nothink=b1, verdict=ev["verdict"] if ev else None, mode=ev["mode"] if ev else "fallback",
                         evidence=ev["text"] if ev else None))
    d = pd.DataFrame(rows)
    use = d[d.evidence.notna()].index.tolist()
    _log(f"{a.tag}: {len(d)} items, engine answers {len(use)}")
    g = Gen(a.model, a.backend, "auto", False, a.max_len, 4)
    for arm in a.arms:
        prompts = [g.prompt(build(q[d.id[i]], d.evidence[i], arm)) for i in use]
        outs = g.generate(prompts, a.max_new)
        col, tok = [None] * len(d), [0] * len(d)
        for i, o in zip(use, outs):
            t, nt = o[0]
            col[i], tok[i] = t, nt
        d[arm + "_text"], d["tok_" + arm] = col, tok
        d[arm] = [parse_yes(t) if isinstance(t, str) else None for t in col]
        _log(f"{arm} done")
        d.to_csv(f"{a.outdir}/items.csv", index=False)
    _log("finished")


if __name__ == "__main__":
    main()
