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
    "read_v2": "The report is the result of an exact computation on the structure and the numbers in the question, and its conclusion is fixed. Do not recompute it and do not doubt it. Write a short answer in two or three sentences that explains the conclusion for the user by pointing to the structure and the result in the report, then end with Answer: yes or Answer: no, the same as the report's conclusion.",
    "read_partial": "The engine could not compute this quantity from the specification, so there is no verdict. Use the structure and the numbers above, reason step by step to the answer, and end with Answer: yes or Answer: no.",
    "read_check": "The report was produced from a machine translation of the question and may contain mistakes. Check it against the question. Write a short answer in two or three sentences, then end with Answer: yes or Answer: no. If the report contradicts the question, answer from your own reasoning.",
}


def inputs():
    from .r76_inputs import BLOB
    return json.loads(gzip.decompress(base64.b64decode(BLOB)))


def explain2(j: dict):
    """Evidence v2 (Round 77): the explain() report plus the reason of the verdict, so that the report is self-contained.
    backadj: validity of each adjustment set against the back-door criterion and the rule that decides between them.
    quantity types: the comparison of the computed value with the threshold, in words, with the polarity stated."""
    from .verbalize import explain
    from .cladder import threshold
    from .causalengine2 import backdoor_valid
    ev = explain(j)
    if ev is None:
        return None
    lines = ev["text"].split("\n")
    body, last = lines[:-1], lines[-1]
    q = j.get("query")
    nm = j.get("variables") or {}
    N = lambda v: nm.get(v, v)
    if q == "backadj":
        try:
            edges = [tuple(map(str, e)) for e in j["edges"] if len(e) == 2]
            X, Y = str(j.get("treatment", "X")), str(j.get("outcome", "Y"))
            s1, s2 = [str(v) for v in j.get("adjust1") or []], [str(v) for v in j.get("adjust2") or []]
            v1, v2 = backdoor_valid(edges, X, Y, set(s1)), backdoor_valid(edges, X, Y, set(s2))
            f = lambda S: "{" + ", ".join(map(N, S)) + "}" if S else "no variable"
            body.append(f"Method 1 adjusts for {f(s1)}: this {'is' if v1 else 'is not'} a valid back-door set for {N(X)} and {N(Y)}.")
            body.append(f"Method 2 adjusts for {f(s2)}: this {'is' if v2 else 'is not'} a valid back-door set for {N(X)} and {N(Y)}.")
            body.append("Rule: a valid set is more correct than an invalid one; when both are valid the smaller set is more correct.")
        except Exception:                                      # noqa: BLE001
            pass
    elif ev.get("value") is not None and q in ("ate", "ett", "nde", "nie", "correlation", "marginal", "collider_bias", "exp_away"):
        thr = threshold(q)
        greater = j.get("yes_if", "greater") == "greater"
        v = ev["value"]
        holds = (v > thr) if greater else (v < thr)
        if holds == (ev["verdict"] == "yes"):               # only when the comparison agrees with the engine verdict (convention values may not)
            body.append(f"Reading of the question: the answer is yes when the quantity is {'greater' if greater else 'less'} than {thr:g}. "
                        f"The value {v:+.3f} is {'' if holds else 'not '}{'greater' if greater else 'less'} than {thr:g}, so the answer is {ev['verdict']}.")
    ev = dict(ev)
    ev["text"] = "\n".join(body + [last])
    return ev


def partial_evidence(j: dict):
    """Round 78: the part of the specification that is available when the engine refuses (valid specification, no verdict): the
    structure, the quantity asked and the probabilities read from the question; no verdict, no value."""
    from .verbalize import QUANT, _graph_words
    if not isinstance(j, dict) or not j.get("edges"):
        return None
    try:
        nm = j.get("variables") or {}
        N = lambda v: nm.get(v, v)
        q = j.get("query")
        X, Y, C = j.get("treatment", "X"), j.get("outcome", "Y"), j.get("condition")
        lines = [f"Causal structure: {_graph_words(j)}."]
        if q in QUANT:
            lines.append("Quantity asked: " + QUANT[q].format(X=N(X), Y=N(Y), C=N(C) if C else "the selection variable") + ".")
            lines.append(f"The question is answered yes when the quantity is {'greater' if j.get('yes_if', 'greater') == 'greater' else 'less'} than 0.")
        elif q == "backadj":
            lines.append(f"Adjustment sets offered: {{{', '.join(map(N, j.get('adjust1') or [])) or 'none'}}} and {{{', '.join(map(N, j.get('adjust2') or [])) or 'none'}}}.")
        else:
            lines.append(f"Query type: {q}.")
        pr = j.get("probabilities") or []
        if pr:
            def fmt(p_):
                ev = ", ".join(f"{N(k)}={v}" for k, v in (p_.get("event") or {}).items())
                gv = ", ".join(f"{N(k)}={v}" for k, v in (p_.get("given") or {}).items())
                return f"P({ev}{' | ' + gv if gv else ''}) = {p_.get('p')}"
            lines.append("Probabilities read from the question: " + "; ".join(fmt(p_) for p_ in pr[:12]) + ".")
        return dict(verdict=None, mode="partial", text="\n".join(lines), value=None)
    except Exception:                                          # noqa: BLE001
        return None


def report_text(text: str, arm: str) -> str:
    if arm == "read_value":
        return "\n".join(ln for ln in text.split("\n") if not ln.startswith("Answer:"))
    return text


def build(question: str, text: str, arm: str) -> list:
    body = f"{question.strip()}\n\nA causal-inference engine analysed this question. Its report:\n{report_text(text, arm)}\n\n{TAIL[arm]}"
    return [{"role": "system", "content": SYS}, {"role": "user", "content": body}]


def evidence_for(j0, v2=False, partial=False):
    try:
        j = json.loads(j0) if j0 else None
        if partial:
            return (explain(j) is None and partial_evidence(j)) or None if isinstance(j, dict) else None
        return (explain2(j) if v2 else explain(j)) if isinstance(j, dict) else None
    except Exception:                                          # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, choices=["q3-8b", "llama", "granite", "nemo", "phi4"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--arms", nargs="+", default=["read_full", "read_value", "read_check"], choices=list(TAIL))   # read_v2 uses the evidence of explain2 for every arm of the run, so it is run alone
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max_new", type=int, default=260)   # read_partial needs room to reason: pass 1500 (the plain-CoT budget)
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
        ev = evidence_for(j0, v2=("read_v2" in a.arms), partial=("read_partial" in a.arms))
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
        if arm == "read_partial":          # as the plain-CoT arm of hgcd.cladder4.reasoned: force a final answer where none parses
            miss = [k for k, i in enumerate(use) if not isinstance(col[i], str) or parse_yes(col[i]) is None]
            if miss:
                fo = g.generate([prompts[k] + (col[use[k]] or "").rstrip() + "\n\nAnswer:" for k in miss], 4)
                for k, o in zip(miss, fo):
                    col[use[k]] = (col[use[k]] or "") + "\n\nAnswer:" + o[0][0]
            _log(f"{arm}: forced a final answer on {len(miss)} of {len(use)} items")
        d[arm + "_text"], d["tok_" + arm] = col, tok
        d[arm] = [parse_yes(t) if isinstance(t, str) else None for t in col]
        _log(f"{arm} done")
        d.to_csv(f"{a.outdir}/items.csv", index=False)
    _log("finished")


if __name__ == "__main__":
    main()
