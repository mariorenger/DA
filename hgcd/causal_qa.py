"""Causal question answering with an engine in the place of retrieval (the system of REVIEW.md, Direction decision 2).

    question text --(retrieve annotated examples, language model translates)--> formal specification
    specification --(identification engine, estimator engine)--> value and verdict
    value and trace --(deterministic account, optional rewrite by the model)--> text answer

`answer_question` takes a translator (a function from question text to a specification dict), so that the same code serves the
Kaggle runs, a local model, and tests with the gold specification. The verdict line of the text answer is fixed by the engine; a
rewrite by the language model must keep it (checked by `keeps_verdict`).

    python -m hgcd.causal_qa --demo        # prints the text answers for three gold specifications of the demonstration pool
"""
from __future__ import annotations

import json
import re
from typing import Callable, Optional

from .verbalize import explain


def answer_question(question: str, translate: Callable[[str], Optional[dict]], fallback: Optional[Callable[[str], str]] = None) -> dict:
    """Returns dict(answer, text, mode, spec). mode is principled, convention or fallback; fallback is used when the specification is
    invalid or the engine abstains, and its answer is marked as not engine-verified."""
    spec = translate(question)
    res = explain(spec) if isinstance(spec, dict) else None
    if res is not None:
        return dict(answer=res["verdict"], text=res["text"], mode=res["mode"], spec=spec)
    if fallback is not None:
        t = fallback(question)
        return dict(answer=_last_yes_no(t), text=t + "\n(Not verified by the engine: the question could not be put in a formal specification.)",
                    mode="fallback", spec=spec)
    return dict(answer=None, text="The question could not be put in a formal specification.", mode="abstain", spec=spec)


def _last_yes_no(t: str) -> Optional[str]:
    m = re.findall(r"\b(yes|no)\b", (t or "").lower())
    return m[-1] if m else None


def keeps_verdict(rewritten: str, verdict: str) -> bool:
    """A rewrite is accepted only when its final answer equals the engine verdict."""
    return _last_yes_no(rewritten) == verdict


def _demo():
    from . import cladder4 as c4
    full = c4.load("full_v1.5_default.csv")
    _, pool = c4.make_sets(full, "report", None)
    seen = set()
    for r in pool.itertuples():
        if r.query_type in ("ate", "nie", "ett") and r.query_type not in seen:
            j = c4.demo_json4(r, full)
            out = answer_question(r.prompt, lambda q, j=j: j)
            if out["mode"] == "abstain":
                continue
            seen.add(r.query_type)
            print("=" * 70, "\nQ:", r.prompt[-260:], "\n" + out["text"], f"\n[mode {out['mode']}, gold {r.label}]")
        if len(seen) == 3:
            break


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        _demo()
