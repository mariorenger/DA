"""Round 60c: where is the written value READ. Activation patching of the edited-number positions, intact into intervened,
per layer (Qwen3-8B; jobs from hgcd.matched).

For every job of hgcd.matched (one result position of an executable GSM8K chain, with a matched and an unmatched edit of
the written result), two readouts whose correct token is known exactly:
  copy    the first later equation that uses the value as an operand: the prefix runs through the (edited) step and the
          intact text up to that operand; the score is LD = log p(new value) - log p(true value) of the operand.
  answer  only when that equation is the final one: the prefix runs through the (edited) step and then "The answer is";
          LD = log p(implied answer) - log p(gold answer).
Runs: intact prefix (LD_ok), edited prefix (LD_ed), edited prefix with the residual-stream OUTPUT of decoder layer l
replaced at the token positions of the written number by its value in the intact run (LD_l), for every --stride-th layer.
Restoration r_l = (LD_ed - LD_l) / (LD_ed - LD_ok): 1 means the intact number at layer l alone restores the intact readout;
restore_true is the same ratio for log p(true readout) alone, the measure used for the value-specific control.
Controls at each layer: (post) the same number of positions AFTER the number in the edited step (the value may already have
been moved there); (other) the number positions of the matched run patched with the activations of the UNMATCHED run, a
different wrong value, whose restore_true (toward the true readout) should stay near 0 if the read is value specific.
Pairs whose intact and edited token sequences differ in length or outside the number span are skipped (Qwen tokenizes
digits one by one, so an edit with the same number of digits aligns).

    python -m hgcd.patchread --model Qwen/Qwen3-8B --device_map auto --jobs out/matched/jobs.json --outdir out
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .compress import msgs
from .gsmprop import TOK, fmt, tof
from .lm import LM
from .matched import next_word

T0 = time.time()


def _log(msg: str):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def _layers(lm: LM):
    m = lm.model
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        o = m
        try:
            for a in path.split("."):
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    raise RuntimeError("decoder layers not found")


def first_use(jb: Dict) -> Optional[Tuple[int, int, int]]:
    """(equation index k, char offset and length of the operand inside its step) of the first later equation using the value."""
    eqs, j = jb["eqs"], jb["j"]
    old = eqs[j]["rhs"]
    for k in range(j + 1, len(eqs)):
        e = eqs[k]
        a, _ = e["lhs_span"]
        st = jb["body"][e["step"]]
        for m in TOK.finditer(st[a:e["lhs_span"][1]]):
            try:
                if abs(tof(m.group(0)) - old) < 1e-9:
                    return k, a + m.start(), len(m.group(0).rstrip("."))
            except ValueError:
                continue
    return None


def build(lm: LM, jb: Dict, edit: str, readout: str):
    """Texts of the intact and the edited run, the char span of the number in both, the two candidate strings."""
    si, j = jb["si"], jb["j"]
    eq = jb["eqs"][j]
    ed = jb["edits"][edit]
    head = "".join(s + "\n\n" for s in jb["body"][:si])
    st_ok, st_ed = jb["body"][si], ed["steps"][-1]
    a, _ = eq["rhs_span"]
    fu = first_use(jb)
    if fu is None:
        return None
    k, off, olen = fu
    if readout == "copy":
        ek = jb["eqs"][k]
        if ek["step"] == si:
            return None
        mid = "".join(s + "\n\n" for s in jb["body"][si + 1:ek["step"]]) + jb["body"][ek["step"]][:off]
        cands = (fmt(ed["new"]), fmt(jb["true"]))
        after = next_word(jb["body"][ek["step"]][off + olen:])
        cands = tuple(x + after for x in cands)
    else:
        if k != len(jb["eqs"]) - 1 or jb["eqs"][k]["step"] == si:
            return None
        mid = "".join(s + "\n\n" for s in jb["body"][si + 1:jb["eqs"][k]["step"]]) + "The answer is"
        cands = (" " + fmt(ed["implied"]), " " + fmt(jb["gold"]))
    base = lm.prompt(msgs(jb["q"]), head)
    t_ok = base + st_ok + "\n\n" + mid
    t_ed = base + st_ed + "\n\n" + mid
    n0 = len(base) + a
    return t_ok, t_ed, (n0, n0 + len(fmt(jb["true"]))), (n0, n0 + len(fmt(ed["new"]))), cands, len(base) + len(st_ed)


def tok_span(lm: LM, text: str, span) -> Tuple[List[int], List[int]]:
    enc = lm.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < span[1] and e > span[0]]
    return enc["input_ids"], pos


class Patcher:
    """Forward hooks on decoder layers: record the output at given positions, or overwrite it."""

    def __init__(self, layers):
        self.layers = layers
        self.mode, self.pos, self.store, self.src = None, None, {}, {}
        self.h = [L.register_forward_hook(self._hook(i)) for i, L in enumerate(layers)]

    def _hook(self, i):
        def f(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            if self.mode == "rec":
                self.store[i] = hs[:, self.pos, :].detach().clone()
            elif self.mode == "patch" and i in self.src:
                hs = hs.clone()
                hs[:, self.pos, :] = self.src[i].to(hs.device, hs.dtype)
                return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
            return None
        return f

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def cand_lp(lm: LM, ids: List[int], cands: Tuple[str, str], prefix_text: str) -> np.ndarray:
    """Sum log-probability of each candidate after the prefix (one forward per candidate, prefix included)."""
    res = []
    for c in cands:
        full = lm.tok(prefix_text + c, add_special_tokens=False).input_ids
        if full[:len(ids)] != ids:
            return None
        x = torch.tensor([full], device=lm.device)
        lg = lm.model(input_ids=x).logits[0].float().log_softmax(-1)
        ct = full[len(ids):]
        res.append(sum(float(lg[len(ids) - 1 + t, ct[t]]) for t in range(len(ct))))
    return np.array(res)


def run_job(lm: LM, P: Patcher, jb: Dict, edit: str, readout: str, layer_ids: List[int], rng: random.Random,
            other: Optional[Dict] = None) -> List[Dict]:
    b = build(lm, jb, edit, readout)
    if b is None:
        return []
    t_ok, t_ed, sp_ok, sp_ed, cands, step_end = b
    ids_ok, pos_ok = tok_span(lm, t_ok, sp_ok)
    ids_ed, pos_ed = tok_span(lm, t_ed, sp_ed)
    if len(ids_ok) != len(ids_ed) or pos_ok != pos_ed or not pos_ed:
        return [dict(uid=jb["uid"], j=jb["j"], edit=edit, readout=readout, skipped="length")]
    diff = [i for i, (x, y) in enumerate(zip(ids_ok, ids_ed)) if x != y]
    if not diff or any(i not in pos_ed for i in diff):
        return [dict(uid=jb["uid"], j=jb["j"], edit=edit, readout=readout, skipped="diff")]
    enc_ed = lm.tok(t_ed, add_special_tokens=False, return_offsets_mapping=True)
    post_cand = [i for i, (s, e) in enumerate(enc_ed["offset_mapping"]) if s >= sp_ed[1] and e <= step_end]
    post = sorted(rng.sample(post_cand, min(len(pos_ed), len(post_cand)))) if post_cand else []
    P.mode = None
    lp_ok = cand_lp(lm, ids_ok, cands, t_ok)
    lp_ed = cand_lp(lm, ids_ed, cands, t_ed)
    if lp_ok is None or lp_ed is None:
        return [dict(uid=jb["uid"], j=jb["j"], edit=edit, readout=readout, skipped="boundary")]
    ld_ok, ld_ed = lp_ok[0] - lp_ok[1], lp_ed[0] - lp_ed[1]
    x_ok = torch.tensor([ids_ok], device=lm.device)
    sources = {"num": (x_ok, pos_ed)}
    if post:
        sources["post"] = (x_ok, post)
    if other is not None:
        bo = build(lm, jb, "unmatched", readout)
        if bo is not None:
            ids_o, pos_o = tok_span(lm, bo[1], bo[3])
            if len(ids_o) == len(ids_ed) and pos_o == pos_ed:
                sources["other"] = (torch.tensor([ids_o], device=lm.device), pos_ed)
    rows = []
    for kind, (xs, pp) in sources.items():
        P.mode, P.pos, P.store = "rec", pp, {}
        lm.model(input_ids=xs)
        cache = dict(P.store)
        for l in layer_ids:
            P.mode, P.pos, P.src = "patch", pp, {l: cache[l]}
            lp = cand_lp(lm, ids_ed, cands, t_ed)
            ld = lp[0] - lp[1]
            den = ld_ed - ld_ok
            dt = lp_ok[1] - lp_ed[1]
            rows.append(dict(uid=jb["uid"], j=jb["j"], si=jb["si"], kind=jb["kind"], edit=edit, readout=readout,
                             patch=kind, layer=l, n_pos=len(pp), ld_ok=ld_ok, ld_ed=ld_ed, ld=ld,
                             lp_new=lp[0], lp_true=lp[1], lp_true_ok=lp_ok[1], lp_true_ed=lp_ed[1],
                             restore=(ld_ed - ld) / den if abs(den) > 1e-6 else float("nan"),
                             # restoration of the log-probability of the TRUE readout alone: the value-specific measure
                             # (a patch from another wrong value can lower log p(new) without raising log p(true))
                             restore_true=(lp[1] - lp_ed[1]) / dt if abs(dt) > 1e-6 else float("nan"), skipped=""))
        P.mode, P.src = None, {}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--jobs", required=True, help="jobs.json written by hgcd.matched")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max_jobs", type=int, default=400)
    ap.add_argument("--max_hours", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device_map", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f"{args.outdir}/args.json", "w"), indent=1)
    rng = random.Random(args.seed)
    jobs = json.load(open(args.jobs))
    jobs = [jb for jb in jobs if "matched" in jb["edits"]][:args.max_jobs]
    lm = LM(args.model, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
    layers = _layers(lm)
    L = len(layers)
    layer_ids = sorted(set(range(0, L, args.stride)) | {L - 1})
    P = Patcher(layers)
    _log(f"loaded {args.model}: {L} layers, patching {layer_ids}; {len(jobs)} jobs")
    rows = []
    for n, jb in enumerate(jobs):
        if (time.time() - T0) / 3600 > args.max_hours:
            _log(f"max_hours reached after {n} jobs")
            break
        for readout in ("copy", "answer"):
            rows += run_job(lm, P, jb, "matched", readout, layer_ids, rng, other=jb)
            rows += run_job(lm, P, jb, "unmatched", readout, layer_ids, rng)
        if n % 10 == 0:
            pd.DataFrame(rows).to_csv(f"{args.outdir}/patch.csv", index=False)
    P.remove()
    d = pd.DataFrame(rows)
    d.to_csv(f"{args.outdir}/patch.csv", index=False)
    if len(d) and "restore" in d:
        ok = d[(d.skipped == "") & ((d.ld_ed - d.ld_ok).abs() > 1)]
        if len(ok):
            s = ok.groupby(["readout", "edit", "patch", "layer"]).restore.median().unstack("layer").round(2)
            _log("median restoration (|LD_ed - LD_ok| > 1 nat)\n" + s.to_string())
    _log(f"skipped: {d.skipped.value_counts().to_dict() if len(d) else {}}")
    _log("done")


if __name__ == "__main__":
    main()
