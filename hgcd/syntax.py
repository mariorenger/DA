"""Round 104: guaranteed-faithful syntactic rewordings of the E4a pairs, and the structure reader on them.

Round 102 (free rewriting by an LLM) lost 9 to 34 points but could not tell a rewriting that changed the structure from a reader error. Here the edge statements are
rendered from the graph by rule in four syntaxes the reader has not met (the structure is correct by construction and verified by a parser of the rendered text):
  passive  "B is directly affected by A and C."                       depends  "B is causally driven by A and C."
  chain    "A affects B, which in turn affects C." (a mediator with one parent and one child is folded into a chain sentence)
  changes  "Changes in A lead to changes in B." (one sentence per edge)
Everything else in the question (head, unobserved statement, the two methods, the final question) is the original text.
Arms: base (the four generator-v3 demonstrations in the original wording, as in Rounds 85 to 101) and div (four demonstrations written in four syntaxes other than the
tested one, leave-one-syntax-out; for the original wording the four new syntaxes).
  CPU gate (no model): python -m hgcd.syntax --gate
  run: python -m hgcd.syntax --model Qwen/Qwen3-8B --load_in_4bit --outdir out
"""
from __future__ import annotations

import argparse, json, os, re, time

import numpy as np

from .pairs import parse_backadj, label_of, _strip

VARIANTS = ["passive", "chain", "depends", "changes"]
T0 = time.time()


def _log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _cap(t):
    return t[0].upper() + t[1:]


def _names(d):
    nm = {}
    for k in d["order"]:
        nm[k] = d["phrase_t"].get(k) or (d["phrase_s"][k][0].lower() + d["phrase_s"][k][1:])
    return nm


def render_variant(d, edges, variant):
    nm = _names(d); E = list(dict.fromkeys(edges)); order = d["order"]
    par = {k: [a for a, b in E if b == k] for k in order}; chi = {k: [b for a, b in E if a == k] for k in order}
    if variant == "passive":
        sents = [f"{_cap(nm[t])} is directly affected by {_join([nm[a] for a in par[t]])}." for t in order if par[t]]
    elif variant == "depends":
        sents = [f"{_cap(nm[t])} is causally driven by {_join([nm[a] for a in par[t]])}." for t in order if par[t]]
    elif variant == "changes":
        sents = [f"Changes in {nm[a]} lead to changes in {nm[b]}." for a, b in E]
    elif variant == "chain":
        used, sents = set(), []
        mid = lambda k: len(par[k]) == 1 and len(chi[k]) == 1
        for b in order:
            if mid(b) and (par[b][0], b) not in used:
                a = par[b][0]; seq = [a, b]; used.add((a, b)); cur = b
                while mid(cur) and (cur, chi[cur][0]) not in used:
                    nxt = chi[cur][0]; used.add((cur, nxt)); seq.append(nxt); cur = nxt
                sents.append(f"{_cap(nm[seq[0]])} affects {nm[seq[1]]}" + "".join(f", which in turn affects {nm[x]}" for x in seq[2:]) + ".")
        rest = {}
        for a, b in E:
            if (a, b) not in used:
                rest.setdefault(a, []).append(b)
        for a in order:
            if a in rest:
                sents.append(f"{_cap(nm[a])} directly affects {_join([nm[b] for b in rest[a]])}.")
    else:
        raise ValueError(variant)
    return d["head"] + " ".join(sents + d["extra"]) + d["tail"]


def parse_variant(text, d, variant):
    """The inverse of render_variant (for the gate): the edge set stated by the rendered text."""
    nm = _names(d); inv = {v.lower(): k for k, v in nm.items()}
    body = text[len(d["head"]):text.rindex(d["tail"])]
    for x in d["extra"]:
        body = body.replace(x, "")
    sents = [s.strip() for s in re.split(r"(?<=\.)\s+", body.strip()) if s.strip()]
    key = lambda s: inv[s.strip().rstrip(".").lower()]
    splt = lambda s: [key(x) for x in re.split(r", and |, | and ", s)]
    out = set()
    for s in sents:
        if variant in ("passive", "depends"):
            m = re.match(r"(.+?) is (?:directly affected|causally driven) by (.+)\.$", s); t = key(m.group(1))
            out |= {(a, t) for a in splt(m.group(2))}
        elif variant == "changes":
            m = re.match(r"Changes in (.+?) lead to changes in (.+)\.$", s); out.add((key(m.group(1)), key(m.group(2))))
        else:
            m = re.match(r"(.+?) directly affects (.+)\.$", s)
            if m:
                a = key(m.group(1)); out |= {(a, b) for b in splt(m.group(2))}
            else:
                m = re.match(r"(.+?) affects (.+)\.$", s); seq = [key(m.group(1))] + [key(x) for x in m.group(2).split(", which in turn affects ")]
                out |= set(zip(seq[:-1], seq[1:]))
    return out


def variant_texts(pairs, variant):
    """texts of the a and b prompts of every pair in the variant ('orig' returns the original wording)."""
    out = []
    for key in ("prompt_a", "prompt_b"):
        for p in pairs:
            out.append(p[key] if variant == "orig" else render_variant(parse_backadj(p[key]), parse_backadj(p[key])["edges"], variant))
    return out


def has_chain(d):
    E = list(dict.fromkeys(d["edges"])); par = {k: [a for a, b in E if b == k] for k in d["order"]}; chi = {k: [b for a, b in E if a == k] for k in d["order"]}
    return any(len(par[k]) == 1 and len(chi[k]) == 1 for k in d["order"])


def gate(pairs):
    bad = 0; n = 0
    for p in pairs:
        for key in ("prompt_a", "prompt_b"):
            d = parse_backadj(p[key])
            for v in VARIANTS:
                t = render_variant(d, d["edges"], v); n += 1
                try:
                    ok = parse_variant(t, d, v) == set(d["edges"])
                except Exception:
                    ok = False
                if not ok:
                    bad += 1
                    if bad <= 3:
                        print("MISMATCH", v, t[len(d["head"]):][:300])
    print(f"gate: {n - bad}/{n} renderings parse back to the gold edge set")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B"); ap.add_argument("--outdir", default="/tmp/syn"); ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--device_map", default="auto"); ap.add_argument("--n_pairs", type=int, default=120); ap.add_argument("--bs", type=int, default=12); ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--gate", action="store_true"); ap.add_argument("--arms", nargs="+", default=["base", "div"])
    a = ap.parse_args()
    from .e4a_slice import DEMOS, pairs as _pairs
    pairs = _pairs()[:a.n_pairs]
    if a.gate:
        from .pairs import get_e4a
        full = get_e4a()
        print("slice", gate(pairs), "| all pairs", gate(full)); return
    from .lm import LM
    from .specread import FMT, answer_of, parse_spec, spec_text
    os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    user = lambda q: f"{FMT}\n\nQuestion: {q}"
    def turns_for(demo_texts):
        t = []
        for q, src in zip(demo_texts, DEMOS):
            t += [{"role": "user", "content": user(q)}, {"role": "assistant", "content": spec_text(parse_backadj(src))}]
        return t
    def demo_set(arm, tested):
        if arm == "base":
            return DEMOS
        syn = [v for v in VARIANTS if v != tested][:4]
        syn = (syn + [v for v in VARIANTS if v != tested])[:4]
        return [render_variant(parse_backadj(p), parse_backadj(p)["edges"], syn[i % len(syn)]) for i, p in enumerate(DEMOS)]
    n = len(pairs); res = {}
    for tested in ["orig"] + VARIANTS:
        texts = variant_texts(pairs, tested)
        chain_flag = [has_chain(parse_backadj(p["prompt_a"])) and has_chain(parse_backadj(p["prompt_b"])) for p in pairs]
        for arm in a.arms:
            turns = turns_for(demo_set(arm, tested)); outs = []
            for s in range(0, len(texts), a.bs):
                outs += lm.generate([lm.prompt(turns + [{"role": "user", "content": user(q)}]) for q in texts[s:s + a.bs]], max_new_tokens=a.max_new, batch_size=a.bs, stop=lm.tok.eos_token)
            ans = [answer_of(parse_spec(o)) for o in outs]
            ok = [bool(ans[i] == pairs[i]["label_a"] and ans[n + i] == pairs[i]["label_b"]) for i in range(n)]
            res[f"{tested}__{arm}"] = dict(pair_ok=ok, has_chain=chain_flag, raw=[o[:260] for o in outs])
            _log(f"{tested:8s} {arm:5s} pair acc {100 * np.mean(ok):.1f}  (chain-containing {100 * np.mean([o for o, c in zip(ok, chain_flag) if c]):.1f}, others {100 * np.mean([o for o, c in zip(ok, chain_flag) if not c]):.1f})")
            json.dump(res, open(f"{a.outdir}/summary.json", "w"))
    _log("done")


if __name__ == "__main__":
    main()
