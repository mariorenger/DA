"""Round 85: edge-swap pairs (E4a) built from the text of CLADDER backadj questions.
A pair is (original question, question whose graph differs by one edge: added, removed or reversed) with the same surface wording, the same
two methods and the same names; the gold label of the perturbed question comes from the back-door rule, which agrees with the CLADDER gold on
1580 of 1580 backadj questions (tools/gate_backadj_labels.py). Only labels that flip are kept, so a model that does not read the edge cannot pass a pair.
The pairs come from the backadj questions outside the 1100 items of Rounds 74 to 85 (sealed set)."""
from __future__ import annotations

import random, re
from typing import Dict, List, Optional, Tuple

import networkx as nx

from .synth import backdoor_valid

_strip = lambda s: re.sub(r"^(the|a|an) ", "", s.strip().lower())


def parse_backadj(p: str) -> Optional[dict]:
    try:
        s = p.split("relationships: ", 1)[1]
        story, rest = s.split(" Method 1:", 1)
        sents, order, phrase_t, phrase_s, verbs, src_order, extra = [], [], {}, {}, {}, [], []
        for sent in re.split(r"(?<=\.)\s+", story.strip()):
            m = re.match(r"(.+?) (has a direct effect on|directly affects) (.+?)\.$", sent.strip())
            if not m:
                extra.append(sent.strip())
                continue
            src = _strip(m.group(1)); phrase_s[src] = m.group(1).strip(); verbs[src] = m.group(2)
            if src not in order:
                order.append(src)
            if src not in src_order:
                src_order.append(src)
            for t in re.split(r", and |, | and ", m.group(3)):
                if t.strip():
                    k = _strip(t); phrase_t[k] = t.strip()
                    sents.append((src, k))
                    if k not in order:
                        order.append(k)
        rest = "Method 1:" + rest
        m1 = re.search(r"Method 1: (.*?) Method 2:", rest).group(1); m2 = re.search(r"Method 2: (.*?) To understand", rest).group(1)
        q = re.search(r"To understand how (.+?) affects (.+?), is it", rest)
        z = lambda m: (lambda k: _strip(k.group(1)) if k else None)(re.search(r"according to (.+?)\.", m))
        return dict(edges=sents, order=order, src_order=src_order, extra=extra, phrase_t=phrase_t, phrase_s=phrase_s, verbs=verbs, x=_strip(q.group(1)), y=_strip(q.group(2)),
                    z1=z(m1), z2=z(m2), head=p.split("relationships: ", 1)[0] + "relationships: ", tail=" Method 1:" + rest.split("Method 1:", 1)[1])
    except Exception:
        return None


def label_of(edges, x, y, z1, z2) -> str:
    ren = {x: "X", y: "Y"}
    E = [(ren.get(a, a), ren.get(b, b)) for a, b in edges]
    val = lambda z: backdoor_valid(E, "X", "Y", set() if z is None else {ren.get(z, z)})
    v1, v2 = val(z1), val(z2)
    if v1 and v2:
        return "yes" if z1 is None else "no"
    return "yes" if v1 else "no"


def render(d: dict, edges) -> str:
    by: Dict[str, List[str]] = {}
    for a, b in edges:
        by.setdefault(a, []).append(b)
    sents = []
    for a in d["src_order"] + [n for n in d["order"] if n not in d["src_order"]]:
        if a not in by:
            continue
        subj = d["phrase_s"].get(a) or (d["phrase_t"][a][0].upper() + d["phrase_t"][a][1:])
        tg = [d["phrase_t"].get(b) or (d["phrase_s"][b][0].lower() + d["phrase_s"][b][1:]) for b in by[a]]
        lst = tg[0] if len(tg) == 1 else ", ".join(tg[:-1]) + " and " + tg[-1]
        sents.append(f"{subj} {d['verbs'].get(a, 'has a direct effect on')} {lst}.")
    return d["head"] + " ".join(sents + d["extra"]) + d["tail"]


def perturbations(d: dict) -> List[Tuple[str, tuple]]:
    E = list(dict.fromkeys(d["edges"])); nodes = d["order"]; out = []
    for e in E:
        out.append(("remove", [f for f in E if f != e]))
        if (e[1], e[0]) not in E:
            out.append(("reverse", [f for f in E if f != e] + [(e[1], e[0])]))
    for u in nodes:
        for v in nodes:
            if u != v and (u, v) not in E and (v, u) not in E:
                out.append(("add", E + [(u, v)]))
    ok = []
    for kind, es in out:
        g = nx.DiGraph(es)
        if nx.is_directed_acyclic_graph(g) and d["x"] in g and d["y"] in g:
            ok.append((kind, es))
    return ok


def build_e4a(full, exclude_ids, seed: int = 0, max_pairs: int = 0) -> List[dict]:
    """full: the CLADDER dataframe (columns id, prompt, label, query_type, graph_id, story_id)."""
    rng = random.Random(seed)
    b = full[(full.query_type == "backadj") & (~full.id.astype(str).isin(set(map(str, exclude_ids))))]
    pairs = []
    for _, r in b.iterrows():
        d = parse_backadj(r.prompt)
        if d is None:
            continue
        gold = label_of(d["edges"], d["x"], d["y"], d["z1"], d["z2"])
        if gold != r.label:
            continue
        cands = [(k, es) for k, es in perturbations(d) if label_of(es, d["x"], d["y"], d["z1"], d["z2"]) != gold]
        if not cands:
            continue
        kind, es = rng.choice(cands)
        pairs.append(dict(id=str(r.id), graph_id=r.graph_id, story_id=r.story_id, kind=kind, prompt_a=r.prompt, label_a=gold, prompt_b=render(d, es),
                          label_b=("no" if gold == "yes" else "yes")))
    rng.shuffle(pairs)
    return pairs[:max_pairs] if max_pairs else pairs


def get_e4a(path: str = "results/synth/e4a_pairs.jsonl.gz", seed: int = 0) -> List[dict]:
    """The sealed pairs: read from `path` when present, else rebuilt deterministically from the CLADDER text (the notebooks carry no data files)."""
    import gzip, json, os
    if os.path.exists(path):
        return [json.loads(l) for l in gzip.open(path, "rt")]
    from .cladder import load
    from .reader import inputs
    full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str)
    return build_e4a(full, list(inputs()["llama"]), seed=seed)


def partner_of(prompt: str, rng: random.Random) -> Optional[Tuple[str, str, str]]:
    """Edge-swap partner of a backadj question (any text that parse_backadj reads): (partner prompt, partner label, original label) or None."""
    d = parse_backadj(prompt)
    if d is None:
        return None
    gold = label_of(d["edges"], d["x"], d["y"], d["z1"], d["z2"])
    cands = [(k, es) for k, es in perturbations(d) if label_of(es, d["x"], d["y"], d["z1"], d["z2"]) != gold]
    if not cands:
        return None
    _, es = rng.choice(cands)
    return render(d, es), ("no" if gold == "yes" else "yes"), gold
