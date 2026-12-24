"""Round 110: the model answers back-door questions alone, by writing a derivation. No engine and no tool at inference; the engine only writes training derivations.
Two derivation formats over the same questions, the same edge line and the same verdict sentence:
  line   the format of Rounds 83 to 85: all back-door paths are written in one line, then each method is judged.
  local  every line needs only the lines above it: parents and children per variable, descendants of X, then for each method a search over (variable, direction)
         with a written queue (the reachability test of d-separation in the graph without the arrows out of X). The number of lines grows with the number of
         variables and not with the number of paths.
  read   (Round 112) the derivation of local, but the graph is read one sentence at a time, the name next to its symbol, in the order of the text; one more line reads
         the two methods. It replaces the single sorted edge line, which had to summarise the whole text at once.
  ans    no derivation, the answer only (baseline on the same questions).
All are deterministic functions of (names, edges, X, Y, methods), so the first wrong line of a generated derivation can be found exactly against the edges the
model itself wrote (`first_error`).
  python -m hgcd.localtrace --selftest
  python -m hgcd.localtrace --model Qwen/Qwen3-8B --load_in_4bit --fmt local --pairs --outdir out"""
from __future__ import annotations

import argparse, gzip, hashlib, json, os, random, re, time
from typing import Dict, List, Optional, Tuple

import networkx as nx

from .causalengine2 import backdoor_valid
from .pairs import label_of, parse_backadj, partner_of
from .synth import backdoor_paths, fmt_path

FMT = ("line", "local", "read")


def spec_of(prompt: str) -> Optional[dict]:
    d = parse_backadj(prompt)
    if d is None or (d["z1"] is None) == (d["z2"] is None):
        return None
    vs = [v for v in dict.fromkeys(list(d["order"]) + [d["x"], d["y"]] + [z for z in (d["z1"], d["z2"]) if z]) if v not in (d["x"], d["y"])]
    sym = {d["x"]: "X", d["y"]: "Y", **{v: f"V{i + 1}" for i, v in enumerate(vs)}}
    return dict(names=[("X", d["x"])] + [(sym[v], v) for v in vs] + [("Y", d["y"])], edges=sorted({(sym[a], sym[b]) for a, b in d["edges"]}), seq=list(dict.fromkeys((sym[a], sym[b]) for a, b in d["edges"])),
                z=[sym[z] if z else None for z in (d["z1"], d["z2"])])


def _verdict(v1, v2, z):
    if v1 and v2:
        e = 1 if z[0] is None else 2
        return f"Both are valid, the smaller set is more correct. Method {e} adjusts for nothing.", ("yes" if e == 1 else "no")
    if v1:
        return "Method 1 is valid and Method 2 is not.", "yes"
    return "Method 1 is not more correct.", "no"


def _line(s, g):
    E = s["edges"]; ps = backdoor_paths(g, set()); out = ["Back-door paths from X to Y: " + (", ".join(fmt_path(g, p) for p, _ in ps) or "none")]; val = []
    for k, z in enumerate(s["z"], 1):
        v = backdoor_valid(E, "X", "Y", {z} if z else set()); val.append(v)
        if z is None:
            op = ", ".join(fmt_path(g, p) for p, b in ps if not b)
            out.append(f"Method {k} adjusts for nothing: " + ("no back-door path exists, so it is valid." if not ps else "all back-door paths are blocked without adjustment, so it is valid."
                       if v else f"open back-door paths without adjustment: {op}, so it is not valid."))
        else:
            st = "; ".join(f"{fmt_path(g, p)}: {'blocked' if b else 'open'} given {z}" for p, b in backdoor_paths(g, {z})) or "no back-door path"
            out.append(f"Method {k} adjusts for {z}: {st}; " + (f"{z} is a descendant of X, so adjusting for it is not allowed." if z in nx.descendants(g, "X") else
                       f"all back-door paths are blocked by {z}." if v else f"a back-door path stays open given {z}."))
    return out, val


def _spread(g, start, nxt, arrow):
    """Breadth-first closure written as one lookup per variable: 'X->V1,Y; V1->none; Y->none'."""
    seen, q, parts = {start}, [start], []
    while q:
        v = q.pop(0); t = nxt[v]; parts.append(f"{v}{arrow}{','.join(t) or 'none'}")
        for u in t:
            if u not in seen:
                seen.add(u); q.append(u)
    return "; ".join(parts), seen - {start}


def _local(s, g):
    order = [k for k, _ in s["names"]]; key = {v: i for i, v in enumerate(order)}
    pa = {v: sorted(g.predecessors(v), key=key.get) for v in order}; ch = {v: sorted(g.successors(v), key=key.get) for v in order}
    j = lambda L: ",".join(L) or "none"
    out = ["Parents: " + "; ".join(f"{v}: {j(pa[v])}" for v in order), "Children: " + "; ".join(f"{v}: {j(ch[v])}" for v in order)]
    txt, desc = _spread(g, "X", ch, "->"); out.append(f"Descendants of X: {txt}. So {j(sorted(desc, key=key.get))}."); val = []
    for k, z in enumerate(s["z"], 1):
        if z in desc:
            out.append(f"Method {k} adjusts for {z}: {z} is a descendant of X, so Method {k} is not valid."); val.append(False); continue
        anc = set()
        if z:
            t, anc = _spread(g, z, pa, "<-"); anc = anc | {z}
            out.append(f"Method {k} adjusts for {z}: {z} is not a descendant of X. Ancestors of {z}: {t}. Opened as colliders: {j(sorted(anc, key=key.get))}.")
        else:
            out.append(f"Method {k} adjusts for nothing. Opened as colliders: none.")
        q = [(p, "up") for p in pa["X"]]; seen = set(q); w = lambda Q: ", ".join(f"{a} {b}" for a, b in Q) or "empty"; reached = False
        out.append(f"Go up from X. Queue: {w(q)}")
        while q:
            v, d = q.pop(0)
            if v == "Y":
                out.append(f"Y {d}: Y is reached."); reached = True; break
            up, down = [], []
            if d == "up":
                why = "adjusted, stop" if v == z else "free"
                if v != z: up, down = pa[v], ch[v]
            else:
                if v != z: down = ch[v]
                if v in anc: up = pa[v]
                why = ("collider open" if v in anc else "collider closed") + (", adjusted" if v == z else ", chain free")
            new = [(u, "up") for u in up if u != "X"] + [(u, "down") for u in down if u != "X"]
            for x in new:
                if x not in seen:
                    seen.add(x); q.append(x)
            out.append(f"{v} {d}: {why}." + ("" if v == z and d == "up" else f" Next {w(new)}.") + f" Queue: {w(q)}")
        val.append(not reached)
        out.append(f"Method {k} is " + ("not valid." if reached else "valid, Y is not reached."))
    return out, val


def _reading(s) -> List[str]:
    """One line per sentence of the text (consecutive edges with the same cause), then the two methods."""
    n = dict(s["names"]); G = []
    for a, b in s.get("seq") or s["edges"]:
        if not G or G[-1][0] != a: G.append((a, []))
        G[-1][1].append(b)
    return [f"{n[a]} {a} -> " + ", ".join(f"{n[b]} {b}" for b in B) for a, B in G] + ["; ".join(f"Method {k} adjusts for " + (f"{n[z]} {z}" if z else "nothing") for k, z in enumerate(s["z"], 1)) + "."]


def read_graph(raw: str, fmt: str):
    """(lines, names {symbol: name}, edges by symbol, number of lines up to the graph, name next to a symbol always agrees with the first line)"""
    L = [x.strip() for x in str(raw).split("\n") if x.strip()]; art = lambda v: re.sub(r"^(the|a|an) ", "", v.strip().lower())
    nm = {k: art(v) for k, v in re.findall(r"(\w+) = ([^;]+?)(?:;|\.$)", L[0].replace("Let ", ""))} if L else {}
    if fmt != "read": return L, nm, re.findall(r"(\w+)->(\w+)", L[1]) if len(L) > 1 else [], 2, True
    W, i, ok = [], 1, True
    while i < len(L) and " -> " in L[i]:
        a, bs = L[i].split(" -> ", 1); part = [x.strip().rsplit(" ", 1) for x in [a] + bs.split(", ")]
        ok &= all(len(x) == 2 and nm.get(x[1]) == art(x[0]) for x in part); W += [(part[0][-1], x[-1]) for x in part[1:]]; i += 1
    return L, nm, W, i, ok


def derive(s: dict, fmt: str) -> Tuple[str, str]:
    g = nx.DiGraph(); g.add_nodes_from(k for k, _ in s["names"]); g.add_edges_from(s["edges"])
    body, val = (_line if fmt == "line" else _local)(s, g)
    last, ans = _verdict(val[0], val[1], s["z"])
    return "\n".join(["Let " + "; ".join(f"{k} = {n}" for k, n in s["names"]) + "."] + (_reading(s) if fmt == "read" else [",".join(f"{a}->{b}" for a, b in s["edges"])]) + body + [last]), ans


def first_error(raw: str, prompt: str, fmt: str) -> str:
    """Kind of the first wrong line. The edges are compared with the text; every later line with what follows from the edges the model wrote."""
    s = spec_of(prompt); L, nm, W, i0, ok = read_graph(raw, fmt)
    if len(L) < 3: return "format"
    inv = {v: k for k, v in nm.items()}
    if set(inv) != {n for _, n in s["names"]} or nm.get("X") != dict(s["names"])["X"] or nm.get("Y") != dict(s["names"])["Y"]: return "names"
    true = {(inv[dict(s["names"])[a]], inv[dict(s["names"])[b]]) for a, b in s["edges"]}
    if set(W) != true or not ok: return "edges"
    z = [inv[dict(s["names"])[t]] if t else None for t in s["z"]]
    t, ans = derive(dict(names=list(nm.items()), edges=W, seq=W, z=z), fmt); T = t.split("\n") + [f"Answer: {ans}"]
    for i in range(i0, len(T)):
        if i >= len(L): return "cut"
        if L[i] != T[i]:
            h = T[i]
            if fmt == "read" and i == i0: return "method reading"
            return next((n for p, n in (("Back-door", "path list"), ("Parents", "table"), ("Children", "table"), ("Descendants", "descendants"), ("Method", "method line"), ("Go up", "search"),
                                        ("Answer", "answer"), ("Both", "verdict")) if h.startswith(p)), "search")
    return "none"


def verdicts_of(raw: str) -> Dict[str, bool]:
    """The validity the model wrote for each method (search formats)."""
    v = {a: b == "valid" for a, b in re.findall(r"^Method (\d) is (valid|not valid)", raw, re.M)}
    v.update({a: False for a in re.findall(r"so Method (\d) is not valid", raw)}); return v


# ---- data

def cladder_graph(prompt: str) -> bool:
    from .synth import is_cladder_like
    s = spec_of(prompt); g = nx.DiGraph(); g.add_nodes_from(k for k, _ in s["names"]); g.add_edges_from(s["edges"])
    return is_cladder_like(g)


def train_items(n: int, seed: int, pairs: bool, fmt: str) -> List[dict]:
    """n training passes on generator-v3 questions (4 to 6 variables, no CLADDER graph); with pairs, n/2 questions each followed by its edge-swap partner."""
    from . import synth
    synth.COMPOUND = True
    base = synth.generate(n + 200, seed, types=["backadj"]); rng = random.Random(1000 + seed); out = []
    for it in base:
        qs = [(it["prompt"], it["label"])]
        if pairs:
            q = partner_of(it["prompt"], rng)
            if q is None or cladder_graph(q[0]): continue        # an edge swap can produce a CLADDER graph, which must stay unseen
            qs.append((q[0], q[1]))
        new = []
        for p, lab in qs:
            t, ans = derive(spec_of(p), "line" if fmt == "ans" else fmt); assert ans == lab, (p, ans, lab)
            new.append(dict(prompt=p, trace=t, label=lab, aux=[-1] * 5))
        out += new
        if len(out) >= n: break
    return out[:n]


def big_graph(rng: random.Random, n: int) -> Optional[nx.DiGraph]:
    """7 to 10 variables and n to n + 4 edges (training graphs have 4 to 6 variables and at most 6 edges). Y never causes X."""
    nodes = ["X", "Y"] + [f"V{i}" for i in range(1, n - 1)]; o = nodes[:]; rng.shuffle(o)
    g = nx.DiGraph(); g.add_nodes_from(nodes); g.add_edges_from(rng.sample([(a, b) for i, a in enumerate(o) for b in o[i + 1:]], rng.randint(n, n + 4)))
    return g if nx.is_weakly_connected(g) and not nx.has_path(g, "Y", "X") else None


def n_paths(prompt: str) -> int:
    s = spec_of(prompt); g = nx.DiGraph(); g.add_nodes_from(k for k, _ in s["names"]); g.add_edges_from(s["edges"])
    return len(backdoor_paths(g, set()))


def big_pairs(n: int, seed: int, lo: int = 7, hi: int = 10) -> List[dict]:
    """Edge-swap pairs on larger random graphs, half of them with three or more back-door paths in one of the two graphs, balanced in the label of the first question."""
    from . import synth
    keep, comp = synth.random_graph, synth.COMPOUND
    synth.random_graph, synth.COMPOUND = big_graph, True
    try:
        rng = random.Random(seed); out = []; cnt: Dict[tuple, int] = {}
        while len(out) < n:
            it = synth.make_item(rng, "backadj", rng.randint(lo, hi))
            q = partner_of(it["prompt"], rng) if it else None
            if q is None: continue
            np_ = [n_paths(it["prompt"]), n_paths(q[0])]; cell = (it["label"], max(np_) >= 3)
            if cnt.get(cell, 0) >= n / 4: continue
            cnt[cell] = cnt.get(cell, 0) + 1
            out.append(dict(id=f"big{seed}_{len(out)}", graph_id=f"n{it['n_nodes']}", story_id=f"b{len(out)}", kind="big", prompt_a=it["prompt"], label_a=it["label"], prompt_b=q[0], label_b=q[1], paths=np_))
        return out
    finally:
        synth.random_graph, synth.COMPOUND = keep, comp


HEAD = {"line": 2, "local": 4}      # lines that only restate the graph: names and edges, and for local the two neighbour tables


def graph_prefix(prompt: str, fmt: str) -> str:
    """The names and the graph as the format writes them, without the methods and without the tables."""
    s = spec_of(prompt); return "\n".join(derive(s, fmt)[0].split("\n")[:len(_reading(s)) if fmt == "read" else 2]) + "\n"


def header_items(n: int, seed: int, fmt: str) -> List[dict]:
    """n questions (edge-swap partners included) on graphs of 7 to 10 variables whose target stops before any reasoning, so that reading is trained at that size and reasoning is not."""
    out = []
    for x in big_pairs(n // 2, seed):
        for k in "ab":
            if fmt == "ans": out.append(dict(prompt=x["prompt_" + k], trace="", label=x["label_" + k], aux=[-1] * 5)); continue     # the baseline does see these answers
            s = spec_of(x["prompt_" + k]); t, _ = derive(s, fmt); h = len(_reading(s)) + 3 if fmt == "read" else HEAD[fmt]
            out.append(dict(prompt=x["prompt_" + k], trace="\n".join(t.split("\n")[:h]) + "\n", label=x["label_" + k], aux=[-1] * 5, open=True))
    return out


def selftest():
    import sys
    t0 = time.time(); n = 0; mx = 0
    from . import synth
    synth.COMPOUND = True; rng = random.Random(5)
    while time.time() - t0 < 20:
        it = synth.make_item(rng, "backadj", rng.randint(4, 10))
        if not it: continue
        for p, lab in [(it["prompt"], it["label"])] + [q[:2] for q in [partner_of(it["prompt"], rng)] if q]:
            s = spec_of(p)
            for f in FMT:
                t, a = derive(s, f); assert a == lab, (p, f, t); assert first_error(t + f"\nAnswer: {a}", p, f) == "none", t
            n += 1
    print("derivations equal to the back-door rule:", n)
    from .pairs import get_e4a
    m = 0
    for x in get_e4a():
        for k in "ab":
            s = spec_of(x["prompt_" + k])
            for f in FMT:
                t, a = derive(s, f); assert a == x["label_" + k], (x["prompt_" + k], t); assert first_error(t + f"\nAnswer: {a}", x["prompt_" + k], f) == "none", t
            m += 1
    print("E4a questions:", m)
    B = big_pairs(200, 1); k0 = 0
    for x in B:
        for k in "ab":
            for f in FMT:
                t, a = derive(spec_of(x["prompt_" + k]), f); assert a == x["label_" + k]; assert first_error(t + f"\nAnswer: {a}", x["prompt_" + k], f) == "none"; k0 += 1
    print("large-graph derivations:", k0)


def main():
    import numpy as np, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--model"); ap.add_argument("--outdir"); ap.add_argument("--fmt", choices=FMT + ("ans",)); ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--n_train", type=int, default=2000); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--accum", type=int, default=8); ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1400); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--train_hours", type=float, default=1.6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--load_in_4bit", action="store_true"); ap.add_argument("--device_map", default="auto")
    ap.add_argument("--e4a_from", type=int, default=0); ap.add_argument("--e4a_n", type=int, default=200); ap.add_argument("--big_n", type=int, default=60); ap.add_argument("--big_seed", type=int, default=9001)
    ap.add_argument("--big_file", default="", help="larger pairs read from a file instead of generated"); ap.add_argument("--cladder_n", type=int, default=165); ap.add_argument("--max_new", type=int, default=0)
    ap.add_argument("--header_n", type=int, default=0); ap.add_argument("--header_seed", type=int, default=5200); ap.add_argument("--gold_n", type=int, default=0, help="pairs of the larger set also answered with the right names and edge lines given")
    ap.add_argument("--adapter_glob", default="", help="evaluate a saved adapter instead of training")
    a = ap.parse_args()
    if a.selftest: return selftest()
    from . import distill as D
    from .cladder import load, parse_yes
    from .cladder4 import ANS
    from .lm import LM
    from .pairs import get_e4a
    a.arm = "ans" if a.fmt == "ans" else "trace"; a.epochs = 1.0; a.aux_lambda = 0.0; a.aux_layer = -1
    os.makedirs(a.outdir, exist_ok=True); json.dump(vars(a), open(f"{a.outdir}/args.json", "w"), indent=1)
    items = [] if a.adapter_glob else train_items(a.n_train, 100, a.pairs, a.fmt) + (header_items(a.header_n, a.header_seed, a.fmt) if a.header_n else [])
    D._log(f"{a.fmt} pairs={a.pairs}: {len(items)} items, md5 {hashlib.md5(''.join(i['prompt'] for i in items).encode()).hexdigest()[:12]}")
    lm = LM(a.model, device_map=a.device_map, load_in_4bit=a.load_in_4bit)
    if a.adapter_glob:
        import glob
        from peft import PeftModel
        g = sorted(glob.glob(a.adapter_glob, recursive=True)); assert len(g) == 1, g
        lm.model = PeftModel.from_pretrained(lm.model, os.path.dirname(g[0])); lm.model.eval(); info = dict(adapter=g[0])
    else: info = D.train(lm, items, a)
    D._log(str(info))
    summ = dict(fmt=a.fmt, pairs=a.pairs, train=info)

    def ev(name, P, qs, budget, pre=None):       # qs: (key, prompt, gold); raw outputs are written after every set
        n0 = [len(lm.tok(q[1]).input_ids) for q in qs]; o = sorted(range(len(qs)), key=lambda i: n0[i]); outs = [None] * len(qs)
        g = D.generate_eval(lm, [lm.prompt([{"role": "user", "content": qs[i][1] + ANS}]) + (pre[i] if pre else "") for i in o], argparse.Namespace(bs=a.bs, max_new=a.max_new or budget))
        for i, r in zip(o, g): outs[i] = (pre[i] if pre else "") + r
        d = pd.DataFrame(dict(key=[q[0] for q in qs], gold=[q[2] for q in qs], pred=[parse_yes(r) for r in outs], error=["" if a.fmt == "ans" else first_error(r, q[1], a.fmt) for r, q in zip(outs, qs)], raw=outs))
        d["ok"] = d.pred == d.gold; d.to_csv(f"{a.outdir}/items_{name}.csv.gz", index=False)
        s = dict(n=len(d), acc=float(d.ok.mean()), chain_right=float((d.error == "none").mean()), errors=d.error.value_counts().to_dict())
        if P:
            k = len(P); ok = d.ok.to_numpy(); s.update(pair=float(np.mean(ok[:k] & ok[k:])), orig=float(ok[:k].mean()), pert=float(ok[k:].mean()))
        summ[name] = s; json.dump(summ, open(f"{a.outdir}/summary.json", "w"), indent=1, default=str); D._log(f"{name} {s}")
    mk = lambda P: [(x["id"] + "a", x["prompt_a"], x["label_a"]) for x in P] + [(x["id"] + "b", x["prompt_b"], x["label_b"]) for x in P]
    b = 24 if a.fmt == "ans" else 420 if a.fmt == "line" else 700 if a.fmt == "local" else 760; B = 24 if a.fmt == "ans" else 1100 if a.fmt == "line" else 1300
    P = get_e4a()[a.e4a_from:a.e4a_from + a.e4a_n]
    if P: ev("e4a", P, mk(P), b)
    if a.big_file:
        import gzip
        with gzip.open(a.big_file, "rt") as f: P = [json.loads(l) for l in f][:a.big_n]
    else: P = big_pairs(a.big_n, a.big_seed) if a.big_n else []
    if P: ev("big", P, mk(P), B)
    if a.gold_n:
        G = P[:a.gold_n]; Q = mk(G); ev("gold", G, Q, B, [graph_prefix(q[1], a.fmt) for q in Q])
    if a.cladder_n:
        from .reader import inputs
        rec = inputs()["llama"]; full = load("full_v1.5_default.csv"); full["id"] = full["id"].astype(str); f = full.set_index("id")
        ids = [i for i in rec if f.loc[i, "query_type"] == "backadj"][:a.cladder_n]
        ev("cladder", [], [(i, f.loc[i, "prompt"], rec[i][2]) for i in ids], b)


if __name__ == "__main__":
    main()
